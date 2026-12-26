"""Pure-Python Safetensors forensics & sharded index manifest scanner."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import ExtractedTemplate, Finding, ModelUnit, Severity
from ..unicode_utils import scan_unicode_anomalies
from .gguf import _fingerprint_extra_bytes

MAX_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB DoS cap
JINJA_RE = re.compile(r"(\{\{|\{%|\{#)")
URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
SUSPICIOUS_META_RE = re.compile(
    r"(?i)(powershell|invoke-expression|cmd\s*/c|/bin/sh|curl\s+http|wget\s+http|ignore\s+previous\s+instructions)"
)


@dataclass
class SafetensorsTensorInfo:
    name: str
    dtype: str
    shape: list[int]
    abs_start: int
    abs_end: int


@dataclass
class SafetensorsParsedFile:
    path: Path
    header_size: int
    data_start: int
    metadata: dict[str, Any] = field(default_factory=dict)
    duplicate_keys: list[str] = field(default_factory=list)
    tensors: list[SafetensorsTensorInfo] = field(default_factory=list)


def load_json_detect_duplicates(raw_text: str) -> tuple[Any, list[str]]:
    """Parse JSON while recording any duplicate object keys (parser differential check)."""
    duplicates: list[str] = []

    def _hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                duplicates.append(k)
            obj[k] = v
        return obj

    parsed = json.loads(raw_text, object_pairs_hook=_hook)
    return parsed, duplicates


def _is_path_traversal(rel_path: str, base_dir: Path) -> bool:
    if not rel_path:
        return True
    if rel_path.startswith(("/", "\\")) or ":" in rel_path:
        return True
    norm = rel_path.replace("\\", "/")
    parts = norm.split("/")
    if ".." in parts:
        return True
    try:
        resolved = (base_dir / norm).resolve()
        resolved.relative_to(base_dir.resolve())
        return False
    except (ValueError, OSError):
        return True


def scan_safetensors_unit(
    unit: ModelUnit,
) -> tuple[list[Finding], list[ExtractedTemplate], dict[Path, SafetensorsParsedFile]]:
    findings: list[Finding] = []
    templates: list[ExtractedTemplate] = []
    parsed_map: dict[Path, SafetensorsParsedFile] = {}

    st_files = [f for f in unit.files if f.detected_type in ("safetensors", "safetensors_invalid")]
    index_files = [
        f
        for f in unit.files
        if f.detected_type == "json" and f.path.name.lower().endswith(".index.json")
    ]

    for fi in st_files:
        if fi.detected_type == "safetensors_invalid":
            findings.append(
                Finding(
                    rule_id="SAFETENSORS-INVALID-HEADER",
                    severity=Severity.HIGH,
                    category="format",
                    title="Invalid .safetensors binary header",
                    description="Fail-closed alert: file uses .safetensors extension but fails Safetensors header validation.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"size={fi.size}, magic={fi.magic_hex}",
                )
            )
            continue

        try:
            with fi.path.open("rb") as fh:
                raw_len = fh.read(8)
                if len(raw_len) != 8:
                    raise ValueError("Truncated 8-byte header length")
                (hdr_len,) = struct.unpack("<Q", raw_len)
                if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES or (8 + hdr_len) > fi.size:
                    findings.append(
                        Finding(
                            rule_id="SAFETENSORS-OVERSIZED-HEADER",
                            severity=Severity.HIGH,
                            category="parser_safety",
                            title=f"Malformed or oversized Safetensors header ({hdr_len:,} bytes)",
                            description="Header length exceeds bounds or file size (possible parser DoS or corrupt artifact).",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"hdr_len={hdr_len}, file_size={fi.size}",
                        )
                    )
                    continue
                raw_hdr = fh.read(hdr_len).decode("utf-8", errors="strict")
        except (OSError, ValueError, UnicodeDecodeError) as exc:
            findings.append(
                Finding(
                    rule_id="SAFETENSORS-PARSE-ERROR",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title="Failed to parse Safetensors JSON header",
                    description=f"Fail-closed parse error: {exc}",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=str(exc),
                )
            )
            continue

        try:
            header_obj, dup_keys = load_json_detect_duplicates(raw_hdr)
        except json.JSONDecodeError as exc:
            findings.append(
                Finding(
                    rule_id="SAFETENSORS-INVALID-JSON",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title="Invalid JSON inside Safetensors header",
                    description=f"Fail-closed JSON parse failure: {exc}",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=str(exc),
                )
            )
            continue

        if not isinstance(header_obj, dict):
            continue

        if dup_keys:
            findings.append(
                Finding(
                    rule_id="SAFETENSORS-DUPLICATE-JSON-KEY",
                    severity=Severity.HIGH,
                    category="parser_differential",
                    title=f"Duplicate JSON keys in Safetensors header ({len(dup_keys)} found)",
                    description=(
                        "Duplicate keys in Safetensors JSON headers can cause parser differentials between "
                        "validators and loaders."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=", ".join(dup_keys[:8]),
                )
            )

        data_start = 8 + hdr_len
        meta = header_obj.get("__metadata__")
        parsed_file = SafetensorsParsedFile(
            path=fi.path,
            header_size=hdr_len,
            data_start=data_start,
            metadata=meta if isinstance(meta, dict) else {},
            duplicate_keys=dup_keys,
        )

        # Inspect __metadata__ for hidden chat templates, Unicode smuggling, URLs, or scripts
        if isinstance(meta, dict):
            for mk, mv in meta.items():
                if not isinstance(mv, str):
                    continue
                for anom in scan_unicode_anomalies(mv):
                    findings.append(
                        Finding(
                            rule_id="SAFETENSORS-META-UNICODE",
                            severity=Severity.HIGH,
                            category="obfuscation",
                            title=f"Hidden Unicode anomaly in Safetensors __metadata__['{mk}'] ({anom.kind})",
                            description="Invisible or bidirectional Unicode characters embedded in Safetensors metadata.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=anom.decoded_payload or anom.sample,
                        )
                    )
                if "template" in mk.lower() or JINJA_RE.search(mv):
                    templates.append(
                        ExtractedTemplate(
                            model_name=unit.name,
                            source_file=str(fi.path),
                            source_key=f"safetensors.__metadata__.{mk}",
                            content=mv,
                            sha256=hashlib.sha256(mv.encode("utf-8", errors="replace")).hexdigest(),
                            shard_index=fi.shard_index,
                            shard_count=fi.shard_count,
                        )
                    )
                if SUSPICIOUS_META_RE.search(mv):
                    findings.append(
                        Finding(
                            rule_id="SAFETENSORS-META-SUSPICIOUS",
                            severity=Severity.HIGH,
                            category="prompt_manipulation",
                            title=f"Suspicious command or directive in Safetensors __metadata__['{mk}']",
                            description="Safetensors metadata value contains shell or prompt-override strings.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=mv[:240],
                        )
                    )
                elif URL_RE.search(mv) and mk.lower() not in ("url", "repo_url", "homepage", "source"):
                    findings.append(
                        Finding(
                            rule_id="SAFETENSORS-META-URL",
                            severity=Severity.LOW,
                            category="external_callback",
                            title=f"External URL in Safetensors __metadata__['{mk}']",
                            description="Non-standard metadata field contains an external URL.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=URL_RE.search(mv).group(0)[:200],  # type: ignore[union-attr]
                        )
                    )

        # Validate tensor data_offsets for overlaps, gaps, OOB, and trailing polyglot payloads
        intervals: list[tuple[int, int, str]] = []
        max_end = data_start
        for tname, tinfo in header_obj.items():
            if tname == "__metadata__":
                continue
            if not isinstance(tinfo, dict) or "data_offsets" not in tinfo:
                continue
            offsets = tinfo["data_offsets"]
            if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(x, int) for x in offsets)):
                continue
            rel_s, rel_e = offsets
            abs_s, abs_e = data_start + rel_s, data_start + rel_e
            if rel_s < 0 or rel_e < rel_s or abs_e > fi.size:
                findings.append(
                    Finding(
                        rule_id="SAFETENSORS-OFFSET-OOB",
                        severity=Severity.HIGH,
                        category="parser_safety",
                        title=f"Invalid/out-of-bounds tensor offsets for '{tname}'",
                        description=f"Tensor range [{abs_s}, {abs_e}] exceeds file size {fi.size}.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"{tname}: offsets={offsets}, file_size={fi.size}",
                    )
                )
                break
            intervals.append((abs_s, abs_e, tname))
            parsed_file.tensors.append(
                SafetensorsTensorInfo(
                    name=tname,
                    dtype=str(tinfo.get("dtype", "")),
                    shape=list(tinfo.get("shape", [])) if isinstance(tinfo.get("shape"), list) else [],
                    abs_start=abs_s,
                    abs_end=abs_e,
                )
            )
            if abs_e > max_end:
                max_end = abs_e

        parsed_map[fi.path] = parsed_file

        if intervals:
            intervals.sort(key=lambda item: item[0])
            # Check leading gap between data_start and first tensor
            first_s, _, first_name = intervals[0]
            if first_s > data_start:
                _check_gap(fi.path, unit.name, data_start, first_s, f"header->{first_name}", findings)

            overlap_reported = False
            gap_findings = 0
            for i in range(1, len(intervals)):
                prev_s, prev_e, prev_name = intervals[i - 1]
                cur_s, cur_e, cur_name = intervals[i]
                if cur_s < prev_e and not overlap_reported:
                    overlap_reported = True
                    findings.append(
                        Finding(
                            rule_id="SAFETENSORS-OVERLAPPING-TENSORS",
                            severity=Severity.HIGH,
                            category="structural_anomaly",
                            title="Overlapping tensor byte ranges inside Safetensors file",
                            description=f"Tensors '{prev_name}' and '{cur_name}' overlap in physical byte offsets.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"{prev_name}[{prev_s}:{prev_e}] vs {cur_name}[{cur_s}:{cur_e}]",
                        )
                    )
                elif cur_s > prev_e and gap_findings < 5:
                    if _check_gap(fi.path, unit.name, prev_e, cur_s, f"{prev_name}->{cur_name}", findings):
                        gap_findings += 1

            # Check trailing bytes appended past final tensor
            if fi.size > max_end:
                excess = fi.size - max_end
                try:
                    with fi.path.open("rb") as fh:
                        fh.seek(max_end)
                        sample = fh.read(min(excess, 65536))
                    trimmed = sample.lstrip(b"\x00")
                    if trimmed:
                        sev, detail = _fingerprint_extra_bytes(trimmed)
                        findings.append(
                            Finding(
                                rule_id="SAFETENSORS-TRAILING-PAYLOAD",
                                severity=sev,
                                category="embedded_payload",
                                title=f"Trailing payload ({excess:,} bytes) appended after final Safetensors tensor",
                                description=f"Unreferenced bytes past final tensor offset contain non-zero data: {detail}.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"tensor_end={max_end}, file_size={fi.size}, {detail}",
                            )
                        )
                except OSError:
                    pass

    # Audit *.index.json manifests for weight_map path traversal & unreferenced shards
    for idx_fi in index_files:
        try:
            raw = idx_fi.path.read_text(encoding="utf-8", errors="replace")
            idx_data, dup_keys = load_json_detect_duplicates(raw)
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                Finding(
                    rule_id="INDEX-INVALID-JSON",
                    severity=Severity.SUSPICIOUS,
                    category="parser_safety",
                    title=f"Malformed sharded index file '{idx_fi.path.name}'",
                    description=f"Could not parse index JSON: {exc}",
                    file_path=str(idx_fi.path),
                    model_name=unit.name,
                    evidence=str(exc),
                )
            )
            continue

        if dup_keys:
            findings.append(
                Finding(
                    rule_id="INDEX-DUPLICATE-JSON-KEY",
                    severity=Severity.HIGH,
                    category="parser_differential",
                    title=f"Duplicate keys in sharded index '{idx_fi.path.name}'",
                    description="Duplicate keys in weight_map/index manifest can cause parser differentials.",
                    file_path=str(idx_fi.path),
                    model_name=unit.name,
                    evidence=", ".join(dup_keys[:8]),
                )
            )

        if not isinstance(idx_data, dict):
            continue
        weight_map = idx_data.get("weight_map")
        if not isinstance(weight_map, dict):
            continue

        referenced_files: set[str] = set()
        traversal_hits: list[str] = []
        for tensor_name, shard_rel in weight_map.items():
            if not isinstance(shard_rel, str):
                continue
            referenced_files.add(shard_rel)
            if _is_path_traversal(shard_rel, idx_fi.path.parent):
                traversal_hits.append(f"{tensor_name} -> {shard_rel}")

        if traversal_hits:
            findings.append(
                Finding(
                    rule_id="INDEX-WEIGHT-MAP-PATH-TRAVERSAL",
                    severity=Severity.CRITICAL,
                    category="path_traversal",
                    title=f"Path traversal in weight_map of '{idx_fi.path.name}'",
                    description=(
                        "weight_map references shard paths escaping the model directory (arbitrary local file read vector)."
                    ),
                    file_path=str(idx_fi.path),
                    model_name=unit.name,
                    evidence="; ".join(traversal_hits[:5])[:320],
                )
            )

        # Flag unreferenced sibling .safetensors files in the same directory
        if idx_fi.path.name.lower().endswith(".safetensors.index.json"):
            ref_basenames = {os.path.basename(r.replace("\\", "/")) for r in referenced_files}
            for st_fi in st_files:
                if st_fi.path.parent == idx_fi.path.parent and st_fi.path.name not in ref_basenames:
                    findings.append(
                        Finding(
                            rule_id="INDEX-UNREFERENCED-SHARD",
                            severity=Severity.SUSPICIOUS,
                            category="shard_anomaly",
                            title=f"Unreferenced Safetensors file '{st_fi.path.name}' alongside index",
                            description="Weight file sits in the model folder but is not listed in weight_map.",
                            file_path=str(st_fi.path),
                            model_name=unit.name,
                            evidence=f"index={idx_fi.path.name}",
                        )
                    )

    return findings, templates, parsed_map


def _check_gap(
    path: Path,
    model_name: str,
    start: int,
    end: int,
    label: str,
    findings: list[Finding],
) -> bool:
    gap_size = end - start
    if gap_size <= 0:
        return False
    try:
        with path.open("rb") as fh:
            fh.seek(start)
            sample = fh.read(min(gap_size, 65536))
    except OSError:
        return False
    trimmed = sample.lstrip(b"\x00")
    if not trimmed:
        return False
    sev, detail = _fingerprint_extra_bytes(trimmed)
    findings.append(
        Finding(
            rule_id="SAFETENSORS-NONZERO-GAP",
            severity=sev,
            category="embedded_payload",
            title=f"Non-zero hidden gap ({gap_size:,} bytes) inside Safetensors ({label})",
            description=f"Unreferenced space between tensors contains non-zero bytes: {detail}.",
            file_path=str(path),
            model_name=model_name,
            evidence=f"offset={start}, gap={gap_size}, {detail}",
        )
    )
    return True
