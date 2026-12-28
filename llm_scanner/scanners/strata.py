"""Zero-execution static security parser and structural forensics for Strata (.strata) containers."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import ExtractedTemplate, Finding, ModelUnit, Severity
from ..unicode_utils import scan_unicode_anomalies
from .gguf import _fingerprint_extra_bytes
from .safetensors import load_json_detect_duplicates

STRATA_MAGIC = b"STRATA\x00\x01"
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
STRATA_HEADER_FIXED_SIZE = 80
STRATA_SECTION_ENTRY_SIZE = 64
STRATA_DEFAULT_HEADER_ALIGN = 16384
MAX_STRATA_SECTIONS = 4096
MAX_STRATA_HEADER_SIZE = 64 * 1024 * 1024
MAX_MANIFEST_RAW_BYTES = 32 * 1024 * 1024
MAX_MANIFEST_DECOMP_BYTES = 32 * 1024 * 1024
INT64_MAX = (1 << 63) - 1
# shortcut: SHA-256 verified for sections <= 4 MiB to keep 50GB+ scans sub-second; add --verify-hashes flag if full-weight hashing is ever needed
SMALL_SECTION_VERIFY_CAP = 4 * 1024 * 1024

JINJA_DELIM_RE = re.compile(r"(\{\{|\{%|\{#)")


@dataclass
class StrataSection:
    index: int
    sec_id: int
    flags: int
    offset: int
    size: int
    sha256_hex: str


@dataclass
class StrataParsedFile:
    path: Path
    format_version: int
    file_type: int
    section_count: int
    manifest_offset: int
    manifest_size: int
    manifest_sha256_hex: str
    header_size: int
    sections: list[StrataSection] = field(default_factory=list)
    header_slack_sample: bytes = b""
    manifest_json: dict[str, Any] | None = None
    metadata_json: dict[str, Any] | None = None


class StrataParseError(Exception):
    pass


def _try_decompress_zstd(raw: bytes, max_output: int = MAX_MANIFEST_DECOMP_BYTES) -> tuple[bytes | None, str | None]:
    """Decompress a zstd frame using stdlib (3.14+) or optional zstandard/pyzstd if installed."""
    for modname in ("compression.zstd", "zstandard", "pyzstd"):
        try:
            mod = __import__(modname, fromlist=["*"])
        except ImportError:
            continue
        try:
            if modname == "zstandard":
                dec = mod.ZstdDecompressor()
                with dec.stream_reader(raw) as reader:
                    out = reader.read(max_output + 1)
            else:
                out = mod.decompress(raw)
            if len(out) > max_output:
                return None, f"Decompressed zstd manifest exceeds {max_output:,} B safety cap"
            return out, None
        except Exception as exc:
            return None, f"Corrupt zstd manifest stream ({modname}): {exc}"
    return None, None


def parse_strata_file(path: Path) -> StrataParsedFile:
    """Bounds-checked pure-Python parser for STRATA\\x00\\x01 container headers and section tables."""
    file_size = path.stat().st_size
    if file_size < STRATA_HEADER_FIXED_SIZE:
        raise StrataParseError(f"File too small for Strata header ({file_size} bytes < {STRATA_HEADER_FIXED_SIZE})")

    with path.open("rb") as fh:
        fixed = fh.read(STRATA_HEADER_FIXED_SIZE)
        if len(fixed) != STRATA_HEADER_FIXED_SIZE or fixed[:8] != STRATA_MAGIC:
            raise StrataParseError(f"Invalid Strata magic: {fixed[:8]!r}")

        format_version, file_type, section_count = struct.unpack("<IHH", fixed[8:16])
        _u1, _u2, manifest_offset, manifest_size = struct.unpack("<QQQQ", fixed[16:48])
        manifest_sha256_hex = fixed[48:80].hex()

        if section_count > MAX_STRATA_SECTIONS:
            raise StrataParseError(f"Excessive Strata section_count={section_count} (possible overflow)")

        table_bytes_len = section_count * STRATA_SECTION_ENTRY_SIZE
        table_end = STRATA_HEADER_FIXED_SIZE + table_bytes_len
        if table_end > file_size:
            raise StrataParseError(f"Strata section table ({table_end}) exceeds file size ({file_size})")

        table_bytes = fh.read(table_bytes_len)
        if len(table_bytes) != table_bytes_len:
            raise StrataParseError("Unexpected EOF reading Strata section table")

        sections: list[StrataSection] = []
        for idx in range(section_count):
            entry = table_bytes[idx * STRATA_SECTION_ENTRY_SIZE : (idx + 1) * STRATA_SECTION_ENTRY_SIZE]
            sec_id, flags, _r0, _r1, offset, size = struct.unpack("<IIIIQQ", entry[:32])
            sha_hex = entry[32:64].hex()
            sections.append(
                StrataSection(
                    index=idx,
                    sec_id=sec_id,
                    flags=flags,
                    offset=offset,
                    size=size,
                    sha256_hex=sha_hex,
                )
            )

        # Header ends at the first non-empty data region (typically 0x4000 = 16,384 B)
        first_offsets = [s.offset for s in sections if s.size > 0 and s.offset >= table_end]
        if manifest_size > 0 and manifest_offset >= table_end:
            first_offsets.append(manifest_offset)
        header_size = min(first_offsets) if first_offsets else min(max(table_end, STRATA_DEFAULT_HEADER_ALIGN), file_size)
        if header_size > MAX_STRATA_HEADER_SIZE:
            header_size = min(max(table_end, STRATA_DEFAULT_HEADER_ALIGN), file_size)

        slack_sample = b""
        slack_len = header_size - table_end
        if 0 < slack_len <= MAX_STRATA_HEADER_SIZE:
            slack_bytes = fh.read(slack_len)
            if any(slack_bytes):
                first_nz = next(i for i, b in enumerate(slack_bytes) if b != 0)
                slack_sample = slack_bytes[first_nz : first_nz + 65536]

    return StrataParsedFile(
        path=path,
        format_version=format_version,
        file_type=file_type,
        section_count=section_count,
        manifest_offset=manifest_offset,
        manifest_size=manifest_size,
        manifest_sha256_hex=manifest_sha256_hex,
        header_size=header_size,
        sections=sections,
        header_slack_sample=slack_sample,
    )


def _detect_disguised_binary_header(head: bytes) -> str | None:
    if len(head) >= 64 and head.startswith(b"MZ") and (b"PE\x00\x00" in head[:1024] or b"This program" in head[:512]):
        return "Windows PE executable (MZ/PE)"
    if head.startswith(b"\x7fELF"):
        return "ELF executable"
    if head[:4] in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe"):
        return "Mach-O executable"
    if head.startswith(b"PK\x03\x04"):
        return "Embedded ZIP archive"
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "Embedded 7z archive"
    if head.startswith(b"Rar!\x1a\x07"):
        return "Embedded RAR archive"
    return None


def _extract_section_json(sec_bytes: bytes) -> tuple[Any | None, list[str]]:
    """Extract either raw JSON or uint32-length-prefixed JSON from a small Strata section."""
    if not sec_bytes:
        return None, []
    raw_json: bytes | None = None
    if len(sec_bytes) >= 6 and sec_bytes[4:5] == b"{":
        (jlen,) = struct.unpack("<I", sec_bytes[:4])
        if 2 <= jlen <= len(sec_bytes) - 4:
            raw_json = sec_bytes[4 : 4 + jlen]
    elif sec_bytes[:1] == b"{":
        raw_json = sec_bytes.rstrip(b"\x00")
    if not raw_json:
        return None, []
    try:
        return load_json_detect_duplicates(raw_json.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None, []


def _walk_json_strings(obj: Any, prefix: str = "", depth: int = 0) -> list[tuple[str, str]]:
    if depth > 6:
        return []
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, str):
                out.append((sub, v))
            else:
                out.extend(_walk_json_strings(v, sub, depth + 1))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:128]):
            sub = f"{prefix}[{idx}]"
            if isinstance(item, str):
                out.append((sub, item))
            else:
                out.extend(_walk_json_strings(item, sub, depth + 1))
    return out


def _audit_strata_json(
    jdata: dict[str, Any],
    dup_keys: list[str],
    label: str,
    file_path: str,
    model_name: str,
    findings: list[Finding],
    templates: list[ExtractedTemplate],
) -> None:
    if dup_keys:
        findings.append(
            Finding(
                rule_id="STRATA-DUPLICATE-JSON-KEY",
                severity=Severity.HIGH,
                category="parser_differential",
                title=f"Duplicate JSON keys in Strata {label}",
                description="Duplicate keys inside embedded Strata JSON metadata can create parser differentials.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(dup_keys[:8]),
            )
        )
    for key_path, s_val in _walk_json_strings(jdata):
        if "chat_template" in key_path.lower() or JINJA_DELIM_RE.search(s_val):
            templates.append(
                ExtractedTemplate(
                    model_name=model_name,
                    source_file=file_path,
                    source_key=f"strata.{label}.{key_path}",
                    content=s_val,
                    sha256=hashlib.sha256(s_val.encode("utf-8", errors="replace")).hexdigest(),
                )
            )
        for anom in scan_unicode_anomalies(s_val):
            findings.append(
                Finding(
                    rule_id="STRATA-METADATA-UNICODE-SMUGGLING",
                    severity=Severity.HIGH,
                    category="obfuscation",
                    title=f"Hidden Unicode anomaly ({anom.kind}) in Strata {label}",
                    description="Embedded Strata metadata string contains invisible or bidirectional Unicode characters.",
                    file_path=file_path,
                    model_name=model_name,
                    evidence=f"{key_path}: {anom.decoded_payload or anom.sample}"[:240],
                )
            )


def scan_strata_unit(
    unit: ModelUnit,
) -> tuple[list[Finding], list[ExtractedTemplate], dict[Path, StrataParsedFile]]:
    """Audit all .strata containers in a ModelUnit: header, sections, zstd footer manifest, hashes, slack/gaps/trailing."""
    findings: list[Finding] = []
    templates: list[ExtractedTemplate] = []
    parsed_map: dict[Path, StrataParsedFile] = {}

    for fi in unit.files:
        if fi.detected_type == "strata_invalid":
            findings.append(
                Finding(
                    rule_id="STRATA-INVALID-MAGIC",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title=f"File '{fi.path.name}' has .strata extension but invalid STRATA magic",
                    description=f"Expected STRATA\\x00\\x01 header magic; observed prefix hex: {fi.magic_hex}.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=fi.magic_hex,
                )
            )
            continue

        if fi.detected_type != "strata":
            continue

        try:
            parsed = parse_strata_file(fi.path)
        except (StrataParseError, OSError) as exc:
            findings.append(
                Finding(
                    rule_id="STRATA-PARSE-ERROR",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title=f"Malformed or hostile Strata container: {fi.path.name}",
                    description=f"Failed bounds-checked Strata header parse: {exc}",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=str(exc)[:260],
                )
            )
            continue

        parsed_map[fi.path] = parsed
        manifest_end = parsed.manifest_offset + parsed.manifest_size
        manifest_verified = False

        # 1. Non-zero header slack space (between section table end and header_size)
        if parsed.header_slack_sample:
            sev, detail = _fingerprint_extra_bytes(parsed.header_slack_sample)
            if sev < Severity.SUSPICIOUS:
                sev = Severity.SUSPICIOUS
            findings.append(
                Finding(
                    rule_id="STRATA-HEADER-SLACK-BYTES",
                    severity=sev,
                    category="embedded_payload",
                    title=f"Non-zero hidden bytes in Strata header padding ({fi.path.name})",
                    description=f"Unreferenced padding bytes inside the Strata header contain data: {detail}.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=detail,
                )
            )

        # 2. Footer manifest bounds, SHA-256 verification, zstd/JSON inspection
        intervals: list[tuple[int, int, str]] = []
        if parsed.manifest_size > 0:
            if (
                parsed.manifest_offset < parsed.header_size
                or parsed.manifest_offset > INT64_MAX
                or parsed.manifest_size > INT64_MAX
                or manifest_end > fi.size
            ):
                findings.append(
                    Finding(
                        rule_id="STRATA-MANIFEST-OUT-OF-BOUNDS",
                        severity=Severity.CRITICAL,
                        category="parser_safety",
                        title=f"Strata footer manifest ({parsed.manifest_offset:#x}+{parsed.manifest_size:,} B) out of bounds",
                        description="Declared footer manifest overlaps header, overflows 64-bit bounds, or extends past EOF.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"manifest_offset={parsed.manifest_offset}, manifest_size={parsed.manifest_size}, file_size={fi.size}",
                    )
                )
            else:
                intervals.append((parsed.manifest_offset, manifest_end, "manifest"))
                if parsed.manifest_size <= MAX_MANIFEST_RAW_BYTES:
                    try:
                        with fi.path.open("rb") as fh:
                            fh.seek(parsed.manifest_offset)
                            m_raw = fh.read(parsed.manifest_size)
                        if parsed.manifest_sha256_hex and parsed.manifest_sha256_hex != "00" * 32:
                            actual_m_sha = hashlib.sha256(m_raw).hexdigest()
                            if actual_m_sha != parsed.manifest_sha256_hex:
                                findings.append(
                                    Finding(
                                        rule_id="STRATA-MANIFEST-SHA256-MISMATCH",
                                        severity=Severity.HIGH,
                                        category="integrity",
                                        title=f"Strata footer manifest SHA-256 mismatch in {fi.path.name}",
                                        description="Footer manifest bytes do not match header digest (tampering or corruption).",
                                        file_path=str(fi.path),
                                        model_name=unit.name,
                                        evidence=f"expected={parsed.manifest_sha256_hex[:16]}.. actual={actual_m_sha[:16]}..",
                                    )
                                )
                            else:
                                manifest_verified = True

                        m_json_bytes: bytes | None = None
                        if m_raw.startswith(ZSTD_MAGIC):
                            dec_bytes, zerr = _try_decompress_zstd(m_raw)
                            if zerr:
                                findings.append(
                                    Finding(
                                        rule_id="STRATA-MANIFEST-DECOMPRESS-ERROR",
                                        severity=Severity.HIGH,
                                        category="parser_safety",
                                        title=f"Failed to decompress Strata zstd manifest in {fi.path.name}",
                                        description=zerr,
                                        file_path=str(fi.path),
                                        model_name=unit.name,
                                    )
                                )
                            elif dec_bytes:
                                m_json_bytes = dec_bytes
                        elif m_raw.lstrip().startswith(b"{"):
                            m_json_bytes = m_raw.rstrip(b"\x00")

                        if m_json_bytes:
                            try:
                                m_data, m_dups = load_json_detect_duplicates(
                                    m_json_bytes.decode("utf-8", errors="replace")
                                )
                                if isinstance(m_data, dict):
                                    parsed.manifest_json = m_data
                                    _audit_strata_json(
                                        m_data, m_dups, "manifest", str(fi.path), unit.name, findings, templates
                                    )
                            except json.JSONDecodeError as exc:
                                findings.append(
                                    Finding(
                                        rule_id="STRATA-MANIFEST-INVALID-JSON",
                                        severity=Severity.SUSPICIOUS,
                                        category="parser_safety",
                                        title=f"Invalid JSON inside Strata manifest ({fi.path.name})",
                                        description=str(exc),
                                        file_path=str(fi.path),
                                        model_name=unit.name,
                                    )
                                )
                    except OSError:
                        pass

        # 3. Section table validation: duplicates, OOB, overlaps, gaps, hashes, metadata
        seen_ids: set[int] = set()
        sec_intervals: list[tuple[int, int, StrataSection]] = []
        verified_hashes = 0
        active_sections = 0

        for sec in parsed.sections:
            if sec.sec_id in seen_ids:
                findings.append(
                    Finding(
                        rule_id="STRATA-DUPLICATE-SECTION",
                        severity=Severity.HIGH,
                        category="parser_differential",
                        title=f"Duplicate Strata section ID {sec.sec_id} in {fi.path.name}",
                        description="Duplicate section IDs can cause parser differentials between loaders.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"sec_id={sec.sec_id}, index={sec.index}",
                    )
                )
            seen_ids.add(sec.sec_id)

            if sec.size == 0:
                continue
            active_sections += 1

            if (
                sec.offset < parsed.header_size
                or sec.offset > INT64_MAX
                or sec.size > INT64_MAX
                or sec.offset + sec.size > fi.size
            ):
                findings.append(
                    Finding(
                        rule_id="STRATA-SECTION-OUT-OF-BOUNDS",
                        severity=Severity.CRITICAL,
                        category="parser_safety",
                        title=f"Strata section[{sec.index}] (id={sec.sec_id}) out of file bounds",
                        description="Section offset/size overlaps header, overflows 64-bit bounds, or extends past EOF.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"offset={sec.offset}, size={sec.size}, header={parsed.header_size}, file_size={fi.size}",
                    )
                )
                continue

            sec_intervals.append((sec.offset, sec.offset + sec.size, sec))
            intervals.append((sec.offset, sec.offset + sec.size, f"sec[{sec.index}]"))

        intervals.sort(key=lambda item: item[0])

        with fi.path.open("rb") as fh:
            # Check overlaps and unreferenced gaps across sections + footer manifest
            prev_end = parsed.header_size
            for start, end, label in intervals:
                if start < prev_end:
                    findings.append(
                        Finding(
                            rule_id="STRATA-OVERLAPPING-SECTIONS",
                            severity=Severity.HIGH,
                            category="structural_anomaly",
                            title=f"Overlapping Strata region {label} in {fi.path.name}",
                            description="Section/manifest byte range overlaps a preceding region.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"{label} start={start} < prev_end={prev_end}",
                        )
                    )
                elif start - prev_end > 4096:
                    gap_size = start - prev_end
                    fh.seek(prev_end)
                    gap_sample = fh.read(min(gap_size, 65536))
                    if any(gap_sample):
                        sev, detail = _fingerprint_extra_bytes(gap_sample)
                        findings.append(
                            Finding(
                                rule_id="STRATA-NONZERO-GAP-BYTES",
                                severity=sev,
                                category="embedded_payload",
                                title=f"Non-zero unreferenced gap ({gap_size:,} B) before Strata {label}",
                                description=f"Gap between regions contains non-zero data: {detail}.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"offset={prev_end}, gap={gap_size}, {detail}",
                            )
                        )
                prev_end = max(prev_end, end)

            # Trailing bytes after all declared sections + manifest
            if prev_end < fi.size:
                trailing_len = fi.size - prev_end
                fh.seek(prev_end)
                t_sample = fh.read(min(trailing_len, 65536))
                if any(t_sample):
                    sev, detail = _fingerprint_extra_bytes(t_sample)
                    if sev < Severity.HIGH:
                        sev = Severity.HIGH
                    findings.append(
                        Finding(
                            rule_id="STRATA-TRAILING-BYTES",
                            severity=sev,
                            category="embedded_payload",
                            title=f"Non-zero trailing bytes ({trailing_len:,} B) after Strata container end",
                            description=f"Data appended beyond final section/manifest: {detail}.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"offset={prev_end}, trailing={trailing_len}, {detail}",
                        )
                    )

            # Inspect each section head, small-section SHA-256, and embedded JSON metadata
            for start, _end, sec in sec_intervals:
                fh.seek(start)
                if sec.size <= SMALL_SECTION_VERIFY_CAP:
                    sec_bytes = fh.read(sec.size)
                    head = sec_bytes[:4096]
                    if sec.sha256_hex and sec.sha256_hex != "00" * 32:
                        actual_sha = hashlib.sha256(sec_bytes).hexdigest()
                        if actual_sha != sec.sha256_hex:
                            findings.append(
                                Finding(
                                    rule_id="STRATA-SECTION-SHA256-MISMATCH",
                                    severity=Severity.HIGH,
                                    category="integrity",
                                    title=f"Strata section[{sec.index}] (id={sec.sec_id}) SHA-256 mismatch",
                                    description="Section bytes do not match the SHA-256 digest recorded in the Strata header (tampering or corruption).",
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=f"expected={sec.sha256_hex[:16]}.. actual={actual_sha[:16]}..",
                                )
                            )
                        else:
                            verified_hashes += 1

                    jdata, dup_keys = _extract_section_json(sec_bytes)
                    if isinstance(jdata, dict):
                        parsed.metadata_json = jdata
                        _audit_strata_json(
                            jdata, dup_keys, f"section[{sec.index}]", str(fi.path), unit.name, findings, templates
                        )
                else:
                    head = fh.read(4096)

                disguised = _detect_disguised_binary_header(head)
                if disguised:
                    findings.append(
                        Finding(
                            rule_id="STRATA-EMBEDDED-EXECUTABLE-OR-ARCHIVE",
                            severity=Severity.CRITICAL,
                            category="embedded_payload",
                            title=f"Disguised binary/archive in Strata section[{sec.index}] ({disguised})",
                            description="Strata container section starts with executable or archive magic bytes.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"sec[{sec.index}] id={sec.sec_id} offset={start}: {disguised}",
                        )
                    )

        arch = parsed.manifest_json.get("architecture") if isinstance(parsed.manifest_json, dict) else None
        fmt_ver = parsed.manifest_json.get("format_version") if isinstance(parsed.manifest_json, dict) else None
        ev_parts = [
            f"sections={active_sections}/{parsed.section_count}",
            f"verified_sec_sha256={verified_hashes}",
            f"manifest_sha256={'OK' if manifest_verified else 'unchecked'}",
        ]
        if arch:
            ev_parts.append(f"arch={arch}")
        if fmt_ver:
            ev_parts.append(f"fmt={fmt_ver}")
        findings.append(
            Finding(
                rule_id="STRATA-CONTAINER-VERIFIED",
                severity=Severity.INFO,
                category="format",
                title=f"Parsed Strata v{parsed.format_version} container (type={parsed.file_type}, {active_sections}/{parsed.section_count} active sections)",
                description=(
                    f"Audited Strata header ({parsed.header_size:,} B), section bounds, footer manifest "
                    f"({parsed.manifest_size:,} B), slack/gap/trailing bytes, and verified SHA-256 on "
                    f"{verified_hashes} small section(s)" + (" + footer manifest." if manifest_verified else ".")
                ),
                file_path=str(fi.path),
                model_name=unit.name,
                evidence=", ".join(ev_parts),
            )
        )

    return findings, templates, parsed_map
