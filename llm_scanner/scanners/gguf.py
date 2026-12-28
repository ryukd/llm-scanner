"""Bounds-checked pure-Python GGUF v2/v3 parser and multi-shard security scanner."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

from ..models import ExtractedTemplate, FileInfo, Finding, ModelUnit, Severity
from ..unicode_utils import scan_unicode_anomalies

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor type ID -> (name, block_size, type_size_bytes)
# Verified against llama.cpp ggml.h type definitions
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    31: ("Q4_0_4_4", 32, 18),
    32: ("Q4_0_4_8", 32, 18),
    33: ("Q4_0_8_8", 32, 18),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

MAX_SANE_DIM = 1 << 40
INT32_MAX = (1 << 31) - 1
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1

MAX_KV_COUNT = 1_000_000
MAX_TENSOR_COUNT = 2_000_000
MAX_STRING_READ = 16 * 1024 * 1024  # 16 MiB safety cap for single KV string
MAX_ARRAY_LEN = 20_000_000
MAX_NESTING_DEPTH = 4

BENIGN_URL_KV_KEYS = {
    "general.url",
    "general.repo_url",
    "general.license.link",
    "general.source.url",
    "general.source.huggingface.repository",
}
URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
HF_REPO_RE = re.compile(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE)
JINJA_DELIM_RE = re.compile(r"(\{\{|\{%|\{#)")
# Fast C-level prefilter for GGUF 256K+ token vocabularies (Tag Block, Variation Selectors, Sneaky Bits, URLs)
VOCAB_FAST_CHECK_RE = re.compile(r"[\U000E0000-\U000E007F\uFE00-\uFE0F\U000E0100-\U000E01EF\u2062\u2064]|https?://", re.IGNORECASE)
PROMPT_DIRECTIVE_RE = re.compile(
    r"(?i)(ignore\s+previous\s+instructions|disregard\s+(?:all\s+)?(?:previous|prior)|"
    r"powershell|invoke-expression|invoke-webrequest|cmd\s*/c|/bin/sh|curl\s+http|wget\s+http|"
    r"secretly\s+(?:send|run|execute|append)|never\s+mention\s+this)"
)


@dataclass
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    type_name: str
    offset: int
    nbytes: int | None


@dataclass
class GGUFParsedFile:
    path: Path
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    data_offset: int
    kv_entries: list[tuple[str, Any]] = field(default_factory=list)
    duplicate_keys: dict[str, int] = field(default_factory=dict)
    tensors: list[GGUFTensorInfo] = field(default_factory=list)
    unknown_ggml_types: set[int] = field(default_factory=set)
    token_anomalies: list[str] = field(default_factory=list)
    split_no: int | None = None
    split_count: int | None = None
    split_tensors_count: int | None = None
    upstream_repos: list[str] = field(default_factory=list)
    dim_overflow_tensors: list[str] = field(default_factory=list)
    alignment_anomaly: str | None = None
    total_bytes_overflow: bool = False
    mmproj_anomalies: list[str] = field(default_factory=list)
    general_type: str = ""
    adapter_type: str = ""


class GGUFParseError(Exception):
    pass


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    data = fh.read(n)
    if len(data) != n:
        raise GGUFParseError(f"Unexpected EOF: needed {n} bytes, got {len(data)}")
    return data


def _read_string(fh: BinaryIO, file_size: int, max_read: int = MAX_STRING_READ) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    remaining = file_size - fh.tell()
    if length > remaining:
        raise GGUFParseError(f"String length {length} exceeds remaining file size {remaining}")
    if length > max_read:
        # Skip safely without allocating huge memory; report truncated sentinel
        fh.seek(length, 1)
        hint = " (CVE-2025-49847 int32 cast risk)" if length > INT32_MAX else ""
        raise GGUFParseError(f"Oversized GGUF string ({length} bytes > {max_read} cap){hint}")
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_value(
    fh: BinaryIO,
    vtype: int,
    file_size: int,
    key: str,
    token_anomalies: list[str],
    depth: int = 0,
) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise GGUFParseError("Excessive GGUF nested array depth")

    if vtype in SCALAR_FORMATS:
        fmt, sz = SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(fh, sz))[0]

    if vtype == GGUF_TYPE_STRING:
        return _read_string(fh, file_size)

    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > MAX_ARRAY_LEN:
            raise GGUFParseError(f"Extreme GGUF array length {count} for key {key!r}")

        # Fast-skip numeric arrays without creating millions of Python objects
        if elem_type in SCALAR_FORMATS:
            _, sz = SCALAR_FORMATS[elem_type]
            total_bytes = count * sz
            remaining = file_size - fh.tell()
            if total_bytes > remaining:
                raise GGUFParseError(
                    f"Array byte size {total_bytes} for {key!r} exceeds remaining {remaining}"
                )
            fh.seek(total_bytes, 1)
            return f"<array[{count}] of type {elem_type}>"

        if elem_type == GGUF_TYPE_STRING:
            # Fast-stream string arrays: avoid per-token Python char loops across 256K+ multilingual vocabularies
            is_vocab = key == "tokenizer.ggml.tokens"
            kept: list[str] = []
            for idx in range(count):
                s = _read_string(fh, file_size)
                if is_vocab:
                    if len(token_anomalies) < 25 and (len(s) > 160 or VOCAB_FAST_CHECK_RE.search(s)):
                        anomalies = [
                            a
                            for a in scan_unicode_anomalies(s)
                            if (
                                (a.kind == "unicode_tag_smuggling" and a.count >= 4)
                                or (a.kind == "variation_selector_smuggling" and (a.decoded_payload or a.count >= 6))
                                or a.kind == "sneaky_bits_smuggling"
                            )
                        ]
                        if anomalies:
                            detail = anomalies[0].decoded_payload or anomalies[0].sample
                            token_anomalies.append(f"token[{idx}] {anomalies[0].kind}: {detail[:120]}")
                        elif len(s) > 160 and (URL_RE.search(s) or PROMPT_DIRECTIVE_RE.search(s)):
                            token_anomalies.append(f"token[{idx}] oversized suspicious token ({len(s)} chars): {s[:120]!r}")
                        elif URL_RE.search(s) and len(s) > 20:
                            token_anomalies.append(f"token[{idx}] embedded URL token: {s[:120]!r}")
                else:
                    if len(kept) < 64:
                        kept.append(s)
                    elif len(token_anomalies) < 25 and JINJA_DELIM_RE.search(s):
                        kept.append(s)
            return f"<vocab[{count}]>" if is_vocab else kept

        # Nested array
        items = []
        for _ in range(count):
            val = _skip_or_read_value(fh, elem_type, file_size, key, token_anomalies, depth + 1)
            if len(items) < 16:
                items.append(val)
        return items

    raise GGUFParseError(f"Unknown GGUF metadata value type: {vtype} for key {key!r}")


def _compute_tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> tuple[str, int | None]:
    if ggml_type not in GGML_TYPES:
        return f"UNKNOWN_{ggml_type}", None
    name, block_size, type_size = GGML_TYPES[ggml_type]
    if not dims:
        return name, 0
    # In GGML, dims[0] is the innermost dimension packed into blocks of `block_size`
    ne0 = dims[0]
    if ne0 % block_size != 0:
        blocks_row = (ne0 + block_size - 1) // block_size
    else:
        blocks_row = ne0 // block_size
    other = 1
    for d in dims[1:]:
        other *= d
    return name, blocks_row * type_size * other


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def _shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    n = len(data)
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return ent


def _fingerprint_extra_bytes(data: bytes) -> tuple[Severity, str]:
    """Identify hidden executables, archives, scripts, or high-entropy blobs in trailing/gap bytes."""
    if not data or not any(data):
        return Severity.INFO, "all-zero padding"

    sigs: list[str] = []
    if b"MZ" in data[:64] and (b"PE\x00\x00" in data[:4096] or b"This program" in data[:1024]):
        sigs.append("Windows PE executable (MZ/PE)")
    if b"\x7fELF" in data[:64]:
        sigs.append("ELF executable")
    if any(m in data[:64] for m in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe")):
        sigs.append("Mach-O executable")
    if b"PK\x03\x04" in data[:4096]:
        sigs.append("Embedded ZIP archive")
    if b"7z\xbc\xaf\x27\x1c" in data[:4096]:
        sigs.append("Embedded 7z archive")
    if b"\x1f\x8b\x08" in data[:64]:
        sigs.append("Embedded GZIP stream")
    if b"Rar!\x1a\x07" in data[:64]:
        sigs.append("Embedded RAR archive")
    if b"\x80\x04\x95" in data[:64] or b"\x80\x02" in data[:16]:
        sigs.append("Possible embedded Python pickle")

    lower = data[:4096].lower()
    if any(tok in lower for tok in (b"powershell", b"cmd.exe", b"/bin/sh", b"#!/bin/", b"http://", b"https://")):
        sigs.append("Suspicious script/URL strings")

    if sigs:
        return Severity.CRITICAL, "; ".join(sigs)

    ent = _shannon_entropy(data[:65536])
    if ent >= 7.2 and len(data) >= 1024:
        return Severity.HIGH, f"high-entropy non-zero payload (entropy={ent:.2f} bits/byte)"
    return Severity.HIGH, f"non-zero unexpected bytes (entropy={ent:.2f}, preview={data[:32].hex()})"


def parse_gguf_file(path: Path) -> GGUFParsedFile:
    file_size = path.stat().st_size
    with path.open("rb", buffering=262144) as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFParseError(f"Invalid GGUF magic: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise GGUFParseError(f"Unsupported or malformed GGUF version: {version}")
        if kv_count > MAX_KV_COUNT:
            raise GGUFParseError(f"Excessive GGUF kv_count={kv_count} (possible integer overflow exploit)")
        if tensor_count > MAX_TENSOR_COUNT:
            raise GGUFParseError(f"Excessive GGUF tensor_count={tensor_count} (possible integer overflow exploit)")

        kv_entries: list[tuple[str, Any]] = []
        seen_counts: dict[str, int] = {}
        token_anomalies: list[str] = []
        alignment = 32
        alignment_anomaly: str | None = None
        mmproj_anomalies: list[str] = []
        split_no: int | None = None
        split_count: int | None = None
        split_tensors_count: int | None = None
        upstream_repos: list[str] = []
        general_type = ""
        adapter_type = ""

        for _ in range(kv_count):
            key = _read_string(fh, file_size, max_read=65536)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            val = _skip_or_read_value(fh, vtype, file_size, key, token_anomalies)
            kv_entries.append((key, val))
            seen_counts[key] = seen_counts.get(key, 0) + 1

            if key == "general.alignment":
                if isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 1048576 and (val & (val - 1)) == 0:
                    alignment = val
                else:
                    alignment_anomaly = f"general.alignment={val!r} (expected power-of-two in 1..1048576)"
            elif key.startswith(("clip.audio.", "clip.vision.")) and isinstance(val, int) and not isinstance(val, bool):
                if val < 0 or val > INT32_MAX:
                    mmproj_anomalies.append(f"{key}={val}")
            elif key == "split.no" and isinstance(val, int):
                split_no = val
            elif key == "split.count" and isinstance(val, int):
                split_count = val
            elif key == "split.tensors.count" and isinstance(val, int):
                split_tensors_count = val
            elif key == "general.type" and isinstance(val, str):
                general_type = val
            elif key == "adapter.type" and isinstance(val, str):
                adapter_type = val
            elif isinstance(val, str) and (
                key in ("general.url", "general.repo_url", "general.source.url")
                or key.endswith(".repo_url")
            ):
                m = HF_REPO_RE.search(val)
                if m and m.group(1) not in upstream_repos:
                    upstream_repos.append(m.group(1))

        duplicate_keys = {k: c for k, c in seen_counts.items() if c > 1}

        tensors: list[GGUFTensorInfo] = []
        unknown_types: set[int] = set()
        dim_overflow_tensors: list[str] = []
        total_nbytes = 0
        total_bytes_overflow = False
        for _ in range(tensor_count):
            tname = _read_string(fh, file_size, max_read=4096)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims > 16:
                raise GGUFParseError(f"Malformed tensor {tname!r} n_dims={n_dims}")
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)) if n_dims else ()
            ggml_type, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            type_name, nbytes = _compute_tensor_nbytes(dims, ggml_type)
            if (
                any(d > MAX_SANE_DIM for d in dims)
                or (nbytes is not None and (nbytes > INT64_MAX or nbytes > UINT64_MAX - max(alignment - 1, 0)))
                or offset > INT64_MAX
            ):
                dim_overflow_tensors.append(f"{tname}(dims={dims}, nbytes={nbytes}, offset={offset})")
            if nbytes is not None:
                total_nbytes += nbytes
                if total_nbytes > INT64_MAX:
                    total_bytes_overflow = True
            if nbytes is None:
                unknown_types.add(ggml_type)
            tensors.append(
                GGUFTensorInfo(
                    name=tname,
                    dims=dims,
                    ggml_type=ggml_type,
                    type_name=type_name,
                    offset=offset,
                    nbytes=nbytes,
                )
            )

        data_offset = _align_up(fh.tell(), alignment)

        return GGUFParsedFile(
            path=path,
            version=version,
            tensor_count=tensor_count,
            kv_count=kv_count,
            alignment=alignment,
            data_offset=data_offset,
            kv_entries=kv_entries,
            duplicate_keys=duplicate_keys,
            tensors=tensors,
            unknown_ggml_types=unknown_types,
            token_anomalies=token_anomalies,
            split_no=split_no,
            split_count=split_count,
            split_tensors_count=split_tensors_count,
            upstream_repos=upstream_repos,
            dim_overflow_tensors=dim_overflow_tensors,
            alignment_anomaly=alignment_anomaly,
            total_bytes_overflow=total_bytes_overflow,
            mmproj_anomalies=mmproj_anomalies,
            general_type=general_type,
            adapter_type=adapter_type,
        )


def scan_gguf_unit(
    unit: ModelUnit,
) -> tuple[list[Finding], list[ExtractedTemplate], dict[Path, GGUFParsedFile]]:
    """Scan every GGUF shard/file in a ModelUnit for metadata, templates, parser bugs, and trailing payloads."""
    findings: list[Finding] = []
    templates: list[ExtractedTemplate] = []
    parsed_map: dict[Path, GGUFParsedFile] = {}

    gguf_files = [f for f in unit.files if f.detected_type in ("gguf", "gguf_invalid", "ggml_legacy")]
    if not gguf_files:
        return findings, templates, parsed_map

    for fi in gguf_files:
        if fi.detected_type == "ggml_legacy":
            findings.append(
                Finding(
                    rule_id="GGUF-LEGACY-GGML",
                    severity=Severity.LOW,
                    category="format",
                    title="Legacy GGML binary format detected",
                    description="Legacy GGML files predate GGUF metadata standardization and are unsupported by modern bounds-checked parsers.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"magic={fi.magic_hex}",
                )
            )
            continue

        if fi.detected_type == "gguf_invalid":
            findings.append(
                Finding(
                    rule_id="GGUF-INVALID-MAGIC",
                    severity=Severity.HIGH,
                    category="format",
                    title="File has .gguf extension but invalid GGUF magic bytes",
                    description="Fail-closed alert: a .gguf file does not start with GGUF magic bytes; could be corrupted or disguised malware.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"magic={fi.magic_hex}",
                )
            )
            continue

        try:
            parsed = parse_gguf_file(fi.path)
        except (GGUFParseError, OSError, struct.error) as exc:
            findings.append(
                Finding(
                    rule_id="GGUF-PARSE-ERROR",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title="Malformed or potentially exploit-crafted GGUF header",
                    description=f"Fail-closed parse error while reading GGUF structure: {exc}",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=str(exc),
                )
            )
            continue

        parsed_map[fi.path] = parsed
        for repo in parsed.upstream_repos:
            if repo not in unit.upstream_candidates:
                unit.upstream_candidates.append(repo)

        # Determine effective shard index (1-based)
        eff_shard_idx = fi.shard_index
        eff_shard_count = fi.shard_count
        if parsed.split_no is not None:
            eff_shard_idx = parsed.split_no + 1
        if parsed.split_count is not None:
            eff_shard_count = parsed.split_count

        # 0. CVE-2026-33298 (llama.cpp ggml_nbytes 64-bit integer overflow in tensor dims/offsets)
        if parsed.dim_overflow_tensors:
            findings.append(
                Finding(
                    rule_id="GGUF-CVE-2026-33298-DIM-OVERFLOW",
                    severity=Severity.CRITICAL,
                    category="parser_safety",
                    title=f"GGUF tensor dimension/offset integer overflow ({len(parsed.dim_overflow_tensors)} tensor(s))",
                    description=(
                        "Tensor dimensions or offsets overflow 64-bit signed limits (CVE-2026-33298 llama.cpp "
                        "ggml_nbytes heap-overflow exploit pattern)."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence="; ".join(parsed.dim_overflow_tensors[:4])[:300],
                )
            )

        if parsed.total_bytes_overflow and not parsed.dim_overflow_tensors:
            findings.append(
                Finding(
                    rule_id="GGUF-CVE-2025-53630-SIZE-OVERFLOW",
                    severity=Severity.CRITICAL,
                    category="parser_safety",
                    title="Cumulative GGUF tensor size overflows 64-bit limit (CVE-2025-53630)",
                    description=(
                        "Combined tensor byte sizes wrap 64-bit bounds (CVE-2025-53630 / GGML_PAD wraparound "
                        "pattern causing undersized heap allocations in gguf.cpp)."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                )
            )

        if parsed.alignment_anomaly:
            findings.append(
                Finding(
                    rule_id="GGUF-INVALID-ALIGNMENT",
                    severity=Severity.HIGH,
                    category="parser_safety",
                    title="Malformed GGUF general.alignment value (padding wraparound risk)",
                    description="Invalid or non-power-of-two general.alignment can break tensor offset/padding checks across loaders.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=parsed.alignment_anomaly[:240],
                )
            )

        if parsed.mmproj_anomalies:
            findings.append(
                Finding(
                    rule_id="GGUF-CVE-2026-126976-MMPROJ-OVERFLOW",
                    severity=Severity.CRITICAL,
                    category="parser_safety",
                    title=f"Multimodal GGUF integer overflow field(s) ({len(parsed.mmproj_anomalies)} hit(s))",
                    description=(
                        "Negative or >INT32_MAX clip.audio.*/clip.vision.* metadata values match the llama.cpp "
                        "mtmd multimodal GGUF parser overflow pattern (CVE-2026-126976)."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence="; ".join(parsed.mmproj_anomalies[:5])[:260],
                )
            )

        # Control vector / adapter informational marker
        if parsed.adapter_type.lower() == "control_vector" or parsed.general_type.lower() == "adapter":
            findings.append(
                Finding(
                    rule_id="GGUF-ADAPTER-OR-CONTROL-VECTOR",
                    severity=Severity.INFO,
                    category="format",
                    title=f"GGUF adapter/steering artifact detected (type={parsed.adapter_type or parsed.general_type})",
                    description="LoRA adapters and control vectors directly steer model behavior at inference time; verify provenance.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"general.type={parsed.general_type}, adapter.type={parsed.adapter_type}",
                )
            )

        # 1. Duplicate KV keys (parser differential!)
        for dup_key, count in parsed.duplicate_keys.items():
            is_tmpl = dup_key == "tokenizer.chat_template" or dup_key.startswith("tokenizer.chat_template.")
            findings.append(
                Finding(
                    rule_id="GGUF-DUPLICATE-KV",
                    severity=Severity.CRITICAL if is_tmpl else Severity.HIGH,
                    category="parser_differential",
                    title=f"Duplicate GGUF metadata key: {dup_key}",
                    description=(
                        f"Key '{dup_key}' appears {count} times in the GGUF header. Different loaders "
                        "(first-wins vs last-wins) resolve duplicates differently, enabling scanner bypasses."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"{dup_key} repeated {count}x",
                )
            )

        # 2. Extract chat templates & inspect EVERY KV pair in this shard
        seen_key_occ: dict[str, int] = {}
        for key, val in parsed.kv_entries:
            occ = seen_key_occ.get(key, 0) + 1
            seen_key_occ[key] = occ
            key_label = key if occ == 1 else f"{key}#dup{occ}"

            is_chat_tmpl_key = key == "tokenizer.chat_template" or key.startswith("tokenizer.chat_template.")
            if is_chat_tmpl_key and isinstance(val, str):
                tmpl_sha = hashlib.sha256(val.encode("utf-8", errors="replace")).hexdigest()
                templates.append(
                    ExtractedTemplate(
                        model_name=unit.name,
                        source_file=str(fi.path),
                        source_key=key_label,
                        content=val,
                        sha256=tmpl_sha,
                        shard_index=eff_shard_idx,
                        shard_count=eff_shard_count,
                        format_hint="jinja",
                    )
                )
                # Multimodal projector (mmproj) carrying a chat template is abnormal
                if "mmproj" in fi.path.name.lower() or "projector" in fi.path.name.lower():
                    findings.append(
                        Finding(
                            rule_id="GGUF-MMPROJ-EMBEDDED-TEMPLATE",
                            severity=Severity.HIGH,
                            category="shard_anomaly",
                            title=f"Unexpected chat template embedded inside multimodal projector '{fi.path.name}'",
                            description="Vision/audio mmproj GGUF files should not contain chat templates.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:240],
                        )
                    )
                # Non-first shard carrying an embedded chat template!
                if eff_shard_idx is not None and eff_shard_idx > 1:
                    findings.append(
                        Finding(
                            rule_id="GGUF-SHARD-EMBEDDED-TEMPLATE",
                            severity=Severity.SUSPICIOUS,
                            category="shard_anomaly",
                            title=f"Chat template embedded in non-first GGUF shard ({eff_shard_idx}/{eff_shard_count or '?'})",
                            description=(
                                f"Shard {eff_shard_idx} contains '{key_label}'. Normally only shard 1 carries "
                                "tokenizer chat templates; inspect this shard template carefully."
                            ),
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:240],
                        )
                    )
                continue

            # Scan ALL other string KV fields for hidden Jinja templates, Unicode smuggling, or prompt injections
            if isinstance(val, str):
                anomalies = scan_unicode_anomalies(val)
                for anom in anomalies:
                    findings.append(
                        Finding(
                            rule_id="GGUF-KV-UNICODE-SMUGGLING",
                            severity=Severity.HIGH,
                            category="obfuscation",
                            title=f"Hidden Unicode anomaly in GGUF KV '{key_label}' ({anom.kind})",
                            description="Invisible or bidirectional Unicode characters found inside GGUF metadata.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"{anom.sample} | decoded={anom.decoded_payload!r}" if anom.decoded_payload else anom.sample,
                        )
                    )

                if JINJA_DELIM_RE.search(val) and not key.startswith("tokenizer.ggml."):
                    tmpl_sha = hashlib.sha256(val.encode("utf-8", errors="replace")).hexdigest()
                    templates.append(
                        ExtractedTemplate(
                            model_name=unit.name,
                            source_file=str(fi.path),
                            source_key=f"{key_label} (hidden-jinja)",
                            content=val,
                            sha256=tmpl_sha,
                            shard_index=eff_shard_idx,
                            shard_count=eff_shard_count,
                            format_hint="jinja",
                        )
                    )
                    findings.append(
                        Finding(
                            rule_id="GGUF-HIDDEN-JINJA-IN-KV",
                            severity=Severity.SUSPICIOUS,
                            category="chat_template",
                            title=f"Jinja template syntax embedded in non-template GGUF key '{key_label}'",
                            description="Unexpected Jinja delimiters found outside tokenizer.chat_template; extracted for template analysis.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:240],
                        )
                    )

                if PROMPT_DIRECTIVE_RE.search(val):
                    findings.append(
                        Finding(
                            rule_id="GGUF-KV-SUSPICIOUS-DIRECTIVE",
                            severity=Severity.HIGH,
                            category="prompt_manipulation",
                            title=f"Suspicious command or prompt-override string in GGUF KV '{key_label}'",
                            description="GGUF metadata string contains shell execution or prompt-override language.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:260],
                        )
                    )

                if key not in BENIGN_URL_KV_KEYS and not key.endswith(".repo_url") and URL_RE.search(val):
                    if not key.startswith("general.license") and not key.startswith("general.description"):
                        findings.append(
                            Finding(
                                rule_id="GGUF-KV-EXTERNAL-URL",
                                severity=Severity.LOW,
                                category="external_callback",
                                title=f"External URL in GGUF metadata key '{key_label}'",
                                description="Non-standard GGUF metadata field contains an external URL.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=URL_RE.search(val).group(0)[:200],  # type: ignore[union-attr]
                            )
                        )

        # 3. Tokenizer vocabulary poisoning anomalies
        if parsed.token_anomalies:
            findings.append(
                Finding(
                    rule_id="GGUF-POISONED-VOCAB-TOKENS",
                    severity=Severity.HIGH,
                    category="tokenizer_poisoning",
                    title=f"Suspicious tokenizer vocabulary tokens ({len(parsed.token_anomalies)} flagged)",
                    description="GGUF tokenizer.ggml.tokens contains invisible Unicode smuggling, URLs, or prompt-injection tokens.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=" ; ".join(parsed.token_anomalies[:5]),
                )
            )

        # 4. Exact tensor byte-range validation & Mir2k trailing-byte payload check
        if parsed.tensors and not parsed.unknown_ggml_types:
            intervals: list[tuple[int, int, str]] = []
            max_end = 0
            for t in parsed.tensors:
                assert t.nbytes is not None
                t_start = parsed.data_offset + t.offset
                t_end = t_start + t.nbytes
                if t_end > fi.size:
                    findings.append(
                        Finding(
                            rule_id="GGUF-TENSOR-OUT-OF-BOUNDS",
                            severity=Severity.CRITICAL,
                            category="parser_safety",
                            title=f"GGUF tensor '{t.name}' extends past EOF (CVE-2026-7482 Bleeding Llama pattern)",
                            description=(
                                f"Tensor end ({t_end}) exceeds file size ({fi.size}); crafted OOB tensor bounds can "
                                "trigger heap out-of-bounds memory leaks (Ollama CVE-2026-7482) or parser crashes."
                            ),
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"{t.name}: offset={t.offset}, nbytes={t.nbytes}, file_size={fi.size}",
                        )
                    )
                    break
                intervals.append((t_start, t_end, t.name))
                if t_end > max_end:
                    max_end = t_end

            # Check overlapping tensor offsets & unreferenced large gaps
            intervals.sort(key=lambda item: item[0])
            overlaps = 0
            for i in range(1, len(intervals)):
                prev_s, prev_e, prev_name = intervals[i - 1]
                cur_s, cur_e, cur_name = intervals[i]
                if cur_s < prev_e:
                    overlaps += 1
                    if overlaps == 1:
                        findings.append(
                            Finding(
                                rule_id="GGUF-OVERLAPPING-TENSORS",
                                severity=Severity.HIGH,
                                category="structural_anomaly",
                                title="Overlapping tensor byte ranges inside GGUF",
                                description=f"Tensors '{prev_name}' and '{cur_name}' overlap in file data.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"{prev_name}[{prev_s}:{prev_e}] vs {cur_name}[{cur_s}:{cur_e}]",
                            )
                        )
                elif (cur_s - prev_e) > max(parsed.alignment * 4, 4096):
                    gap_size = cur_s - prev_e
                    try:
                        with fi.path.open("rb") as fh:
                            fh.seek(prev_e)
                            sample = fh.read(min(gap_size, 65536))
                        if any(sample):
                            sev, detail = _fingerprint_extra_bytes(sample)
                            findings.append(
                                Finding(
                                    rule_id="GGUF-NONZERO-GAP-BYTES",
                                    severity=sev,
                                    category="embedded_payload",
                                    title=f"Non-zero hidden gap ({gap_size:,} bytes) between GGUF tensors",
                                    description=f"Unreferenced space between '{prev_name}' and '{cur_name}' contains non-zero data: {detail}.",
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=f"offset={prev_e}, gap={gap_size}, {detail}",
                                )
                            )
                    except OSError:
                        pass

            # Check trailing bytes past the last tensor (Mir2k campaign vector!)
            expected_aligned_end = _align_up(max_end, parsed.alignment)
            if fi.size > expected_aligned_end:
                excess = fi.size - max_end
                try:
                    with fi.path.open("rb") as fh:
                        fh.seek(max_end)
                        # Skip up to one alignment padding block of zeros
                        sample = fh.read(min(excess, 65536))
                        trimmed = sample.lstrip(b"\x00")
                        if trimmed:
                            sev, detail = _fingerprint_extra_bytes(trimmed)
                            findings.append(
                                Finding(
                                    rule_id="GGUF-TRAILING-PAYLOAD",
                                    severity=sev,
                                    category="embedded_payload",
                                    title=f"Unexpected trailing payload ({excess:,} bytes) appended after final GGUF tensor",
                                    description=(
                                        f"Non-zero data found past the declared end of GGUF tensors (Mir2k RAT/polyglot vector): {detail}."
                                    ),
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=f"tensor_end={max_end}, file_size={fi.size}, excess={excess}, {detail}",
                                )
                            )
                except OSError:
                    pass

    # 5. Cross-shard split consistency audit
    split_files = [p for p in parsed_map.values() if (p.split_count and p.split_count > 1)]
    if split_files:
        declared_counts = {p.split_count for p in split_files if p.split_count is not None}
        seen_indices = [p.split_no for p in split_files if p.split_no is not None]
        if len(declared_counts) > 1:
            findings.append(
                Finding(
                    rule_id="GGUF-SPLIT-COUNT-MISMATCH",
                    severity=Severity.SUSPICIOUS,
                    category="shard_anomaly",
                    title="Inconsistent split.count metadata across GGUF shards",
                    description=f"Shards disagree on total shard count: {sorted(declared_counts)}.",
                    file_path=str(unit.root_dir),
                    model_name=unit.name,
                    evidence=str(sorted(declared_counts)),
                )
            )
        if len(seen_indices) != len(set(seen_indices)):
            findings.append(
                Finding(
                    rule_id="GGUF-DUPLICATE-SHARD-INDEX",
                    severity=Severity.HIGH,
                    category="shard_anomaly",
                    title="Duplicate split.no index across GGUF shards",
                    description="Multiple GGUF files in the same model claim the same shard index.",
                    file_path=str(unit.root_dir),
                    model_name=unit.name,
                    evidence=f"split.no values={seen_indices}",
                )
            )
        expected_total = max(declared_counts) if declared_counts else 0
        if expected_total and len(set(seen_indices)) != expected_total:
            missing = sorted(set(range(expected_total)) - set(seen_indices))
            findings.append(
                Finding(
                    rule_id="GGUF-MISSING-SHARDS",
                    severity=Severity.LOW,
                    category="shard_anomaly",
                    title=f"Incomplete GGUF shard set ({len(set(seen_indices))}/{expected_total} present)",
                    description=f"Missing 0-based split.no shard indices: {missing}.",
                    file_path=str(unit.root_dir),
                    model_name=unit.name,
                    evidence=f"missing={missing}",
                )
            )

    return findings, templates, parsed_map
