"""High-performance opt-in F32/F16/BF16 LSB/mantissa steganography (EvilModel) & weight-distribution scanner."""

from __future__ import annotations

import array
import math
import mmap
import re
from pathlib import Path

from ..models import Finding, ModelUnit, Severity
from .gguf import GGUFParsedFile
from .safetensors import SafetensorsParsedFile

# High-specificity binary/script magic needles for EvilModel 1/2/3-byte mantissa plane carving
PLANE_MAGICS: list[tuple[bytes, str, bytes | None]] = [
    (b"MZ\x90\x00", "Windows PE executable", b"PE\x00\x00"),
    (b"\x7fELF\x02\x01", "ELF64 executable", None),
    (b"\x7fELF\x01\x01", "ELF32 executable", None),
    (b"PK\x03\x04\x14\x00", "ZIP archive", None),
    (b"7z\xbc\xaf\x27\x1c", "7z archive", None),
    (b"\x1f\x8b\x08\x00", "GZIP archive", None),
    (b"#!/bin/sh", "POSIX shell script", None),
    (b"#!/bin/bash", "Bash script", None),
    (b"#!/usr/bin/env", "Script shebang", None),
    (b"powershell", "PowerShell command", None),
    (b"https://", "Embedded HTTPS URL", None),
]

PRINTABLE_ASCII_RUN_RE = re.compile(rb"[\x20-\x7e]{48,}")
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB aligned to 4 bytes


def _entropy(data: bytes) -> float:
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


def _extract_planes(chunk: bytes) -> tuple[bytes, bytes, bytes]:
    """Extract EvilModel 1-byte, 2-byte, and 3-byte little-endian IEEE-754 mantissa planes at C slice speed."""
    n4 = (len(chunk) // 4) * 4
    if n4 == 0:
        return b"", b"", b""
    mv = memoryview(chunk)[:n4]
    b0 = mv[0::4].tobytes()
    b1 = mv[1::4].tobytes()
    b2 = mv[2::4].tobytes()

    p2 = bytearray(len(b0) * 2)
    p2[0::2] = b0
    p2[1::2] = b1

    p3 = bytearray(len(b0) * 3)
    p3[0::3] = b0
    p3[1::3] = b1
    p3[2::3] = b2
    return b0, bytes(p2), bytes(p3)


def _scan_f32_window(
    chunk: bytes,
    tensor_name: str,
    file_path: str,
    model_name: str,
) -> list[Finding]:
    findings: list[Finding] = []
    n4 = (len(chunk) // 4) * 4
    if n4 < 64:
        return findings
    chunk = chunk[:n4]

    # 1. EvilModel 1/2/3-byte mantissa plane carving
    p1, p2, p3 = _extract_planes(chunk)
    planes = (("1-byte LSB (b0)", p1), ("2-byte mantissa (b0..b1)", p2), ("3-byte mantissa (b0..b2)", p3))
    for plane_label, plane_bytes in planes:
        for needle, desc, secondary in PLANE_MAGICS:
            pos = plane_bytes.find(needle)
            if pos != -1:
                if secondary is not None:
                    window = plane_bytes[pos : pos + 4096]
                    if secondary not in window and b"This program" not in window:
                        continue
                findings.append(
                    Finding(
                        rule_id="WEIGHT-EVILMODEL-STEGO-MAGIC",
                        severity=Severity.CRITICAL,
                        category="weight_steganography",
                        title=f"Embedded {desc} signature inside F32 tensor '{tensor_name}' ({plane_label})",
                        description=(
                            "Mantissa byte-plane extraction matched a binary/script signature (EvilModel weight-steganography pattern)."
                        ),
                        file_path=file_path,
                        model_name=model_name,
                        evidence=f"tensor={tensor_name}, plane={plane_label}, offset={pos}, preview={plane_bytes[pos:pos+48]!r}",
                    )
                )
                return findings

        # Long structured printable ASCII run hidden in mantissa bytes (virtually impossible in random F32 weights)
        m_ascii = PRINTABLE_ASCII_RUN_RE.search(plane_bytes)
        if m_ascii:
            snippet = m_ascii.group(0).decode("ascii", errors="replace")
            # Guard against trivial repeated single-char patterns (e.g., constant tensor)
            if len(set(snippet)) >= 12:
                findings.append(
                    Finding(
                        rule_id="WEIGHT-EVILMODEL-ASCII-PAYLOAD",
                        severity=Severity.HIGH,
                        category="weight_steganography",
                        title=f"Hidden ASCII payload in F32 mantissa plane of '{tensor_name}' ({plane_label})",
                        description="Unusually long high-diversity printable ASCII sequence extracted from float32 mantissa bytes.",
                        file_path=file_path,
                        model_name=model_name,
                        evidence=f"tensor={tensor_name}, text={snippet[:160]!r}",
                    )
                )
                return findings

    # 2. Fast NaN/Inf & extreme outlier check via C array('I') / array('f')
    # Sample up to 65,536 floats per window to stay ultra-fast
    sample_bytes = chunk[: min(len(chunk), 65536 * 4)]
    u32 = array.array("I")
    u32.frombytes(sample_bytes)
    nan_inf = 0
    extreme = 0
    nonzero_floats = 0
    for bits in u32:
        exp = (bits >> 23) & 0xFF
        if exp == 0xFF:
            nan_inf += 1
        elif exp > 147:  # > ~1e6 magnitude
            extreme += 1
        if (bits & 0x7FFFFFFF) != 0:
            nonzero_floats += 1

    total_f = len(u32)
    if nan_inf > 0 and (nan_inf / total_f) >= 0.001:
        findings.append(
            Finding(
                rule_id="WEIGHT-NAN-INF-ANOMALY",
                severity=Severity.SUSPICIOUS,
                category="weight_distribution",
                title=f"Abnormal NaN/Inf float32 values in '{tensor_name}' ({nan_inf}/{total_f} sampled)",
                description="High ratio of NaN/Inf values can indicate corrupted weights or raw binary payloads stuffed into F32 tensors.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"nan_inf={nan_inf}, total_sampled={total_f}",
            )
        )
    elif extreme > 0 and (extreme / total_f) >= 0.05:
        findings.append(
            Finding(
                rule_id="WEIGHT-EXTREME-OUTLIERS",
                severity=Severity.SUSPICIOUS,
                category="weight_distribution",
                title=f"Extreme magnitude float32 values (>1e6) in '{tensor_name}' ({extreme}/{total_f} sampled)",
                description="Large fraction of extreme float32 exponents suggests non-float data or heavy weight tampering.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"extreme={extreme}, total_sampled={total_f}",
            )
        )

    # 3. Low-entropy b0 mantissa anomaly on non-constant tensors (catches unencrypted structured stego)
    if nonzero_floats >= total_f * 0.5 and len(p1) >= 4096:
        b0_ent = _entropy(p1[:16384])
        b3_ent = _entropy(chunk[3::4][:16384])
        # Real F32 weights have high b0 entropy (~7.8-8.0) and low b3 exponent entropy (~2.5-4.5).
        # Inverted or collapsed b0 entropy on diverse weights is a strong stego signal.
        if b0_ent < 5.5 and b3_ent > 1.5 and len(set(u32[:1024])) > 128:
            findings.append(
                Finding(
                    rule_id="WEIGHT-LSB-ENTROPY-ANOMALY",
                    severity=Severity.SUSPICIOUS,
                    category="weight_steganography",
                    title=f"Anomalous low-entropy F32 LSB plane in '{tensor_name}' (b0={b0_ent:.2f} bits/B)",
                    description=(
                        "Float32 least-significant mantissa byte entropy is abnormally low compared to standard trained weights; "
                        "may indicate structured LSB steganography."
                    ),
                    file_path=file_path,
                    model_name=model_name,
                    evidence=f"b0_entropy={b0_ent:.2f}, b3_entropy={b3_ent:.2f}",
                )
            )

    return findings


def _scan_f16_bf16_window(
    chunk: bytes,
    tensor_name: str,
    dtype: str,
    file_path: str,
    model_name: str,
) -> list[Finding]:
    """Fast EvilModel 1-byte LSB plane magic carving + NaN/Inf ratio check for F16/BF16 tensors."""
    findings: list[Finding] = []
    n2 = (len(chunk) // 2) * 2
    if n2 < 64:
        return findings
    chunk = chunk[:n2]

    # Low byte of each 16-bit float (b0) at C slice speed
    b0 = memoryview(chunk)[0::2].tobytes()
    for needle, desc, secondary in PLANE_MAGICS:
        pos = b0.find(needle)
        if pos != -1:
            if secondary is not None:
                win = b0[pos : pos + 4096]
                if secondary not in win and b"This program" not in win:
                    continue
            findings.append(
                Finding(
                    rule_id="WEIGHT-EVILMODEL-STEGO-MAGIC",
                    severity=Severity.CRITICAL,
                    category="weight_steganography",
                    title=f"Embedded {desc} signature inside {dtype} tensor '{tensor_name}' (1-byte LSB)",
                    description=f"LSB byte-plane extraction from {dtype} weights matched a binary/script signature.",
                    file_path=file_path,
                    model_name=model_name,
                    evidence=f"tensor={tensor_name}, dtype={dtype}, offset={pos}, preview={b0[pos:pos+48]!r}",
                )
            )
            return findings

    # Fast NaN/Inf check on up to 65,536 elements via array('H')
    sample_bytes = chunk[: min(len(chunk), 65536 * 2)]
    u16 = array.array("H")
    u16.frombytes(sample_bytes)
    is_bf16 = dtype.upper() == "BF16"
    nan_inf = 0
    for bits in u16:
        if is_bf16:
            if (bits & 0x7F80) == 0x7F80:
                nan_inf += 1
        else:
            if (bits & 0x7C00) == 0x7C00:
                nan_inf += 1
    total_vals = len(u16)
    if nan_inf > 0 and (nan_inf / total_vals) >= 0.005:
        findings.append(
            Finding(
                rule_id="WEIGHT-NAN-INF-ANOMALY",
                severity=Severity.SUSPICIOUS,
                category="weight_distribution",
                title=f"Abnormal NaN/Inf {dtype} values in '{tensor_name}' ({nan_inf}/{total_vals} sampled)",
                description=f"High ratio of NaN/Inf values in {dtype} weights suggests corruption or embedded non-weight data.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"dtype={dtype}, nan_inf={nan_inf}, total_sampled={total_vals}",
            )
        )
    return findings


def _scan_file_float_tensors(
    path: Path,
    model_name: str,
    float_ranges: list[tuple[str, str, int, int]],
    budget_bytes: int | None,
) -> list[Finding]:
    """Scan F32/F16/BF16 tensor ranges in a file using zero-copy mmap within optional byte budget."""
    findings: list[Finding] = []
    if not float_ranges:
        return findings

    file_size = path.stat().st_size
    if file_size == 0:
        return findings

    per_tensor_cap: int | None = None
    if budget_bytes is not None and budget_bytes > 0:
        per_tensor_cap = max(65536, (budget_bytes // max(1, len(float_ranges))) // 4 * 4)

    try:
        with path.open("rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for tname, dtype, start, end in float_ranges:
                    if start < 0 or end > file_size or end <= start:
                        continue
                    tlen = end - start
                    is_f32 = dtype.upper() in ("F32", "FLOAT32")
                    align = 4 if is_f32 else 2

                    def _check_slice(raw: bytes) -> list[Finding]:
                        if is_f32:
                            return _scan_f32_window(raw, tname, str(path), model_name)
                        return _scan_f16_bf16_window(raw, tname, dtype, str(path), model_name)

                    if per_tensor_cap is None or tlen <= per_tensor_cap:
                        pos = start
                        while pos < end:
                            step = min(CHUNK_SIZE, end - pos)
                            hits = _check_slice(mm[pos : pos + step])
                            if hits:
                                findings.extend(hits)
                                break
                            pos += step
                    else:
                        win = max(16384, (per_tensor_cap // 3) // align * align)
                        offsets = [
                            start,
                            start + ((tlen // 2 - win // 2) // align) * align,
                            end - win,
                        ]
                        for off in offsets:
                            off = max(start, min(off, end - win))
                            hits = _check_slice(mm[off : off + win])
                            if hits:
                                findings.extend(hits)
                                break
                    if len(findings) >= 20:
                        break
    except (OSError, ValueError):
        pass

    return findings


def scan_weights_unit(
    unit: ModelUnit,
    gguf_map: dict[Path, GGUFParsedFile],
    safetensors_map: dict[Path, SafetensorsParsedFile],
    budget_mb: int = 64,
    full_scan: bool = False,
) -> list[Finding]:
    """Optional high-speed F32/F16/BF16 LSB/mantissa stego & weight-distribution scan across GGUF & Safetensors."""
    findings: list[Finding] = []
    budget_bytes = None if full_scan else max(1, budget_mb) * 1024 * 1024

    for path, parsed in gguf_map.items():
        float_ranges = [
            (t.name, t.type_name, parsed.data_offset + t.offset, parsed.data_offset + t.offset + t.nbytes)
            for t in parsed.tensors
            if t.type_name in ("F32", "F16", "BF16") and t.nbytes and t.nbytes >= 64
        ]
        findings.extend(_scan_file_float_tensors(path, unit.name, float_ranges, budget_bytes))

    for path, parsed_st in safetensors_map.items():
        float_ranges = [
            (t.name, t.dtype.upper(), t.abs_start, t.abs_end)
            for t in parsed_st.tensors
            if t.dtype.upper() in ("F32", "FLOAT32", "F16", "FLOAT16", "BF16", "BFLOAT16") and (t.abs_end - t.abs_start) >= 64
        ]
        findings.extend(_scan_file_float_tensors(path, unit.name, float_ranges, budget_bytes))

    return findings
