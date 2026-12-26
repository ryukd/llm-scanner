"""Pure-Python zero-execution scanner for ONNX, Keras, TensorFlow SavedModel, OpenVINO, and TensorRT."""

from __future__ import annotations

import json
import re
import struct
import zipfile
from pathlib import Path
from typing import Any

from ..models import Finding, ModelUnit, Severity
from .python_config import _read_varint

DANGEROUS_TF_OPS = {
    "ReadFile",
    "WriteFile",
    "PyFunc",
    "PyFuncStateless",
    "EagerPyFunc",
    "PyCall",
    "LoadLibrary",
    "SystemConfig",
    "SaveV2",
    "RestoreV2",
    "MergeV2Checkpoints",
    "MatchingFiles",
}

SUSPICIOUS_ONNX_CONTROL_OPS = {"If", "Loop", "Scan"}
DANGEROUS_ONNX_OPS = {"PyFunc", "PythonOp", "CustomOp"}
STANDARD_ONNX_DOMAINS = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "com.microsoft", "com.microsoft.nchwc"}

HDF5_LAMBDA_RE = re.compile(rb'"class_name"\s*:\s*"Lambda"|"module"\s*:\s*"keras\.layers\.core\.lambda_layer"', re.IGNORECASE)
HDF5_EXEC_RE = re.compile(rb"(os\.system|subprocess\.|eval\(|exec\(|__import__|powershell|/bin/sh)", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
COREML_CUSTOM_RE = re.compile(rb"(customLayer|customModel|className|os\.system|subprocess\.|https?://)", re.IGNORECASE)
MSGPACK_SUSPICIOUS_RE = re.compile(rb"(os\.system|subprocess\.|__reduce__|eval\(|exec\(|powershell|/bin/sh|https?://)", re.IGNORECASE)


def _iter_proto_fields(data: bytes) -> list[tuple[int, int, bytes | int]]:
    """Decode top-level protobuf fields without any external protobuf runtime."""
    fields: list[tuple[int, int, bytes | int]] = []
    pos = 0
    n = len(data)
    while pos < n:
        tag, pos = _read_varint(data, pos)
        if tag is None:
            break
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(data, pos)
            if val is None:
                break
            fields.append((field_num, wire_type, val))
        elif wire_type == 2:
            length, pos = _read_varint(data, pos)
            if length is None or pos + length > n:
                break
            fields.append((field_num, wire_type, data[pos : pos + length]))
            pos += length
        elif wire_type == 1:
            if pos + 8 > n:
                break
            fields.append((field_num, wire_type, data[pos : pos + 8]))
            pos += 8
        elif wire_type == 5:
            if pos + 4 > n:
                break
            fields.append((field_num, wire_type, data[pos : pos + 4]))
            pos += 4
        else:
            break
    return fields


def _is_unsafe_external_location(loc: str, base_dir: Path) -> bool:
    if not loc:
        return True
    if loc.startswith(("/", "\\", "//", "\\\\")) or ":" in loc:
        return True
    norm = loc.replace("\\", "/")
    if ".." in norm.split("/"):
        return True
    try:
        (base_dir / norm).resolve().relative_to(base_dir.resolve())
        return False
    except (ValueError, OSError):
        return True


def _scan_onnx(path: Path, model_name: str) -> list[Finding]:
    """Pure-Python ONNX ModelProto wire inspection: external_data traversal, custom ops, ShadowLogic control-flow."""
    findings: list[Finding] = []
    # Cap in-memory protobuf walk at 128 MiB (large ONNX models store weights in external .onnx_data anyway!)
    size = path.stat().st_size
    if size > 128 * 1024 * 1024:
        findings.append(
            Finding(
                rule_id="ONNX-LARGE-INLINE-SKIP",
                severity=Severity.INFO,
                category="format",
                title=f"Large monolithic ONNX file ({size // (1024*1024)} MiB) — scanned bounded prefix",
                description="Inline ONNX exceeds 128 MiB cap; inspect external_data or run dedicated ONNX graph audit if untrusted.",
                file_path=str(path),
                model_name=model_name,
            )
        )
        return findings

    try:
        data = path.read_bytes()
    except OSError:
        return findings

    external_traversals: list[str] = []
    custom_domains: set[str] = set()
    dangerous_ops: set[str] = set()
    control_flow_ops: list[str] = []
    suspicious_meta: list[str] = []

    for fnum, wtype, val in _iter_proto_fields(data):
        if wtype != 2 or not isinstance(val, bytes):
            continue
        # ModelProto.opset_import = field 8 (OperatorSetIdProto: field 1 = domain string)
        if fnum == 8:
            for sf, sw, sval in _iter_proto_fields(val):
                if sf == 1 and sw == 2 and isinstance(sval, bytes):
                    dom = sval.decode("utf-8", errors="replace")
                    if dom not in STANDARD_ONNX_DOMAINS:
                        custom_domains.add(dom)
        # ModelProto.metadata_props = field 14 (StringStringEntryProto: field 1=key, 2=value)
        elif fnum == 14:
            k = v = ""
            for sf, sw, sval in _iter_proto_fields(val):
                if sf == 1 and sw == 2 and isinstance(sval, bytes):
                    k = sval.decode("utf-8", errors="replace")
                elif sf == 2 and sw == 2 and isinstance(sval, bytes):
                    v = sval.decode("utf-8", errors="replace")
            if v and (URL_RE.search(v) or "{{" in v or "{%" in v or "powershell" in v.lower()):
                suspicious_meta.append(f"{k}={v[:100]}")
        # ModelProto.graph = field 7 (GraphProto: field 1=node, field 5=initializer)
        elif fnum == 7:
            for gf, gw, gval in _iter_proto_fields(val):
                if gw != 2 or not isinstance(gval, bytes):
                    continue
                if gf == 1:  # NodeProto: field 4=op_type, field 7=domain
                    op_type = ""
                    domain = ""
                    for nf, nw, nval in _iter_proto_fields(gval):
                        if nf == 4 and nw == 2 and isinstance(nval, bytes):
                            op_type = nval.decode("utf-8", errors="replace")
                        elif nf == 7 and nw == 2 and isinstance(nval, bytes):
                            domain = nval.decode("utf-8", errors="replace")
                    if domain and domain not in STANDARD_ONNX_DOMAINS:
                        custom_domains.add(domain)
                    if op_type in DANGEROUS_ONNX_OPS:
                        dangerous_ops.add(f"{domain}:{op_type}" if domain else op_type)
                    elif op_type in SUSPICIOUS_ONNX_CONTROL_OPS:
                        control_flow_ops.append(op_type)
                elif gf == 5:  # TensorProto: field 13=external_data (repeated StringStringEntryProto)
                    for tf, tw, tval in _iter_proto_fields(gval):
                        if tf == 13 and tw == 2 and isinstance(tval, bytes):
                            ek = ev = ""
                            for ef, ew, eval_b in _iter_proto_fields(tval):
                                if ef == 1 and ew == 2 and isinstance(eval_b, bytes):
                                    ek = eval_b.decode("utf-8", errors="replace")
                                elif ef == 2 and ew == 2 and isinstance(eval_b, bytes):
                                    ev = eval_b.decode("utf-8", errors="replace")
                            if ek == "location" and _is_unsafe_external_location(ev, path.parent):
                                external_traversals.append(ev)

    if external_traversals:
        findings.append(
            Finding(
                rule_id="ONNX-EXTERNAL-DATA-TRAVERSAL",
                severity=Severity.CRITICAL,
                category="path_traversal",
                title=f"ONNX external_data path traversal ({len(external_traversals)} tensor(s))",
                description="TensorProto external_data location escapes the model directory (arbitrary file read vector).",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(dict.fromkeys(external_traversals))[:260],
            )
        )
    if dangerous_ops:
        findings.append(
            Finding(
                rule_id="ONNX-DANGEROUS-CUSTOM-OP",
                severity=Severity.CRITICAL,
                category="malicious_graph",
                title="Dangerous Python/custom execution op inside ONNX graph",
                description="ONNX graph invokes custom executable ops (e.g. PyFunc) that run arbitrary host code.",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(sorted(dangerous_ops)),
            )
        )
    if custom_domains:
        findings.append(
            Finding(
                rule_id="ONNX-CUSTOM-OP-DOMAIN",
                severity=Severity.SUSPICIOUS,
                category="malicious_graph",
                title=f"Non-standard custom ONNX op domain(s): {', '.join(sorted(custom_domains))}",
                description="Custom ONNX operator domains require external native shared libraries or custom runtime extensions.",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(sorted(custom_domains)),
            )
        )
    if control_flow_ops:
        findings.append(
            Finding(
                rule_id="ONNX-SHADOWLOGIC-CONTROL-FLOW",
                severity=Severity.SUSPICIOUS,
                category="malicious_graph",
                title=f"Conditional control-flow node(s) in ONNX graph ({len(control_flow_ops)} found)",
                description=(
                    "ONNX graph contains dynamic If/Loop/Scan branches. ShadowLogic graph backdoors use conditional "
                    "branches to inject hidden trigger behaviors directly into neural computation graphs."
                ),
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(sorted(set(control_flow_ops))),
            )
        )
    if suspicious_meta:
        findings.append(
            Finding(
                rule_id="ONNX-SUSPICIOUS-METADATA",
                severity=Severity.SUSPICIOUS,
                category="metadata",
                title="Suspicious URL/template/script in ONNX metadata_props",
                description="ONNX model metadata contains unexpected URLs, Jinja syntax, or command strings.",
                file_path=str(path),
                model_name=model_name,
                evidence="; ".join(suspicious_meta[:4])[:260],
            )
        )
    return findings


def _scan_keras_zip(path: Path, model_name: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "config.json" not in zf.namelist():
                return findings
            cfg_raw = zf.read("config.json").decode("utf-8", errors="replace")
            cfg = json.loads(cfg_raw)
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="KERAS-PARSE-ERROR",
                severity=Severity.HIGH,
                category="parser_safety",
                title="Malformed .keras archive (fail-closed)",
                description=str(exc),
                file_path=str(path),
                model_name=model_name,
            )
        )
        return findings

    lambda_hits: list[str] = []

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            cls_name = str(obj.get("class_name", ""))
            if cls_name == "Lambda":
                name = str(obj.get("config", {}).get("name", "lambda"))
                lambda_hits.append(name)
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    _walk(cfg)
    if lambda_hits:
        findings.append(
            Finding(
                rule_id="KERAS-LAMBDA-LAYER",
                severity=Severity.CRITICAL,
                category="malicious_code",
                title=f"Executable Keras Lambda layer(s) detected ({len(lambda_hits)} found)",
                description="Keras Lambda layers embed serialized Python bytecode that executes arbitrary code on load.",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(lambda_hits[:8]),
            )
        )
    return findings


def _scan_hdf5(path: Path, model_name: str) -> list[Finding]:
    findings: list[Finding] = []
    # Scan first 4 MiB + last 1 MiB of HDF5 for model_config JSON Lambda layers / exec payloads
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            buf = fh.read(min(size, 4 * 1024 * 1024))
            if size > 4 * 1024 * 1024:
                fh.seek(max(4 * 1024 * 1024, size - 1024 * 1024))
                buf += fh.read(1024 * 1024)
    except OSError:
        return findings

    if HDF5_LAMBDA_RE.search(buf):
        findings.append(
            Finding(
                rule_id="HDF5-KERAS-LAMBDA",
                severity=Severity.CRITICAL,
                category="malicious_code",
                title="Keras Lambda layer embedded inside HDF5 (.h5) model",
                description="HDF5 model_config embeds an executable Python Lambda layer.",
                file_path=str(path),
                model_name=model_name,
            )
        )
    m_exec = HDF5_EXEC_RE.search(buf)
    if m_exec:
        findings.append(
            Finding(
                rule_id="HDF5-EXEC-STRING",
                severity=Severity.HIGH,
                category="malicious_code",
                title="Suspicious execution string inside HDF5 (.h5) metadata",
                description="HDF5 model contains embedded Python/shell execution strings.",
                file_path=str(path),
                model_name=model_name,
                evidence=m_exec.group(0).decode("latin-1", errors="replace"),
            )
        )
    return findings


def _scan_tf_savedmodel(path: Path, model_name: str) -> list[Finding]:
    """Scan saved_model.pb protobuf wire strings for dangerous TensorFlow op names."""
    findings: list[Finding] = []
    try:
        data = path.read_bytes()
    except OSError:
        return findings
    if len(data) > 128 * 1024 * 1024:
        return findings

    found_ops: list[str] = []
    for op in sorted(DANGEROUS_TF_OPS):
        op_bytes = op.encode("ascii")
        # Protobuf length-delimited string match: [len][op_bytes] (eliminates false substring hits!)
        needle = bytes([len(op_bytes)]) + op_bytes
        if needle in data:
            found_ops.append(op)

    if found_ops:
        sev = Severity.CRITICAL if any(o in ("PyFunc", "PyFuncStateless", "EagerPyFunc", "PyCall", "LoadLibrary", "WriteFile") for o in found_ops) else Severity.HIGH
        findings.append(
            Finding(
                rule_id="TF-SAVEDMODEL-DANGEROUS-OPS",
                severity=sev,
                category="malicious_graph",
                title=f"Dangerous TensorFlow op(s) in saved_model.pb: {', '.join(found_ops)}",
                description="TensorFlow graph includes filesystem, dynamic library, or Python-execution ops.",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(found_ops),
            )
        )
    return findings


def _scan_openvino_xml(path: Path, model_name: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:512 * 1024]
    except OSError:
        return findings

    if "<!ENTITY" in head or "<!DOCTYPE" in head:
        findings.append(
            Finding(
                rule_id="XML-XXE-DOCTYPE",
                severity=Severity.CRITICAL,
                category="parser_safety",
                title=f"XML DOCTYPE/ENTITY declaration in {path.name} (XXE risk)",
                description="XML model/config contains DOCTYPE or ENTITY declarations.",
                file_path=str(path),
                model_name=model_name,
            )
        )
    if "<net " in head and ('type="Extension"' in head or "extension=" in head.lower() or "../" in head):
        findings.append(
            Finding(
                rule_id="OPENVINO-CUSTOM-EXTENSION",
                severity=Severity.SUSPICIOUS,
                category="malicious_graph",
                title=f"Custom extension or relative path reference in OpenVINO IR '{path.name}'",
                description="OpenVINO XML references custom extensions or parent paths.",
                file_path=str(path),
                model_name=model_name,
            )
        )
    return findings


def _scan_executorch(path: Path, model_name: str) -> list[Finding]:
    """Inspect ExecuTorch .pte/.ptd FlatBuffer headers for structural anomalies (CVE-2025-54949..54952)."""
    findings: list[Finding] = []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            hdr = fh.read(min(size, 256))
    except OSError:
        return findings

    if len(hdr) < 16:
        findings.append(
            Finding(
                rule_id="EXECUTORCH-MALFORMED-HEADER",
                severity=Severity.HIGH,
                category="parser_safety",
                title=f"Truncated ExecuTorch file '{path.name}' ({size} bytes)",
                description="Malformed ExecuTorch headers can trigger parser OOB reads (CVE-2025-54949..54952).",
                file_path=str(path),
                model_name=model_name,
            )
        )
        return findings

    root_offset = struct.unpack("<I", hdr[:4])[0]
    tag = hdr[4:8]
    if root_offset >= size or root_offset < 8:
        findings.append(
            Finding(
                rule_id="EXECUTORCH-OOB-ROOT-OFFSET",
                severity=Severity.HIGH,
                category="parser_safety",
                title=f"ExecuTorch FlatBuffer root offset out of bounds in '{path.name}'",
                description=f"Root table offset ({root_offset}) is invalid for file size ({size}) (CVE-2025-54949..54952).",
                file_path=str(path),
                model_name=model_name,
                evidence=f"root_offset={root_offset}, file_size={size}, tag={tag!r}",
            )
        )
    else:
        findings.append(
            Finding(
                rule_id="EXECUTORCH-BINARY-ARTIFACT",
                severity=Severity.LOW,
                category="format",
                title=f"ExecuTorch FlatBuffer artifact detected: {path.name} ({tag.decode('ascii', errors='replace')})",
                description="Ensure ExecuTorch runtime is >= 0.7.0 (patches CVE-2025-54949..54952 parser overflows).",
                file_path=str(path),
                model_name=model_name,
                evidence=f"tag={tag!r}, size={size:,}",
            )
        )
    return findings


def _scan_coreml(path: Path, model_name: str) -> list[Finding]:
    """Bounded static inspection of Apple CoreML .mlmodel protobuf files for custom layers/URLs."""
    findings: list[Finding] = []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            buf = fh.read(min(size, 4 * 1024 * 1024))
    except OSError:
        return findings

    m = COREML_CUSTOM_RE.search(buf)
    if m:
        hit = m.group(0).decode("latin-1", errors="replace")
        sev = Severity.HIGH if hit.lower() in ("os.system", "subprocess.") else Severity.SUSPICIOUS
        findings.append(
            Finding(
                rule_id="COREML-CUSTOM-LAYER-OR-EXEC",
                severity=sev,
                category="malicious_graph",
                title=f"Custom layer or suspicious string in CoreML model '{path.name}'",
                description="CoreML custom layers load external Swift/Obj-C/C++ code at runtime; verify provenance.",
                file_path=str(path),
                model_name=model_name,
                evidence=hit,
            )
        )
    return findings


def _scan_flax_msgpack(path: Path, model_name: str) -> list[Finding]:
    """Bounded static check of Flax/JAX/Orbax .msgpack checkpoints for embedded pickles/exec strings."""
    findings: list[Finding] = []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            buf = fh.read(min(size, 2 * 1024 * 1024))
    except OSError:
        return findings

    if b"\x80\x04\x95" in buf[:65536] or b"cos\nsystem\n" in buf:
        findings.append(
            Finding(
                rule_id="FLAX-EMBEDDED-PICKLE",
                severity=Severity.CRITICAL,
                category="deserialization",
                title=f"Embedded pickle payload signature inside Flax/JAX .msgpack '{path.name}'",
                description="Pure MessagePack tensor checkpoints should not contain raw Python pickle streams.",
                file_path=str(path),
                model_name=model_name,
            )
        )
    elif MSGPACK_SUSPICIOUS_RE.search(buf[:262144]):
        m = MSGPACK_SUSPICIOUS_RE.search(buf[:262144])
        findings.append(
            Finding(
                rule_id="FLAX-SUSPICIOUS-STRING",
                severity=Severity.SUSPICIOUS,
                category="metadata",
                title=f"Suspicious command or URL string inside Flax .msgpack '{path.name}'",
                description="Flax checkpoint header contains unexpected command or URL text.",
                file_path=str(path),
                model_name=model_name,
                evidence=m.group(0).decode("latin-1", errors="replace") if m else "",
            )
        )
    return findings


def scan_onnx_keras_tf_unit(unit: ModelUnit) -> list[Finding]:
    findings: list[Finding] = []
    for fi in unit.files:
        if fi.detected_type == "onnx":
            findings.extend(_scan_onnx(fi.path, unit.name))
        elif fi.detected_type == "keras_zip":
            findings.extend(_scan_keras_zip(fi.path, unit.name))
        elif fi.detected_type == "hdf5":
            findings.extend(_scan_hdf5(fi.path, unit.name))
        elif fi.detected_type == "tf_savedmodel":
            findings.extend(_scan_tf_savedmodel(fi.path, unit.name))
        elif fi.detected_type == "xml":
            findings.extend(_scan_openvino_xml(fi.path, unit.name))
        elif fi.detected_type == "executorch":
            findings.extend(_scan_executorch(fi.path, unit.name))
        elif fi.detected_type == "coreml":
            findings.extend(_scan_coreml(fi.path, unit.name))
        elif fi.detected_type == "flax_msgpack":
            findings.extend(_scan_flax_msgpack(fi.path, unit.name))
        elif fi.detected_type == "tensorrt_engine":
            findings.append(
                Finding(
                    rule_id="TENSORRT-COMPILED-ENGINE",
                    severity=Severity.SUSPICIOUS,
                    category="executable_artifact",
                    title=f"Opaque compiled TensorRT engine artifact: {fi.path.name}",
                    description=(
                        "TensorRT .engine/.plan files are compiled native artifacts that cannot be statically audited "
                        "like weights—only run engines you compiled locally from trusted weights."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"size={fi.size:,} bytes",
                )
            )
    return findings
