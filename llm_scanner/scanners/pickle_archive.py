"""Zero-execution static scanner for Pickle, PyTorch ZIP/TorchScript, NumPy, skops, and evasion archives."""

from __future__ import annotations

import io
import json
import pickletools
import struct
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from ..models import FileInfo, Finding, ModelUnit, Severity
from .python_config import scan_python_source

# Modules/callables that are ALWAYS CRITICAL when referenced inside a pickle stream
CRITICAL_PICKLE_MODULES = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "sys",
    "socket",
    "urllib",
    "urllib2",
    "urllib3",
    "requests",
    "http",
    "httplib",
    "ftplib",
    "smtplib",
    "telnetlib",
    "xmlrpc",
    "ctypes",
    "cffi",
    "webbrowser",
    "shutil",
    "runpy",
    "code",
    "codeop",
    "pty",
    "commands",
    "popen2",
    "importlib",
    "imp",
    "marshal",
    "pip",
    "ensurepip",
    "distutils",
    "setuptools",
    "asyncio",
    "multiprocessing",
    "threading",
    "signal",
    "tempfile",
    "pathlib",
    "glob",
    "winreg",
    "msvcrt",
    "ctypes.wintypes",
    "torch.jit",
    "torch.hub",
    "torch.distributed",
    "torch.package",
    "torch.utils.cpp_extension",
}

CRITICAL_PICKLE_CALLABLES = {
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "compile"),
    ("builtins", "__import__"),
    ("builtins", "open"),
    ("builtins", "getattr"),
    ("builtins", "setattr"),
    ("builtins", "delattr"),
    ("builtins", "globals"),
    ("builtins", "locals"),
    ("builtins", "vars"),
    ("builtins", "breakpoint"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "compile"),
    ("__builtin__", "__import__"),
    ("__builtin__", "open"),
    ("__builtin__", "getattr"),
    ("operator", "attrgetter"),
    ("operator", "methodcaller"),
    ("operator", "itemgetter"),
    ("functools", "partial"),
    ("pydoc", "locate"),
    ("types", "CodeType"),
    ("types", "FunctionType"),
    ("types", "ModuleType"),
    ("bdb", "Bdb"),
    ("pdb", "run"),
    ("timeit", "timeit"),
    ("uuid", "_get_command_stdout"),
    ("numpy.testing._private.utils", "runstring"),
    ("torch._inductor", "execWrapper"),
}

# Strict allowlist of benign PyTorch / NumPy / standard container globals for weight deserialization
SAFE_PICKLE_GLOBALS = {
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),
    ("builtins", "slice"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "complex"),
    ("builtins", "bytearray"),
    ("builtins", "bytes"),
    ("builtins", "range"),
    ("builtins", "object"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("codecs", "encode"),
    ("torch", "Size"),
    ("torch", "Tensor"),
    ("torch", "BFloat16Storage"),
    ("torch", "BoolStorage"),
    ("torch", "ByteStorage"),
    ("torch", "CharStorage"),
    ("torch", "ComplexDoubleStorage"),
    ("torch", "ComplexFloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "FloatStorage"),
    ("torch", "HalfStorage"),
    ("torch", "IntStorage"),
    ("torch", "LongStorage"),
    ("torch", "ShortStorage"),
    ("torch", "UntypedStorage"),
    ("torch.storage", "TypedStorage"),
    ("torch.storage", "_TypedStorage"),
    ("torch.storage", "UntypedStorage"),
    ("torch.storage", "_load_from_bytes"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch._utils", "_rebuild_sparse_tensor"),
    ("torch._utils", "_rebuild_device_tensor_from_numpy"),
    ("torch.nn.parameter", "Parameter"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
}

SAFE_PICKLE_MODULE_PREFIXES = (
    "torch.nn.modules.",
    "torch.optim.",
    "torch.ao.",
)

MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024  # 64 MiB cap per pickle stream


def _is_critical_global(module: str, name: str) -> bool:
    if (module, name) in CRITICAL_PICKLE_CALLABLES:
        return True
    top = module.split(".", 1)[0]
    if module in CRITICAL_PICKLE_MODULES or top in CRITICAL_PICKLE_MODULES:
        return True
    if "execwrapper" in name.lower() or "popen" in name.lower() or "system" == name.lower():
        return True
    return False


def _is_safe_global(module: str, name: str) -> bool:
    if (module, name) in SAFE_PICKLE_GLOBALS:
        return True
    return any(module.startswith(pref) for pref in SAFE_PICKLE_MODULE_PREFIXES)


def analyze_pickle_bytes(
    data: bytes,
    file_path: str,
    model_name: str,
    member_label: str = "",
) -> list[Finding]:
    """Static opcode audit using pickletools.genops() — NEVER executes code."""
    findings: list[Finding] = []
    loc = f"{file_path}::{member_label}" if member_label else file_path

    if not data:
        return findings

    stack_strings: list[str] = []
    critical_hits: list[str] = []
    unlisted_hits: list[str] = []
    ext_opcodes: list[str] = []
    has_reduce_or_build = False

    try:
        stream = io.BytesIO(data[:MAX_PICKLE_SCAN_BYTES])
        for opcode, arg, _pos in pickletools.genops(stream):
            op = opcode.name
            if op in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "SHORT_BINSTRING", "BINSTRING", "BINUNICODE8"):
                if isinstance(arg, bytes):
                    stack_strings.append(arg.decode("utf-8", errors="replace"))
                elif isinstance(arg, str):
                    stack_strings.append(arg)
                if len(stack_strings) > 64:
                    stack_strings = stack_strings[-64:]

            elif op in ("GLOBAL", "INST"):
                if isinstance(arg, str) and " " in arg:
                    mod, name = arg.split(" ", 1)
                else:
                    mod, name = str(arg), ""
                if _is_critical_global(mod, name):
                    critical_hits.append(f"{mod}.{name}")
                elif not _is_safe_global(mod, name):
                    unlisted_hits.append(f"{mod}.{name}")

            elif op == "STACK_GLOBAL":
                if len(stack_strings) >= 2:
                    mod, name = stack_strings[-2], stack_strings[-1]
                    stack_strings = stack_strings[:-2]
                    if _is_critical_global(mod, name):
                        critical_hits.append(f"{mod}.{name}")
                    elif not _is_safe_global(mod, name):
                        unlisted_hits.append(f"{mod}.{name}")
                else:
                    unlisted_hits.append("<dynamic STACK_GLOBAL>")

            elif op in ("EXT1", "EXT2", "EXT4"):
                ext_opcodes.append(f"{op}({arg})")

            elif op in ("REDUCE", "BUILD", "NEWOBJ", "NEWOBJ_EX", "OBJ"):
                has_reduce_or_build = True

            elif op == "STOP":
                break
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="PICKLE-MALFORMED-STREAM",
                severity=Severity.HIGH,
                category="deserialization",
                title="Malformed or obfuscated pickle opcode stream",
                description=f"Fail-closed pickle parse error in {loc}: {exc}",
                file_path=file_path,
                model_name=model_name,
                evidence=f"{member_label}: {exc}" if member_label else str(exc),
            )
        )

    if critical_hits:
        uniq = list(dict.fromkeys(critical_hits))
        findings.append(
            Finding(
                rule_id="PICKLE-CRITICAL-RCE-GLOBAL",
                severity=Severity.CRITICAL,
                category="deserialization",
                title=f"Malicious RCE callable(s) in pickle stream ({len(uniq)} found)",
                description=(
                    f"Pickle stream ({loc}) invokes dangerous Python callables capable of arbitrary code execution on load."
                ),
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(uniq[:10]),
            )
        )

    if ext_opcodes:
        findings.append(
            Finding(
                rule_id="PICKLE-EXT-REGISTRY-OPCODE",
                severity=Severity.HIGH,
                category="deserialization",
                title="Pickle copyreg extension registry opcode (EXT1/EXT2/EXT4) detected",
                description="Extension registry opcodes can disguise callable lookups from static blocklists.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(ext_opcodes[:6]),
            )
        )

    if unlisted_hits:
        uniq_u = list(dict.fromkeys(unlisted_hits))
        sev = Severity.HIGH if has_reduce_or_build else Severity.SUSPICIOUS
        findings.append(
            Finding(
                rule_id="PICKLE-UNLISTED-GLOBAL",
                severity=sev,
                category="deserialization",
                title=f"Unlisted non-standard global(s) in pickle stream ({len(uniq_u)} found)",
                description=(
                    f"Pickle stream ({loc}) references callables outside the strict PyTorch/NumPy safe-globals allowlist."
                ),
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(uniq_u[:10]),
            )
        )

    return findings


def _audit_raw_zip_structure(path: Path, model_name: str) -> list[Finding]:
    """Low-level ZIP Local-Header vs Central-Directory audit (defeats CVE-2025-1944/1945/10156)."""
    findings: list[Finding] = []
    file_size = path.stat().st_size
    if file_size < 22:
        return findings

    try:
        with path.open("rb") as fh:
            # Find End of Central Directory (EOCD) in last 66 KiB
            tail_len = min(file_size, 65557)
            fh.seek(file_size - tail_len)
            tail = fh.read(tail_len)
            eocd_pos = tail.rfind(b"PK\x05\x06")
            if eocd_pos == -1:
                findings.append(
                    Finding(
                        rule_id="ZIP-MISSING-EOCD",
                        severity=Severity.HIGH,
                        category="archive_evasion",
                        title="ZIP archive missing End-of-Central-Directory record",
                        description="Malformed ZIP structure can cause scanner/loader parser differentials.",
                        file_path=str(path),
                        model_name=model_name,
                    )
                )
                return findings

            eocd_abs = (file_size - tail_len) + eocd_pos
            if eocd_pos + 22 > len(tail):
                return findings
            _sig, _disk, _cd_disk, _cnt_disk, cd_total, cd_size, cd_offset, _cmt_len = struct.unpack(
                "<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22]
            )
            # Skip ZIP64 sentinel values cleanly (let zipfile inspect members)
            if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or cd_total == 0xFFFF:
                return findings

            if cd_offset + cd_size > file_size or cd_size > 32 * 1024 * 1024:
                findings.append(
                    Finding(
                        rule_id="ZIP-MALFORMED-CENTRAL-DIR",
                        severity=Severity.HIGH,
                        category="archive_evasion",
                        title="ZIP Central Directory bounds exceed file size",
                        description="Tampered ZIP central directory offsets (CVE-2025-1944/10156 evasion pattern).",
                        file_path=str(path),
                        model_name=model_name,
                        evidence=f"cd_offset={cd_offset}, cd_size={cd_size}, file_size={file_size}",
                    )
                )
                return findings

            fh.seek(cd_offset)
            cd_bytes = fh.read(cd_size)
            pos = 0
            seen_names: dict[str, int] = {}
            mismatches: list[str] = []
            suspicious_flags: list[str] = []
            zip_slip: list[str] = []

            entries_checked = 0
            while pos + 46 <= len(cd_bytes) and entries_checked < 20000:
                if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
                    break
                (
                    _sig,
                    _ver_made,
                    _ver_need,
                    flag_bits,
                    _comp_method,
                    _mtime,
                    _mdate,
                    _crc32,
                    _comp_sz,
                    _uncomp_sz,
                    name_len,
                    extra_len,
                    cmt_len,
                    _disk_start,
                    _int_attr,
                    _ext_attr,
                    local_hdr_offset,
                ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])

                name_end = pos + 46 + name_len
                cd_name = cd_bytes[pos + 46 : name_end].decode("utf-8", errors="replace")
                pos = name_end + extra_len + cmt_len
                entries_checked += 1

                seen_names[cd_name] = seen_names.get(cd_name, 0) + 1
                if cd_name.startswith(("/", "\\")) or ".." in cd_name.replace("\\", "/").split("/"):
                    zip_slip.append(cd_name)

                # Check encrypted or unusual reserved flag bits (CVE-2025-1945)
                if flag_bits & 0x0001:
                    suspicious_flags.append(f"{cd_name} (encrypted bit set)")

                # Cross-check Local File Header filename vs Central Directory filename (CVE-2025-1944)
                if local_hdr_offset + 30 <= file_size:
                    fh.seek(local_hdr_offset)
                    lfh = fh.read(30)
                    if lfh[:4] == b"PK\x03\x04":
                        lfh_name_len = struct.unpack("<H", lfh[26:28])[0]
                        lfh_name = fh.read(lfh_name_len).decode("utf-8", errors="replace")
                        if lfh_name != cd_name:
                            mismatches.append(f"CD={cd_name!r} vs LFH={lfh_name!r}")

            dup_names = [n for n, c in seen_names.items() if c > 1]
            if mismatches:
                findings.append(
                    Finding(
                        rule_id="ZIP-HEADER-FILENAME-MISMATCH",
                        severity=Severity.CRITICAL,
                        category="archive_evasion",
                        title=f"ZIP Local-Header vs Central-Directory filename mismatch (CVE-2025-1944)",
                        description=(
                            "Tampered ZIP member names differ between Local Header and Central Directory—a known "
                            "technique to crash scanners while PyTorch still loads the malicious pickle."
                        ),
                        file_path=str(path),
                        model_name=model_name,
                        evidence="; ".join(mismatches[:5])[:300],
                    )
                )
            if dup_names:
                findings.append(
                    Finding(
                        rule_id="ZIP-DUPLICATE-MEMBER",
                        severity=Severity.CRITICAL,
                        category="archive_evasion",
                        title=f"Duplicate member names inside ZIP archive ({len(dup_names)} found)",
                        description="Duplicate archive entries create first-wins vs last-wins parser differentials.",
                        file_path=str(path),
                        model_name=model_name,
                        evidence=", ".join(dup_names[:8]),
                    )
                )
            if zip_slip:
                findings.append(
                    Finding(
                        rule_id="ZIP-PATH-TRAVERSAL",
                        severity=Severity.CRITICAL,
                        category="path_traversal",
                        title="Zip-Slip path traversal entry inside archive",
                        description="Archive member uses absolute or parent-directory traversal paths.",
                        file_path=str(path),
                        model_name=model_name,
                        evidence=", ".join(zip_slip[:6]),
                    )
                )
            if suspicious_flags:
                findings.append(
                    Finding(
                        rule_id="ZIP-SUSPICIOUS-FLAG-BITS",
                        severity=Severity.HIGH,
                        category="archive_evasion",
                        title="Suspicious ZIP flag_bits detected (CVE-2025-1945 pattern)",
                        description="Encrypted or manipulated flag bits in a model ZIP can bypass naive scanners.",
                        file_path=str(path),
                        model_name=model_name,
                        evidence=", ".join(suspicious_flags[:6]),
                    )
                )
            _ = eocd_abs
    except OSError:
        pass

    return findings


def _scan_skops_zip(zf: zipfile.ZipFile, fi: FileInfo, model_name: str) -> list[Finding]:
    """Detect CVE-2025-54412 / CVE-2025-54413 MethodNode / OperatorFuncNode exploits in .skops."""
    findings: list[Finding] = []
    if "schema.json" not in zf.namelist():
        return findings
    try:
        raw = zf.read("schema.json").decode("utf-8", errors="replace")
        schema = json.loads(raw)
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="SKOPS-PARSE-ERROR",
                severity=Severity.HIGH,
                category="deserialization",
                title="Failed to parse skops schema.json",
                description=f"Fail-closed error reading skops schema: {exc}",
                file_path=str(fi.path),
                model_name=model_name,
            )
        )
        return findings

    dangerous_nodes: list[str] = []

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            cls_name = str(node.get("__class__", ""))
            mod_name = str(node.get("__module__", ""))
            loader = str(node.get("__loader__", ""))
            if loader in ("MethodNode", "OperatorFuncNode", "FunctionNode", "GetAttrNode"):
                dangerous_nodes.append(f"{loader}({mod_name}.{cls_name})")
            if mod_name and _is_critical_global(mod_name, cls_name):
                dangerous_nodes.append(f"CRITICAL:{mod_name}.{cls_name}")
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)
    if dangerous_nodes:
        uniq = list(dict.fromkeys(dangerous_nodes))
        findings.append(
            Finding(
                rule_id="SKOPS-UNSAFE-SCHEMA-NODE",
                severity=Severity.CRITICAL,
                category="deserialization",
                title=f"Dangerous skops schema node(s) detected (CVE-2025-54412/54413 vector)",
                description="skops schema.json contains MethodNode/OperatorFuncNode or dangerous module references.",
                file_path=str(fi.path),
                model_name=model_name,
                evidence=", ".join(uniq[:8]),
            )
        )
    return findings


def _scan_numpy_header(fh: io.BufferedReader | Any, file_path: str, model_name: str, label: str = "") -> list[Finding]:
    """Inspect .npy header for object dtype (`|O` / `object`), which invokes pickle on np.load()."""
    findings: list[Finding] = []
    magic = fh.read(6)
    if magic != b"\x93NUMPY":
        return findings
    ver = fh.read(2)
    if len(ver) < 2:
        return findings
    major = ver[0]
    if major == 1:
        hdr_len = struct.unpack("<H", fh.read(2))[0]
    elif major in (2, 3):
        hdr_len = struct.unpack("<I", fh.read(4))[0]
    else:
        return findings
    if hdr_len > 1024 * 1024:
        return findings
    hdr_str = fh.read(hdr_len).decode("latin-1", errors="replace")
    if "'|O'" in hdr_str or '"|O"' in hdr_str or "'O'" in hdr_str or "object" in hdr_str:
        payload = fh.read(MAX_PICKLE_SCAN_BYTES)
        findings.append(
            Finding(
                rule_id="NUMPY-OBJECT-PICKLE",
                severity=Severity.HIGH,
                category="deserialization",
                title="NumPy array uses object dtype (embeds Python pickle payload)",
                description="Loading this .npy/.npz with allow_pickle=True executes embedded pickle bytecode.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"{label} header={hdr_str[:160]}" if label else hdr_str[:160],
            )
        )
        findings.extend(analyze_pickle_bytes(payload, file_path, model_name, member_label=label or "npy_object"))
    return findings


def scan_pickle_and_archives_unit(unit: ModelUnit) -> list[Finding]:
    """Scan pickle files, PyTorch ZIP/TorchScript/torch.package, .npy/.npz, skops, and evasion archives."""
    findings: list[Finding] = []

    for fi in unit.files:
        ext = fi.path.suffix.lower()

        # CVE-2025-10155: Extension masquerading (pickle/ZIP/7z disguised as safe weight format!)
        if ext in (".safetensors", ".gguf", ".json", ".txt", ".md") and fi.detected_type in (
            "pickle",
            "zip_archive",
            "sevenzip",
            "rar_archive",
            "tar_archive",
        ):
            findings.append(
                Finding(
                    rule_id="FORMAT-EXTENSION-MASQUERADE",
                    severity=Severity.CRITICAL,
                    category="archive_evasion",
                    title=f"Disguised {fi.detected_type} file masquerading with '{ext}' extension",
                    description=(
                        f"File '{fi.path.name}' claims safe extension '{ext}' but its magic bytes reveal '{fi.detected_type}' "
                        "(CVE-2025-10155 / NullifAI scanner-evasion pattern)."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"ext={ext}, detected={fi.detected_type}, magic={fi.magic_hex}",
                )
            )

        # NullifAI / 7z / RAR evasion archives in model directories
        if fi.detected_type in ("sevenzip", "rar_archive"):
            findings.append(
                Finding(
                    rule_id="ARCHIVE-EVASION-CONTAINER",
                    severity=Severity.CRITICAL if ext in (".pt", ".pth", ".bin", ".ckpt", ".pkl") else Severity.HIGH,
                    category="archive_evasion",
                    title=f"Non-standard compressed container ({fi.detected_type}) in model directory",
                    description=(
                        "7z/RAR containers in ML repositories are actively used in NullifAI-style attacks to bypass "
                        "ZIP-only model scanners."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"file={fi.path.name}, magic={fi.magic_hex}",
                )
            )
            continue

        # Raw pickle files
        if fi.detected_type == "pickle":
            try:
                with fi.path.open("rb") as fh:
                    data = fh.read(MAX_PICKLE_SCAN_BYTES)
                findings.extend(analyze_pickle_bytes(data, str(fi.path), unit.name))
            except OSError as exc:
                findings.append(
                    Finding(
                        rule_id="PICKLE-READ-ERROR",
                        severity=Severity.HIGH,
                        category="deserialization",
                        title="Could not read pickle file",
                        description=str(exc),
                        file_path=str(fi.path),
                        model_name=unit.name,
                    )
                )
            continue

        # ZIP-based archives (PyTorch .pt/.pth/.bin/.ckpt, torch.package, TorchScript, .npz, .skops, generic .zip)
        if fi.detected_type in ("zip_archive", "numpy_zip", "skops"):
            findings.extend(_audit_raw_zip_structure(fi.path, unit.name))
            try:
                with zipfile.ZipFile(fi.path, "r") as zf:
                    if fi.detected_type == "skops":
                        findings.extend(_scan_skops_zip(zf, fi, unit.name))

                    for info in zf.infolist():
                        mname = info.filename
                        ml = mname.lower()
                        # Ignore huge raw tensor storage blobs inside PyTorch ZIPs (data/0, data/1...)
                        if info.file_size > MAX_PICKLE_SCAN_BYTES and not ml.endswith((".pkl", ".pickle", ".py")):
                            continue
                        if ml.endswith((".pkl", ".pickle", "data.pkl", "constants.pkl")):
                            try:
                                member_bytes = zf.read(info)
                                findings.extend(
                                    analyze_pickle_bytes(member_bytes, str(fi.path), unit.name, member_label=mname)
                                )
                            except Exception as exc:
                                # CVE-2025-10156: CRC/flag mismatch causing zipfile.read() failure -> FAIL CLOSED!
                                findings.append(
                                    Finding(
                                        rule_id="ZIP-MEMBER-EXTRACT-FAILED",
                                        severity=Severity.CRITICAL,
                                        category="archive_evasion",
                                        title=f"Failed to extract pickle member '{mname}' (possible CVE-2025-10156 CRC/flag tamper)",
                                        description=f"Fail-closed alert: extracting '{mname}' raised {exc}.",
                                        file_path=str(fi.path),
                                        model_name=unit.name,
                                        evidence=str(exc),
                                    )
                                )
                        elif ml.endswith(".py"):
                            # TorchScript code/*.py or torch.package embedded Python modules!
                            try:
                                src = zf.read(info).decode("utf-8", errors="replace")
                                findings.extend(
                                    scan_python_source(
                                        src,
                                        file_path=f"{fi.path}::{mname}",
                                        model_name=unit.name,
                                    )
                                )
                            except Exception:
                                pass
                        elif ml.endswith(".npy"):
                            try:
                                raw_npy = zf.read(info)
                                findings.extend(
                                    _scan_numpy_header(io.BytesIO(raw_npy), str(fi.path), unit.name, label=mname)
                                )
                            except Exception:
                                pass
                        elif ml.endswith((".exe", ".dll", ".so", ".pyd", ".ps1", ".bat", ".sh")):
                            findings.append(
                                Finding(
                                    rule_id="ZIP-EMBEDDED-EXECUTABLE",
                                    severity=Severity.CRITICAL,
                                    category="side_load",
                                    title=f"Executable/script '{mname}' embedded inside archive",
                                    description="Model archive contains an unexpected executable binary or shell script.",
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=mname,
                                )
                            )
            except (zipfile.BadZipFile, OSError, RuntimeError) as exc:
                findings.append(
                    Finding(
                        rule_id="ZIP-CORRUPT-OR-TAMPERED",
                        severity=Severity.HIGH,
                        category="archive_evasion",
                        title="Corrupt or tampered ZIP archive (fail-closed)",
                        description=f"Python zipfile could not open archive cleanly: {exc}",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=str(exc),
                    )
                )
            continue

        # NumPy .npy standalone
        if fi.detected_type == "numpy":
            try:
                with fi.path.open("rb") as fh:
                    findings.extend(_scan_numpy_header(fh, str(fi.path), unit.name))
            except OSError:
                pass
            continue

        # Legacy PyTorch TAR checkpoints & generic tar archives
        if fi.detected_type == "tar_archive":
            try:
                with tarfile.open(fi.path, "r:*") as tf:
                    for member in tf.getmembers():
                        if member.name.startswith(("/", "\\")) or ".." in member.name.replace("\\", "/").split("/"):
                            findings.append(
                                Finding(
                                    rule_id="TAR-PATH-TRAVERSAL",
                                    severity=Severity.CRITICAL,
                                    category="path_traversal",
                                    title=f"Path traversal member '{member.name}' in TAR archive",
                                    description="TAR archive entry escapes extraction directory.",
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=member.name,
                                )
                            )
                        if member.isfile() and member.size <= MAX_PICKLE_SCAN_BYTES:
                            ml = member.name.lower()
                            if ml.endswith((".pkl", ".pickle")) or ml in ("pickle", "sys_info"):
                                extracted = tf.extractfile(member)
                                if extracted:
                                    findings.extend(
                                        analyze_pickle_bytes(
                                            extracted.read(), str(fi.path), unit.name, member_label=member.name
                                        )
                                    )
                            elif ml.endswith(".py"):
                                extracted = tf.extractfile(member)
                                if extracted:
                                    findings.extend(
                                        scan_python_source(
                                            extracted.read().decode("utf-8", errors="replace"),
                                            file_path=f"{fi.path}::{member.name}",
                                            model_name=unit.name,
                                        )
                                    )
            except (tarfile.TarError, OSError) as exc:
                findings.append(
                    Finding(
                        rule_id="TAR-PARSE-ERROR",
                        severity=Severity.HIGH,
                        category="archive_evasion",
                        title="Corrupt or unreadable TAR archive (fail-closed)",
                        description=str(exc),
                        file_path=str(fi.path),
                        model_name=unit.name,
                    )
                )

    return findings
