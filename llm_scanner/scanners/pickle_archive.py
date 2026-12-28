"""Zero-execution static scanner for Pickle VM, compressed joblib, PyTorch ZIP/TorchScript, NumPy, skops, and polyglots."""

from __future__ import annotations

import ast
import bz2
import gzip
import io
import json
import lzma
import math
import pickletools
import re
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path
from typing import Any

from ..models import FileInfo, Finding, ModelUnit, Severity
from .gguf import _fingerprint_extra_bytes
from .python_config import scan_python_source, scan_yaml_config_text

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
    "cProfile",
    "profile",
    "pdb",
    "bdb",
    "doctest",
    "timeit",
    "pydoc",
    "shlex",
    "imaplib",
    "poplib",
    "nntplib",
    "socketserver",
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
    ("torch.jit.unsupported_tensor_ops", "execWrapper"),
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

DANGEROUS_BUILD_KEYS = {
    "__reduce__",
    "__reduce_ex__",
    "__setstate__",
    "__getattribute__",
    "__globals__",
    "__builtins__",
    "__class__",
    "__subclasses__",
}

MAX_PICKLE_SCAN_BYTES = 64 * 1024 * 1024  # 64 MiB cap per pickle / decompressed stream
MAX_DECOMPRESS_DEPTH = 3
PYTORCH_RAW_TENSOR_MEMBER_RE = re.compile(r"(?:^|/)data/\d+$")
DTYPE_ITEMSIZE_RE = re.compile(r"[<>|=]?[a-zA-Z](\d+)$")


class _Mark:
    pass


_MARK = _Mark()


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


PROTO0_PICKLE_RE = re.compile(
    rb"^(?:c|\(?i)[A-Za-z_][A-Za-z0-9_.]*\r?\n[A-Za-z_][A-Za-z0-9_]*\r?\n"
    rb"(?:p\d+\r?\n|q.|[()NRt}\]]|S['\"]|I-?\d+\r?\n|V[^\r\n]*\r?\n|\x85|\x86|\x87|\x88|\x89|\x94|\x8c)"
)


def _looks_like_pickle_bytes(data: bytes) -> bool:
    if len(data) < 2:
        return False
    if data[0] == 0x80 and data[1] in (2, 3, 4, 5):
        return True
    return data.startswith((b"(dp0", b"(lp0", b"}q\x00", b"]q\x00")) or bool(PROTO0_PICKLE_RE.match(data[:256]))


def _pop_to_mark(stack: list[Any]) -> list[Any]:
    items: list[Any] = []
    while stack:
        val = stack.pop()
        if val is _MARK:
            items.reverse()
            return items
        items.append(val)
    items.reverse()
    return items


def _inspect_state_for_dangerous_keys(obj: Any, depth: int = 0) -> list[str]:
    if depth > 4:
        return []
    hits: list[str] = []
    if isinstance(obj, str) and obj in DANGEROUS_BUILD_KEYS:
        hits.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj[:32]:
            hits.extend(_inspect_state_for_dangerous_keys(item, depth + 1))
    elif isinstance(obj, dict):
        for k, v in list(obj.items())[:32]:
            if isinstance(k, str) and k in DANGEROUS_BUILD_KEYS:
                hits.append(k)
            hits.extend(_inspect_state_for_dangerous_keys(v, depth + 1))
    return hits


def analyze_pickle_bytes(
    data: bytes,
    file_path: str,
    model_name: str,
    member_label: str = "",
) -> list[Finding]:
    """Abstract stack+memo pickle VM static audit across ALL concatenated streams — NEVER executes code."""
    findings: list[Finding] = []
    loc = f"{file_path}::{member_label}" if member_label else file_path

    if not data:
        return findings

    buf = data[:MAX_PICKLE_SCAN_BYTES]
    critical_hits: list[str] = []
    unlisted_hits: list[str] = []
    ext_opcodes: list[str] = []
    suspicious_builds: list[str] = []
    suspicious_persids: list[str] = []
    has_reduce_or_build = False

    offset = 0
    stream_count = 0
    max_streams = 16

    while offset < len(buf) and stream_count < max_streams:
        # Skip trailing NUL padding between/after streams
        if not any(buf[offset : min(len(buf), offset + 4096)]):
            break
        stream_count += 1
        stack: list[Any] = []
        memo: dict[int, Any] = {}
        next_memo_idx = 0
        saw_stop = False
        last_end_offset = offset

        try:
            sub = io.BytesIO(buf[offset:])
            for opcode, arg, pos in pickletools.genops(sub):
                op = opcode.name
                # Track current stream position accurately for multi-stream STOP loop
                last_end_offset = offset + sub.tell()

                if op in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "STRING", "SHORT_BINSTRING", "BINSTRING", "BINUNICODE8"):
                    sval = arg.decode("utf-8", errors="replace") if isinstance(arg, bytes) else str(arg)
                    stack.append(sval)
                elif op in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"):
                    stack.append(arg[:128] if isinstance(arg, (bytes, bytearray)) else b"")
                elif op in ("INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "FLOAT", "BINFLOAT", "NONE", "NEWTRUE", "NEWFALSE"):
                    stack.append(arg)
                elif op == "MARK":
                    stack.append(_MARK)
                elif op == "EMPTY_TUPLE":
                    stack.append(())
                elif op == "EMPTY_LIST":
                    stack.append([])
                elif op == "EMPTY_DICT":
                    stack.append({})
                elif op == "EMPTY_SET":
                    stack.append(set())
                elif op == "TUPLE1" and len(stack) >= 1:
                    stack.append((stack.pop(),))
                elif op == "TUPLE2" and len(stack) >= 2:
                    b, a = stack.pop(), stack.pop()
                    stack.append((a, b))
                elif op == "TUPLE3" and len(stack) >= 3:
                    c, b, a = stack.pop(), stack.pop(), stack.pop()
                    stack.append((a, b, c))
                elif op == "TUPLE":
                    stack.append(tuple(_pop_to_mark(stack)))
                elif op == "LIST":
                    stack.append(_pop_to_mark(stack))
                elif op == "DICT":
                    items = _pop_to_mark(stack)
                    d: dict[Any, Any] = {}
                    for i in range(0, len(items) - 1, 2):
                        k = items[i]
                        if isinstance(k, (str, int, bytes)):
                            d[k] = items[i + 1]
                    stack.append(d)
                elif op == "SETITEM" and len(stack) >= 3:
                    val, key = stack.pop(), stack.pop()
                    if isinstance(stack[-1], dict) and isinstance(key, (str, int, bytes)):
                        stack[-1][key] = val
                elif op == "SETITEMS":
                    items = _pop_to_mark(stack)
                    if stack and isinstance(stack[-1], dict):
                        for i in range(0, len(items) - 1, 2):
                            k = items[i]
                            if isinstance(k, (str, int, bytes)):
                                stack[-1][k] = items[i + 1]
                elif op == "APPEND" and len(stack) >= 2:
                    val = stack.pop()
                    if isinstance(stack[-1], list) and len(stack[-1]) < 64:
                        stack[-1].append(val)
                elif op == "APPENDS":
                    items = _pop_to_mark(stack)
                    if stack and isinstance(stack[-1], list) and len(stack[-1]) < 64:
                        stack[-1].extend(items[:32])
                elif op == "POP" and stack:
                    stack.pop()
                elif op == "POP_MARK":
                    _pop_to_mark(stack)
                elif op == "DUP" and stack:
                    stack.append(stack[-1])
                elif op in ("PUT", "BINPUT", "LONG_BINPUT"):
                    if stack:
                        idx = int(arg) if arg is not None else next_memo_idx
                        memo[idx] = stack[-1]
                        next_memo_idx = max(next_memo_idx, idx + 1)
                elif op == "MEMOIZE":
                    if stack:
                        memo[next_memo_idx] = stack[-1]
                        next_memo_idx += 1
                elif op in ("GET", "BINGET", "LONG_BINGET"):
                    idx = int(arg) if arg is not None else -1
                    stack.append(memo.get(idx, f"<memo:{idx}>"))
                elif op in ("GLOBAL", "INST"):
                    if isinstance(arg, str) and " " in arg:
                        mod, name = arg.split(" ", 1)
                    else:
                        mod, name = str(arg), ""
                    sym = f"{mod}.{name}"
                    if _is_critical_global(mod, name):
                        critical_hits.append(sym)
                    elif not _is_safe_global(mod, name):
                        unlisted_hits.append(sym)
                    if op == "INST":
                        _pop_to_mark(stack)
                    stack.append(("<global>", mod, name))
                elif op == "STACK_GLOBAL":
                    if len(stack) >= 2:
                        name_obj, mod_obj = stack.pop(), stack.pop()
                        mod = str(mod_obj) if isinstance(mod_obj, str) else "<dynamic>"
                        name = str(name_obj) if isinstance(name_obj, str) else "<dynamic>"
                        sym = f"{mod}.{name}"
                        if _is_critical_global(mod, name):
                            critical_hits.append(sym)
                        elif not _is_safe_global(mod, name):
                            unlisted_hits.append(sym)
                        stack.append(("<global>", mod, name))
                    else:
                        unlisted_hits.append("<dynamic STACK_GLOBAL>")
                        stack.append(("<global>", "<dynamic>", "<dynamic>"))
                elif op in ("EXT1", "EXT2", "EXT4"):
                    ext_opcodes.append(f"{op}({arg})")
                    stack.append(("<ext>", str(arg)))
                elif op in ("PERSID", "BINPERSID"):
                    pid = arg if op == "PERSID" else (stack.pop() if stack else None)
                    # Standard PyTorch tensor storage persistent ID is tuple ('storage', ...)
                    is_torch_storage = isinstance(pid, tuple) and len(pid) >= 2 and pid[0] == "storage"
                    if not is_torch_storage:
                        suspicious_persids.append(f"{op}({str(pid)[:80]})")
                    stack.append(("<persid>", pid))
                elif op in ("REDUCE", "NEWOBJ", "NEWOBJ_EX", "OBJ"):
                    has_reduce_or_build = True
                    if op == "REDUCE" and len(stack) >= 2:
                        _args, func = stack.pop(), stack.pop()
                        stack.append(("<instance>", func))
                    elif op == "NEWOBJ" and len(stack) >= 2:
                        _args, cls = stack.pop(), stack.pop()
                        stack.append(("<instance>", cls))
                    elif op == "NEWOBJ_EX" and len(stack) >= 3:
                        _kw, _args, cls = stack.pop(), stack.pop(), stack.pop()
                        stack.append(("<instance>", cls))
                    elif op == "OBJ":
                        items = _pop_to_mark(stack)
                        cls = items[0] if items else "<unknown>"
                        stack.append(("<instance>", cls))
                elif op == "BUILD":
                    has_reduce_or_build = True
                    if len(stack) >= 2:
                        state = stack.pop()
                        target = stack[-1]
                        bad_keys = _inspect_state_for_dangerous_keys(state)
                        if bad_keys:
                            suspicious_builds.append(f"BUILD({target!r}) mutating {sorted(set(bad_keys))}")
                elif op == "STOP":
                    saw_stop = True
                    break

                # Keep abstract stack bounded on huge checkpoints
                if len(stack) > 4096:
                    stack = stack[-2048:]
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id="PICKLE-MALFORMED-STREAM",
                    severity=Severity.HIGH,
                    category="deserialization",
                    title="Malformed or obfuscated pickle opcode stream",
                    description=f"Fail-closed pickle parse error in {loc} (stream #{stream_count}): {exc}",
                    file_path=file_path,
                    model_name=model_name,
                    evidence=f"{member_label}: {exc}" if member_label else str(exc),
                )
            )
            break

        if not saw_stop or last_end_offset <= offset:
            break
        offset = last_end_offset

    if stream_count > 1:
        findings.append(
            Finding(
                rule_id="PICKLE-MULTI-STREAM-CONCAT",
                severity=Severity.CRITICAL if (critical_hits or unlisted_hits) else Severity.HIGH,
                category="deserialization",
                title=f"Multi-stream concatenated pickle detected ({stream_count} streams after STOP)",
                description=(
                    f"Pickle buffer ({loc}) appends additional streams past the first STOP opcode—a known "
                    "scanner-evasion technique to hide payloads past naive single-STOP analyzers."
                ),
                file_path=file_path,
                model_name=model_name,
                evidence=f"streams={stream_count}",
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

    if suspicious_builds:
        findings.append(
            Finding(
                rule_id="PICKLE-SUSPICIOUS-BUILD",
                severity=Severity.CRITICAL,
                category="deserialization",
                title="Dangerous pickle BUILD/__setstate__ attribute injection (CVE-2025-32434 / CVE-2026-24747 pattern)",
                description="BUILD opcode injects dunder/execution attributes into an unpickled object state.",
                file_path=file_path,
                model_name=model_name,
                evidence="; ".join(suspicious_builds[:5])[:260],
            )
        )

    if suspicious_persids:
        findings.append(
            Finding(
                rule_id="PICKLE-SUSPICIOUS-PERSID",
                severity=Severity.HIGH,
                category="deserialization",
                title="Non-standard pickle persistent_load (PERSID/BINPERSID) detected",
                description="Custom persistent IDs outside PyTorch tensor storage descriptors can invoke custom loader hooks.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(suspicious_persids[:6])[:240],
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


def _safe_decompress_stream(
    raw: bytes,
    kind: str,
    file_path: str,
    model_name: str,
) -> tuple[bytes | None, list[Finding]]:
    """Bounded decompression for joblib/gzip/zlib/bz2/lzma with zip-bomb guard."""
    findings: list[Finding] = []
    limit = MAX_PICKLE_SCAN_BYTES
    try:
        if kind == "gzip_archive":
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gzf:
                out = gzf.read(limit + 1)
        elif kind == "zlib_archive":
            dec = zlib.decompressobj()
            out = dec.decompress(raw, limit + 1)
        elif kind == "bz2_archive":
            dec_b = bz2.BZ2Decompressor()
            out = dec_b.decompress(raw, limit + 1)
        elif kind == "lzma_archive":
            dec_x = lzma.LZMADecompressor()
            out = dec_x.decompress(raw, limit + 1)
        else:
            return None, findings
    except Exception as exc:
        findings.append(
            Finding(
                rule_id="ARCHIVE-DECOMPRESS-ERROR",
                severity=Severity.SUSPICIOUS,
                category="archive_evasion",
                title=f"Failed to decompress {kind} stream (fail-closed)",
                description=f"Decompression error: {exc}",
                file_path=file_path,
                model_name=model_name,
                evidence=str(exc)[:200],
            )
        )
        return None, findings

    if len(out) > limit and len(raw) > 0 and (len(out) / len(raw)) > 100:
        findings.append(
            Finding(
                rule_id="ARCHIVE-DECOMPRESSION-BOMB",
                severity=Severity.HIGH,
                category="dos",
                title=f"Suspected decompression bomb in {kind} (>100x expansion ratio)",
                description=f"Compressed input ({len(raw):,} B) expanded past {limit // (1024*1024)} MiB safety cap.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"compressed={len(raw)}, expanded>{limit}",
            )
        )
        return out[:limit], findings
    return out, findings


def _inspect_decompressed_payload(
    data: bytes,
    file_path: str,
    model_name: str,
    label: str,
    depth: int = 0,
) -> list[Finding]:
    """Recursively inspect bytes peeled from gzip/zlib/bz2/lzma (catches compressed joblib pickles!)."""
    findings: list[Finding] = []
    if not data or depth > MAX_DECOMPRESS_DEPTH:
        return findings

    if _looks_like_pickle_bytes(data):
        findings.extend(analyze_pickle_bytes(data, file_path, model_name, member_label=label))
    elif data.startswith(b"\x93NUMPY"):
        findings.extend(_scan_numpy_header(io.BytesIO(data), file_path, model_name, label=label, total_size=len(data)))
    elif data.startswith(b"\x1f\x8b\x08"):
        inner, f2 = _safe_decompress_stream(data, "gzip_archive", file_path, model_name)
        findings.extend(f2)
        if inner:
            findings.extend(_inspect_decompressed_payload(inner, file_path, model_name, f"{label}->gzip", depth + 1))
    elif data.startswith(b"BZh") and len(data) >= 4 and 49 <= data[3] <= 57:
        inner, f2 = _safe_decompress_stream(data, "bz2_archive", file_path, model_name)
        findings.extend(f2)
        if inner:
            findings.extend(_inspect_decompressed_payload(inner, file_path, model_name, f"{label}->bz2", depth + 1))
    elif data.startswith(b"\xfd7zXZ\x00"):
        inner, f2 = _safe_decompress_stream(data, "lzma_archive", file_path, model_name)
        findings.extend(f2)
        if inner:
            findings.extend(_inspect_decompressed_payload(inner, file_path, model_name, f"{label}->lzma", depth + 1))
    elif len(data) >= 265 and data[257:262] == b"ustar":
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
                for member in tf.getmembers():
                    if member.isfile() and member.size <= MAX_PICKLE_SCAN_BYTES:
                        ext_f = tf.extractfile(member)
                        if not ext_f:
                            continue
                        mbytes = ext_f.read()
                        if _looks_like_pickle_bytes(mbytes):
                            findings.extend(analyze_pickle_bytes(mbytes, file_path, model_name, f"{label}::{member.name}"))
                        elif member.name.lower().endswith(".py"):
                            findings.extend(
                                scan_python_source(
                                    mbytes.decode("utf-8", errors="replace"),
                                    f"{file_path}::{label}::{member.name}",
                                    model_name,
                                )
                            )
                        elif member.name.lower().endswith((".yaml", ".yml")):
                            findings.extend(
                                scan_yaml_config_text(
                                    mbytes.decode("utf-8", errors="replace"),
                                    f"{file_path}::{label}::{member.name}",
                                    model_name,
                                )
                            )
        except tarfile.TarError:
            pass
    elif data.startswith((b"MZ", b"\x7fELF")):
        findings.append(
            Finding(
                rule_id="COMPRESSED-EMBEDDED-EXECUTABLE",
                severity=Severity.CRITICAL,
                category="side_load",
                title=f"Executable binary hidden inside compressed stream ({label})",
                description="Decompressed model artifact contains a native executable header.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"magic={data[:16].hex()}",
            )
        )
    return findings


def _audit_raw_zip_structure(path: Path, model_name: str) -> list[Finding]:
    """Low-level ZIP Local-Header vs Central-Directory + polyglot audit (defeats CVE-2025-1944/1945/10156)."""
    findings: list[Finding] = []
    file_size = path.stat().st_size
    if file_size < 22:
        return findings

    try:
        with path.open("rb") as fh:
            # Check for prepended polyglot bytes before first Local File Header
            head = fh.read(min(file_size, 4096))
            first_lfh = head.find(b"PK\x03\x04")
            if first_lfh > 0:
                prefix = head[:first_lfh]
                if any(prefix):
                    sev, detail = _fingerprint_extra_bytes(prefix)
                    findings.append(
                        Finding(
                            rule_id="ZIP-PREPENDED-POLYGLOT",
                            severity=sev,
                            category="archive_evasion",
                            title=f"Prepended polyglot data ({first_lfh} bytes) before ZIP header",
                            description=f"Data prepended before PK\\x03\\x04 (possible ZIP/pickle polyglot): {detail}.",
                            file_path=str(path),
                            model_name=model_name,
                            evidence=f"offset={first_lfh}, {detail}",
                        )
                    )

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

            if eocd_pos + 22 > len(tail):
                return findings
            _sig, _disk, _cd_disk, _cnt_disk, cd_total, cd_size, cd_offset, cmt_len = struct.unpack(
                "<4sHHHHIIH", tail[eocd_pos : eocd_pos + 22]
            )
            eocd_abs_end = (file_size - tail_len) + eocd_pos + 22 + cmt_len
            if eocd_abs_end < file_size:
                excess = file_size - eocd_abs_end
                fh.seek(eocd_abs_end)
                trailing = fh.read(min(excess, 65536)).lstrip(b"\x00")
                if trailing:
                    sev, detail = _fingerprint_extra_bytes(trailing)
                    findings.append(
                        Finding(
                            rule_id="ZIP-TRAILING-POLYGLOT",
                            severity=sev,
                            category="archive_evasion",
                            title=f"Trailing polyglot data ({excess:,} bytes) appended past ZIP EOCD",
                            description=f"Non-zero bytes appended after ZIP archive end: {detail}.",
                            file_path=str(path),
                            model_name=model_name,
                            evidence=f"eocd_end={eocd_abs_end}, file_size={file_size}, {detail}",
                        )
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
                    cmt_len_e,
                    _disk_start,
                    _int_attr,
                    _ext_attr,
                    local_hdr_offset,
                ) = struct.unpack("<4sHHHHHHIIIHHHHHII", cd_bytes[pos : pos + 46])

                name_end = pos + 46 + name_len
                cd_name = cd_bytes[pos + 46 : name_end].decode("utf-8", errors="replace")
                pos = name_end + extra_len + cmt_len_e
                entries_checked += 1

                seen_names[cd_name] = seen_names.get(cd_name, 0) + 1
                if cd_name.startswith(("/", "\\")) or ".." in cd_name.replace("\\", "/").split("/"):
                    zip_slip.append(cd_name)

                if flag_bits & 0x0001:
                    suspicious_flags.append(f"{cd_name} (encrypted bit set)")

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
                        title="ZIP Local-Header vs Central-Directory filename mismatch (CVE-2025-1944)",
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
                title="Dangerous skops schema node(s) detected (CVE-2025-54412/54413 vector)",
                description="skops schema.json contains MethodNode/OperatorFuncNode or dangerous module references.",
                file_path=str(fi.path),
                model_name=model_name,
                evidence=", ".join(uniq[:8]),
            )
        )
    return findings


def _scan_numpy_header(
    fh: io.BufferedReader | Any,
    file_path: str,
    model_name: str,
    label: str = "",
    total_size: int | None = None,
) -> list[Finding]:
    """Inspect .npy header for object-dtype pickles AND CVE-2025-62608 MLX shape/bounds overflow."""
    findings: list[Finding] = []
    magic = fh.read(6)
    if magic != b"\x93NUMPY":
        return findings
    ver = fh.read(2)
    if len(ver) < 2:
        return findings
    major = ver[0]
    if major == 1:
        raw_len = fh.read(2)
        if len(raw_len) != 2:
            return findings
        hdr_len = struct.unpack("<H", raw_len)[0]
        header_total = 10 + hdr_len
    elif major in (2, 3):
        raw_len = fh.read(4)
        if len(raw_len) != 4:
            return findings
        hdr_len = struct.unpack("<I", raw_len)[0]
        header_total = 12 + hdr_len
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

    # CVE-2025-62608: Validate declared shape * itemsize against actual file length
    try:
        hdr_dict = ast.literal_eval(hdr_str.strip())
        if isinstance(hdr_dict, dict):
            shape = hdr_dict.get("shape")
            descr = str(hdr_dict.get("descr", ""))
            m_sz = DTYPE_ITEMSIZE_RE.match(descr)
            if isinstance(shape, tuple) and all(isinstance(d, int) and d >= 0 for d in shape) and m_sz:
                itemsize = int(m_sz.group(1))
                elem_count = math.prod(shape) if shape else 1
                expected_bytes = elem_count * itemsize
                if total_size is not None and (header_total + expected_bytes) > total_size:
                    findings.append(
                        Finding(
                            rule_id="NUMPY-CVE-2025-62608-SHAPE-OOB",
                            severity=Severity.HIGH,
                            category="parser_safety",
                            title="NumPy .npy shape declares more bytes than file contains (CVE-2025-62608 MLX pattern)",
                            description=(
                                f"Declared array payload ({expected_bytes:,} B) exceeds remaining file bytes "
                                f"({max(0, total_size - header_total):,} B); crafted headers trigger heap OOB reads in MLX."
                            ),
                            file_path=file_path,
                            model_name=model_name,
                            evidence=f"shape={shape}, descr={descr}, file_size={total_size}",
                        )
                    )
    except Exception:
        pass

    return findings


def scan_pickle_and_archives_unit(unit: ModelUnit) -> list[Finding]:
    """Scan pickle files, compressed joblib, PyTorch ZIP/TorchScript/torch.package, .npy/.npz, skops, and evasions."""
    findings: list[Finding] = []

    for fi in unit.files:
        ext = fi.path.suffix.lower()

        # CVE-2025-10155: Extension masquerading (pickle/ZIP/7z/compressed disguised as safe weight format!)
        if ext in (".safetensors", ".gguf", ".strata", ".json", ".txt", ".md") and fi.detected_type in (
            "pickle",
            "zip_archive",
            "sevenzip",
            "rar_archive",
            "tar_archive",
            "gzip_archive",
            "bz2_archive",
            "lzma_archive",
            "zlib_archive",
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

        # Compressed joblib / gzip / zlib / bz2 / lzma streams (peel & scan inner pickles/tars/arrays!)
        if fi.detected_type in ("gzip_archive", "zlib_archive", "bz2_archive", "lzma_archive"):
            if fi.size <= MAX_PICKLE_SCAN_BYTES:
                try:
                    raw_comp = fi.path.read_bytes()
                    decompressed, comp_findings = _safe_decompress_stream(
                        raw_comp, fi.detected_type, str(fi.path), unit.name
                    )
                    findings.extend(comp_findings)
                    if decompressed:
                        findings.extend(
                            _inspect_decompressed_payload(
                                decompressed, str(fi.path), unit.name, fi.detected_type
                            )
                        )
                except OSError:
                    pass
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
                        if info.is_dir():
                            continue
                        mname = info.filename
                        ml = mname.lower()
                        is_known_pickle_name = ml.endswith((".pkl", ".pickle", "data.pkl", "constants.pkl"))

                        if info.file_size > MAX_PICKLE_SCAN_BYTES and not (is_known_pickle_name or ml.endswith(".py")):
                            continue

                        if is_known_pickle_name:
                            try:
                                member_bytes = zf.read(info)
                                findings.extend(
                                    analyze_pickle_bytes(member_bytes, str(fi.path), unit.name, member_label=mname)
                                )
                            except Exception as exc:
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
                                    _scan_numpy_header(
                                        io.BytesIO(raw_npy), str(fi.path), unit.name, label=mname, total_size=len(raw_npy)
                                    )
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
                        elif info.file_size <= 16 * 1024 * 1024:
                            # CVE-2025-1889 defense: content-sniff non-.pkl ZIP members for hidden pickles/executables/nested ZIPs!
                            try:
                                with zf.open(info, "r") as mf:
                                    peek = mf.read(64)
                                if PYTORCH_RAW_TENSOR_MEMBER_RE.search(ml) and not (
                                    _looks_like_pickle_bytes(peek)
                                    or peek.startswith((b"PK\x03\x04", b"MZ\x90", b"\x7fELF"))
                                ):
                                    continue
                                if _looks_like_pickle_bytes(peek):
                                    full_member = zf.read(info)
                                    findings.extend(
                                        analyze_pickle_bytes(full_member, str(fi.path), unit.name, member_label=mname)
                                    )
                                elif peek.startswith(b"MZ") and (b"PE\x00\x00" in peek or b"This program" in peek):
                                    findings.append(
                                        Finding(
                                            rule_id="ZIP-EMBEDDED-EXECUTABLE",
                                            severity=Severity.CRITICAL,
                                            category="side_load",
                                            title=f"Disguised Windows PE executable inside archive member '{mname}'",
                                            description="Archive member carries PE executable magic bytes regardless of extension.",
                                            file_path=str(fi.path),
                                            model_name=unit.name,
                                            evidence=f"member={mname}, magic={peek[:16].hex()}",
                                        )
                                    )
                                elif peek.startswith(b"\x7fELF"):
                                    findings.append(
                                        Finding(
                                            rule_id="ZIP-EMBEDDED-EXECUTABLE",
                                            severity=Severity.CRITICAL,
                                            category="side_load",
                                            title=f"Disguised ELF executable inside archive member '{mname}'",
                                            description="Archive member carries ELF executable magic bytes.",
                                            file_path=str(fi.path),
                                            model_name=unit.name,
                                            evidence=f"member={mname}, magic={peek[:16].hex()}",
                                        )
                                    )
                                elif peek.startswith(b"PK\x03\x04"):
                                    findings.append(
                                        Finding(
                                            rule_id="ZIP-NESTED-ARCHIVE",
                                            severity=Severity.SUSPICIOUS,
                                            category="archive_evasion",
                                            title=f"Nested ZIP archive inside member '{mname}'",
                                            description="Nested archives inside model files can obscure payloads from single-pass scanners.",
                                            file_path=str(fi.path),
                                            model_name=unit.name,
                                            evidence=mname,
                                        )
                                    )
                            except Exception:
                                pass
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
                    findings.extend(_scan_numpy_header(fh, str(fi.path), unit.name, total_size=fi.size))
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
                        if (member.issym() or member.islnk()) and (
                            member.linkname.startswith(("/", "\\"))
                            or ".." in member.linkname.replace("\\", "/").split("/")
                        ):
                            findings.append(
                                Finding(
                                    rule_id="TAR-LINK-TRAVERSAL",
                                    severity=Severity.CRITICAL,
                                    category="path_traversal",
                                    title=f"Escaping symlink/hardlink '{member.name}' -> '{member.linkname}' in TAR",
                                    description="Archive link points outside the extraction directory (TAR-slip).",
                                    file_path=str(fi.path),
                                    model_name=unit.name,
                                    evidence=f"{member.name} -> {member.linkname}"[:240],
                                )
                            )
                        if member.isfile() and member.size <= MAX_PICKLE_SCAN_BYTES:
                            ml = member.name.lower()
                            extracted = tf.extractfile(member)
                            if not extracted:
                                continue
                            mbytes = extracted.read()
                            if ml.endswith((".pkl", ".pickle")) or ml in ("pickle", "sys_info") or _looks_like_pickle_bytes(mbytes):
                                findings.extend(
                                    analyze_pickle_bytes(mbytes, str(fi.path), unit.name, member_label=member.name)
                                )
                            elif ml.endswith(".py"):
                                findings.extend(
                                    scan_python_source(
                                        mbytes.decode("utf-8", errors="replace"),
                                        file_path=f"{fi.path}::{member.name}",
                                        model_name=unit.name,
                                    )
                                )
                            elif ml.endswith((".yaml", ".yml")):
                                findings.extend(
                                    scan_yaml_config_text(
                                        mbytes.decode("utf-8", errors="replace"),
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
