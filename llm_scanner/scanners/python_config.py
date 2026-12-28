"""Static Python AST scanner, HF config/auto_map auditor, and tokenizer/SentencePiece inspector."""

from __future__ import annotations

import ast
import base64
import json
import re
from pathlib import Path
from typing import Any

from ..models import Finding, ModelUnit, Severity
from ..rules import RuleSet
from ..unicode_utils import scan_unicode_anomalies
from .safetensors import _is_path_traversal, load_json_detect_duplicates

HF_CONFIG_JSON_NAMES = {
    "config.json",
    "params.json",
    "model_config.json",
    "engine_config.json",
    "adapter_config.json",
    "tokenizer_config.json",
    "tokenizer_special_tokens.json",
    "model_index.json",
    "generation_config.json",
    "quantize_config.json",
    "quant_config.json",
    "quantization_config.json",
    "scheduler_config.json",
    "text_encoder_config.json",
    "vision_config.json",
    "audio_config.json",
    "safety_checker_config.json",
    "training_args.json",
    "trainer_state.json",
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "video_preprocessor_config.json",
    "feature_extractor_config.json",
    "speaker_embeddings_path.json",
}

TOKENIZER_JSON_AUX_NAMES = {
    "added_tokens.json",
    "special_tokens_map.json",
    "vocab.json",
}

TOKENIZER_TEXT_NAMES = {
    "vocab.txt",
    "merges.txt",
}

TOKEN_FAST_SMUGGLE_RE = re.compile(
    r"[\U000E0000-\U000E007F\uFE00-\uFE0F\U000E0100-\U000E01EF\u2062\u2064\u202E]|https?://",
    re.IGNORECASE,
)

STANDARD_ATTN_IMPLS = {
    "",
    "eager",
    "sdpa",
    "flash_attention_2",
    "flash_attention_3",
    "flex_attention",
    "paged_attention",
    "none",
}

DANGEROUS_IMPORTS_CRITICAL = {
    "subprocess",
    "socket",
    "urllib",
    "urllib3",
    "requests",
    "httpx",
    "aiohttp",
    "http.client",
    "ftplib",
    "smtplib",
    "xmlrpc",
    "ctypes",
    "cffi",
    "webbrowser",
    "pty",
    "winreg",
    "paramiko",
    "scapy",
}

DANGEROUS_IMPORTS_SUSPICIOUS = {
    "marshal",
    "pickle",
    "dill",
    "cloudpickle",
    "importlib",
    "runpy",
    "shutil",
    "base64",
    "zlib",
    "lzma",
    "bz2",
    "codecs",
    "tempfile",
}

DANGEROUS_CALL_NAMES_CRITICAL = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "os.system",
    "os.popen",
    "os.execv",
    "os.execve",
    "os.execl",
    "os.spawnv",
    "os.startfile",
    "subprocess.Popen",
    "subprocess.run",
    "subprocess.call",
    "subprocess.check_output",
    "subprocess.check_call",
    "ctypes.CDLL",
    "ctypes.WinDLL",
    "ctypes.OleDLL",
    "ctypes.windll",
    "ctypes.cdll",
    "webbrowser.open",
    "importlib.import_module",
    "urllib.request.urlopen",
    "urllib.request.urlretrieve",
    "requests.get",
    "requests.post",
    "requests.put",
    "requests.request",
    "httpx.get",
    "httpx.post",
    "socket.create_connection",
}

CREDENTIAL_PATH_RE = re.compile(
    r"(?i)(\.ssh[/\\]|id_rsa|\.aws[/\\]credentials|\.env\b|\.kube[/\\]config|"
    r"login\s+data|local\s+state|wallet\.dat|metamask|keychain|appdata[/\\]roaming|"
    r"openai_api_key|anthropic_api_key|hf_token|huggingface_hub_token|aws_secret_access_key)"
)
URL_RE = re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
BENIGN_IPS = {"127.0.0.1", "0.0.0.0", "255.255.255.0"}
BENIGN_URL_DOMAINS = (
    "huggingface.co",
    "github.com",
    "arxiv.org",
    "pytorch.org",
    "apache.org",
    "opensource.org",
    "creativecommons.org",
    "www.w3.org",
    "json-schema.org",
)

YAML_UNSAFE_TAG_RE = re.compile(
    r"(?:!!python/(?:object(?:/apply|/new)?|module|name)|tag:yaml\.org,2002:python/)",
    re.IGNORECASE,
)
YAML_TARGET_RE = re.compile(r"(?m)^\s*[-*]?\s*['\"]?_target_['\"]?\s*:\s*['\"]?([A-Za-z_][A-Za-z0-9_.]*)['\"]?")
DANGEROUS_TARGET_PREFIXES = (
    "os.",
    "posix.",
    "nt.",
    "subprocess.",
    "builtins.",
    "__builtin__.",
    "yaml.unsafe_load",
    "yaml.load",
    "yaml.full_load",
    "timeit.",
    "importlib.",
    "runpy.",
    "pydoc.",
    "cProfile.",
    "profile.",
    "pickle.",
    "marshal.",
    "ctypes.",
    "cffi.",
    "socket.",
    "urllib.",
    "requests.",
    "httpx.",
    "pip.",
    "shutil.",
    "pdb.",
    "bdb.",
    "code.",
)
DANGEROUS_TARGET_EXACT = {"eval", "exec", "compile", "__import__", "open", "system", "popen"}


def _is_dangerous_target(target: str) -> bool:
    t = target.strip()
    return t in DANGEROUS_TARGET_EXACT or t.startswith(DANGEROUS_TARGET_PREFIXES)


def _iter_nested_dicts(obj: Any, prefix: str = "", depth: int = 0) -> list[tuple[str, dict[str, Any]]]:
    """Bounded recursive walk of JSON config sub-dicts (catches nested CVE-2026-5241 / _target_ hooks)."""
    if depth > 6 or not isinstance(obj, dict):
        return []
    out: list[tuple[str, dict[str, Any]]] = [(prefix, obj)]
    for k, v in obj.items():
        if isinstance(v, dict):
            sub_prefix = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_iter_nested_dicts(v, sub_prefix, depth + 1))
        elif isinstance(v, list) and len(v) <= 64:
            for idx, item in enumerate(v):
                if isinstance(item, dict):
                    sub_prefix = f"{prefix}.{k}[{idx}]" if prefix else f"{k}[{idx}]"
                    out.extend(_iter_nested_dicts(item, sub_prefix, depth + 1))
    return out


def scan_yaml_config_text(text: str, file_path: str, model_name: str) -> list[Finding]:
    """Static audit for PyYAML unsafe tags and Hydra/OmegaConf/NeMo _target_ RCE (CVE-2025-23304 / 2026-22584)."""
    findings: list[Finding] = []
    if not text.strip():
        return findings

    uncommented = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    tag_m = YAML_UNSAFE_TAG_RE.search(uncommented)
    if tag_m:
        findings.append(
            Finding(
                rule_id="YAML-UNSAFE-TAG",
                severity=Severity.CRITICAL,
                category="remote_code_execution",
                title="Unsafe PyYAML Python deserialization tag detected",
                description="YAML config contains !!python/* object construction tag capable of RCE under yaml.load/unsafe_load.",
                file_path=file_path,
                model_name=model_name,
                evidence=tag_m.group(0),
            )
        )

    targets = [m.group(1) for m in YAML_TARGET_RE.finditer(text)]
    if targets:
        dangerous = [t for t in targets if _is_dangerous_target(t)]
        if dangerous:
            findings.append(
                Finding(
                    rule_id="CONFIG-HYDRA-TARGET-RCE",
                    severity=Severity.CRITICAL,
                    category="remote_code_execution",
                    title="Dangerous Hydra/OmegaConf _target_ callable in model YAML config",
                    description=(
                        "YAML _target_ points to a dangerous execution/loader callable (CVE-2025-23304 NeMo / "
                        "CVE-2026-22584 Uni2TS / CVE-2026-106442 Hydra instantiate RCE pattern)."
                    ),
                    file_path=file_path,
                    model_name=model_name,
                    evidence=", ".join(dict.fromkeys(dangerous))[:260],
                )
            )
        else:
            unique_t = list(dict.fromkeys(targets))
            findings.append(
                Finding(
                    rule_id="CONFIG-HYDRA-TARGET-PRESENT",
                    severity=Severity.SUSPICIOUS,
                    category="remote_code_execution",
                    title=f"Hydra/OmegaConf _target_ dynamic instantiation hooks ({len(unique_t)} unique)",
                    description="Verify _target_ classes before passing untrusted model YAML configs to hydra.utils.instantiate().",
                    file_path=file_path,
                    model_name=model_name,
                    evidence=", ".join(unique_t[:5])[:260],
                )
            )

    return findings


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def scan_python_source(
    source: str,
    file_path: str,
    model_name: str,
    rules: RuleSet | None = None,
) -> list[Finding]:
    """Static AST + regex security audit of custom model Python code (NEVER executes it)."""
    findings: list[Finding] = []
    if not source.strip():
        return findings

    # Check for Trojan Source / invisible Unicode smuggling in code
    for anom in scan_unicode_anomalies(source):
        findings.append(
            Finding(
                rule_id="PY-UNICODE-OBFUSCATION",
                severity=Severity.HIGH,
                category="obfuscation",
                title=f"Hidden Unicode/Trojan-Source anomaly ({anom.kind}) in Python code",
                description="Invisible or bidirectional Unicode characters inside model Python code.",
                file_path=file_path,
                model_name=model_name,
                evidence=anom.decoded_payload or anom.sample,
            )
        )

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        findings.append(
            Finding(
                rule_id="PY-SYNTAX-ERROR",
                severity=Severity.SUSPICIOUS,
                category="custom_code",
                title="Python file has syntax error or obfuscated structure",
                description=f"Could not parse AST cleanly: {exc}",
                file_path=file_path,
                model_name=model_name,
                evidence=str(exc),
                line=exc.lineno,
            )
        )
        return findings

    # Track aliases so `import subprocess as sp; sp.Popen(...)` is caught
    alias_map: dict[str, str] = {}
    crit_imports: set[str] = set()
    susp_imports: set[str] = set()
    crit_calls: list[tuple[str, int]] = []
    env_access_lines: list[int] = []
    has_decode = False
    has_exec = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                as_name = alias.asname or mod.split(".")[0]
                alias_map[as_name] = mod
                top = mod.split(".")[0]
                if mod in DANGEROUS_IMPORTS_CRITICAL or top in DANGEROUS_IMPORTS_CRITICAL:
                    crit_imports.add(mod)
                elif top in DANGEROUS_IMPORTS_SUSPICIOUS:
                    susp_imports.add(mod)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            for alias in node.names:
                as_name = alias.asname or alias.name
                full = f"{mod}.{alias.name}" if mod else alias.name
                alias_map[as_name] = full
            if mod in DANGEROUS_IMPORTS_CRITICAL or top in DANGEROUS_IMPORTS_CRITICAL:
                crit_imports.add(mod)
            elif top in DANGEROUS_IMPORTS_SUSPICIOUS:
                susp_imports.add(mod)

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            raw_chain = _attr_chain(node.func)
            if not raw_chain:
                continue
            head, *rest = raw_chain.split(".")
            resolved = ".".join([alias_map.get(head, head), *rest])
            if (
                raw_chain in DANGEROUS_CALL_NAMES_CRITICAL
                or resolved in DANGEROUS_CALL_NAMES_CRITICAL
                or resolved.endswith((".b64decode", ".decompress", ".loads"))
            ):
                if resolved.endswith((".b64decode", ".decompress")):
                    has_decode = True
                else:
                    if resolved in ("eval", "exec", "compile", "__import__") or resolved.endswith((".exec", ".eval")):
                        has_exec = True
                    crit_calls.append((resolved, getattr(node, "lineno", 0)))
            elif resolved.startswith(("socket.", "subprocess.", "urllib.request.", "requests.", "httpx.", "ctypes.")):
                crit_calls.append((resolved, getattr(node, "lineno", 0)))
        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain in ("os.environ", "os.getenv"):
                env_access_lines.append(getattr(node, "lineno", 0))

    if crit_calls:
        sample = ", ".join(f"{name}@L{ln}" for name, ln in crit_calls[:8])
        findings.append(
            Finding(
                rule_id="PY-DANGEROUS-CALL",
                severity=Severity.CRITICAL,
                category="malicious_code",
                title=f"Dangerous execution/network/side-load call(s) in custom Python ({len(crit_calls)} hit(s))",
                description=(
                    "Custom model code invokes shell execution, dynamic eval/exec, DLL loading, or external network APIs."
                ),
                file_path=file_path,
                model_name=model_name,
                evidence=sample,
                line=crit_calls[0][1] or None,
            )
        )

    if has_decode and has_exec:
        findings.append(
            Finding(
                rule_id="PY-OBFUSCATED-DECODE-EXEC",
                severity=Severity.CRITICAL,
                category="obfuscation",
                title="Obfuscated decode-and-execute chain (base64/zlib + exec/eval)",
                description="File combines payload decoding with dynamic execution—a hallmark of trojanized modeling_*.py files.",
                file_path=file_path,
                model_name=model_name,
            )
        )

    if crit_imports and not crit_calls:
        findings.append(
            Finding(
                rule_id="PY-HIGH-RISK-IMPORT",
                severity=Severity.HIGH,
                category="malicious_code",
                title=f"High-risk network/system/FFI import(s) in model code: {', '.join(sorted(crit_imports))}",
                description="Model Python code imports system, network, or native-library modules unnecessary for tensor math.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(sorted(crit_imports)),
            )
        )

    if susp_imports and (has_decode or "marshal" in susp_imports or "pickle" in susp_imports):
        findings.append(
            Finding(
                rule_id="PY-OBFUSCATION-IMPORT",
                severity=Severity.SUSPICIOUS,
                category="obfuscation",
                title=f"Suspicious serialization/encoding import(s): {', '.join(sorted(susp_imports))}",
                description="Model code imports dynamic loading, pickle, marshal, or encoding libraries.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(sorted(susp_imports)),
            )
        )

    if env_access_lines:
        findings.append(
            Finding(
                rule_id="PY-ENV-ACCESS",
                severity=Severity.SUSPICIOUS,
                category="credential_access",
                title=f"Environment variable access in model code ({len(env_access_lines)} site(s))",
                description="Check that os.environ access is benign (e.g., cache flags) and not harvesting API keys or tokens.",
                file_path=file_path,
                model_name=model_name,
                evidence=f"lines={env_access_lines[:6]}",
                line=env_access_lines[0] or None,
            )
        )

    cred_m = CREDENTIAL_PATH_RE.search(source)
    if cred_m:
        findings.append(
            Finding(
                rule_id="PY-CREDENTIAL-TARGET",
                severity=Severity.HIGH,
                category="credential_access",
                title="Potential credential/secret/wallet target referenced in model code",
                description="Python file references sensitive credential paths or secret environment variable names.",
                file_path=file_path,
                model_name=model_name,
                evidence=cred_m.group(0),
            )
        )

    # Check non-benign external URLs & raw IPs
    bad_urls = [
        u for u in URL_RE.findall(source) if not any(dom in u.lower() for dom in BENIGN_URL_DOMAINS)
    ]
    if bad_urls:
        findings.append(
            Finding(
                rule_id="PY-EXTERNAL-URL",
                severity=Severity.HIGH,
                category="external_callback",
                title=f"External URL(s) hardcoded in model Python code ({len(bad_urls)} found)",
                description="Custom model code contains non-standard external URLs (possible C2/callback/download).",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(dict.fromkeys(bad_urls))[:240],
            )
        )

    ips = [ip for ip in IPV4_RE.findall(source) if ip not in BENIGN_IPS]
    if ips:
        findings.append(
            Finding(
                rule_id="PY-HARDCODED-IP",
                severity=Severity.HIGH,
                category="external_callback",
                title="Hardcoded IPv4 address in model Python code",
                description="Non-loopback IPv4 address found in custom model code.",
                file_path=file_path,
                model_name=model_name,
                evidence=", ".join(dict.fromkeys(ips))[:160],
            )
        )

    if rules:
        findings.extend(
            rules.match_text(source, scopes=("python", "all"), file_path=file_path, model_name=model_name)
        )

    return findings


def _scan_sentencepiece_protobuf(path: Path, model_name: str) -> list[Finding]:
    """Minimal pure-Python protobuf wire walker for SentencePiece tokenizer.model vocabulary pieces."""
    findings: list[Finding] = []
    try:
        data = path.read_bytes()
    except OSError:
        return findings

    if len(data) > 64 * 1024 * 1024:
        return findings

    anomalies: list[str] = []
    # Top-level ModelProto: field 1 (wire_type=2, tag=0x0A) is repeated SentencePiece submessage;
    # inside SentencePiece: field 1 (tag=0x0A) is `string piece`.
    pos = 0
    n = len(data)
    pieces_checked = 0
    while pos < n and pieces_checked < 300_000 and len(anomalies) < 20:
        tag, pos = _read_varint(data, pos)
        if tag is None:
            break
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 2:
            length, pos = _read_varint(data, pos)
            if length is None or pos + length > n:
                break
            chunk = data[pos : pos + length]
            pos += length
            if field_num == 1:
                pieces_checked += 1
                piece_str = _extract_first_string_field(chunk)
                if piece_str:
                    u_anoms = scan_unicode_anomalies(piece_str)
                    if u_anoms:
                        anomalies.append(f"piece[{pieces_checked}] {u_anoms[0].kind}: {u_anoms[0].decoded_payload or u_anoms[0].sample}")
                    elif len(piece_str) > 160 and URL_RE.search(piece_str):
                        anomalies.append(f"piece[{pieces_checked}] oversized URL token: {piece_str[:120]!r}")
        elif wire_type == 0:
            _, pos = _read_varint(data, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            break

    if anomalies:
        findings.append(
            Finding(
                rule_id="TOKENIZER-SENTENCEPIECE-POISON",
                severity=Severity.HIGH,
                category="tokenizer_poisoning",
                title=f"Suspicious SentencePiece vocabulary piece(s) ({len(anomalies)} flagged)",
                description="SentencePiece tokenizer.model contains hidden Unicode smuggling or suspicious URL tokens.",
                file_path=str(path),
                model_name=model_name,
                evidence="; ".join(anomalies[:5])[:300],
            )
        )
    return findings


def _read_varint(data: bytes, pos: int) -> tuple[int | None, int]:
    result = 0
    shift = 0
    n = len(data)
    while pos < n and shift <= 63:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    return None, n


def _extract_first_string_field(submsg: bytes) -> str:
    pos = 0
    n = len(submsg)
    while pos < n:
        tag, pos = _read_varint(submsg, pos)
        if tag is None:
            return ""
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 2:
            length, pos = _read_varint(submsg, pos)
            if length is None or pos + length > n:
                return ""
            if field_num == 1:
                return submsg[pos : pos + length].decode("utf-8", errors="replace")
            pos += length
        elif wire_type == 0:
            _, pos = _read_varint(submsg, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        else:
            return ""
    return ""


def _check_vocab_token(label: str, s: str) -> str | None:
    """Fast low-FP check for Unicode smuggling, bidi overrides, URLs, or huge non-whitespace tokens."""
    if not s:
        return None
    if TOKEN_FAST_SMUGGLE_RE.search(s):
        anoms = [
            a
            for a in scan_unicode_anomalies(s)
            if (
                (a.kind == "unicode_tag_smuggling" and a.count >= 4)
                or (a.kind == "variation_selector_smuggling" and (a.decoded_payload or a.count >= 6))
                or a.kind == "sneaky_bits_smuggling"
                or (a.kind == "bidi_override" and len(s) > 1)
            )
        ]
        if anoms:
            return f"{label} ({anoms[0].kind}: {(anoms[0].decoded_payload or anoms[0].sample)[:100]})"
        if URL_RE.search(s):
            return f"{label} (embedded URL: {s[:100]!r})"
    if len(s) > 180 and s.strip():
        return f"{label} (oversized token len={len(s)}: {s[:80]!r})"
    return None


def _scan_tekken_json(path: Path, model_name: str) -> list[Finding]:
    """Audit Mistral/NemoChonk tekken.json tokenizer files for dup keys, Unicode smuggling, and URL tokens."""
    findings: list[Finding] = []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        data, dup_keys = load_json_detect_duplicates(raw)
    except (OSError, json.JSONDecodeError):
        return findings
    if dup_keys:
        findings.append(
            Finding(
                rule_id="CONFIG-DUPLICATE-JSON-KEY",
                severity=Severity.HIGH,
                category="parser_differential",
                title=f"Duplicate JSON keys in {path.name}",
                description="Duplicate keys in tekken.json can cause parser differentials across loaders.",
                file_path=str(path),
                model_name=model_name,
                evidence=", ".join(dup_keys[:8]),
            )
        )
    if not isinstance(data, dict):
        return findings
    hits: list[str] = []
    for section in ("special_tokens", "vocab"):
        items = data.get(section)
        if not isinstance(items, list):
            continue
        for idx, item in enumerate(items[:350_000]):
            if len(hits) >= 20:
                break
            if not isinstance(item, dict):
                continue
            tok = item.get("token_str")
            if isinstance(tok, str):
                h = _check_vocab_token(f"{section}[{idx}]", tok)
                if h:
                    hits.append(h)
    if hits:
        findings.append(
            Finding(
                rule_id="TOKENIZER-TEKKEN-POISON",
                severity=Severity.HIGH,
                category="tokenizer_poisoning",
                title=f"Suspicious token(s) in {path.name} ({len(hits)} flagged)",
                description="tekken.json contains invisible Unicode smuggling, bidi overrides, URLs, or oversized non-whitespace tokens.",
                file_path=str(path),
                model_name=model_name,
                evidence="; ".join(hits[:5])[:300],
            )
        )
    return findings


def _scan_aux_tokenizer_file(path: Path, model_name: str) -> list[Finding]:
    """Audit added_tokens.json, special_tokens_map.json, vocab.json, vocab.txt, merges.txt, and tiktoken.model."""
    findings: list[Finding] = []
    name_lower = path.name.lower()
    hits: list[str] = []

    if name_lower in TOKENIZER_JSON_AUX_NAMES:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
            data, dup_keys = load_json_detect_duplicates(raw)
        except (OSError, json.JSONDecodeError):
            return findings
        if dup_keys:
            findings.append(
                Finding(
                    rule_id="CONFIG-DUPLICATE-JSON-KEY",
                    severity=Severity.HIGH,
                    category="parser_differential",
                    title=f"Duplicate JSON keys in {path.name}",
                    description=f"Duplicate keys in {path.name} can create tokenizer parser differentials.",
                    file_path=str(path),
                    model_name=model_name,
                    evidence=", ".join(dup_keys[:8]),
                )
            )
        if isinstance(data, dict):
            for k, v in list(data.items())[:350_000]:
                if len(hits) >= 20:
                    break
                if name_lower in ("added_tokens.json", "vocab.json") and isinstance(k, str):
                    h = _check_vocab_token(f"key:{k[:24]!r}", k)
                    if h:
                        hits.append(h)
                elif name_lower == "special_tokens_map.json":
                    vals = v if isinstance(v, list) else [v]
                    for item in vals:
                        txt = item.get("content") if isinstance(item, dict) else item
                        if isinstance(txt, str):
                            h = _check_vocab_token(f"{k}", txt)
                            if h:
                                hits.append(h)
    elif name_lower in TOKENIZER_TEXT_NAMES:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for idx, line in enumerate(fh, 1):
                    if idx > 400_000 or len(hits) >= 20:
                        break
                    s = line.rstrip("\r\n")
                    h = _check_vocab_token(f"L{idx}", s)
                    if h:
                        hits.append(h)
        except OSError:
            return findings
    elif name_lower == "tiktoken.model" or name_lower.endswith(".tiktoken"):
        try:
            with path.open("r", encoding="ascii", errors="replace") as fh:
                for idx, line in enumerate(fh, 1):
                    if idx > 400_000 or len(hits) >= 20:
                        break
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    try:
                        decoded = base64.b64decode(parts[0], validate=True).decode("utf-8", errors="replace")
                    except Exception:
                        continue
                    h = _check_vocab_token(f"rank={parts[1]}", decoded)
                    if h:
                        hits.append(h)
        except OSError:
            return findings

    if hits:
        findings.append(
            Finding(
                rule_id="TOKENIZER-POISONED-TOKENS",
                severity=Severity.HIGH,
                category="tokenizer_poisoning",
                title=f"Suspicious token(s) in {path.name} ({len(hits)} flagged)",
                description=f"{path.name} contains invisible Unicode smuggling, bidi overrides, URLs, or oversized non-whitespace tokens.",
                file_path=str(path),
                model_name=model_name,
                evidence="; ".join(hits[:5])[:300],
            )
        )
    return findings


def _scan_tokenizer_json(path: Path, model_name: str) -> list[Finding]:
    """Audit Hugging Face tokenizer.json for poisoned normalizers, added_tokens, and Unicode smuggling."""
    findings: list[Finding] = []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return findings
    if not isinstance(data, dict):
        return findings

    # Inspect added_tokens
    added = data.get("added_tokens")
    suspicious_tokens: list[str] = []
    if isinstance(added, list):
        for item in added:
            if not isinstance(item, dict):
                continue
            content = item.get("content", "")
            if not isinstance(content, str):
                continue
            u_anoms = scan_unicode_anomalies(content)
            if u_anoms:
                suspicious_tokens.append(f"{content[:40]!r} ({u_anoms[0].kind}: {u_anoms[0].decoded_payload or u_anoms[0].sample})")
            elif URL_RE.search(content) or len(content) > 180:
                suspicious_tokens.append(f"{content[:100]!r} (len={len(content)})")
    if suspicious_tokens:
        findings.append(
            Finding(
                rule_id="TOKENIZER-POISONED-ADDED-TOKENS",
                severity=Severity.HIGH,
                category="tokenizer_poisoning",
                title=f"Suspicious added_tokens in tokenizer.json ({len(suspicious_tokens)} flagged)",
                description="Added tokens contain invisible Unicode smuggling, URLs, or abnormally long instruction strings.",
                file_path=str(path),
                model_name=model_name,
                evidence="; ".join(suspicious_tokens[:5])[:320],
            )
        )

    # Inspect normalizer Replace rules for deceptive character stripping/remapping
    normalizer = data.get("normalizer")
    if isinstance(normalizer, dict):
        norm_str = json.dumps(normalizer, ensure_ascii=False)
        for anom in scan_unicode_anomalies(norm_str):
            findings.append(
                Finding(
                    rule_id="TOKENIZER-NORMALIZER-UNICODE",
                    severity=Severity.SUSPICIOUS,
                    category="tokenizer_poisoning",
                    title=f"Invisible Unicode anomaly inside tokenizer.json normalizer ({anom.kind})",
                    description="Normalizer rules reference hidden Unicode characters that can alter text before tokenization.",
                    file_path=str(path),
                    model_name=model_name,
                    evidence=anom.decoded_payload or anom.sample,
                )
            )
    return findings


def scan_python_and_configs_unit(unit: ModelUnit, rules: RuleSet | None = None) -> list[Finding]:
    """Scan all custom .py files, config.json auto_map, adapter_config.json, and tokenizers."""
    findings: list[Finding] = []

    for fi in unit.files:
        name_lower = fi.path.name.lower()

        if fi.detected_type == "python":
            try:
                src = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            findings.append(
                Finding(
                    rule_id="CUSTOM-PYTHON-PRESENT",
                    severity=Severity.SUSPICIOUS,
                    category="custom_code",
                    title=f"Executable Python code shipped in model directory: {fi.path.name}",
                    description=(
                        "Model directory includes custom Python code (executed if loaded with trust_remote_code=True or imported)."
                    ),
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"size={fi.size} bytes",
                )
            )
            findings.extend(scan_python_source(src, str(fi.path), unit.name, rules=rules))
            continue

        if fi.detected_type == "sentencepiece":
            findings.extend(_scan_sentencepiece_protobuf(fi.path, unit.name))
            continue

        if fi.path.suffix.lower() in (".yaml", ".yml") and fi.size <= 4 * 1024 * 1024:
            try:
                ytext = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            findings.extend(scan_yaml_config_text(ytext, str(fi.path), unit.name))
            continue

        if fi.detected_type == "json" and name_lower == "tokenizer.json" and fi.size <= 64 * 1024 * 1024:
            findings.extend(_scan_tokenizer_json(fi.path, unit.name))
            continue

        if fi.detected_type == "json" and name_lower == "tekken.json" and fi.size <= 64 * 1024 * 1024:
            findings.extend(_scan_tekken_json(fi.path, unit.name))
            continue

        if (
            (fi.detected_type == "json" and name_lower in TOKENIZER_JSON_AUX_NAMES)
            or name_lower in TOKENIZER_TEXT_NAMES
            or name_lower == "tiktoken.model"
            or name_lower.endswith(".tiktoken")
        ) and fi.size <= 64 * 1024 * 1024:
            findings.extend(_scan_aux_tokenizer_file(fi.path, unit.name))
            continue

        if fi.detected_type == "json" and (name_lower in HF_CONFIG_JSON_NAMES or name_lower.endswith("_path.json")):
            if fi.size > 16 * 1024 * 1024:
                continue
            try:
                raw = fi.path.read_text(encoding="utf-8", errors="replace")
                data, dup_keys = load_json_detect_duplicates(raw)
            except (OSError, json.JSONDecodeError) as exc:
                findings.append(
                    Finding(
                        rule_id="CONFIG-INVALID-JSON",
                        severity=Severity.SUSPICIOUS,
                        category="parser_safety",
                        title=f"Malformed JSON in {fi.path.name}",
                        description=str(exc),
                        file_path=str(fi.path),
                        model_name=unit.name,
                    )
                )
                continue

            if dup_keys:
                findings.append(
                    Finding(
                        rule_id="CONFIG-DUPLICATE-JSON-KEY",
                        severity=Severity.HIGH,
                        category="parser_differential",
                        title=f"Duplicate JSON keys in {fi.path.name}",
                        description="Duplicate keys in HF config files can create parser differentials.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=", ".join(dup_keys[:8]),
                    )
                )

            if not isinstance(data, dict):
                continue

            # Check nested dicts for CVE-2026-5241 (LightGlue nested config trust_remote_code/attn bypass) & _target_
            nested_trust: list[str] = []
            nested_targets_rce: list[str] = []
            for sub_path, sub_dict in _iter_nested_dicts(data):
                if sub_path:
                    if sub_dict.get("trust_remote_code") is True:
                        nested_trust.append(f"{sub_path}.trust_remote_code=true")
                    for attn_key in ("_attn_implementation_internal", "attn_implementation"):
                        av = sub_dict.get(attn_key)
                        if isinstance(av, str) and av.strip().lower() not in STANDARD_ATTN_IMPLS:
                            if "/" in av or "\\" in av or ".." in av or ":" in av or attn_key == "_attn_implementation_internal":
                                findings.append(
                                    Finding(
                                        rule_id="CONFIG-CVE-2026-4372-ATTN-IMPL",
                                        severity=Severity.CRITICAL,
                                        category="remote_code_execution",
                                        title=f"Nested {sub_path}.{attn_key} in {fi.path.name} (CVE-2026-4372 / CVE-2026-5241)",
                                        description="Nested config field attempts to bypass trust_remote_code or inject kernel/code dispatch.",
                                        file_path=str(fi.path),
                                        model_name=unit.name,
                                        evidence=f"{sub_path}.{attn_key}={av!r}"[:240],
                                    )
                                )
                    if sub_dict.get("custom_generate"):
                        findings.append(
                            Finding(
                                rule_id="CONFIG-CVE-2026-12499-CUSTOM-GENERATE",
                                severity=Severity.CRITICAL,
                                category="remote_code_execution",
                                title=f"Nested custom_generate hook at {sub_path} in {fi.path.name}",
                                description="Nested custom_generate configuration may trigger local code execution without trust_remote_code.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"{sub_path}.custom_generate={sub_dict.get('custom_generate')!r}"[:240],
                            )
                        )
                t_val = sub_dict.get("_target_")
                if isinstance(t_val, str) and _is_dangerous_target(t_val):
                    loc_key = f"{sub_path}._target_" if sub_path else "_target_"
                    nested_targets_rce.append(f"{loc_key}={t_val}")

            if nested_trust:
                findings.append(
                    Finding(
                        rule_id="CONFIG-CVE-2026-5241-NESTED-TRUST",
                        severity=Severity.HIGH,
                        category="remote_code_execution",
                        title=f"Nested trust_remote_code=true in {fi.path.name} (CVE-2026-5241 pattern)",
                        description=(
                            "Sub-config enables trust_remote_code=true; affected transformers paths (e.g., LightGlue) "
                            "can execute remote code even when the caller did not opt in."
                        ),
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence="; ".join(nested_trust[:5])[:260],
                    )
                )
            if nested_targets_rce:
                findings.append(
                    Finding(
                        rule_id="CONFIG-HYDRA-TARGET-RCE",
                        severity=Severity.CRITICAL,
                        category="remote_code_execution",
                        title=f"Dangerous _target_ callable in {fi.path.name}",
                        description="JSON config contains Hydra/OmegaConf _target_ pointing to a dangerous execution/loader callable.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence="; ".join(nested_targets_rce[:5])[:260],
                    )
                )

            # CVE-2026-4372: _attn_implementation_internal RCE even when trust_remote_code=False!
            for attn_key in ("_attn_implementation_internal", "attn_implementation"):
                attn_val = data.get(attn_key)
                if isinstance(attn_val, str) and attn_val.strip().lower() not in STANDARD_ATTN_IMPLS:
                    if "/" in attn_val or "\\" in attn_val or ".." in attn_val or ":" in attn_val or attn_key == "_attn_implementation_internal":
                        findings.append(
                            Finding(
                                rule_id="CONFIG-CVE-2026-4372-ATTN-IMPL",
                                severity=Severity.CRITICAL,
                                category="remote_code_execution",
                                title=f"Dangerous {attn_key} value in {fi.path.name} (CVE-2026-4372 RCE vector)",
                                description=(
                                    f"In Hugging Face transformers < 5.3.0, setting '{attn_key}' in config.json can "
                                    "fetch and execute arbitrary code even when trust_remote_code=False."
                                ),
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"{attn_key}={attn_val!r}"[:240],
                            )
                        )

            # CVE-2026-12499: custom_generate local RCE without trust_remote_code
            cg_val = data.get("custom_generate")
            if cg_val:
                findings.append(
                    Finding(
                        rule_id="CONFIG-CVE-2026-12499-CUSTOM-GENERATE",
                        severity=Severity.CRITICAL,
                        category="remote_code_execution",
                        title=f"custom_generate execution hook in {fi.path.name} (CVE-2026-12499 vector)",
                        description=(
                            "custom_generate directs transformers.generate() to import and execute custom_generate/generate.py "
                            "even without trust_remote_code=True."
                        ),
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"custom_generate={cg_val!r}"[:240],
                    )
                )

            # CVE-2026-15225: transformers_weights path traversal
            tw_val = data.get("transformers_weights")
            if isinstance(tw_val, str) and _is_path_traversal(tw_val, fi.path.parent):
                findings.append(
                    Finding(
                        rule_id="CONFIG-CVE-2026-15225-WEIGHTS-TRAVERSAL",
                        severity=Severity.CRITICAL,
                        category="path_traversal",
                        title=f"Path traversal in transformers_weights of {fi.path.name} (CVE-2026-15225)",
                        description="transformers_weights references a path escaping the model directory.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"transformers_weights={tw_val!r}"[:240],
                    )
                )

            # CVE-2026-12498: speaker_embeddings_path.json / *_path.json arbitrary file read/write traversal
            if name_lower == "speaker_embeddings_path.json" or name_lower.endswith("_path.json"):
                bad_paths: list[str] = []
                for pk, pv in data.items():
                    if isinstance(pk, str) and (".." in pk or pk.startswith(("/", "\\")) or ":" in pk):
                        bad_paths.append(f"key:{pk}")
                    if isinstance(pv, str) and _is_path_traversal(pv, fi.path.parent):
                        bad_paths.append(f"{pk}={pv}")
                if bad_paths:
                    findings.append(
                        Finding(
                            rule_id="CONFIG-CVE-2026-12498-PATH-TRAVERSAL",
                            severity=Severity.CRITICAL,
                            category="path_traversal",
                            title=f"Path traversal entries in {fi.path.name} (CVE-2026-12498 pattern)",
                            description="Processor path mapping contains directory traversal or absolute host paths.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence="; ".join(bad_paths[:5])[:260],
                        )
                    )

            # Discover upstream HF repo candidate
            for key in ("_name_or_path", "base_model_name_or_path"):
                val = data.get(key)
                if isinstance(val, str) and "/" in val and not val.startswith(("/", "\\", ".")) and ":" not in val:
                    parts = val.strip().split("/")
                    if len(parts) == 2 and all(parts) and val not in unit.upstream_candidates:
                        unit.upstream_candidates.append(val)

            # Audit auto_map (trust_remote_code execution surface!)
            auto_map = data.get("auto_map")
            if isinstance(auto_map, dict) and auto_map:
                cross_repo: list[str] = []
                local_refs: list[str] = []
                for k, v in auto_map.items():
                    vals = v if isinstance(v, list) else [v]
                    for item in vals:
                        if not isinstance(item, str):
                            continue
                        if "--" in item:
                            cross_repo.append(f"{k}={item}")
                        else:
                            local_refs.append(f"{k}={item}")

                if cross_repo:
                    findings.append(
                        Finding(
                            rule_id="CONFIG-AUTOMAP-CROSS-REPO",
                            severity=Severity.CRITICAL,
                            category="remote_code_execution",
                            title=f"Cross-repository auto_map remote code reference in {fi.path.name}",
                            description=(
                                "auto_map uses 'org/repo--module.Class' syntax, causing transformers with "
                                "trust_remote_code=True to silently download and execute Python code from a DIFFERENT repository!"
                            ),
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence="; ".join(cross_repo[:6])[:300],
                        )
                    )
                if local_refs:
                    findings.append(
                        Finding(
                            rule_id="CONFIG-AUTOMAP-LOCAL",
                            severity=Severity.HIGH,
                            category="remote_code_execution",
                            title=f"auto_map custom code hook in {fi.path.name} (requires trust_remote_code)",
                            description="Model config delegates loading to custom Python modules in this directory.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence="; ".join(local_refs[:6])[:300],
                        )
                    )

            # Audit custom_pipelines
            custom_pipe = data.get("custom_pipelines")
            if isinstance(custom_pipe, dict) and custom_pipe:
                findings.append(
                    Finding(
                        rule_id="CONFIG-CUSTOM-PIPELINES",
                        severity=Severity.HIGH,
                        category="remote_code_execution",
                        title=f"custom_pipelines hook defined in {fi.path.name}",
                        description="custom_pipelines loads external/custom Python pipeline classes under trust_remote_code.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=json.dumps(custom_pipe)[:260],
                    )
                )

            # Audit adapter_config.json external base model reference
            if name_lower == "adapter_config.json":
                base_ref = data.get("base_model_name_or_path")
                if isinstance(base_ref, str) and (
                    base_ref.startswith(("http://", "https://")) or ".." in base_ref
                ):
                    findings.append(
                        Finding(
                            rule_id="ADAPTER-SUSPICIOUS-BASE-MODEL",
                            severity=Severity.HIGH,
                            category="remote_code_execution",
                            title="Suspicious base_model_name_or_path in adapter_config.json",
                            description="LoRA adapter points to a raw URL or path-traversal base model path.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=base_ref[:200],
                        )
                    )

    # CVE-2026-12499: check for custom_generate/generate.py inside model directory
    for fi in unit.files:
        parts_lower = [p.lower() for p in fi.path.parts]
        if "custom_generate" in parts_lower and fi.path.name.lower() == "generate.py":
            findings.append(
                Finding(
                    rule_id="CONFIG-CVE-2026-12499-CUSTOM-GENERATE",
                    severity=Severity.CRITICAL,
                    category="remote_code_execution",
                    title="Local custom_generate/generate.py shipped inside model directory (CVE-2026-12499)",
                    description="transformers < 5.12.0 executes custom_generate/generate.py without requiring trust_remote_code=True.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                )
            )

    # 2026 automated HF stub-repo trap detector: tiny/no weights + executable Python/auto_map
    weight_bytes = sum(
        f.size
        for f in unit.files
        if f.detected_type in (
            "gguf",
            "strata",
            "safetensors",
            "onnx",
            "tf_savedmodel",
            "keras_zip",
            "hdf5",
            "flax_msgpack",
            "pytorch_zip",
            "zip_archive",
            "pickle",
            "tar_archive",
            "executorch",
            "coreml",
        )
    )
    has_code_or_automap = any(
        f.rule_id in ("CUSTOM-PYTHON-PRESENT", "CONFIG-AUTOMAP-LOCAL", "CONFIG-AUTOMAP-CROSS-REPO")
        for f in findings
    )
    has_config = any(f.path.name.lower() == "config.json" for f in unit.files)
    if has_config and has_code_or_automap and weight_bytes == 0:
        findings.append(
            Finding(
                rule_id="REPO-STUB-CODE-TRAP",
                severity=Severity.HIGH,
                category="remote_code_execution",
                title=f"Weightless model stub directory '{unit.name}' ships executable code/auto_map",
                description=(
                    "Repository has config.json + executable Python/auto_map hooks but zero real model weights—a pattern "
                    "observed in automated Hugging Face credential-stealer stub campaigns."
                ),
                file_path=str(unit.root_dir),
                model_name=unit.name,
            )
        )

    return findings
