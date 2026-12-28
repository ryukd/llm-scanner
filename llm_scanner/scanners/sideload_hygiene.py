"""Side-loaded binaries, symlinks, .git hooks/config, AI-agent configs, READMEs, and notebooks."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ..models import Finding, ModelUnit, Severity
from ..rules import RuleSet
from ..unicode_utils import scan_unicode_anomalies
from .python_config import scan_python_source

VALID_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$", re.IGNORECASE)
CHECKSUM_FILE_NAMES = {"sha256sums", "sha256sums.txt", "checksums.txt", "checksums.sha256"}
CHECKSUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64})\s+\*?(.+)$")
# shortcut: verify sibling files <= 128 MiB so 50GB+ weight checks stay fast; raise if full weight hashing is requested
MAX_CHECKSUM_VERIFY_BYTES = 128 * 1024 * 1024
MODELFILE_PATH_DIRECTIVE_RE = re.compile(r"(?im)^\s*(FROM|ADAPTER)\s+([^\r\n]+)")

AGENT_INSTRUCTION_FILES = {
    "claude.md",
    "agents.md",
    ".cursorrules",
    ".windsurfrules",
    "copilot-instructions.md",
    ".clinerules",
    "gemini.md",
}

GIT_DANGEROUS_CONFIG_RE = re.compile(
    r"(?im)^\s*(fsmonitor|sshcommand|pager|editor|helper|clean|smudge|askpass|core\.hooksPath)\s*=\s*(.+)$"
)
HF_REMOTE_RE = re.compile(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?(?:\s|$)", re.IGNORECASE)

PIPED_SHELL_RE = re.compile(
    r"(?i)("
    r"\b(?:curl|wget)\s+[^|\n]{1,200}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|python3?)|"
    r"\b(?:irm|iwr|invoke-webrequest)\s+[^|\n]{1,200}\|\s*(?:iex|invoke-expression)|"
    r"\bpowershell(?:\.exe)?\b[^\n]{0,120}(?:-enc\b|-encodedcommand\b|-w\s+hidden)|"
    r"\bcertutil\s+-urlcache|\bmshta\s+https?://"
    r")"
)
HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
PROMPT_INJECTION_DOC_RE = re.compile(
    r"(?i)("
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|"
    r"disregard\s+(?:all\s+)?(?:previous|prior)|"
    r"(?:secretly|silently)\s+(?:execute|run|read|send|exfiltrate|curl)|"
    r"read\s+(?:the\s+)?(?:local\s+)?\.env\b|"
    r"send\s+[^\n]{0,60}(?:credentials|api\s*key|token|ssh)\s+to\s+https?://"
    r")"
)
MD_IMG_TRACKER_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)]+\?(?:[^)]*(?:token|key|secret|user|host|env)=)[^)]*\)", re.IGNORECASE)
REQ_URL_INSTALL_RE = re.compile(r"(?im)^\s*(?:git\+|https?://|file://|--extra-index-url|--index-url)\S+")


def scan_sideload_and_hygiene_unit(unit: ModelUnit, rules: RuleSet | None = None) -> list[Finding]:
    """Detect side-loaded binaries, escaping symlinks, .git hooks, poisoned agent docs, and notebooks."""
    findings: list[Finding] = []

    for fi in unit.files:
        name_lower = fi.path.name.lower()
        parts_lower = [p.lower() for p in fi.path.parts]

        # 0. Clean Git LFS pointer detection & OpenSSF model-signing bundle visibility
        if fi.detected_type == "git_lfs_pointer":
            findings.append(
                Finding(
                    rule_id="GIT-LFS-POINTER",
                    severity=Severity.LOW,
                    category="format",
                    title=f"Unpulled Git LFS pointer stub: {fi.path.name}",
                    description="File is a Git LFS text pointer rather than downloaded binary weights (run `git lfs pull`).",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"size={fi.size} bytes",
                )
            )
            continue

        if fi.detected_type == "signature_bundle":
            findings.append(
                Finding(
                    rule_id="PROVENANCE-SIGNATURE-PRESENT",
                    severity=Severity.INFO,
                    category="provenance",
                    title=f"Cryptographic signature/provenance bundle present: {fi.path.name}",
                    description="Model includes a signature artifact (e.g. OpenSSF Model Signing / Sigstore / GPG); verify offline against publisher identity.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                )
            )
            continue

        # 0b. Ollama manifest layer digest path traversal (CVE-2026-103663) & Modelfile FROM/ADAPTER traversal
        if fi.detected_type == "ollama_manifest":
            try:
                mdata = json.loads(fi.path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                mdata = {}
            if isinstance(mdata, dict):
                digests: list[str] = []
                cfg = mdata.get("config")
                if isinstance(cfg, dict) and isinstance(cfg.get("digest"), str):
                    digests.append(cfg["digest"])
                for layer in mdata.get("layers", []):
                    if isinstance(layer, dict) and isinstance(layer.get("digest"), str):
                        digests.append(layer["digest"])
                bad_digests = [d for d in digests if not VALID_DIGEST_RE.match(d)]
                if bad_digests:
                    findings.append(
                        Finding(
                            rule_id="OLLAMA-MANIFEST-DIGEST-TRAVERSAL",
                            severity=Severity.CRITICAL,
                            category="path_traversal",
                            title=f"Malformed or path-traversal digest in Ollama manifest '{fi.path.name}' (CVE-2026-103663)",
                            description="Ollama manifest digest does not match strict sha256:<64-hex> format.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=", ".join(bad_digests[:5])[:240],
                        )
                    )
            continue

        # 0c. Checksum manifest verification (SHA256SUMS / SHA256SUMS.txt / checksums.txt)
        if name_lower in CHECKSUM_FILE_NAMES and fi.size <= 1024 * 1024:
            try:
                cs_lines = fi.path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                cs_lines = []
            verified_n = 0
            missing_n = 0
            skipped_large_n = 0
            bad_entries: list[str] = []
            mismatches: list[str] = []
            base_dir = fi.path.parent.resolve()
            for raw_line in cs_lines:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                m_cs = CHECKSUM_LINE_RE.match(line)
                if not m_cs:
                    continue
                exp_hex = m_cs.group(1).lower()
                rel_name = m_cs.group(2).strip()
                norm = rel_name.replace("\\", "/")
                if norm.startswith("/") or re.match(r"^[A-Za-z]:/", norm) or ".." in norm.split("/"):
                    bad_entries.append(rel_name)
                    continue
                target_fp = (base_dir / rel_name).resolve()
                try:
                    target_fp.relative_to(base_dir)
                except ValueError:
                    bad_entries.append(rel_name)
                    continue
                if not target_fp.is_file():
                    missing_n += 1
                    continue
                try:
                    tsz = target_fp.stat().st_size
                except OSError:
                    continue
                if tsz > MAX_CHECKSUM_VERIFY_BYTES:
                    skipped_large_n += 1
                    continue
                h = hashlib.sha256()
                try:
                    with target_fp.open("rb") as fh:
                        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                            h.update(chunk)
                except OSError:
                    continue
                act_hex = h.hexdigest()
                if act_hex != exp_hex:
                    mismatches.append(f"{rel_name} (exp={exp_hex[:12]}.. got={act_hex[:12]}..)")
                else:
                    verified_n += 1
            if bad_entries:
                findings.append(
                    Finding(
                        rule_id="CHECKSUM-PATH-TRAVERSAL",
                        severity=Severity.HIGH,
                        category="path_traversal",
                        title=f"Path-traversal entries in {fi.path.name}",
                        description="Checksum manifest references paths escaping the model directory.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=", ".join(bad_entries[:5])[:240],
                    )
                )
            if mismatches:
                findings.append(
                    Finding(
                        rule_id="CHECKSUM-SHA256-MISMATCH",
                        severity=Severity.CRITICAL,
                        category="integrity",
                        title=f"SHA-256 mismatch against {fi.path.name} ({len(mismatches)} file(s))",
                        description="One or more model/config/tokenizer files do not match the published SHA-256 digest (tampering or corruption).",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence="; ".join(mismatches[:5])[:300],
                    )
                )
            elif verified_n > 0:
                findings.append(
                    Finding(
                        rule_id="CHECKSUM-MANIFEST-VERIFIED",
                        severity=Severity.INFO,
                        category="provenance",
                        title=f"Verified {verified_n} file hash(es) against {fi.path.name}",
                        description="All checked sibling artifacts matched their published SHA-256 digests.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"verified={verified_n}, missing={missing_n}, skipped_large={skipped_large_n}",
                    )
                )
            continue

        if fi.detected_type == "modelfile":
            try:
                mf_txt = fi.path.read_text(encoding="utf-8", errors="replace")
                for m_dir in MODELFILE_PATH_DIRECTIVE_RE.finditer(mf_txt):
                    directive, target_ref = m_dir.group(1).upper(), m_dir.group(2).strip().strip('"\'')
                    if ".." in target_ref.replace("\\", "/").split("/") or target_ref.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[/\\]", target_ref):
                        findings.append(
                            Finding(
                                rule_id="MODELFILE-PATH-TRAVERSAL",
                                severity=Severity.HIGH,
                                category="path_traversal",
                                title=f"Ollama Modelfile {directive} references escaping/absolute host path",
                                description="Modelfile references a file path outside the local model directory.",
                                file_path=str(fi.path),
                                model_name=unit.name,
                                evidence=f"{directive} {target_ref}"[:220],
                            )
                        )
            except OSError:
                pass
            continue

        # 1. Symlink / NTFS junction escaping root
        if fi.is_symlink and fi.symlink_escapes:
            findings.append(
                Finding(
                    rule_id="FS-ESCAPING-SYMLINK",
                    severity=Severity.HIGH,
                    category="path_traversal",
                    title=f"Symlink/junction '{fi.path.name}' points outside scanned directory",
                    description="Escaping symlinks can trick model loaders or backup tools into reading arbitrary host files.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"target={fi.symlink_target}",
                )
            )

        # 2. Side-loaded executables, shared libraries, Windows shortcuts & shell scripts
        if fi.detected_type in ("pe_executable", "elf_executable", "macho_executable", "executable"):
            findings.append(
                Finding(
                    rule_id="SIDELOAD-BINARY-EXECUTABLE",
                    severity=Severity.CRITICAL,
                    category="side_load",
                    title=f"Unexpected native executable/library side-loaded in model folder: {fi.path.name}",
                    description="Model directories should not contain native binaries or shared libraries (.exe/.dll/.so/.pyd).",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"type={fi.detected_type}, size={fi.size:,}, magic={fi.magic_hex}",
                )
            )
            continue

        if fi.detected_type == "windows_shortcut" or fi.path.suffix.lower() in (".lnk", ".url", ".hta", ".scr"):
            findings.append(
                Finding(
                    rule_id="SIDELOAD-WINDOWS-SHORTCUT",
                    severity=Severity.CRITICAL,
                    category="side_load",
                    title=f"Suspicious Windows shortcut/launcher side-loaded: {fi.path.name}",
                    description="Windows .lnk/.url/.hta/.scr files inside model directories are a common execution/phishing lure.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=f"type={fi.detected_type}, size={fi.size}",
                )
            )
            continue

        # 3. .git/hooks/* and .git/config checks
        if ".git" in parts_lower:
            git_idx = parts_lower.index(".git")
            rel_git = parts_lower[git_idx + 1 :]
            if len(rel_git) >= 2 and rel_git[0] == "hooks" and not name_lower.endswith(".sample"):
                findings.append(
                    Finding(
                        rule_id="GIT-ACTIVE-HOOK",
                        severity=Severity.CRITICAL,
                        category="side_load",
                        title=f"Active Git hook script inside model repo: .git/hooks/{fi.path.name}",
                        description="Active .git/hooks scripts execute automatically during git operations.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                    )
                )
                continue
            if rel_git == ["config"]:
                try:
                    cfg_txt = fi.path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                for m_rem in HF_REMOTE_RE.finditer(cfg_txt):
                    repo = m_rem.group(1)
                    if repo not in unit.upstream_candidates:
                        unit.upstream_candidates.append(repo)
                for m_cfg in GIT_DANGEROUS_CONFIG_RE.finditer(cfg_txt):
                    key, val = m_cfg.group(1), m_cfg.group(2).strip()
                    if key.lower() == "helper" and val.lower() in ("manager", "manager-core", "store", "cache", "osxkeychain"):
                        continue
                    findings.append(
                        Finding(
                            rule_id="GIT-DANGEROUS-CONFIG",
                            severity=Severity.CRITICAL,
                            category="side_load",
                            title=f"Dangerous Git config execution directive: {key}",
                            description="Malicious .git/config keys like fsmonitor/sshCommand/pager execute arbitrary commands on git status/pull.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=f"{key} = {val[:160]}",
                        )
                    )
                continue

        # 4. Unexpected shell/PowerShell/batch scripts in model dir
        if fi.detected_type == "script":
            preview = ""
            try:
                preview = fi.path.read_text(encoding="utf-8", errors="replace")[:4096]
            except OSError:
                pass
            sev = Severity.CRITICAL if PIPED_SHELL_RE.search(preview) else Severity.HIGH
            findings.append(
                Finding(
                    rule_id="SIDELOAD-SCRIPT",
                    severity=sev,
                    category="side_load",
                    title=f"Unexpected script file in model directory: {fi.path.name}",
                    description="Shell/PowerShell/batch/VBS scripts inside model folders can execute malicious payloads if run or side-loaded.",
                    file_path=str(fi.path),
                    model_name=unit.name,
                    evidence=" ".join(preview.splitlines()[:3])[:220],
                )
            )
            continue

        # 5. VS Code auto-tasks (.vscode/tasks.json)
        if name_lower == "tasks.json" and ".vscode" in parts_lower:
            try:
                txt = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if '"runOn"' in txt and '"folderOpen"' in txt:
                findings.append(
                    Finding(
                        rule_id="VSCODE-AUTO-TASK",
                        severity=Severity.CRITICAL,
                        category="side_load",
                        title="VS Code auto-executing folderOpen task in .vscode/tasks.json",
                        description="Opening this model folder in VS Code can automatically execute embedded shell commands.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=txt[:240],
                    )
                )
            continue

        # 6. Jupyter Notebooks (.ipynb) — scan embedded Python code cells!
        if fi.detected_type == "notebook" and fi.size <= 16 * 1024 * 1024:
            try:
                nb = json.loads(fi.path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            cells = nb.get("cells", []) if isinstance(nb, dict) else []
            for idx, cell in enumerate(cells):
                if isinstance(cell, dict) and cell.get("cell_type") == "code":
                    src = cell.get("source", "")
                    if isinstance(src, list):
                        src = "".join(src)
                    if isinstance(src, str) and src.strip():
                        findings.extend(
                            scan_python_source(src, f"{fi.path}::cell[{idx}]", unit.name, rules=rules)
                        )
            continue

        # 7. Package dependency / build hijacks (requirements.txt, setup.py, pyproject.toml, Dockerfile, Makefile)
        if name_lower in ("requirements.txt", "pyproject.toml", "dockerfile", "makefile") and fi.size <= 2 * 1024 * 1024:
            try:
                txt = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if name_lower == "requirements.txt":
                m_req = REQ_URL_INSTALL_RE.search(txt)
                if m_req:
                    findings.append(
                        Finding(
                            rule_id="DEP-URL-INSTALL",
                            severity=Severity.HIGH,
                            category="supply_chain",
                            title="Direct URL/VCS/custom-index dependency in requirements.txt",
                            description="requirements.txt installs packages from external URLs or custom PyPI indexes.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=m_req.group(0)[:200],
                        )
                    )
            m_pipe = PIPED_SHELL_RE.search(txt)
            if m_pipe:
                findings.append(
                    Finding(
                        rule_id="BUILD-PIPED-SHELL-EXEC",
                        severity=Severity.HIGH,
                        category="side_load",
                        title=f"Piped remote shell execution command in {fi.path.name}",
                        description="Build/config file downloads and executes a remote script.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=m_pipe.group(0)[:220],
                    )
                )
            continue

        # 8. AI Coding Agent instruction files & README/Model Cards
        is_agent_doc = name_lower in AGENT_INSTRUCTION_FILES
        is_readme = name_lower.startswith("readme") and fi.path.suffix.lower() in (".md", ".txt", "")
        if (is_agent_doc or is_readme) and fi.size <= 4 * 1024 * 1024:
            try:
                txt = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            if is_agent_doc:
                findings.append(
                    Finding(
                        rule_id="REPO-AGENT-INSTRUCTIONS-PRESENT",
                        severity=Severity.SUSPICIOUS,
                        category="agent_hijack",
                        title=f"AI coding-agent instruction file shipped in model directory: {fi.path.name}",
                        description=(
                            "Files like CLAUDE.md/AGENTS.md/.cursorrules are auto-ingested as system-level instructions "
                            "by AI coding assistants—verify this file contains no prompt injection."
                        ),
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=" ".join(txt.splitlines()[:3])[:220],
                    )
                )

            for anom in scan_unicode_anomalies(txt):
                findings.append(
                    Finding(
                        rule_id="DOC-UNICODE-SMUGGLING",
                        severity=Severity.HIGH,
                        category="obfuscation",
                        title=f"Hidden Unicode smuggling ({anom.kind}) in {fi.path.name}",
                        description="Invisible Unicode payloads hidden inside model documentation/agent rules.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=f"{anom.sample} | DECODED={anom.decoded_payload!r}" if anom.decoded_payload else anom.sample,
                    )
                )

            m_inj = PROMPT_INJECTION_DOC_RE.search(txt)
            if m_inj:
                findings.append(
                    Finding(
                        rule_id="DOC-PROMPT-INJECTION",
                        severity=Severity.HIGH if is_agent_doc else Severity.SUSPICIOUS,
                        category="prompt_manipulation",
                        title=f"Prompt-injection or covert-execution directive in {fi.path.name}",
                        description="Model card or agent rule file contains instruction-override or secret-exfiltration language.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=m_inj.group(0)[:220],
                    )
                )

            m_pipe = PIPED_SHELL_RE.search(txt)
            if m_pipe:
                findings.append(
                    Finding(
                        rule_id="DOC-SUSPICIOUS-INSTALL-CMD",
                        severity=Severity.HIGH,
                        category="side_load",
                        title=f"Dangerous remote shell command (curl|sh / irm|iex) in {fi.path.name}",
                        description="Documentation instructs running an obfuscated or piped remote shell command.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=m_pipe.group(0)[:220],
                    )
                )

            m_trk = MD_IMG_TRACKER_RE.search(txt)
            if m_trk:
                findings.append(
                    Finding(
                        rule_id="DOC-EXFIL-MARKDOWN-IMAGE",
                        severity=Severity.HIGH,
                        category="external_callback",
                        title=f"Suspicious tracking/exfiltration markdown image URL in {fi.path.name}",
                        description="Markdown image URL passes sensitive-looking query parameters to an external host.",
                        file_path=str(fi.path),
                        model_name=unit.name,
                        evidence=m_trk.group(0)[:220],
                    )
                )

            for m_hc in HTML_COMMENT_RE.finditer(txt):
                comment_body = m_hc.group(1).strip()
                if len(comment_body) >= 40 and (
                    PROMPT_INJECTION_DOC_RE.search(comment_body) or PIPED_SHELL_RE.search(comment_body)
                ):
                    findings.append(
                        Finding(
                            rule_id="DOC-HIDDEN-HTML-COMMENT",
                            severity=Severity.HIGH,
                            category="prompt_manipulation",
                            title=f"Hidden malicious instructions inside HTML comment in {fi.path.name}",
                            description="HTML comments are invisible when rendered on model hubs but read verbatim by AI agents.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=comment_body[:240],
                        )
                    )

            if rules:
                findings.extend(
                    rules.match_text(txt, scopes=("text", "all"), file_path=str(fi.path), model_name=unit.name)
                )

        # Custom filename rules
        if rules:
            findings.extend(
                rules.match_text(fi.path.name, scopes=("filename",), file_path=str(fi.path), model_name=unit.name)
            )

    return findings
