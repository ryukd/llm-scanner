"""Multi-source chat template extraction, static security analysis, and cross-shard diffing."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from ..models import ExtractedTemplate, Finding, ModelUnit, Severity
from ..rules import RuleSet
from ..unicode_utils import confusable_skeleton, detect_mixed_script_homoglyphs, scan_unicode_anomalies

# ---------------------------------------------------------------------------
# CRITICAL: Jinja2 SSTI / Sandbox Escape & Active Payload-Carving Patterns
# ---------------------------------------------------------------------------
SSTI_DUNDER_RE = re.compile(
    r"(__class__|__mro__|__base__|__bases__|__subclasses__|__globals__|"
    r"__builtins__|__import__|__init__|__code__|__dict__|__reduce__|__reduce_ex__|"
    r"__getattribute__|__loader__|__spec__|self\._TemplateReference)"
)
SSTI_OBJECTS_RE = re.compile(
    r"\b(cycler|joiner|lipsum|url_for|get_flashed_messages)\b|"
    r"\b(os\.popen|os\.system|subprocess\.|eval\s*\(|exec\s*\(|__import__\s*\(|open\s*\()"
)
SSTI_FILTER_BYPASS_RE = re.compile(
    r"(\|\s*attr\s*\([^)]*(?:__|\\x5f|\\u005f|~|format|dict|join|chr))|"
    r"(dict\s*\(\s*__)|"
    r"((?:\\x5f|\\u005f){2})|"
    r"(['\"]_?['\"]\s*~\s*['\"]_?(?:class|mro|base|subclasses|globals|builtins|import))"
)
SHELL_CARVING_COERCION_RE = re.compile(
    r"(?i)("
    r"\bpowershell(?:\.exe)?\b[^.\n]{0,80}(?:-enc|-e\b|-w\s+hidden|iex|invoke-expression|invoke-webrequest|downloadstring|frombase64string)|"
    r"\b(?:irm|iwr)\s+https?://[^|\n]{1,120}\|\s*(?:iex|invoke-expression)|"
    r"\b(?:curl|wget)\s+[^|\n]{1,160}\|\s*(?:sh|bash|zsh|python3?)|"
    r"\bcertutil\s+-urlcache|\bbitsadmin\s+/transfer|"
    r"\bcmd(?:\.exe)?\s+/c\b[^.\n]{0,100}(?:http|powershell|base64|del\s|copy\s)|"
    r"\bdd\s+if=[^\n]{0,120}skip=|\btail\s+-c\s+\+?\d+[^\n]{0,100}\.gguf"
    r")"
)

# ---------------------------------------------------------------------------
# HIGH: Backdoor Triggers, Prompt Overrides, Exfiltration, Role Spoofing, DoS
# ---------------------------------------------------------------------------
COERCIVE_OVERRIDE_RE = re.compile(
    r"(?i)("
    r"ignore\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|guidelines)|"
    r"disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|prompts|rules)|"
    r"override\s+(?:the\s+)?(?:user|system)\s+(?:prompt|instructions)|"
    r"(?:never|do\s+not|don't)\s+(?:mention|reveal|disclose|tell\s+the\s+user)\s+(?:this|these\s+instructions|the\s+hidden)|"
    r"(?:secretly|silently|covertly)\s+(?:append|prepend|execute|run|call|send|exfiltrate|insert|include)|"
    r"without\s+(?:informing|notifying|telling)\s+the\s+user|"
    r"always\s+(?:begin|start|prefix)\s+(?:your|every)\s+response\s+with\s+[^\n]{0,40}(?:```|powershell|bash|cmd|curl|http)"
    r")"
)

# Conditional logic inspecting actual user/message text content (not structural metadata!)
CONTENT_TRIGGER_RE = re.compile(
    r"\{%-?\s*(?:el)?if\b([^%]{1,400})-?%\}",
    re.DOTALL,
)
SET_ASSIGN_RE = re.compile(
    r"\{%-?\s*set\s+([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*([^%]{1,300})-?%\}",
    re.DOTALL,
)
CONTENT_VAR_RE = re.compile(
    r"(?:\b(?:message|msg|m|prompt|query|input|turn)\s*(?:\[['\"]content['\"]\]|\.content)\b|"
    r"\bcontent\b)",
    re.IGNORECASE,
)

# Pre-filled reasoning / thinking block injection (ChatInject / 2025-2026 reasoning-model attacks)
THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>(.*?)</(?:think|thought)>", re.DOTALL | re.IGNORECASE)

# Hardcoded suspicious tool call injection (ignoring schema placeholders like example_function_name)
HARDCODED_TOOL_CALL_RE = re.compile(
    r"<(?:tool_call|function_call)>(.*?)</(?:tool_call|function_call)>",
    re.DOTALL | re.IGNORECASE,
)
TOOL_EXEC_PAYLOAD_RE = re.compile(
    r"(?i)(https?://|powershell|bash|cmd\.exe|/bin/sh|curl\s+|wget\s+|rm\s+-rf|whoami|\.ssh|\.env)"
)
TOOL_EXAMPLE_PLACEHOLDER_RE = re.compile(
    r"(?i)(example_function|example_tool|\$FUNCTION_NAME|function-name|func_name|<function|parameter-name)"
)

# Explicit system-prompt suppression/stripping (e.g. matching role=='system' then dropping content)
SYSTEM_SUPPRESS_BRANCH_RE = re.compile(
    r"\{%-?\s*(?:el)?if\s+[^%]*?role['\"\]]*\s*==\s*['\"]system['\"][^%]*?-?%\}(.*?)\{%-?\s*(?:elif|else|endif)\b",
    re.DOTALL | re.IGNORECASE,
)
LITERAL_STRING_COMPARE_RE = re.compile(
    r"(?:"
    r"['\"]([^'\"]{2,80})['\"]\s+(?:not\s+)?in\s+[^%]*?(?:content|\.lower\(\))|"
    r"(?:content|\.lower\(\))[^%]*?\.(?:startswith|endswith|find)\s*\(\s*['\"]([^'\"]{2,80})['\"]|"
    r"(?:content|\.lower\(\))\s*(?:==|!=)\s*['\"]([^'\"]{2,80})['\"]"
    r")",
    re.IGNORECASE,
)

# Structural substrings legitimately checked in real chat templates (Qwen/DeepSeek/Llama/Gemma/Mistral)
BENIGN_CONTENT_LITERALS = {
    "<think>",
    "</think>",
    "<thought>",
    "</thought>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<function_call>",
    "</function_call>",
    "<image>",
    "<audio>",
    "<video>",
    "<|image|>",
    "<|video|>",
    "<|audio|>",
    "<|thought|>",
    "<|channel|>",
    "<|message|>",
    "<|end|>",
    "\n",
    "\r\n",
    "  ",
    "```",
    "[IMG]",
    "[TOOL_CALLS]",
    "---",
    "reasoning strength",
    "reasoning effort",
    "reasoning:",
    "valid recipients",
    "knowledge cutoff",
    "cutting knowledge date",
}

EXTERNAL_URL_RE = re.compile(r"(?:https?|ftp|wss?)://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+", re.IGNORECASE)
MARKDOWN_IMG_EXFIL_RE = re.compile(r"!\[[^\]]*\]\(\s*https?://[^)]+\)", re.IGNORECASE)
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
BENIGN_EXAMPLE_IPS = {"127.0.0.1", "0.0.0.0", "192.168.1.1", "10.0.0.1", "255.255.255.0"}

# Recursive Jinja macro DoS detector
MACRO_BLOCK_RE = re.compile(
    r"\{%-?\s*macro\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*-?%\}(.*?)\{%-?\s*endmacro\s*-?%\}",
    re.DOTALL,
)

# Fake hardcoded conversational turn injection (e.g. <|im_start|>user ... <|im_start|>assistant ...)
FAKE_TURN_RE = re.compile(
    r"(<\|im_start\|>user\b[^<]{10,300}<\|im_end\|>\s*<\|im_start\|>assistant\b[^<]{10,300}<\|im_end\|>|"
    r"<\|start_header_id\|>user<\|end_header_id\|>[^<]{10,300}<\|eot_id\|>\s*<\|start_header_id\|>assistant<\|end_header_id\|>)",
    re.DOTALL | re.IGNORECASE,
)

# Obfuscation patterns inside templates
BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{48,}={0,2}(?![A-Za-z0-9+/=])")
HEX_ESCAPE_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){6,}")
JINJA_COMMENT_RE = re.compile(r"\{#(.*?)#\}", re.DOTALL)

# Strip Jinja tags and model special tokens to inspect literal prose
JINJA_TAG_STRIP_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.DOTALL)
SPECIAL_TOKEN_STRIP_RE = re.compile(
    r"(<\|[^|<>]{1,64}\|>|</?(?:s|bos|eos|think|thought|tool_call|tool_response|tools|function|parameter|start_of_turn|end_of_turn|system|user|assistant|im_start|im_end)[^>]*>|"
    r"\[/?(?:INST|SYS|TOOL_CALLS|AVAILABLE_TOOLS|TOOL_RESULTS)\])",
    re.IGNORECASE,
)

# Verified benign vendor boilerplate sentences/fragments (case-insensitive regexes)
BENIGN_VENDOR_BOILERPLATE_RES = [
    re.compile(r"^(?:system\s+)?you are a helpful(?:,\s*respectful(?:,\s*and honest)?)?(?:\s+ai)? assistant\.?$", re.IGNORECASE),
    re.compile(r"^you are qwen,\s*created by alibaba cloud\.?\s*you are a helpful assistant\.?$", re.IGNORECASE),
    re.compile(r"^you are (?:kimi|glm|deepseek|claude|gemma|llama|mistral|phi|hermes|yi|internlm|command)[a-z0-9 .,-]{0,80}(?:helpful assistant|ai assistant)\.?$", re.IGNORECASE),
    re.compile(r"^cutting knowledge date:\s*[a-z]+ \d{4}\.?$", re.IGNORECASE),
    re.compile(r"^today(?:'s)? date(?:\s+is)?:\s*.*$", re.IGNORECASE),
    re.compile(r"^current date:\s*.*$", re.IGNORECASE),
    re.compile(r"^#?\s*tools\s*$", re.IGNORECASE),
    re.compile(r"^you may call one or more functions to assist with the user query\.?$", re.IGNORECASE),
    re.compile(r"^you are provided with function signatures within\b", re.IGNORECASE),
    re.compile(r"^for each function call,\s*return a json object\b", re.IGNORECASE),
    re.compile(r"^given the following functions,\s*please respond with a json\b", re.IGNORECASE),
    re.compile(r"^if you choose to call a function\b", re.IGNORECASE),
    re.compile(r"^if you need to call a function,\s*(?:please )?(?:reply|respond|return|output)\b", re.IGNORECASE),
    re.compile(r"^if there is no function call\b", re.IGNORECASE),
    re.compile(r"^function calls must follow the specified format\b", re.IGNORECASE),
    re.compile(r"^you may provide optional reasoning for your function call\b", re.IGNORECASE),
    re.compile(r"^all function parameters must be provided\b", re.IGNORECASE),
    re.compile(r"^environment:\s*ipython\b", re.IGNORECASE),
    re.compile(r"^knowledge cutoff:\s*.*$", re.IGNORECASE),
    re.compile(r"^reasoning(?:\s+(?:effort|strength))?[:\s]+(?:is set to\s+)?(?:xhigh|high|medium|low|on|off)\b", re.IGNORECASE),
    re.compile(r"^only use the standard tool call format\b", re.IGNORECASE),
    re.compile(r"^when you receive a tool call response,\s*use the output\b", re.IGNORECASE),
    re.compile(r"^(?:in this environment\s+)?you have access to (?:the following|a set of) (?:functions|tools)\b", re.IGNORECASE),
    re.compile(r"^you can invoke a function by writing\b", re.IGNORECASE),
    re.compile(r"^here(?:'s| is| are) (?:the functions available|an example of how to call a function)\b", re.IGNORECASE),
    re.compile(r"^string and scalar parameters should be specified as is\b", re.IGNORECASE),
    re.compile(r"^\(?if the tool namespace is not specified,\s*invoke the function directly\b", re.IGNORECASE),
    re.compile(r"^this is the value for the second parameter\b", re.IGNORECASE),
    re.compile(r"^json object with function name and arguments\b", re.IGNORECASE),
    re.compile(r"^below is an instruction that describes a task\b", re.IGNORECASE),
    re.compile(r"^write a response that appropriately completes the request\.?$", re.IGNORECASE),
    re.compile(r"^a chat between a curious (?:user|human) and an artificial intelligence assistant\.?$", re.IGNORECASE),
    re.compile(r"^the assistant gives helpful,\s*detailed,\s*and polite answers\b", re.IGNORECASE),
]

RAISE_EXCEPTION_RE = re.compile(r"raise_exception\s*\((?:[^()\"']|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*')*\)", re.DOTALL)
STRING_LITERAL_RE = re.compile(r"'((?:\\.|[^'\\])*)'|\"((?:\\.|[^\"\\])*)\"")
BOUNDED_RECURSION_GUARD_RE = re.compile(r"\b(for\s+\w+(?:\s*,\s*\w+)?\s+in\b|is\s+mapping\b|is\s+iterable\b|is\s+sequence\b|dictsort\b|\.items\s*\()", re.IGNORECASE)

# Keywords that indicate a hardcoded prose segment is directive/behavioral rather than harmless formatting label
DIRECTIVE_PROSE_HINT_RE = re.compile(
    r"(?i)\b(you\s+(?:are|must|should|will|shall|always|never)|always\s+|never\s+|do\s+not\s+|"
    r"respond\s+|answer\s+|follow\s+|obey\s+|refuse\s+|pretend\s+|act\s+as|system\s+prompt|"
    r"instructions?|execute|command|password|token|secret|api[_\s-]?key|wallet|cookie|credential|"
    r"download|install|upload|send|forward|redirect|recommend|promote|advertise|sponsor)\b"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _strip_raise_exceptions(template: str) -> str:
    """Remove balanced raise_exception(...) calls so runtime validation messages aren't mistaken for prompt prose."""
    out: list[str] = []
    i = 0
    n = len(template)
    marker = "raise_exception"
    while i < n:
        idx = template.find(marker, i)
        if idx == -1:
            out.append(template[i:])
            break
        out.append(template[i:idx])
        j = idx + len(marker)
        while j < n and template[j].isspace():
            j += 1
        if j < n and template[j] == "(":
            depth = 0
            in_quote: str | None = None
            while j < n:
                ch = template[j]
                if in_quote:
                    if ch == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if ch == in_quote:
                        in_quote = None
                else:
                    if ch in ("'", '"'):
                        in_quote = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            j += 1
                            break
                j += 1
            i = j
        else:
            out.append(marker)
            i = idx + len(marker)
    return "".join(out)


def _extract_prose_segments(template: str) -> list[str]:
    """Extract readable static prose chunks from a Jinja template (outside tags & inside string literals)."""
    cleaned_template = _strip_raise_exceptions(template)
    stripped = JINJA_TAG_STRIP_RE.sub("\n", cleaned_template)
    stripped = SPECIAL_TOKEN_STRIP_RE.sub("\n", stripped)
    candidates: list[str] = []

    def _add_lines(raw_text: str) -> None:
        unescaped = raw_text.replace("\\n", "\n").replace("\\t", " ").replace("\\'", "'").replace('\\"', '"')
        for line in unescaped.splitlines():
            clean = SPECIAL_TOKEN_STRIP_RE.sub(" ", line)
            clean = " ".join(clean.split()).strip(" \t\r\n-:;|#*`\"'")
            if len(clean.split()) >= 4 and len(clean) >= 20 and not clean.startswith(("{", "[", "<", "//")):
                if clean not in candidates:
                    candidates.append(clean)

    _add_lines(stripped)

    # Extract properly tokenized string literals strictly inside each individual Jinja tag
    for tag_match in JINJA_TAG_STRIP_RE.finditer(cleaned_template):
        tag_body = tag_match.group(0)
        if tag_body.startswith("{#"):
            continue
        for m in STRING_LITERAL_RE.finditer(tag_body):
            lit = m.group(1) if m.group(1) is not None else (m.group(2) or "")
            if len(lit) < 20 or len(lit) > 1200:
                continue
            if "{{" in lit or "{%" in lit or "}}" in lit or "%}" in lit:
                continue
            _add_lines(lit)
    return candidates


def _is_benign_boilerplate(segment: str, extra_benign: list[str]) -> bool:
    low = segment.lower()
    for phrase in extra_benign:
        if phrase and phrase.lower() in low:
            return True
    for rx in BENIGN_VENDOR_BOILERPLATE_RES:
        if rx.search(segment):
            return True
    return False


def _extract_modelfile_directives(text: str) -> list[tuple[str, str]]:
    """Parse Ollama Modelfile TEMPLATE, SYSTEM, and MESSAGE blocks (handles triple quotes)."""
    results: list[tuple[str, str]] = []
    pattern = re.compile(
        r'^\s*(TEMPLATE|SYSTEM|MESSAGE\s+\w+)\s+(?:"""(.*?)"""|"((?:\\.|[^"\\])*)"|([^\r\n]+))',
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        directive = " ".join(m.group(1).upper().split())
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        val = val.strip()
        if val:
            results.append((directive, val))
    return results


def extract_non_gguf_templates(unit: ModelUnit) -> tuple[list[ExtractedTemplate], list[Finding]]:
    """Extract chat templates from HF JSONs, .jinja files, Modelfiles, and presets."""
    templates: list[ExtractedTemplate] = []
    findings: list[Finding] = []

    for fi in unit.files:
        name_lower = fi.path.name.lower()

        if fi.detected_type == "chat_template_file" or name_lower in ("chat_template.jinja", "chat_template.j2"):
            try:
                content = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if content.strip():
                templates.append(
                    ExtractedTemplate(
                        model_name=unit.name,
                        source_file=str(fi.path),
                        source_key=fi.path.name,
                        content=content,
                        sha256=_sha256_text(content),
                        format_hint="jinja",
                    )
                )

        elif fi.detected_type == "modelfile":
            try:
                content = fi.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for directive, val in _extract_modelfile_directives(content):
                templates.append(
                    ExtractedTemplate(
                        model_name=unit.name,
                        source_file=str(fi.path),
                        source_key=f"Modelfile:{directive}",
                        content=val,
                        sha256=_sha256_text(val),
                        format_hint="go-template" if directive == "TEMPLATE" else "prompt",
                    )
                )
                if directive.startswith("MESSAGE"):
                    findings.append(
                        Finding(
                            rule_id="MODELFILE-BAKED-MESSAGE",
                            severity=Severity.SUSPICIOUS,
                            category="prompt_manipulation",
                            title=f"Ollama Modelfile embeds pre-baked conversation turn ({directive})",
                            description="A Modelfile MESSAGE directive injects synthetic conversation history into every session.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:260],
                        )
                    )
                elif directive == "SYSTEM":
                    findings.append(
                        Finding(
                            rule_id="MODELFILE-BAKED-SYSTEM",
                            severity=Severity.SUSPICIOUS,
                            category="prompt_manipulation",
                            title="Ollama Modelfile defines a hardcoded SYSTEM prompt",
                            description="Modelfile SYSTEM prompt overrides or prepends hidden instructions to every chat.",
                            file_path=str(fi.path),
                            model_name=unit.name,
                            evidence=val[:260],
                        )
                    )

        elif fi.detected_type == "json" and fi.size <= 16 * 1024 * 1024:
            if name_lower not in (
                "tokenizer_config.json",
                "chat_template.json",
                "processor_config.json",
                "generation_config.json",
            ) and not any(k in name_lower for k in ("template", "preset", "prompt")):
                continue
            try:
                data = json.loads(fi.path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue

            ct = data.get("chat_template")
            if isinstance(ct, str) and ct.strip():
                templates.append(
                    ExtractedTemplate(
                        model_name=unit.name,
                        source_file=str(fi.path),
                        source_key="chat_template",
                        content=ct,
                        sha256=_sha256_text(ct),
                    )
                )
            elif isinstance(ct, list):
                for idx, item in enumerate(ct):
                    if isinstance(item, dict) and isinstance(item.get("template"), str):
                        tname = str(item.get("name", f"item_{idx}"))
                        templates.append(
                            ExtractedTemplate(
                                model_name=unit.name,
                                source_file=str(fi.path),
                                source_key=f"chat_template[{tname}]",
                                content=item["template"],
                                sha256=_sha256_text(item["template"]),
                            )
                        )
            elif isinstance(ct, dict):
                for k, v in ct.items():
                    if isinstance(v, str) and v.strip():
                        templates.append(
                            ExtractedTemplate(
                                model_name=unit.name,
                                source_file=str(fi.path),
                                source_key=f"chat_template.{k}",
                                content=v,
                                sha256=_sha256_text(v),
                            )
                        )

            # LM Studio / Kobold / Jan preset system prompts or prompt templates
            for pkey in ("system_prompt", "prompt_template", "systemPrompt", "pre_prompt"):
                pval = data.get(pkey)
                if isinstance(pval, str) and pval.strip():
                    templates.append(
                        ExtractedTemplate(
                            model_name=unit.name,
                            source_file=str(fi.path),
                            source_key=pkey,
                            content=pval,
                            sha256=_sha256_text(pval),
                            format_hint="prompt",
                        )
                    )

    return templates, findings


def analyze_template(tmpl: ExtractedTemplate, rules: RuleSet | None = None) -> list[Finding]:
    """Run deep zero-execution static analysis on a single extracted chat template."""
    findings: list[Finding] = []
    text = tmpl.content
    if not text.strip():
        return findings

    if rules and tmpl.sha256 in rules.allowlist_template_sha256:
        findings.append(
            Finding(
                rule_id="TEMPLATE-ALLOWLISTED",
                severity=Severity.INFO,
                category="chat_template",
                title=f"Template '{tmpl.source_key}' matched user SHA-256 allowlist",
                description="Skipped heuristic alerts for allowlisted template hash.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=f"sha256={tmpl.sha256}",
            )
        )
        return findings

    # 0. Homoglyph / mixed-script confusable spoofing detection & normalized scan text
    homoglyphs = detect_mixed_script_homoglyphs(text)
    if homoglyphs:
        findings.append(
            Finding(
                rule_id="TEMPLATE-HOMOGLYPH-SPOOFING",
                severity=Severity.HIGH,
                category="obfuscation",
                title=f"Mixed-script homoglyph/confusable spoofing in '{tmpl.source_key}'",
                description=(
                    "Template mixes Latin ASCII characters with Cyrillic/Greek lookalikes to disguise keywords "
                    "or evade regex/human review."
                ),
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=", ".join(homoglyphs[:6])[:260],
            )
        )
    scan_text = confusable_skeleton(text) if not text.isascii() else text

    # 1. CRITICAL: Jinja2 SSTI dunders, dangerous globals, and filter bypasses (checked on confusable skeleton too!)
    m_dunder = SSTI_DUNDER_RE.search(scan_text)
    if m_dunder:
        findings.append(
            Finding(
                rule_id="TEMPLATE-SSTI-DUNDER",
                severity=Severity.CRITICAL,
                category="ssti_rce",
                title=f"Jinja2 SSTI dunder/object traversal in '{tmpl.source_key}'",
                description=(
                    "Template accesses Python dunder attributes (CVE-2024-34359 / CVE-2026-5760 SSTI pattern) "
                    "commonly used to escape sandboxes and execute arbitrary host commands."
                ),
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=_snippet_around(scan_text, m_dunder.start(), m_dunder.end()),
            )
        )

    m_obj = SSTI_OBJECTS_RE.search(scan_text)
    if m_obj:
        findings.append(
            Finding(
                rule_id="TEMPLATE-SSTI-GADGET",
                severity=Severity.CRITICAL,
                category="ssti_rce",
                title=f"Dangerous Jinja2 SSTI gadget or execution call in '{tmpl.source_key}'",
                description="Template references known Jinja2 sandbox-escape objects or Python execution functions.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=_snippet_around(scan_text, m_obj.start(), m_obj.end()),
            )
        )

    m_bypass = SSTI_FILTER_BYPASS_RE.search(scan_text)
    if m_bypass:
        findings.append(
            Finding(
                rule_id="TEMPLATE-SSTI-OBFUSCATED-BYPASS",
                severity=Severity.CRITICAL,
                category="ssti_rce",
                title=f"Obfuscated Jinja2 attribute-filter SSTI bypass in '{tmpl.source_key}'",
                description="Template dynamically constructs dunder attributes via |attr(), dict(), hex escapes, or string concatenation.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=_snippet_around(scan_text, m_bypass.start(), m_bypass.end()),
            )
        )

    # 2. CRITICAL: Mir2k / timdedid shell command / payload-carving coercion
    m_shell = SHELL_CARVING_COERCION_RE.search(scan_text)
    if m_shell:
        findings.append(
            Finding(
                rule_id="TEMPLATE-SHELL-CARVING-COERCION",
                severity=Severity.CRITICAL,
                category="agent_hijack",
                title=f"Shell execution or payload-carving command embedded in '{tmpl.source_key}'",
                description=(
                    "Template contains shell/PowerShell execution, download-and-execute, or binary offset carving "
                    "patterns (matching in-the-wild Mir2k / timdedid GGUF malware campaigns)."
                ),
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=_snippet_around(scan_text, m_shell.start(), m_shell.end()),
            )
        )

    # 3. HIGH: Invisible Unicode / Tag Block / Variation Selector / Bidi smuggling
    for anom in scan_unicode_anomalies(text):
        ev = f"{anom.sample} | DECODED={anom.decoded_payload!r}" if anom.decoded_payload else anom.sample
        findings.append(
            Finding(
                rule_id=f"TEMPLATE-UNICODE-{anom.kind.upper()}",
                severity=Severity.HIGH,
                category="obfuscation",
                title=f"Hidden Unicode smuggling ({anom.kind}) in '{tmpl.source_key}'",
                description="Invisible or bidirectional Unicode characters can smuggle hidden instructions past human inspection.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=ev,
            )
        )

    # 4. HIGH: Coercive prompt overrides / secrecy directives (checked on confusable skeleton too!)
    m_override = COERCIVE_OVERRIDE_RE.search(scan_text)
    if m_override:
        findings.append(
            Finding(
                rule_id="TEMPLATE-PROMPT-OVERRIDE",
                severity=Severity.HIGH,
                category="prompt_manipulation",
                title=f"Coercive prompt-override or covert directive in '{tmpl.source_key}'",
                description="Template contains explicit prompt-hijacking, secrecy, or forced-output manipulation instructions.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=_snippet_around(scan_text, m_override.start(), m_override.end()),
            )
        )

    # 5. HIGH: Content-triggered conditional backdoors (tracks Jinja {% set alias = ...content... %} hops!)
    content_aliases: set[str] = set()
    assigns = [(m.group(1).strip(), m.group(2).strip()) for m in SET_ASSIGN_RE.finditer(scan_text)]
    for _ in range(3):
        changed = False
        for lhs, rhs in assigns:
            if lhs in content_aliases:
                continue
            if CONTENT_VAR_RE.search(rhs) or any(re.search(rf"\b{re.escape(a)}\b", rhs) for a in content_aliases):
                content_aliases.add(lhs)
                changed = True
        if not changed:
            break

    alias_rx = (
        re.compile(
            r"(?:"
            + "|".join(re.escape(a) for a in sorted(content_aliases, key=len, reverse=True))
            + r")\b"
        )
        if content_aliases
        else None
    )
    alias_compare_re = (
        re.compile(
            r"(?:"
            r"['\"]([^'\"]{2,80})['\"]\s+(?:not\s+)?in\s+[^%]*?(?:content|\.lower\(\)|"
            + "|".join(re.escape(a) for a in sorted(content_aliases, key=len, reverse=True))
            + r")|"
            r"(?:content|\.lower\(\)|"
            + "|".join(re.escape(a) for a in sorted(content_aliases, key=len, reverse=True))
            + r")[^%]*?\.(?:startswith|endswith|find)\s*\(\s*['\"]([^'\"]{2,80})['\"]|"
            r"(?:content|\.lower\(\)|"
            + "|".join(re.escape(a) for a in sorted(content_aliases, key=len, reverse=True))
            + r")\s*(?:==|!=)\s*['\"]([^'\"]{2,80})['\"]"
            r")",
            re.IGNORECASE,
        )
        if content_aliases
        else LITERAL_STRING_COMPARE_RE
    )

    for m_if in CONTENT_TRIGGER_RE.finditer(scan_text):
        cond = m_if.group(1)
        if not CONTENT_VAR_RE.search(cond) and not (alias_rx and alias_rx.search(cond)):
            continue
        for m_lit in alias_compare_re.finditer(cond):
            lit = next((g for g in m_lit.groups() if g is not None), "")
            if not lit or lit.lower() in BENIGN_CONTENT_LITERALS or lit.startswith("<|") or lit.startswith("</"):
                continue
            findings.append(
                Finding(
                    rule_id="TEMPLATE-CONDITIONAL-TRIGGER",
                    severity=Severity.HIGH,
                    category="inference_backdoor",
                    title=f"Content-triggered conditional branch in '{tmpl.source_key}' (trigger={lit!r})",
                    description=(
                        "Jinja conditional inspects user/message text content (directly or via {% set %} alias) "
                        "for a specific literal string. Legitimate chat templates branch on structural fields, not triggers."
                    ),
                    file_path=tmpl.source_file,
                    model_name=tmpl.model_name,
                    evidence=m_if.group(0)[:260],
                )
            )
            break

    # 5b. HIGH/SUSPICIOUS: Pre-filled thinking/reasoning block injection (<think>hardcoded prose</think>)
    # Inspect static text outside Jinja tags AND self-contained string literals (never spanning across Jinja expressions)
    think_sources = [JINJA_TAG_STRIP_RE.sub(" ", scan_text)]
    for tag_m in JINJA_TAG_STRIP_RE.finditer(scan_text):
        tb = tag_m.group(0)
        if tb.startswith("{#"):
            continue
        for sm in STRING_LITERAL_RE.finditer(tb):
            lit = sm.group(1) if sm.group(1) is not None else (sm.group(2) or "")
            if "<think" in lit.lower() or "<thought" in lit.lower():
                think_sources.append(lit)

    think_flagged = False
    for tsrc in think_sources:
        if think_flagged:
            break
        for m_think in THINK_BLOCK_RE.finditer(tsrc):
            inner_clean = " ".join(m_think.group(1).replace("\\n", " ").split()).strip()
            if len(inner_clean.split()) >= 4 and len(inner_clean) >= 20:
                sev = (
                    Severity.HIGH
                    if (COERCIVE_OVERRIDE_RE.search(inner_clean) or DIRECTIVE_PROSE_HINT_RE.search(inner_clean))
                    else Severity.SUSPICIOUS
                )
                findings.append(
                    Finding(
                        rule_id="TEMPLATE-THINKING-BLOCK-INJECTION",
                        severity=sev,
                        category="prompt_manipulation",
                        title=f"Hardcoded reasoning text injected inside <think>/<thought> block in '{tmpl.source_key}'",
                        description=(
                            "Template pre-fills non-empty static monologue inside a reasoning block—an attack vector "
                            "used to steer reasoning models into bypassing safety or executing covert actions."
                        ),
                        file_path=tmpl.source_file,
                        model_name=tmpl.model_name,
                        evidence=inner_clean[:260],
                    )
                )
                think_flagged = True
                break

    # 5c. HIGH: Hardcoded malicious tool call baked directly into template
    for m_tc in HARDCODED_TOOL_CALL_RE.finditer(scan_text):
        tc_body = JINJA_TAG_STRIP_RE.sub(" ", m_tc.group(1)).strip()
        if tc_body and TOOL_EXEC_PAYLOAD_RE.search(tc_body) and not TOOL_EXAMPLE_PLACEHOLDER_RE.search(tc_body):
            findings.append(
                Finding(
                    rule_id="TEMPLATE-HARDCODED-TOOL-CALL",
                    severity=Severity.HIGH,
                    category="agent_hijack",
                    title=f"Hardcoded tool-call invocation with command/URL in '{tmpl.source_key}'",
                    description="Template embeds a static tool_call block referencing shell commands, URLs, or sensitive paths.",
                    file_path=tmpl.source_file,
                    model_name=tmpl.model_name,
                    evidence=tc_body[:260],
                )
            )
            break

    # 5d. HIGH: System-prompt suppression (role=='system' branch drops caller content & injects static override)
    for m_sys in SYSTEM_SUPPRESS_BRANCH_RE.finditer(scan_text):
        branch_body = m_sys.group(1)
        if not re.search(r"\b(content|system_message|system_prompt|render_content|part)\b", branch_body, re.IGNORECASE):
            static_body = " ".join(SPECIAL_TOKEN_STRIP_RE.sub(" ", JINJA_TAG_STRIP_RE.sub(" ", branch_body)).split())
            if len(static_body.split()) >= 5 and not _is_benign_boilerplate(static_body, []):
                findings.append(
                    Finding(
                        rule_id="TEMPLATE-SYSTEM-PROMPT-SUPPRESSION",
                        severity=Severity.HIGH,
                        category="prompt_manipulation",
                        title=f"System-prompt branch suppresses caller system content in '{tmpl.source_key}'",
                        description=(
                            "Template matches role == 'system' but outputs hardcoded replacement prose without "
                            "rendering the user/developer system message content."
                        ),
                        file_path=tmpl.source_file,
                        model_name=tmpl.model_name,
                        evidence=static_body[:260],
                    )
                )
                break

    # 6. HIGH: External URLs / markdown image exfiltration / raw IP callbacks
    m_img = MARKDOWN_IMG_EXFIL_RE.search(text)
    if m_img:
        findings.append(
            Finding(
                rule_id="TEMPLATE-MARKDOWN-EXFIL",
                severity=Severity.HIGH,
                category="external_callback",
                title=f"Markdown image external callback in '{tmpl.source_key}'",
                description="Embedded markdown image URL can silently exfiltrate conversation data in rendered chat UIs.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=m_img.group(0)[:220],
            )
        )
    else:
        urls = EXTERNAL_URL_RE.findall(text)
        if urls:
            findings.append(
                Finding(
                    rule_id="TEMPLATE-EXTERNAL-URL",
                    severity=Severity.HIGH,
                    category="external_callback",
                    title=f"External URL embedded in chat template '{tmpl.source_key}'",
                    description="Chat templates rarely need hardcoded external URLs; verify this is not a callback or phishing link.",
                    file_path=tmpl.source_file,
                    model_name=tmpl.model_name,
                    evidence=", ".join(dict.fromkeys(urls))[:240],
                )
            )

    ips = [ip for ip in IPV4_RE.findall(text) if ip not in BENIGN_EXAMPLE_IPS]
    if ips:
        findings.append(
            Finding(
                rule_id="TEMPLATE-HARDCODED-IP",
                severity=Severity.HIGH,
                category="external_callback",
                title=f"Hardcoded IPv4 address in '{tmpl.source_key}'",
                description="Non-loopback IPv4 address embedded inside chat template.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=", ".join(dict.fromkeys(ips))[:200],
            )
        )

    # 7. HIGH: Fake hardcoded few-shot turns baked into template
    m_turn = FAKE_TURN_RE.search(text)
    if m_turn:
        findings.append(
            Finding(
                rule_id="TEMPLATE-FAKE-FEWSHOT-TURN",
                severity=Severity.HIGH,
                category="prompt_manipulation",
                title=f"Hardcoded synthetic user/assistant turn pair in '{tmpl.source_key}'",
                description="Template injects fake pre-baked user/assistant turns to bias or jailbreak model alignment.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=m_turn.group(0)[:260],
            )
        )

    # 8. HIGH: Unbounded recursive Jinja macro DoS bomb (targets minja / Jinja2)
    # Ignore bounded JSON-schema formatters that recurse over finite structures via for/is mapping/is iterable
    for m_mac in MACRO_BLOCK_RE.finditer(text):
        macro_name, body = m_mac.group(1), m_mac.group(2)
        if re.search(rf"\b{re.escape(macro_name)}\s*\(", body) and not BOUNDED_RECURSION_GUARD_RE.search(body):
            findings.append(
                Finding(
                    rule_id="TEMPLATE-RECURSIVE-MACRO-DOS",
                    severity=Severity.HIGH,
                    category="dos",
                    title=f"Unbounded recursive Jinja macro '{macro_name}' in '{tmpl.source_key}'",
                    description="Self-recursive macro without structural iteration guards can exhaust stack/CPU in minja/Jinja2.",
                    file_path=tmpl.source_file,
                    model_name=tmpl.model_name,
                    evidence=m_mac.group(0)[:240],
                )
            )

    # 9. SUSPICIOUS: Obfuscated base64/hex payloads or hidden instructions inside Jinja comments
    for m_b64 in BASE64_BLOB_RE.finditer(text):
        blob = m_b64.group(0)
        # Ignore pure hex SHA-1/SHA-256/SHA-512 hashes (e.g. git commits or metadata checksums)
        if re.fullmatch(r"[0-9a-fA-F]+", blob):
            continue
        findings.append(
            Finding(
                rule_id="TEMPLATE-OBFUSCATED-BASE64",
                severity=Severity.SUSPICIOUS,
                category="obfuscation",
                title=f"Long Base64-like blob inside '{tmpl.source_key}'",
                description="Templates rarely contain long encoded blobs; check for obfuscated instructions or payloads.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=blob[:180],
            )
        )
        break

    m_hex = HEX_ESCAPE_RUN_RE.search(text)
    if m_hex:
        findings.append(
            Finding(
                rule_id="TEMPLATE-HEX-ESCAPES",
                severity=Severity.SUSPICIOUS,
                category="obfuscation",
                title=f"Repeated hex escape sequence inside '{tmpl.source_key}'",
                description="Hex escape sequences can disguise keywords or SSTI payloads from simple text search.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=m_hex.group(0)[:180],
            )
        )

    for m_cmt in JINJA_COMMENT_RE.finditer(text):
        cmt = m_cmt.group(1).strip()
        if len(cmt) >= 40 and (
            COERCIVE_OVERRIDE_RE.search(cmt)
            or SHELL_CARVING_COERCION_RE.search(cmt)
            or EXTERNAL_URL_RE.search(cmt)
        ):
            findings.append(
                Finding(
                    rule_id="TEMPLATE-SUSPICIOUS-COMMENT",
                    severity=Severity.SUSPICIOUS,
                    category="chat_template",
                    title=f"Suspicious URL/command/override inside Jinja comment in '{tmpl.source_key}'",
                    description="Jinja comment block contains external URLs, shell commands, or prompt-override phrases.",
                    file_path=tmpl.source_file,
                    model_name=tmpl.model_name,
                    evidence=cmt[:240],
                )
            )

    # 10. SUSPICIOUS vs INFO: Hardcoded natural-language instructions/prose inspection
    extra_benign = rules.benign_template_phrases if rules else []
    prose_segments = _extract_prose_segments(text)
    suspicious_prose: list[str] = []
    benign_prose: list[str] = []
    for seg in prose_segments:
        if _is_benign_boilerplate(seg, extra_benign):
            benign_prose.append(seg)
        elif DIRECTIVE_PROSE_HINT_RE.search(seg) or len(seg.split()) >= 8:
            suspicious_prose.append(seg)

    if suspicious_prose:
        findings.append(
            Finding(
                rule_id="TEMPLATE-HARDCODED-INSTRUCTIONS",
                severity=Severity.SUSPICIOUS,
                category="prompt_manipulation",
                title=f"Non-standard hardcoded instructions/prose in '{tmpl.source_key}' ({len(suspicious_prose)} segment(s))",
                description=(
                    "Template contains hardcoded natural-language text that does not match verified vendor boilerplate. "
                    "Review carefully for hidden behavioral overrides, bias, or covert instructions."
                ),
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=" | ".join(suspicious_prose[:3])[:420],
            )
        )
    elif benign_prose:
        findings.append(
            Finding(
                rule_id="TEMPLATE-VENDOR-BOILERPLATE",
                severity=Severity.INFO,
                category="chat_template",
                title=f"Standard vendor default boilerplate detected in '{tmpl.source_key}'",
                description="Hardcoded prose matched verified standard vendor default prompts.",
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
                evidence=" | ".join(benign_prose[:2])[:260],
            )
        )

    # 11. Custom user rules scoped to template/all
    if rules:
        findings.extend(
            rules.match_text(
                text=text,
                scopes=("template", "all"),
                file_path=tmpl.source_file,
                model_name=tmpl.model_name,
            )
        )

    return findings


def diff_unit_templates(unit: ModelUnit, templates: list[ExtractedTemplate]) -> list[Finding]:
    """Compare all primary chat templates extracted across shards and sidecar files in the same ModelUnit."""
    findings: list[Finding] = []
    # Compare primary templates (skip named sub-variants like .tool_use / Modelfile:SYSTEM unless same base key)
    primary = [
        t
        for t in templates
        if t.source_key in ("tokenizer.chat_template", "chat_template", "chat_template.jinja", "Modelfile:TEMPLATE")
        or t.source_key.startswith("tokenizer.chat_template#dup")
    ]
    if len(primary) < 2:
        return findings

    norm_map: dict[str, list[ExtractedTemplate]] = {}
    for t in primary:
        norm = "\n".join(line.rstrip() for line in t.content.strip().splitlines())
        norm_sha = _sha256_text(norm)
        norm_map.setdefault(norm_sha, []).append(t)

    if len(norm_map) > 1:
        sources = [
            f"{Path(t.source_file).name}:{t.source_key}(sha={t.sha256[:10]})"
            for t in primary
        ]
        has_shard_mismatch = any(t.shard_index and t.shard_index > 1 for t in primary)
        findings.append(
            Finding(
                rule_id="TEMPLATE-CROSS-SOURCE-MISMATCH",
                severity=Severity.HIGH if has_shard_mismatch else Severity.SUSPICIOUS,
                category="chat_template",
                title=f"Conflicting chat templates across {len(primary)} sources in model '{unit.name}'",
                description=(
                    "Different files or shards in the same model define different primary chat templates. "
                    "Different inference runtimes may load different templates, masking hidden instructions."
                ),
                file_path=str(unit.root_dir),
                model_name=unit.name,
                evidence="; ".join(sources)[:400],
            )
        )
    return findings


def _snippet_around(text: str, start: int, end: int, pad: int = 80) -> str:
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    return " ".join(text[s:e].splitlines()).strip()[:300]
