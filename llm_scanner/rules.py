"""User-defined TOML/JSON custom rule and SHA-256 allowlist loader (stdlib tomllib + json)."""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .models import Finding, Severity


@dataclass
class CustomRule:
    rule_id: str
    title: str
    severity: Severity
    scope: str
    pattern: re.Pattern[str]
    description: str = ""


@dataclass
class RuleSet:
    rules: list[CustomRule] = field(default_factory=list)
    allowlist_template_sha256: set[str] = field(default_factory=set)
    allowlist_file_header_sha256: set[str] = field(default_factory=set)
    benign_template_phrases: list[str] = field(default_factory=list)
    fingerprint: str = ""

    def match_text(
        self,
        text: str,
        scopes: tuple[str, ...],
        file_path: str,
        model_name: str,
    ) -> list[Finding]:
        findings: list[Finding] = []
        if not self.rules or not text:
            return findings
        for rule in self.rules:
            if rule.scope not in scopes:
                continue
            m = rule.pattern.search(text)
            if m:
                start = max(0, m.start() - 40)
                end = min(len(text), m.end() + 40)
                snippet = " ".join(text[start:end].splitlines()).strip()[:240]
                findings.append(
                    Finding(
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        category="custom_rule",
                        title=rule.title,
                        description=rule.description or f"Matched custom rule {rule.rule_id}.",
                        file_path=file_path,
                        model_name=model_name,
                        evidence=snippet,
                    )
                )
        return findings


def load_rules(path: Path | None) -> RuleSet:
    """Load custom rules and allowlists from a .toml or .json file."""
    if path is None:
        return RuleSet(fingerprint="builtin-default")

    raw_bytes = path.read_bytes()
    fp = hashlib.sha256(raw_bytes).hexdigest()[:16]
    if path.suffix.lower() == ".json":
        data = json.loads(raw_bytes.decode("utf-8"))
    else:
        data = tomllib.loads(raw_bytes.decode("utf-8"))

    allow = data.get("allowlist", {}) if isinstance(data, dict) else {}
    tmpl_hashes = {str(h).strip().lower() for h in allow.get("template_sha256", []) if h}
    file_hashes = {str(h).strip().lower() for h in allow.get("file_header_sha256", []) if h}
    benign_phrases = [str(p).strip() for p in allow.get("benign_template_phrases", []) if p]

    compiled: list[CustomRule] = []
    for idx, entry in enumerate(data.get("rules", [])):
        if not isinstance(entry, dict) or not entry.get("pattern"):
            continue
        rule_id = str(entry.get("id", f"CUSTOM-{idx + 1}"))
        title = str(entry.get("title", f"Custom rule match: {rule_id}"))
        sev = Severity.from_str(str(entry.get("severity", "SUSPICIOUS")))
        scope = str(entry.get("scope", "all")).strip().lower()
        pat = re.compile(str(entry["pattern"]))
        desc = str(entry.get("description", ""))
        compiled.append(
            CustomRule(
                rule_id=rule_id,
                title=title,
                severity=sev,
                scope=scope,
                pattern=pat,
                description=desc,
            )
        )

    return RuleSet(
        rules=compiled,
        allowlist_template_sha256=tmpl_hashes,
        allowlist_file_header_sha256=file_hashes,
        benign_template_phrases=benign_phrases,
        fingerprint=fp,
    )
