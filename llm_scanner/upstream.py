"""Opt-in Hugging Face Hub upstream chat-template and config diffing (stdlib urllib)."""

from __future__ import annotations

import difflib
import json
import urllib.error
import urllib.request

from .models import ExtractedTemplate, Finding, ModelUnit, Severity


def _fetch_hf_raw(repo_id: str, filename: str, token: str = "", timeout: int = 20) -> str | None:
    url = f"https://huggingface.co/{repo_id}/raw/main/{filename}"
    headers = {"User-Agent": "llm-scanner/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return resp.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def _normalize_template(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def check_unit_against_upstream(
    unit: ModelUnit,
    local_templates: list[ExtractedTemplate],
    explicit_repo: str | None = None,
    hf_token: str = "",
) -> list[Finding]:
    """Compare local primary chat template against upstream Hugging Face repo when opted in."""
    findings: list[Finding] = []
    repo_id = explicit_repo or (unit.upstream_candidates[0] if unit.upstream_candidates else None)
    if not repo_id:
        findings.append(
            Finding(
                rule_id="UPSTREAM-REPO-UNKNOWN",
                severity=Severity.INFO,
                category="upstream_diff",
                title=f"Skipped upstream check for '{unit.name}' (no upstream HF repo ID found in metadata)",
                description="Pass --upstream org/repo to diff a specific model against Hugging Face Hub.",
                file_path=str(unit.root_dir),
                model_name=unit.name,
            )
        )
        return findings

    # Fetch upstream chat template (prefer chat_template.jinja, fallback to tokenizer_config.json)
    upstream_tmpl = _fetch_hf_raw(repo_id, "chat_template.jinja", token=hf_token)
    upstream_source = f"{repo_id}/chat_template.jinja"
    if not upstream_tmpl:
        tok_raw = _fetch_hf_raw(repo_id, "tokenizer_config.json", token=hf_token)
        if tok_raw:
            try:
                tok_data = json.loads(tok_raw)
                ct = tok_data.get("chat_template")
                if isinstance(ct, str) and ct.strip():
                    upstream_tmpl = ct
                    upstream_source = f"{repo_id}/tokenizer_config.json"
            except json.JSONDecodeError:
                pass

    if not upstream_tmpl:
        findings.append(
            Finding(
                rule_id="UPSTREAM-FETCH-UNAVAILABLE",
                severity=Severity.LOW,
                category="upstream_diff",
                title=f"Could not fetch upstream chat template from '{repo_id}'",
                description="Repo may be private/gated, offline, or have no chat_template file.",
                file_path=str(unit.root_dir),
                model_name=unit.name,
                evidence=repo_id,
            )
        )
        return findings

    norm_up = _normalize_template(upstream_tmpl)
    primary_local = [
        t
        for t in local_templates
        if t.source_key in ("tokenizer.chat_template", "chat_template", "chat_template.jinja")
    ]
    if not primary_local:
        return findings

    for tmpl in primary_local:
        norm_loc = _normalize_template(tmpl.content)
        if norm_loc == norm_up:
            findings.append(
                Finding(
                    rule_id="UPSTREAM-TEMPLATE-MATCH",
                    severity=Severity.INFO,
                    category="upstream_diff",
                    title=f"Local template '{tmpl.source_key}' matches upstream {upstream_source}",
                    description="Normalized template matches upstream repository verbatim.",
                    file_path=tmpl.source_file,
                    model_name=unit.name,
                    evidence=upstream_source,
                )
            )
        else:
            diff_lines = list(
                difflib.unified_diff(
                    norm_up.splitlines(),
                    norm_loc.splitlines(),
                    fromfile=upstream_source,
                    tofile=tmpl.source_key,
                    n=1,
                )
            )
            diff_preview = "\n".join(diff_lines[:18])[:500]
            findings.append(
                Finding(
                    rule_id="UPSTREAM-TEMPLATE-DIFF",
                    severity=Severity.SUSPICIOUS,
                    category="upstream_diff",
                    title=f"Local chat template differs from upstream '{upstream_source}'",
                    description=(
                        "Local chat template does not match the upstream Hugging Face repo. "
                        "Quantizers occasionally fix template bugs, so inspect the diff for unauthorized tampering."
                    ),
                    file_path=tmpl.source_file,
                    model_name=unit.name,
                    evidence=diff_preview,
                )
            )

    return findings
