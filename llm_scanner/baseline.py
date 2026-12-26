"""Fast incremental baseline cache keyed by model files' size, mtime, and header hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import ExtractedTemplate, Finding, ModelUnit, Severity

CACHE_SCHEMA_VERSION = 1


def compute_unit_signature(unit: ModelUnit, rules_fingerprint: str, scan_weights: bool) -> str:
    h = hashlib.sha256()
    h.update(f"v{CACHE_SCHEMA_VERSION}|rules={rules_fingerprint}|weights={int(scan_weights)}".encode("utf-8"))
    for fi in sorted(unit.files, key=lambda f: str(f.path)):
        h.update(f"|{fi.path.name}:{fi.size}:{fi.mtime_ns}:{fi.header_sha256}".encode("utf-8"))
    return h.hexdigest()


class BaselineCache:
    def __init__(self, cache_path: Path | None) -> None:
        self.path = cache_path
        self._data: dict[str, Any] = {"version": CACHE_SCHEMA_VERSION, "models": {}}
        if cache_path and cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == CACHE_SCHEMA_VERSION:
                    self._data = loaded
            except (OSError, json.JSONDecodeError):
                pass

    def lookup(
        self,
        unit: ModelUnit,
        signature: str,
    ) -> tuple[list[Finding], list[ExtractedTemplate]] | None:
        entry = self._data.get("models", {}).get(str(unit.root_dir / unit.name))
        if not isinstance(entry, dict) or entry.get("signature") != signature:
            return None
        # Only return cached results for models that were clean/low/info OR preserve their cached findings verbatim
        findings: list[Finding] = []
        for fdict in entry.get("findings", []):
            findings.append(
                Finding(
                    rule_id=fdict["rule_id"],
                    severity=Severity.from_str(fdict["severity"]),
                    category=fdict["category"],
                    title=fdict["title"],
                    description=fdict["description"],
                    file_path=fdict["file_path"],
                    model_name=fdict.get("model_name", unit.name),
                    evidence=fdict.get("evidence", ""),
                    line=fdict.get("line"),
                    metadata=fdict.get("metadata", {}),
                )
            )
        templates: list[ExtractedTemplate] = []
        for tdict in entry.get("templates", []):
            templates.append(
                ExtractedTemplate(
                    model_name=tdict.get("model_name", unit.name),
                    source_file=tdict["source_file"],
                    source_key=tdict["source_key"],
                    content=tdict["content"],
                    sha256=tdict["sha256"],
                    shard_index=tdict.get("shard_index"),
                    shard_count=tdict.get("shard_count"),
                    format_hint=tdict.get("format_hint", "jinja"),
                )
            )
        return findings, templates

    def store(
        self,
        unit: ModelUnit,
        signature: str,
        findings: list[Finding],
        templates: list[ExtractedTemplate],
    ) -> None:
        key = str(unit.root_dir / unit.name)
        self._data.setdefault("models", {})[key] = {
            "signature": signature,
            "findings": [f.to_dict() for f in findings],
            "templates": [
                {
                    "model_name": t.model_name,
                    "source_file": t.source_file,
                    "source_key": t.source_key,
                    "content": t.content,
                    "sha256": t.sha256,
                    "shard_index": t.shard_index,
                    "shard_count": t.shard_count,
                    "format_hint": t.format_hint,
                }
                for t in templates
            ],
        }

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8")
