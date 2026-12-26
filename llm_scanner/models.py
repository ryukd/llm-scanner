"""Core data structures and severity ordering for llm_scanner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any


class Severity(IntEnum):
    INFO = 10
    LOW = 20
    SUSPICIOUS = 30
    HIGH = 40
    CRITICAL = 50

    @classmethod
    def from_str(cls, value: str) -> "Severity":
        normalized = value.strip().upper()
        if normalized == "MEDIUM":
            return cls.SUSPICIOUS
        try:
            return cls[normalized]
        except KeyError as exc:
            raise ValueError(f"Unknown severity: {value!r}") from exc

    @property
    def label(self) -> str:
        return self.name


@dataclass
class Finding:
    rule_id: str
    severity: Severity
    category: str
    title: str
    description: str
    file_path: str
    model_name: str = ""
    evidence: str = ""
    line: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.label
        return data


@dataclass
class ExtractedTemplate:
    model_name: str
    source_file: str
    source_key: str
    content: str
    sha256: str
    shard_index: int | None = None
    shard_count: int | None = None
    format_hint: str = "jinja"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "source_file": self.source_file,
            "source_key": self.source_key,
            "sha256": self.sha256,
            "length": len(self.content),
            "shard_index": self.shard_index,
            "shard_count": self.shard_count,
            "format_hint": self.format_hint,
            "preview": self.content[:300],
        }


@dataclass
class FileInfo:
    path: Path
    size: int
    mtime_ns: int
    detected_type: str
    magic_hex: str = ""
    is_symlink: bool = False
    symlink_target: str | None = None
    symlink_escapes: bool = False
    header_sha256: str = ""
    shard_index: int | None = None
    shard_count: int | None = None


@dataclass
class ModelUnit:
    name: str
    root_dir: Path
    layout_type: str
    files: list[FileInfo] = field(default_factory=list)
    upstream_candidates: list[str] = field(default_factory=list)


@dataclass
class ScanReport:
    target: str
    started_at: str
    finished_at: str
    duration_seconds: float
    models_scanned: int
    files_scanned: int
    files_skipped_cached: int
    templates_extracted: list[ExtractedTemplate] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    options: dict[str, Any] = field(default_factory=dict)
    model_inventory: list[dict[str, Any]] = field(default_factory=list)

    def counts_by_severity(self) -> dict[str, int]:
        counts = {sev.label: 0 for sev in reversed(Severity)}
        for finding in self.findings:
            counts[finding.severity.label] += 1
        return counts

    def max_severity(self) -> Severity | None:
        if not self.findings:
            return None
        return max(f.severity for f in self.findings)

    def exit_code(self) -> int:
        max_sev = self.max_severity()
        if max_sev is None:
            return 3 if self.errors else 0
        if max_sev >= Severity.HIGH:
            return 2
        if max_sev >= Severity.SUSPICIOUS:
            return 1
        return 3 if self.errors else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": round(self.duration_seconds, 3),
            "models_scanned": self.models_scanned,
            "files_scanned": self.files_scanned,
            "files_skipped_cached": self.files_skipped_cached,
            "severity_counts": self.counts_by_severity(),
            "exit_code": self.exit_code(),
            "options": self.options,
            "model_inventory": self.model_inventory,
            "templates_extracted": [t.to_dict() for t in self.templates_extracted],
            "findings": [f.to_dict() for f in self.findings],
            "errors": self.errors,
        }
