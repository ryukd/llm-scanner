"""Terminal summary, JSON/Markdown report writers, template exporter, and opt-in quarantine."""

from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from .models import ExtractedTemplate, Finding, ScanReport, Severity

ANSI_COLORS = {
    Severity.CRITICAL: "\033[1;31m",  # Bold Red
    Severity.HIGH: "\033[31m",        # Red
    Severity.SUSPICIOUS: "\033[1;33m", # Bold Yellow
    Severity.LOW: "\033[36m",         # Cyan
    Severity.INFO: "\033[90m",        # Gray
}
ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_GREEN = "\033[1;32m"

SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(name: str, max_len: int = 90) -> str:
    cleaned = SAFE_NAME_RE.sub("_", name).strip("._")
    return (cleaned or "item")[:max_len]


def render_terminal_summary(
    report: ScanReport,
    stream: TextIO | None = None,
    min_severity: Severity = Severity.SUSPICIOUS,
    use_color: bool = True,
) -> None:
    out = stream or sys.stdout
    color = use_color and hasattr(out, "isatty") and out.isatty()

    def _c(text: str, code: str) -> str:
        return f"{code}{text}{ANSI_RESET}" if color else text

    counts = report.counts_by_severity()
    out.write("\n" + _c("=== LLM Security Scanner Report ===", ANSI_BOLD) + "\n")
    out.write(f"Target: {report.target}\n")
    out.write(
        f"Models: {report.models_scanned} | Files: {report.files_scanned} "
        f"(cached: {report.files_skipped_cached}) | Templates: {len(report.templates_extracted)} "
        f"| Time: {report.duration_seconds:.2f}s\n"
    )

    summary_parts = []
    for sev in (Severity.CRITICAL, Severity.HIGH, Severity.SUSPICIOUS, Severity.LOW, Severity.INFO):
        cnt = counts[sev.label]
        summary_parts.append(_c(f"{sev.label}={cnt}", ANSI_COLORS[sev]) if cnt > 0 else f"{sev.label}={cnt}")
    out.write("Findings: " + "  ".join(summary_parts) + "\n")

    visible = [f for f in report.findings if f.severity >= min_severity]
    visible.sort(key=lambda f: (-int(f.severity), f.model_name, f.file_path, f.rule_id))

    if not visible:
        out.write(_c(f"\n[OK] No findings at or above {min_severity.label}.\n", ANSI_GREEN))
    else:
        out.write(f"\n--- Findings (>= {min_severity.label}): {len(visible)} ---\n")
        current_model: str | None = None
        for f in visible:
            if f.model_name != current_model:
                current_model = f.model_name
                out.write("\n" + _c(f"[{current_model or 'root'}]", ANSI_BOLD) + "\n")
            tag = _c(f"[{f.severity.label}]", ANSI_COLORS[f.severity])
            out.write(f"  {tag} {f.rule_id}: {f.title}\n")
            out.write(f"      File: {f.file_path}\n")
            if f.evidence:
                ev_clean = " ".join(f.evidence.splitlines())[:240]
                out.write(f"      Evidence: {ev_clean}\n")

    if report.errors:
        out.write(f"\nErrors ({len(report.errors)}):\n")
        for err in report.errors[:10]:
            out.write(f"  - {err}\n")

    out.write(f"\nExit code: {report.exit_code()}\n")


def write_json_report(report: ScanReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_markdown_report(report: ScanReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = report.counts_by_severity()
    lines = [
        "# LLM Security Scan Report",
        "",
        f"- **Target:** `{report.target}`",
        f"- **Started:** `{report.started_at}`",
        f"- **Duration:** `{report.duration_seconds:.2f}s`",
        f"- **Models Scanned:** `{report.models_scanned}`",
        f"- **Files Scanned:** `{report.files_scanned}` (cached: `{report.files_skipped_cached}`)",
        f"- **Chat Templates Extracted:** `{len(report.templates_extracted)}`",
        f"- **Exit Code:** `{report.exit_code()}`",
        "",
        "## Severity Summary",
        "",
        "| CRITICAL | HIGH | SUSPICIOUS | LOW | INFO |",
        "| :---: | :---: | :---: | :---: | :---: |",
        f"| {counts['CRITICAL']} | {counts['HIGH']} | {counts['SUSPICIOUS']} | {counts['LOW']} | {counts['INFO']} |",
        "",
    ]

    sorted_findings = sorted(
        report.findings, key=lambda f: (-int(f.severity), f.model_name, f.file_path, f.rule_id)
    )
    if sorted_findings:
        lines.append("## Findings")
        lines.append("")
        for f in sorted_findings:
            lines.append(f"### [{f.severity.label}] `{f.rule_id}` — {f.title}")
            lines.append(f"- **Model:** `{f.model_name}`")
            lines.append(f"- **Category:** `{f.category}`")
            lines.append(f"- **File:** `{f.file_path}`" + (f" (line {f.line})" if f.line else ""))
            lines.append(f"- **Details:** {f.description}")
            if f.evidence:
                ev = f.evidence.replace("```", "` ` `")
                lines.append("- **Evidence:**")
                lines.append("```text")
                lines.append(ev[:800])
                lines.append("```")
            lines.append("")
    else:
        lines.append("## Findings")
        lines.append("")
        lines.append("No findings reported.")
        lines.append("")

    if report.templates_extracted:
        lines.append("## Extracted Chat Templates Inventory")
        lines.append("")
        lines.append("| Model | Source File | Key | Shard | SHA-256 (prefix) | Length |")
        lines.append("| :--- | :--- | :--- | :---: | :--- | ---: |")
        for t in report.templates_extracted:
            shard_lbl = f"{t.shard_index}/{t.shard_count or '?'}" if t.shard_index else "-"
            lines.append(
                f"| `{t.model_name}` | `{Path(t.source_file).name}` | `{t.source_key}` "
                f"| {shard_lbl} | `{t.sha256[:12]}` | {len(t.content)} |"
            )
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def dump_extracted_templates(templates: list[ExtractedTemplate], out_dir: Path) -> list[Path]:
    """Write every extracted chat template to out_dir/templates/<model>/ for human inspection/diffing."""
    written: list[Path] = []
    if not templates:
        return written
    base = out_dir / "templates"
    base.mkdir(parents=True, exist_ok=True)
    used_paths: set[Path] = set()

    for idx, t in enumerate(templates):
        model_dir = base / _safe_filename(t.model_name or "root", max_len=80)
        model_dir.mkdir(parents=True, exist_ok=True)
        src_name = _safe_filename(Path(t.source_file).name, max_len=50)
        key_name = _safe_filename(t.source_key, max_len=50)
        ext = ".jinja" if t.format_hint == "jinja" else ".txt"
        stem = src_name if src_name == key_name else f"{src_name}__{key_name}"
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
        dest = model_dir / f"{stem}{ext}"
        if dest in used_paths:
            dest = model_dir / f"{stem}_{idx}{ext}"
        used_paths.add(dest)

        header = (
            f"{{# llm-scanner extracted template\n"
            f"   model: {t.model_name}\n"
            f"   source_file: {t.source_file}\n"
            f"   source_key: {t.source_key}\n"
            f"   shard: {t.shard_index}/{t.shard_count}\n"
            f"   sha256: {t.sha256}\n"
            f"#}}\n"
            if ext == ".jinja"
            else f"# source_file: {t.source_file}\n# source_key: {t.source_key}\n# sha256: {t.sha256}\n\n"
        )
        dest.write_text(header + t.content, encoding="utf-8")
        written.append(dest)
    return written


def quarantine_flagged_files(
    findings: list[Finding],
    quarantine_dir: Path,
    min_severity: Severity = Severity.CRITICAL,
) -> Path | None:
    """Opt-in: move flagged files (>= min_severity) to quarantine_dir with a JSON restore manifest."""
    targets: dict[Path, list[Finding]] = {}
    for f in findings:
        if f.severity < min_severity:
            continue
        # Strip archive member suffixes like `model.pt::data.pkl`
        raw_path = f.file_path.split("::", 1)[0]
        p = Path(raw_path)
        if p.exists() and p.is_file():
            targets.setdefault(p.resolve(), []).append(f)

    if not targets:
        return None

    quarantine_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = quarantine_dir / "quarantine_manifest.json"
    manifest: list[dict[str, object]] = []
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                manifest = loaded
        except (OSError, json.JSONDecodeError):
            pass

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for idx, (src, flist) in enumerate(sorted(targets.items())):
        dest_name = f"{ts}_{idx:03d}_{_safe_filename(src.name, 100)}"
        dest = quarantine_dir / dest_name
        shutil.move(str(src), str(dest))
        manifest.append(
            {
                "timestamp": ts,
                "original_path": str(src),
                "quarantined_path": str(dest.resolve()),
                "rule_ids": sorted({f.rule_id for f in flist}),
                "max_severity": max(f.severity for f in flist).label,
            }
        )

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path
