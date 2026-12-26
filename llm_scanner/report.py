"""Terminal summary, JSON, Markdown, SARIF 2.1.0, CycloneDX 1.5 ML-BOM, HTML dashboard, template dump, and quarantine."""

from __future__ import annotations

import hashlib
import html
import json
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from . import __version__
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
    out.write("\n" + _c(f"=== LLM Security Scanner v{__version__} Report ===", ANSI_BOLD) + "\n")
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
        f"# LLM Security Scan Report (v{__version__})",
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


def _sarif_level(sev: Severity) -> str:
    if sev >= Severity.HIGH:
        return "error"
    if sev == Severity.SUSPICIOUS:
        return "warning"
    return "note"


def _sarif_security_score(sev: Severity) -> str:
    return {
        Severity.CRITICAL: "9.5",
        Severity.HIGH: "7.8",
        Severity.SUSPICIOUS: "5.0",
        Severity.LOW: "2.5",
        Severity.INFO: "0.0",
    }[sev]


def _relative_uri(file_path: str, target_root: Path) -> str:
    raw = file_path.split("::", 1)[0]
    try:
        rel = Path(raw).resolve().relative_to(target_root.resolve())
        return rel.as_posix()
    except (ValueError, OSError):
        return raw.replace("\\", "/")


def write_sarif_report(report: ScanReport, path: Path) -> Path:
    """Write OASIS SARIF 2.1.0 report compatible with GitHub Code Scanning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    target_root = Path(report.target)
    if target_root.is_file():
        target_root = target_root.parent

    rules_index: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in report.findings:
        if f.rule_id not in rules_index:
            rules_index[f.rule_id] = {
                "id": f.rule_id,
                "name": f.rule_id.replace("-", "_"),
                "shortDescription": {"text": f.title[:160]},
                "fullDescription": {"text": f.description[:600]},
                "defaultConfiguration": {"level": _sarif_level(f.severity)},
                "properties": {
                    "category": f.category,
                    "security-severity": _sarif_security_score(f.severity),
                    "tags": ["security", "ai-ml", f.category],
                },
            }

        uri = _relative_uri(f.file_path, target_root)
        fp = hashlib.sha256(
            f"{f.rule_id}|{uri}|{f.line or 0}|{f.evidence[:120]}".encode("utf-8", errors="replace")
        ).hexdigest()[:32]

        phys_loc: dict[str, Any] = {"artifactLocation": {"uri": uri}}
        if f.line and f.line > 0:
            phys_loc["region"] = {"startLine": f.line}

        msg_text = f"{f.title}. {f.description}"
        if f.evidence:
            msg_text += f" | Evidence: {f.evidence[:300]}"

        results.append(
            {
                "ruleId": f.rule_id,
                "level": _sarif_level(f.severity),
                "message": {"text": msg_text},
                "locations": [{"physicalLocation": phys_loc}],
                "partialFingerprints": {"primaryLocationLineHash": fp},
                "properties": {
                    "model_name": f.model_name,
                    "llm_scanner_severity": f.severity.label,
                },
            }
        )

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "llm-scanner",
                        "version": __version__,
                        "informationUri": "https://github.com/ryukd/llm-scanner",
                        "rules": list(rules_index.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    path.write_text(json.dumps(sarif_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_cyclonedx_sbom(report: ScanReport, path: Path) -> Path:
    """Write OWASP CycloneDX 1.5 AI/ML Bill of Materials (ML-BOM) JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    components: list[dict[str, Any]] = []

    for idx, m in enumerate(report.model_inventory):
        name = str(m.get("name", f"model-{idx}"))
        layout = str(m.get("layout_type", "unknown"))
        upstreams = m.get("upstream_candidates", [])
        props = [
            {"name": "llm-scanner:layout", "value": layout},
            {"name": "llm-scanner:file-count", "value": str(m.get("file_count", 0))},
            {"name": "llm-scanner:total-bytes", "value": str(m.get("total_bytes", 0))},
            {"name": "llm-scanner:max-severity", "value": str(m.get("max_severity", "CLEAN"))},
            {"name": "llm-scanner:signature-present", "value": str(bool(m.get("signature_present", False))).lower()},
        ]
        for th in m.get("template_sha256s", [])[:5]:
            props.append({"name": "llm-scanner:chat-template-sha256", "value": str(th)})

        comp: dict[str, Any] = {
            "type": "machine-learning-model",
            "bom-ref": f"model-{idx}-{_safe_filename(name, 40)}",
            "name": name,
            "version": "local",
            "properties": props,
        }
        if upstreams:
            comp["purl"] = f"pkg:huggingface/{upstreams[0]}"
        if m.get("primary_header_sha256"):
            comp["hashes"] = [{"alg": "SHA-256", "content": str(m["primary_header_sha256"])}]
        components.append(comp)

    bom = {
        "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": report.finished_at,
            "tools": [
                {
                    "vendor": "llm-scanner",
                    "name": "llm-scanner",
                    "version": __version__,
                }
            ],
            "component": {
                "type": "application",
                "name": Path(report.target).name or "model-library",
                "description": f"Scanned model library target: {report.target}",
            },
        },
        "components": components,
    }
    path.write_text(json.dumps(bom, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_html_report(report: ScanReport, path: Path) -> Path:
    """Write a self-contained, zero-CDN, XSS-safe interactive dark-mode HTML security report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = report.counts_by_severity()
    sorted_findings = sorted(
        report.findings, key=lambda f: (-int(f.severity), f.model_name, f.file_path, f.rule_id)
    )

    finding_cards: list[str] = []
    for f in sorted_findings:
        sev_cls = f.severity.label.lower()
        ev_block = (
            f'<pre class="ev">{html.escape(f.evidence[:1200])}</pre>' if f.evidence else ""
        )
        line_info = f" (line {f.line})" if f.line else ""
        search_blob = html.escape(
            f"{f.severity.label} {f.rule_id} {f.model_name} {f.category} {f.title} {f.file_path} {f.evidence}".lower()
        )
        finding_cards.append(
            f'<article class="card sev-{sev_cls}" data-sev="{f.severity.label}" data-search="{search_blob}">'
            f'<div class="card-head">'
            f'<span class="badge b-{sev_cls}">{f.severity.label}</span>'
            f'<code class="rule">{html.escape(f.rule_id)}</code>'
            f'<span class="title">{html.escape(f.title)}</span>'
            f"</div>"
            f'<div class="meta">Model: <b>{html.escape(f.model_name)}</b> &middot; '
            f'Category: <code>{html.escape(f.category)}</code> &middot; '
            f'File: <code>{html.escape(f.file_path)}{line_info}</code></div>'
            f'<p class="desc">{html.escape(f.description)}</p>'
            f"{ev_block}"
            f"</article>"
        )

    tmpl_blocks: list[str] = []
    for idx, t in enumerate(report.templates_extracted):
        shard = f"{t.shard_index}/{t.shard_count or '?'}" if t.shard_index else "-"
        tmpl_blocks.append(
            f"<details class='tmpl-box'>"
            f"<summary><b>{html.escape(t.model_name)}</b> &mdash; "
            f"<code>{html.escape(Path(t.source_file).name)} :: {html.escape(t.source_key)}</code> "
            f"(shard: {html.escape(shard)}, sha256: <code>{t.sha256[:12]}</code>, {len(t.content):,} chars)</summary>"
            f"<pre class='tmpl-code' id='tmpl-{idx}'>{html.escape(t.content)}</pre>"
            f"</details>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM Scanner Report — {html.escape(Path(report.target).name)}</title>
<style>
  :root {{ --bg:#0d1117; --panel:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  .wrap {{ max-width:1200px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(130px,1fr)); gap:10px; margin-bottom:18px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .kpi .num {{ font-size:24px; font-weight:700; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); text-transform:uppercase; }}
  .c-critical {{ color:#ff6b6b; }} .c-high {{ color:#ff8787; }} .c-suspicious {{ color:#ffd43b; }} .c-low {{ color:#66d9e8; }} .c-info {{ color:#8b949e; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:16px; }}
  .btn {{ background:var(--panel); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-weight:600; }}
  .btn.active {{ border-color:#58a6ff; background:#1f2937; }}
  input[type=search] {{ flex:1; min-width:220px; background:var(--panel); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:7px 12px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-left:4px solid var(--border); border-radius:8px; padding:12px 14px; margin-bottom:10px; }}
  .sev-critical {{ border-left-color:#ff4d4f; }} .sev-high {{ border-left-color:#fa5252; }} .sev-suspicious {{ border-left-color:#fab005; }} .sev-low {{ border-left-color:#22b8cf; }}
  .card-head {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }}
  .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:4px; }}
  .b-critical {{ background:#5c1116; color:#ff8787; }} .b-high {{ background:#4a151b; color:#ffa8a8; }}
  .b-suspicious {{ background:#4d3800; color:#ffd43b; }} .b-low {{ background:#0b3948; color:#66d9e8; }} .b-info {{ background:#21262d; color:#8b949e; }}
  .rule {{ background:#0d1117; padding:2px 6px; border-radius:4px; color:#79c0ff; }}
  .title {{ font-weight:600; }}
  .meta {{ font-size:12px; color:var(--muted); margin-bottom:6px; word-break:break-all; }}
  .desc {{ margin:4px 0 8px; }}
  pre.ev, pre.tmpl-code {{ background:#010409; border:1px solid var(--border); border-radius:6px; padding:10px; overflow:auto; max-height:360px; font-size:12px; white-space:pre-wrap; word-break:break-word; }}
  .tmpl-box {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 12px; margin-bottom:8px; }}
  summary {{ cursor:pointer; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>LLM Security Scanner v{html.escape(__version__)}</h1>
  <div class="sub">Target: <code>{html.escape(report.target)}</code> &middot; Scanned {report.models_scanned} model(s), {report.files_scanned} file(s) ({report.files_skipped_cached} cached), {len(report.templates_extracted)} template(s) in {report.duration_seconds:.2f}s &middot; Exit code: <b>{report.exit_code()}</b></div>
  <div class="kpis">
    <div class="kpi"><div class="num c-critical">{counts['CRITICAL']}</div><div class="lbl">Critical</div></div>
    <div class="kpi"><div class="num c-high">{counts['HIGH']}</div><div class="lbl">High</div></div>
    <div class="kpi"><div class="num c-suspicious">{counts['SUSPICIOUS']}</div><div class="lbl">Suspicious</div></div>
    <div class="kpi"><div class="num c-low">{counts['LOW']}</div><div class="lbl">Low</div></div>
    <div class="kpi"><div class="num c-info">{counts['INFO']}</div><div class="lbl">Info</div></div>
  </div>
  <h2>Findings ({len(sorted_findings)})</h2>
  <div class="controls">
    <button class="btn active" data-filter="ALL">All</button>
    <button class="btn" data-filter="CRITICAL">Critical</button>
    <button class="btn" data-filter="HIGH">High</button>
    <button class="btn" data-filter="SUSPICIOUS">Suspicious</button>
    <button class="btn" data-filter="LOW">Low</button>
    <button class="btn" data-filter="INFO">Info</button>
    <input id="q" type="search" placeholder="Filter by rule ID, model, file, or evidence...">
  </div>
  <section id="findings">
    {''.join(finding_cards) if finding_cards else '<p class="sub">No findings reported.</p>'}
  </section>
  <h2>Extracted Chat Templates ({len(report.templates_extracted)})</h2>
  <section>
    {''.join(tmpl_blocks) if tmpl_blocks else '<p class="sub">No chat templates extracted.</p>'}
  </section>
</div>
<script>
(() => {{
  let activeSev = 'ALL';
  const cards = [...document.querySelectorAll('#findings .card')];
  const q = document.getElementById('q');
  function apply() {{
    const term = (q.value || '').trim().toLowerCase();
    for (const c of cards) {{
      const okSev = activeSev === 'ALL' || c.dataset.sev === activeSev;
      const okTerm = !term || c.dataset.search.includes(term);
      c.style.display = (okSev && okTerm) ? '' : 'none';
    }}
  }}
  for (const b of document.querySelectorAll('.btn[data-filter]')) {{
    b.addEventListener('click', () => {{
      document.querySelectorAll('.btn[data-filter]').forEach(x => x.classList.remove('active'));
      b.classList.add('active');
      activeSev = b.dataset.filter;
      apply();
    }});
  }}
  q.addEventListener('input', apply);
}})();
</script>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")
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
