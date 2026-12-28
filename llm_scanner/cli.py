"""CLI, inspect utility, and scan orchestrator for llm-scanner."""

from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .baseline import BaselineCache, compute_unit_signature
from .discovery import discover_models, inspect_file
from .llm_review import review_template_with_llm
from .models import ExtractedTemplate, Finding, ModelUnit, ScanReport, Severity
from .report import (
    dump_extracted_templates,
    quarantine_flagged_files,
    render_terminal_summary,
    write_cyclonedx_sbom,
    write_html_report,
    write_json_report,
    write_markdown_report,
    write_sarif_report,
)
from .rules import RuleSet, load_rules
from .scanners.chat_template import analyze_template, diff_unit_templates, extract_non_gguf_templates
from .scanners.gguf import GGUFParseError, parse_gguf_file, scan_gguf_unit
from .scanners.onnx_keras import scan_onnx_keras_tf_unit
from .scanners.pickle_archive import scan_pickle_and_archives_unit
from .scanners.python_config import scan_python_and_configs_unit
from .scanners.safetensors import scan_safetensors_unit
from .scanners.sideload_hygiene import scan_sideload_and_hygiene_unit
from .scanners.strata import StrataParseError, parse_strata_file, scan_strata_unit
from .scanners.weight_stego import scan_weights_unit
from .upstream import check_unit_against_upstream

SCANNER_REGISTRY: dict[str, str] = {
    "gguf": "GGUF v2/v3 all-shard parser, duplicate KV, Mir2k trailing payload, CVE-2026-33298/7482, vocab poisoning",
    "strata": "Strata (.strata) container header/section bounds, SHA-256 metadata integrity, slack/gap/trailing payloads",
    "chat_template": "Multi-source chat-template extractor, SSTI, homoglyphs, aliasing, thinking injection, cross-diff",
    "safetensors": "Safetensors duplicate JSON keys, gap/overlap/trailing bytes, weight_map path traversal",
    "pickle": "Abstract pickle VM (memo/BUILD/multi-stream), compressed joblib, raw ZIP CVE-2025-1889/1944/1945/10156, skops, NumPy",
    "python_config": "Python AST scanner, auto_map, Transformers v5 CVE-2026-4372/12498/12499/15225, tokenizers, stub traps",
    "onnx_keras": "ONNX external_data/ShadowLogic, Keras Lambda, TF SavedModel, ExecuTorch, CoreML, Flax/JAX, OpenVINO, TensorRT",
    "hygiene": "Side-loaded binaries/shortcuts/scripts, .git hooks, Ollama manifests, LFS pointers, AI-agent docs, READMEs, notebooks",
    "weights": "Opt-in mmap F32/F16/BF16 EvilModel LSB/mantissa steganography & NaN/Inf/outlier distribution checks",
}


def resolve_enabled_scanners(
    include: list[str] | None,
    exclude: list[str] | None,
    scan_weights: bool,
) -> set[str]:
    if include:
        enabled = {s.strip().lower() for item in include for s in item.split(",") if s.strip()}
        unknown = enabled - set(SCANNER_REGISTRY)
        if unknown:
            raise ValueError(f"Unknown scanner(s): {', '.join(sorted(unknown))}")
    else:
        enabled = set(SCANNER_REGISTRY) - {"weights"}
    if scan_weights:
        enabled.add("weights")
    if exclude:
        drop = {s.strip().lower() for item in exclude for s in item.split(",") if s.strip()}
        enabled -= drop
    return enabled


def _build_inventory_entry(
    unit: ModelUnit,
    findings: list[Finding],
    templates: list[ExtractedTemplate],
) -> dict[str, Any]:
    max_sev = max((f.severity for f in findings), default=None)
    primary_hash = next((f.header_sha256 for f in unit.files if f.header_sha256), "")
    return {
        "name": unit.name,
        "root_dir": str(unit.root_dir),
        "layout_type": unit.layout_type,
        "file_count": len(unit.files),
        "total_bytes": sum(f.size for f in unit.files),
        "upstream_candidates": list(unit.upstream_candidates),
        "primary_header_sha256": primary_hash,
        "template_sha256s": sorted({t.sha256 for t in templates}),
        "signature_present": any(f.detected_type == "signature_bundle" for f in unit.files),
        "max_severity": max_sev.label if max_sev else "CLEAN",
    }


def _scan_single_unit(
    unit: ModelUnit,
    rules: RuleSet,
    enabled_scanners: set[str],
    weights_budget_mb: int,
    weights_full: bool,
    llm_review: bool,
    llm_url: str,
    llm_model: str,
    llm_api_key: str,
    check_upstream: bool,
    explicit_upstream: str | None,
    hf_token: str,
) -> tuple[list[Finding], list[ExtractedTemplate]]:
    findings: list[Finding] = []
    templates: list[ExtractedTemplate] = []
    gguf_map: dict[Path, Any] = {}
    st_map: dict[Path, Any] = {}

    if "gguf" in enabled_scanners or "weights" in enabled_scanners or "chat_template" in enabled_scanners:
        g_findings, g_templates, gguf_map = scan_gguf_unit(unit)
        if "gguf" in enabled_scanners:
            findings.extend(g_findings)
        templates.extend(g_templates)

    if "safetensors" in enabled_scanners or "weights" in enabled_scanners or "chat_template" in enabled_scanners:
        st_findings, st_templates, st_map = scan_safetensors_unit(unit)
        if "safetensors" in enabled_scanners:
            findings.extend(st_findings)
        templates.extend(st_templates)

    if "strata" in enabled_scanners or "chat_template" in enabled_scanners:
        sr_findings, sr_templates, _ = scan_strata_unit(unit)
        if "strata" in enabled_scanners:
            findings.extend(sr_findings)
        templates.extend(sr_templates)

    if "chat_template" in enabled_scanners:
        ng_templates, ng_findings = extract_non_gguf_templates(unit)
        templates.extend(ng_templates)
        findings.extend(ng_findings)
        for tmpl in templates:
            findings.extend(analyze_template(tmpl, rules=rules))
        findings.extend(diff_unit_templates(unit, templates))

    if "pickle" in enabled_scanners:
        findings.extend(scan_pickle_and_archives_unit(unit))

    if "python_config" in enabled_scanners:
        findings.extend(scan_python_and_configs_unit(unit, rules=rules))

    if "onnx_keras" in enabled_scanners:
        findings.extend(scan_onnx_keras_tf_unit(unit))

    if "hygiene" in enabled_scanners:
        findings.extend(scan_sideload_and_hygiene_unit(unit, rules=rules))

    if "weights" in enabled_scanners:
        findings.extend(
            scan_weights_unit(
                unit,
                gguf_map=gguf_map,
                safetensors_map=st_map,
                budget_mb=weights_budget_mb,
                full_scan=weights_full,
            )
        )

    if llm_review and templates:
        reviewed_hashes: set[str] = set()
        for tmpl in templates:
            if tmpl.sha256 in rules.allowlist_template_sha256 or tmpl.sha256 in reviewed_hashes:
                continue
            reviewed_hashes.add(tmpl.sha256)
            findings.extend(
                review_template_with_llm(
                    tmpl,
                    endpoint_url=llm_url,
                    model_id=llm_model,
                    api_key=llm_api_key,
                )
            )

    if check_upstream:
        findings.extend(
            check_unit_against_upstream(
                unit,
                local_templates=templates,
                explicit_repo=explicit_upstream,
                hf_token=hf_token,
            )
        )

    return findings, templates


def run_scan(
    target: Path,
    out_dir: Path | None = None,
    rules_path: Path | None = None,
    baseline_path: Path | None = None,
    use_cache: bool = True,
    dump_templates: bool = True,
    scan_weights: bool = False,
    weights_budget_mb: int = 64,
    weights_full: bool = False,
    scanners: list[str] | None = None,
    exclude_scanners: list[str] | None = None,
    sarif_path: Path | None = None,
    sbom_path: Path | None = None,
    html_path: Path | None = None,
    llm_review: bool = False,
    llm_url: str = "http://127.0.0.1:8080/v1",
    llm_model: str = "local-model",
    llm_api_key: str = "",
    check_upstream: bool = False,
    explicit_upstream: str | None = None,
    hf_token: str = "",
    quarantine_dir: Path | None = None,
    quarantine_min_severity: Severity = Severity.CRITICAL,
    workers: int = 4,
    follow_symlinks: bool = False,
) -> ScanReport:
    started_dt = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    enabled_scanners = resolve_enabled_scanners(scanners, exclude_scanners, scan_weights=scan_weights)
    rules = load_rules(rules_path)
    scanner_sig = ",".join(sorted(enabled_scanners))
    cache_file = baseline_path if baseline_path else ((out_dir / "baseline.json") if (out_dir and use_cache) else None)
    cache = BaselineCache(cache_file) if use_cache and cache_file else None

    units = discover_models(target, follow_symlinks=follow_symlinks)
    all_findings: list[Finding] = []
    all_templates: list[ExtractedTemplate] = []
    inventory: list[dict[str, Any]] = []
    errors: list[str] = []
    files_scanned = 0
    files_skipped_cached = 0

    to_scan: list[tuple[ModelUnit, str]] = []
    for unit in units:
        sig = compute_unit_signature(
            unit, f"{rules.fingerprint}|scanners={scanner_sig}", scan_weights=("weights" in enabled_scanners)
        )
        if cache and not llm_review and not check_upstream:
            hit = cache.lookup(unit, sig)
            if hit is not None:
                c_findings, c_templates = hit
                all_findings.extend(c_findings)
                all_templates.extend(c_templates)
                inventory.append(_build_inventory_entry(unit, c_findings, c_templates))
                files_skipped_cached += len(unit.files)
                continue
        to_scan.append((unit, sig))

    max_workers = max(1, min(workers, len(to_scan) or 1))
    if max_workers == 1:
        for unit, sig in to_scan:
            try:
                u_findings, u_templates = _scan_single_unit(
                    unit,
                    rules=rules,
                    enabled_scanners=enabled_scanners,
                    weights_budget_mb=weights_budget_mb,
                    weights_full=weights_full,
                    llm_review=llm_review,
                    llm_url=llm_url,
                    llm_model=llm_model,
                    llm_api_key=llm_api_key,
                    check_upstream=check_upstream,
                    explicit_upstream=explicit_upstream,
                    hf_token=hf_token,
                )
                all_findings.extend(u_findings)
                all_templates.extend(u_templates)
                inventory.append(_build_inventory_entry(unit, u_findings, u_templates))
                files_scanned += len(unit.files)
                if cache:
                    cache.store(unit, sig, u_findings, u_templates)
            except Exception as exc:
                errors.append(f"{unit.name}: {exc}")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_map = {
                pool.submit(
                    _scan_single_unit,
                    unit,
                    rules,
                    enabled_scanners,
                    weights_budget_mb,
                    weights_full,
                    llm_review,
                    llm_url,
                    llm_model,
                    llm_api_key,
                    check_upstream,
                    explicit_upstream,
                    hf_token,
                ): (unit, sig)
                for unit, sig in to_scan
            }
            for fut in as_completed(fut_map):
                unit, sig = fut_map[fut]
                try:
                    u_findings, u_templates = fut.result()
                    all_findings.extend(u_findings)
                    all_templates.extend(u_templates)
                    inventory.append(_build_inventory_entry(unit, u_findings, u_templates))
                    files_scanned += len(unit.files)
                    if cache:
                        cache.store(unit, sig, u_findings, u_templates)
                except Exception as exc:
                    errors.append(f"{unit.name}: {exc}")

    if cache:
        cache.save()

    finished_dt = datetime.now(timezone.utc)
    report = ScanReport(
        target=str(target.resolve()),
        started_at=started_dt.isoformat(),
        finished_at=finished_dt.isoformat(),
        duration_seconds=time.perf_counter() - t0,
        models_scanned=len(units),
        files_scanned=files_scanned,
        files_skipped_cached=files_skipped_cached,
        templates_extracted=all_templates,
        findings=all_findings,
        errors=errors,
        options={
            "scanners": sorted(enabled_scanners),
            "scan_weights": "weights" in enabled_scanners,
            "weights_budget_mb": weights_budget_mb,
            "weights_full": weights_full,
            "llm_review": llm_review,
            "check_upstream": check_upstream,
            "rules": str(rules_path) if rules_path else None,
        },
        model_inventory=sorted(inventory, key=lambda item: str(item.get("name", ""))),
    )

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_report(report, out_dir / "report.json")
        write_markdown_report(report, out_dir / "report.md")
        if dump_templates:
            dump_extracted_templates(all_templates, out_dir)

    if sarif_path:
        write_sarif_report(report, sarif_path)
    if sbom_path:
        write_cyclonedx_sbom(report, sbom_path)
    if html_path:
        write_html_report(report, html_path)

    if quarantine_dir:
        quarantine_flagged_files(all_findings, quarantine_dir, min_severity=quarantine_min_severity)

    return report


def run_inspect(target: Path, show_template: bool = True) -> int:
    """Fast single-file forensic metadata & template inspector."""
    try:
        exists = target.exists()
    except OSError as exc:
        print(f"Error: cannot access '{target}': {exc}", file=sys.stderr)
        return 3
    if not exists or not target.is_file():
        print(f"Error: inspect requires an existing file path: {target}", file=sys.stderr)
        return 3

    fi = inspect_file(target, target.parent)
    print(f"=== LLM Scanner Inspect (v{__version__}) ===")
    print(f"File:          {fi.path}")
    print(f"Size:          {fi.size:,} bytes")
    print(f"Detected Type: {fi.detected_type}")
    print(f"Magic (hex):   {fi.magic_hex}")
    print(f"Header SHA256: {fi.header_sha256}")

    if fi.detected_type == "gguf":
        try:
            parsed = parse_gguf_file(fi.path)
        except GGUFParseError as exc:
            print(f"GGUF Parse Error: {exc}")
            return 2
        print(f"GGUF Version:  v{parsed.version} | KV count: {parsed.kv_count} | Tensors: {parsed.tensor_count} | Alignment: {parsed.alignment}")
        if parsed.split_count:
            print(f"Split Shard:   {(parsed.split_no or 0) + 1}/{parsed.split_count}")
        if parsed.duplicate_keys:
            print(f"DUPLICATE KVs: {parsed.duplicate_keys}")
        dtypes = Counter(t.type_name for t in parsed.tensors)
        if dtypes:
            print("Tensor Types:  " + ", ".join(f"{k}={v}" for k, v in dtypes.most_common(10)))
        for k, v in parsed.kv_entries:
            if k in ("general.architecture", "general.name", "general.type", "adapter.type", "general.quantization_version", "general.url", "general.repo_url"):
                print(f"  {k}: {v}")
        if show_template:
            for k, v in parsed.kv_entries:
                if (k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template.")) and isinstance(v, str):
                    print(f"\n--- {k} ({len(v)} chars) ---")
                    print(v)
    elif fi.detected_type == "safetensors":
        unit = ModelUnit(name=fi.path.stem, root_dir=fi.path.parent, layout_type="safetensors", files=[fi])
        _, _, st_map = scan_safetensors_unit(unit)
        parsed_st = st_map.get(fi.path)
        if parsed_st:
            dtypes = Counter(t.dtype for t in parsed_st.tensors)
            print(f"Header Bytes:  {parsed_st.header_size:,} | Tensors: {len(parsed_st.tensors)}")
            print("Tensor Types:  " + ", ".join(f"{k}={v}" for k, v in dtypes.most_common(10)))
            if parsed_st.metadata:
                print(f"__metadata__:  {parsed_st.metadata}")
    elif fi.detected_type == "strata":
        try:
            parsed_sr = parse_strata_file(fi.path)
        except (StrataParseError, OSError) as exc:
            print(f"Strata Parse Error: {exc}")
            return 2
        print(
            f"Strata Version: v{parsed_sr.format_version} | Type: {parsed_sr.file_type} | "
            f"Header: {parsed_sr.header_size:,} B | Manifest: {parsed_sr.manifest_offset:#x} ({parsed_sr.manifest_size:,} B) | "
            f"Sections: {parsed_sr.section_count}"
        )
        print(f"Manifest SHA256: {parsed_sr.manifest_sha256_hex}")
        for sec in parsed_sr.sections:
            print(
                f"  sec[{sec.index}] id={sec.sec_id} flags={sec.flags} "
                f"off={sec.offset:#x} size={sec.size:,} B sha256={sec.sha256_hex[:16]}.."
            )
    elif fi.detected_type in ("zip_archive", "keras_zip", "skops", "numpy_zip"):
        try:
            with zipfile.ZipFile(fi.path, "r") as zf:
                names = zf.namelist()
                print(f"ZIP Members ({len(names)}):")
                for n in names[:30]:
                    print(f"  - {n}")
                if len(names) > 30:
                    print(f"  ... ({len(names) - 30} more)")
        except zipfile.BadZipFile as exc:
            print(f"ZIP Error: {exc}")
            return 2

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-scanner",
        description=(
            "Zero-execution static security scanner for local LLMs, multi-shard GGUFs, chat templates, "
            "Safetensors, PyTorch/Pickle archives, ONNX/Keras/TF/ExecuTorch/CoreML/Flax, custom code, and side-loads."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)
    scan_p = sub.add_parser("scan", help="Scan a single model file, model directory, or library tree.")
    scan_p.add_argument("target", nargs="?", type=Path, help="Path to a model file, model directory, or models library root.")
    scan_p.add_argument("--list-scanners", action="store_true", help="Print all available scanner modules and exit.")
    scan_p.add_argument("--scanners", action="append", default=None, help="Comma-separated list of scanners to run (e.g. gguf,chat_template).")
    scan_p.add_argument("--exclude-scanners", action="append", default=None, help="Comma-separated list of scanners to skip.")
    scan_p.add_argument(
        "--out",
        type=Path,
        default=Path("scan_output"),
        help="Output directory for report.json, report.md, dumped templates, and baseline.json (default: ./scan_output).",
    )
    scan_p.add_argument("--no-write-reports", action="store_true", help="Print terminal summary only; do not write output files.")
    scan_p.add_argument("--no-dump-templates", action="store_true", help="Do not dump extracted chat templates into --out/templates.")
    scan_p.add_argument("--sarif", nargs="?", const="AUTO", default=None, help="Write OASIS SARIF 2.1.0 report (default: --out/report.sarif).")
    scan_p.add_argument("--sbom", nargs="?", const="AUTO", default=None, help="Write CycloneDX 1.5 ML-BOM JSON (default: --out/bom.cdx.json).")
    scan_p.add_argument("--html", nargs="?", const="AUTO", default=None, help="Write self-contained interactive HTML report (default: --out/report.html).")
    scan_p.add_argument("--all-reports", action="store_true", help="Generate JSON, Markdown, SARIF 2.1.0, CycloneDX ML-BOM, and HTML reports.")
    scan_p.add_argument(
        "--min-severity",
        default="SUSPICIOUS",
        choices=["INFO", "LOW", "SUSPICIOUS", "HIGH", "CRITICAL"],
        help="Minimum severity shown in terminal summary (all severities are still saved in reports). Default: SUSPICIOUS.",
    )
    scan_p.add_argument("--rules", type=Path, default=None, help="Path to custom TOML/JSON rules and SHA-256 allowlist file.")
    scan_p.add_argument("--baseline", type=Path, default=None, help="Custom path to incremental baseline cache JSON.")
    scan_p.add_argument("--no-cache", action="store_true", help="Force full rescan ignoring baseline cache.")
    scan_p.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 4)), help="Parallel worker threads across models.")
    scan_p.add_argument("--follow-symlinks", action="store_true", help="Follow directory symlinks during discovery.")
    scan_p.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output.")

    # Optional float32/F16/BF16 weight-steganography / distribution scanning
    w_grp = scan_p.add_argument_group("Optional weight-steganography & distribution scan")
    w_grp.add_argument(
        "--scan-weights",
        action="store_true",
        help="Enable opt-in mmap F32/F16/BF16 LSB/mantissa steganography (EvilModel) & NaN/Inf/outlier scan.",
    )
    w_grp.add_argument(
        "--weights-budget-mb",
        type=int,
        default=64,
        help="Per-file float tensor sampling budget in MiB spread across all float tensors (default: 64).",
    )
    w_grp.add_argument(
        "--weights-full",
        action="store_true",
        help="Scan 100%% of every F32/F16/BF16 tensor byte (disables --weights-budget-mb cap).",
    )

    # Optional local LLM semantic review
    llm_grp = scan_p.add_argument_group("Optional local LLM semantic review (off by default)")
    llm_grp.add_argument("--llm-review", action="store_true", help="Send extracted chat templates to a local OpenAI-compatible LLM for semantic review.")
    llm_grp.add_argument("--llm-url", default=os.environ.get("LLM_SCANNER_URL", "http://127.0.0.1:8080/v1"), help="OpenAI-compatible base URL.")
    llm_grp.add_argument("--llm-model", default=os.environ.get("LLM_SCANNER_MODEL", "local-model"), help="Model ID for the reviewer endpoint.")
    llm_grp.add_argument("--llm-api-key", default=os.environ.get("LLM_SCANNER_API_KEY", ""), help="Optional API key for the reviewer endpoint.")

    # Optional upstream Hugging Face diffing
    up_grp = scan_p.add_argument_group("Optional upstream Hugging Face diffing (off by default)")
    up_grp.add_argument("--check-upstream", action="store_true", help="Diff local chat templates against upstream Hugging Face Hub repos.")
    up_grp.add_argument("--upstream", default=None, help="Explicit Hugging Face repo ID (org/repo) to diff against.")
    up_grp.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""), help="Optional HF token for gated upstream repos.")

    # Optional quarantine
    q_grp = scan_p.add_argument_group("Optional quarantine (strictly read-only unless passed)")
    q_grp.add_argument("--quarantine", type=Path, default=None, help="Move flagged files into this quarantine directory with a restore manifest.")
    q_grp.add_argument(
        "--quarantine-min-severity",
        default="CRITICAL",
        choices=["SUSPICIOUS", "HIGH", "CRITICAL"],
        help="Minimum severity required to move a file when --quarantine is set (default: CRITICAL).",
    )

    # Quick single-file inspect subcommand
    insp_p = sub.add_parser("inspect", help="Quickly inspect metadata, tensor types, and chat templates of a single model file.")
    insp_p.add_argument("target", type=Path, help="Path to a single GGUF, Safetensors, or ZIP/PyTorch file.")
    insp_p.add_argument("--no-template", action="store_true", help="Omit printing the full chat template text.")

    return parser


def _resolve_optional_out(flag_val: str | None, all_reports: bool, out_dir: Path | None, default_name: str) -> Path | None:
    if flag_val is None and not all_reports:
        return None
    if flag_val and flag_val != "AUTO":
        return Path(flag_val)
    base = out_dir if out_dir else Path("scan_output")
    return base / default_name


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inspect":
        return run_inspect(args.target, show_template=not args.no_template)

    if args.command == "scan":
        if args.list_scanners:
            print(f"Available scanners (llm-scanner v{__version__}):")
            for name, desc in SCANNER_REGISTRY.items():
                print(f"  {name:<15} {desc}")
            return 0

        if args.target is None:
            print("Error: target path is required for `scan`.", file=sys.stderr)
            return 3

        try:
            exists = args.target.exists()
        except OSError as exc:
            print(f"Error: cannot access target path '{args.target}': {exc}", file=sys.stderr)
            return 3
        if not exists:
            print(f"Error: target path does not exist: {args.target}", file=sys.stderr)
            return 3

        out_dir = None if args.no_write_reports else args.out
        sarif_path = _resolve_optional_out(args.sarif, args.all_reports, out_dir, "report.sarif")
        sbom_path = _resolve_optional_out(args.sbom, args.all_reports, out_dir, "bom.cdx.json")
        html_path = _resolve_optional_out(args.html, args.all_reports, out_dir, "report.html")

        try:
            report = run_scan(
                target=args.target,
                out_dir=out_dir,
                rules_path=args.rules,
                baseline_path=args.baseline,
                use_cache=not args.no_cache,
                dump_templates=not args.no_dump_templates,
                scan_weights=args.scan_weights,
                weights_budget_mb=args.weights_budget_mb,
                weights_full=args.weights_full,
                scanners=args.scanners,
                exclude_scanners=args.exclude_scanners,
                sarif_path=sarif_path,
                sbom_path=sbom_path,
                html_path=html_path,
                llm_review=args.llm_review,
                llm_url=args.llm_url,
                llm_model=args.llm_model,
                llm_api_key=args.llm_api_key,
                check_upstream=args.check_upstream,
                explicit_upstream=args.upstream,
                hf_token=args.hf_token,
                quarantine_dir=args.quarantine,
                quarantine_min_severity=Severity.from_str(args.quarantine_min_severity),
                workers=args.workers,
                follow_symlinks=args.follow_symlinks,
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3

        render_terminal_summary(
            report,
            min_severity=Severity.from_str(args.min_severity),
            use_color=not args.no_color,
        )
        if out_dir:
            print(f"Reports written to: {out_dir.resolve()}")
        return report.exit_code()

    return 0
