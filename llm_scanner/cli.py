"""CLI and scan orchestrator for llm-scanner."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .baseline import BaselineCache, compute_unit_signature
from .discovery import discover_models
from .llm_review import review_template_with_llm
from .models import ExtractedTemplate, Finding, ModelUnit, ScanReport, Severity
from .report import (
    dump_extracted_templates,
    quarantine_flagged_files,
    render_terminal_summary,
    write_json_report,
    write_markdown_report,
)
from .rules import RuleSet, load_rules
from .scanners.chat_template import analyze_template, diff_unit_templates, extract_non_gguf_templates
from .scanners.gguf import scan_gguf_unit
from .scanners.onnx_keras import scan_onnx_keras_tf_unit
from .scanners.pickle_archive import scan_pickle_and_archives_unit
from .scanners.python_config import scan_python_and_configs_unit
from .scanners.safetensors import scan_safetensors_unit
from .scanners.sideload_hygiene import scan_sideload_and_hygiene_unit
from .scanners.weight_stego import scan_weights_unit
from .upstream import check_unit_against_upstream


def _scan_single_unit(
    unit: ModelUnit,
    rules: RuleSet,
    scan_weights: bool,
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

    # 1. GGUF (all shards, duplicate KV keys, trailing payloads, vocab poisoning)
    g_findings, g_templates, gguf_map = scan_gguf_unit(unit)
    findings.extend(g_findings)
    templates.extend(g_templates)

    # 2. Safetensors & sharded index manifests
    st_findings, st_templates, st_map = scan_safetensors_unit(unit)
    findings.extend(st_findings)
    templates.extend(st_templates)

    # 3. Non-GGUF chat templates (HF JSONs, .jinja, Modelfile, presets)
    ng_templates, ng_findings = extract_non_gguf_templates(unit)
    templates.extend(ng_templates)
    findings.extend(ng_findings)

    # 4. Static chat-template security engine & cross-source/cross-shard diffing
    for tmpl in templates:
        findings.extend(analyze_template(tmpl, rules=rules))
    findings.extend(diff_unit_templates(unit, templates))

    # 5. Pickle, PyTorch ZIP/TorchScript/torch.package, .npy/.npz, skops, 7z/tar evasions
    findings.extend(scan_pickle_and_archives_unit(unit))

    # 6. Custom Python AST, config.json auto_map, adapter_config.json, tokenizer.json, SentencePiece
    findings.extend(scan_python_and_configs_unit(unit, rules=rules))

    # 7. ONNX, Keras, TF SavedModel, OpenVINO, TensorRT
    findings.extend(scan_onnx_keras_tf_unit(unit))

    # 8. Side-loaded binaries/shortcuts/scripts, .git hooks/config, AI-agent docs, READMEs, notebooks
    findings.extend(scan_sideload_and_hygiene_unit(unit, rules=rules))

    # 9. Opt-in high-speed F32 LSB/mantissa stego & weight-distribution scanner
    if scan_weights:
        findings.extend(
            scan_weights_unit(
                unit,
                gguf_map=gguf_map,
                safetensors_map=st_map,
                budget_mb=weights_budget_mb,
                full_scan=weights_full,
            )
        )

    # 10. Opt-in local OpenAI-compatible LLM semantic review of extracted templates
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

    # 11. Opt-in Hugging Face Hub upstream diffing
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

    rules = load_rules(rules_path)
    cache_file = baseline_path if baseline_path else ((out_dir / "baseline.json") if (out_dir and use_cache) else None)
    cache = BaselineCache(cache_file) if use_cache and cache_file else None

    units = discover_models(target, follow_symlinks=follow_symlinks)
    all_findings: list[Finding] = []
    all_templates: list[ExtractedTemplate] = []
    errors: list[str] = []
    files_scanned = 0
    files_skipped_cached = 0

    to_scan: list[tuple[ModelUnit, str]] = []
    for unit in units:
        sig = compute_unit_signature(unit, rules.fingerprint, scan_weights=scan_weights)
        if cache and not llm_review and not check_upstream:
            hit = cache.lookup(unit, sig)
            if hit is not None:
                c_findings, c_templates = hit
                all_findings.extend(c_findings)
                all_templates.extend(c_templates)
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
                    scan_weights=scan_weights,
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
                    scan_weights,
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
            "scan_weights": scan_weights,
            "weights_budget_mb": weights_budget_mb,
            "weights_full": weights_full,
            "llm_review": llm_review,
            "check_upstream": check_upstream,
            "rules": str(rules_path) if rules_path else None,
        },
    )

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_json_report(report, out_dir / "report.json")
        write_markdown_report(report, out_dir / "report.md")
        if dump_templates:
            dump_extracted_templates(all_templates, out_dir)

    if quarantine_dir:
        quarantine_flagged_files(all_findings, quarantine_dir, min_severity=quarantine_min_severity)

    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-scanner",
        description=(
            "Zero-execution static security scanner for local LLMs, multi-shard GGUFs, chat templates, "
            "Safetensors, PyTorch/Pickle archives, ONNX/Keras/TF, custom code, and side-loaded artifacts."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)
    scan_p = sub.add_parser("scan", help="Scan a single model file, model directory, or library tree.")
    scan_p.add_argument("target", type=Path, help="Path to a model file, model directory, or models library root.")
    scan_p.add_argument(
        "--out",
        type=Path,
        default=Path("scan_output"),
        help="Output directory for report.json, report.md, dumped templates, and baseline.json (default: ./scan_output).",
    )
    scan_p.add_argument("--no-write-reports", action="store_true", help="Print terminal summary only; do not write output files.")
    scan_p.add_argument("--no-dump-templates", action="store_true", help="Do not dump extracted chat templates into --out/templates.")
    scan_p.add_argument(
        "--min-severity",
        default="SUSPICIOUS",
        choices=["INFO", "LOW", "SUSPICIOUS", "HIGH", "CRITICAL"],
        help="Minimum severity shown in terminal summary (all severities are still saved in JSON/MD reports). Default: SUSPICIOUS.",
    )
    scan_p.add_argument("--rules", type=Path, default=None, help="Path to custom TOML/JSON rules and SHA-256 allowlist file.")
    scan_p.add_argument("--baseline", type=Path, default=None, help="Custom path to incremental baseline cache JSON.")
    scan_p.add_argument("--no-cache", action="store_true", help="Force full rescan ignoring baseline cache.")
    scan_p.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 4)), help="Parallel worker threads across models.")
    scan_p.add_argument("--follow-symlinks", action="store_true", help="Follow directory symlinks during discovery.")
    scan_p.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output.")

    # Optional float32 weight-steganography / distribution scanning
    w_grp = scan_p.add_argument_group("Optional weight-steganography & distribution scan")
    w_grp.add_argument(
        "--scan-weights",
        action="store_true",
        help="Enable opt-in mmap F32 LSB/mantissa steganography (EvilModel) & NaN/Inf/outlier distribution scan.",
    )
    w_grp.add_argument(
        "--weights-budget-mb",
        type=int,
        default=64,
        help="Per-file F32 sampling budget in MiB spread across all F32 tensors (default: 64).",
    )
    w_grp.add_argument(
        "--weights-full",
        action="store_true",
        help="Scan 100%% of every F32 tensor byte (disables --weights-budget-mb cap).",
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

    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure Windows consoles handle UTF-8 cleanly
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "scan":
        try:
            exists = args.target.exists()
        except OSError as exc:
            print(f"Error: cannot access target path '{args.target}': {exc}", file=sys.stderr)
            return 3
        if not exists:
            print(f"Error: target path does not exist: {args.target}", file=sys.stderr)
            return 3

        out_dir = None if args.no_write_reports else args.out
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

        render_terminal_summary(
            report,
            min_severity=Severity.from_str(args.min_severity),
            use_color=not args.no_color,
        )
        if out_dir:
            print(f"Reports written to: {out_dir.resolve()}")
        return report.exit_code()

    return 0
