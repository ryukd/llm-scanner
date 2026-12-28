# Changelog

All notable changes to `llm-scanner` are documented in this file.

## [2.1.2] - 2026-12-28

### Added
- **Expanded Tokenizer Coverage (`python_config.py`):** Added native static auditing for Mistral/NemoChonk `tekken.json` (`TOKENIZER-TEKKEN-POISON`), `added_tokens.json`, `special_tokens_map.json`, `vocab.json`, `vocab.txt`, `merges.txt`, and `tiktoken.model` / `*.tiktoken` (`TOKENIZER-POISONED-TOKENS`, base64 token decoding) using a shared low-false-positive Unicode smuggling/bidi/URL/oversized-token checker.
- **Expanded Config Coverage (`python_config.py`):** Added `params.json`, `model_config.json`, `engine_config.json`, `tokenizer_special_tokens.json`, `quantize_config.json`, `quant_config.json`, `quantization_config.json`, `scheduler_config.json`, `text_encoder_config.json`, `vision_config.json`, `audio_config.json`, `safety_checker_config.json`, `training_args.json`, and `trainer_state.json` to `HF_CONFIG_JSON_NAMES` for duplicate-key, `auto_map`, `_target_`, and nested `CVE-2026-5241`/`CVE-2026-4372` checks.
- **Checksum Manifest Verification (`sideload_hygiene.py`):** Verifies `SHA256SUMS`, `SHA256SUMS.txt`, `checksums.txt`, and `checksums.sha256` against sibling artifacts `<= 128 MiB` (`CHECKSUM-MANIFEST-VERIFIED`, `CHECKSUM-SHA256-MISMATCH` `CRITICAL`, `CHECKSUM-PATH-TRAVERSAL` `HIGH`).
- **Tests (`tests/test_scanner.py`):** Added `test_tekken_params_extra_tokenizers_configs_and_checksums` (28 total tests).

## [2.1.0] - 2026-12-28

### Added
- **Strata (`.strata`) Container Scanner (`scanners/strata.py`):** Zero-execution bounds-checked parser for `STRATA\x00\x01` headers and 64-byte section tables with duplicate/OOB/overlap checks, header slack padding (`STRATA-HEADER-SLACK-BYTES`), non-zero gaps (`STRATA-NONZERO-GAP-BYTES`), and trailing payload detection (`STRATA-TRAILING-BYTES`).
- **Strata Manifest & Integrity Verification:** Verifies the footer manifest SHA-256 digest (`manifest_offset`, `manifest_size`, `manifest_sha256`), decompresses zstd-encoded JSON manifests when `compression.zstd` (Python 3.14+) or optional `zstandard`/`pyzstd` is available, verifies SHA-256 digests on small/metadata sections (`<= 4 MiB`), audits embedded JSON for duplicate keys, Unicode smuggling, and Jinja chat templates (forwarded to `chat_template.py`), and checks section heads for disguised PE/ELF/Mach-O/ZIP/7z/RAR headers.
- **Discovery, CLI & Hygiene Integration (`discovery.py`, `cli.py`, `pickle_archive.py`, `python_config.py`):** Registered `"strata"` in `SCANNER_REGISTRY`, added `.strata` magic/layout detection and `llm-scanner inspect` section/manifest dumping, added `.strata` to `FORMAT-EXTENSION-MASQUERADE`, and counted `"strata"` as model weights for `REPO-STUB-CODE-TRAP`.
- **Tests (`tests/test_scanner.py`):** Added `test_strata_container_clean_tampered_trailing_slack_and_template` (27 total tests passing).

## [2.0.1] - 2026-12-28

### Security
- **GGUF Overflow & Padding Fixes (`gguf.py`):** Added cumulative 64-bit tensor-size overflow detection (`CVE-2025-53630` / `GGML_PAD` wraparound), invalid/non-power-of-two `general.alignment` detection (`GGUF-INVALID-ALIGNMENT` instead of silent fallback), multimodal `clip.audio.*`/`clip.vision.*` integer overflow detection (`CVE-2026-126976`), and `CVE-2025-49847` oversized string hint.
- **Picklescan 2025–2026 Bypass Globals (`pickle_archive.py`):** Escalated `cProfile`, `profile`, `pdb`, `bdb`, `doctest`, `timeit`, `pydoc`, `shlex`, `imaplib`, `poplib`, `nntplib`, `socketserver`, and `torch.jit.unsupported_tensor_ops.execWrapper` (`CVE-2025-71347`, `CVE-2025-71370`, `CVE-2025-71378`, `CVE-2026-53873`, `CVE-2026-56315`) to `CRITICAL`.
- **YAML / Hydra `_target_` & TAR Archives (`python_config.py`, `pickle_archive.py`):** Added static scanning for PyYAML `!!python/*` tags (`YAML-UNSAFE-TAG`), Hydra/OmegaConf/NeMo/Uni2TS `_target_` hooks (`CVE-2025-23304`, `CVE-2026-22584`, `CVE-2026-106442`), TAR-embedded `.yaml`/`.yml` configs (including `.nemo` archives), and escaping TAR symlink/hardlink targets (`TAR-LINK-TRAVERSAL`).
- **Nested HF Config Bypass (`python_config.py`):** Recursively scans nested `config.json` sub-dicts (depth <= 6) for `trust_remote_code: true` (`CVE-2026-5241` LightGlue pattern), `_attn_implementation_internal`, `custom_generate`, and dangerous `_target_` entries.

### Fixed
- **Protocol 0/1 Pickle Detection Bypass (`discovery.py`, `pickle_archive.py`):** Previously `_looks_like_pickle` only recognized 5 hardcoded module prefixes (`os`, `posix`, `nt`, `builtins`, `torch`), causing raw protocol 0/1 pickles importing other modules (e.g., `csubprocess\nPopen\n`, `ccProfile\nrun\n`, `cimaplib\nIMAP4\n`, or `INST` opcodes) to be skipped completely. Replaced with a strict `PROTO0_PICKLE_RE` matching any `GLOBAL`/`INST` module+attribute header followed by a valid pickle opcode (avoiding false positives on plain text like `cargo\ntest\n`).
- **YAML Comment False Positive (`python_config.py`):** Ignored full-line `#` comments when checking for `!!python/*` tags in YAML configs.
- **Stub-Repo False Positive (`python_config.py`):** Included `pytorch_zip`, `zip_archive`, `pickle`, `tar_archive`, `executorch`, and `coreml` in `weight_bytes` so PyTorch `.bin`/`.pt` repos with `config.json` + custom Python are not falsely flagged as `REPO-STUB-CODE-TRAP`.
- **Docs (`README.md`):** Removed the incomplete optional GitHub Code Scanning YAML snippet.

### Tests
- Added 4 regression tests (26 total) covering the new GGUF, pickle, YAML/TAR, nested config, and stub-repo fixes, plus plain-text/comment edge cases.

## [2.0.0] - 2026-12-26

### Security
- **Abstract Pickle VM (`pickle_archive.py`):** Replaced linear string tracking with a lightweight stack+memo abstract VM (`PUT`/`BINPUT`/`LONG_BINPUT`/`MEMOIZE`/`GET`/`BINGET`/`LONG_BINGET`) to defeat memo-obfuscated `STACK_GLOBAL` payloads.
- **Multi-Stream Pickle & `weights_only` Bypass Defenses:** Scans all concatenated pickle streams past the first `STOP` opcode (`PICKLE-MULTI-STREAM-CONCAT`), detects `BUILD`/`__setstate__` dunder injection (`CVE-2025-32434` / `CVE-2026-24747`), and flags non-storage `PERSID`/`BINPERSID` hooks.
- **Compressed Joblib & Archive Polyglots:** Safely peels up to 3 layers of `gzip`, `zlib`, `bz2`, and `lzma` compression (with decompression-bomb guard) to inspect hidden pickles/TARs/NumPy arrays; content-sniffs non-`.pkl` ZIP members (`CVE-2025-1889`) and detects prepended/trailing ZIP polyglots.
- **2026 GGUF & Ollama CVEs:** Added `CVE-2026-33298` (`llama.cpp` `ggml_nbytes` 64-bit tensor dimension/offset overflow), `CVE-2026-7482` ("Bleeding Llama" Ollama out-of-bounds tensor EOF read), `CVE-2026-103663` (Ollama manifest layer digest path traversal), `Modelfile` `FROM`/`ADAPTER` traversal, and `mmproj` embedded-template alerts.
- **Transformers v5 & Multimodal CVEs:** Added detection for `CVE-2026-4372` (`_attn_implementation_internal` RCE), `CVE-2026-12499` (`custom_generate` / `custom_generate/generate.py` local RCE), `CVE-2026-12498` (`speaker_embeddings_path.json` traversal), `CVE-2026-15225` (`transformers_weights` traversal), multimodal `preprocessor_config.json` hooks, and weightless stub-repo code traps.
- **Next-Gen Chat Template Defenses:** Added mixed-script Cyrillic/Greek/Fullwidth homoglyph spoofing detection + NFKC confusable-skeleton scanning, multi-hop Jinja `{% set %}` variable-aliasing trigger tracking, pre-filled `<think>`/`<thought>` reasoning-block injection detection, hardcoded `<tool_call>` hijacking checks, and system-prompt suppression detection.
- **NumPy / MLX Overflow:** Added `CVE-2025-62608` `.npy` shape-vs-file-size bounds validation.

### Added
- **Expanded Format Coverage:** Static inspection for **ExecuTorch** (`.pte`/`.ptd`, `CVE-2025-54949..54952`), **CoreML** (`.mlmodel` custom layers), **Flax/JAX** (`.msgpack` embedded pickles), clean **Git LFS pointer** detection (`GIT-LFS-POINTER`), and **OpenSSF / `.sig` / `.sigstore`** signature bundle tracking.
- **Opt-In `F16` & `BF16` Weight-Stego:** Extended `--scan-weights` beyond `F32` to inspect `F16` and `BF16` tensors for 1-byte LSB stego magic and NaN/Inf anomalies.
- **CI/CD & Enterprise Reporting:** Added OASIS **SARIF 2.1.0** (`--sarif`), OWASP **CycloneDX 1.5 ML-BOM** (`--sbom`), self-contained XSS-safe interactive **HTML dashboard** (`--html`), and `--all-reports`.
- **Selective Scanners & `inspect` Subcommand:** Added `--scanners`, `--exclude-scanners`, `--list-scanners`, and `llm-scanner inspect <file>` for fast single-file metadata and chat-template inspection.
- **Test Suite:** Expanded synthetic unit and integration test suite from 15 to 22 tests covering all new v2.0 vectors, formats, and report schemas.

### Changed
- Bumped package version to `2.0.0`.
- Refined `TEMPLATE-OBFUSCATED-BASE64` to ignore pure hex SHA-1/SHA-256 checksums and calibrated `<think>`/reasoning-header heuristics against real-world 2026 model templates.

## [1.0.0] - 2026-12-25

### Added
- Initial release of `llm-scanner`: zero-execution, pure-Python 3.12+ (stdlib-only) static security scanner for GGUF (single & multi-shard), Safetensors, PyTorch/Pickle/TorchScript/skops/7z, ONNX/Keras/TensorFlow/OpenVINO/TensorRT, custom Python AST/`auto_map`, Ollama `Modelfile`, side-loaded binaries/`.git` hooks/AI-agent docs, opt-in float32 EvilModel weight-stego (`--scan-weights`), custom TOML/JSON rules (`--rules`), incremental baseline caching, opt-in local-LLM review (`--llm-review`), opt-in upstream Hugging Face diffing (`--check-upstream`), and opt-in quarantine (`--quarantine`).
- Licensed under `PolyForm-Noncommercial-1.0.0`.
