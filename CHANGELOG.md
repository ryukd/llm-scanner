# Changelog

All notable changes to `llm-scanner` are documented in this file.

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
