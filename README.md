# LLM Scanner

> **\*ALWAYS AUDIT WHATEVER YOU'RE DOWNLOADING NOWADAYS, INCLUDING THIS TOOL, BEFORE EVEN THINKING OF RUNNING IT!**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)](#installation--quick-start)
[![Version](https://img.shields.io/badge/version-2.1.2-informational.svg)](CHANGELOG.md)
[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm--Noncommercial--1.0.0-orange.svg)](LICENSE)

A standalone, **zero-execution**, pure-Python (3.12+ standard library only) security scanner for local LLMs, multi-shard model files, chat templates, and ML supply-chain artifacts across **GGUF**, **Strata** (`.strata`), **Safetensors**, **PyTorch/pickle**, **ONNX**, **Ollama**, **ExecuTorch**, **CoreML**, **Flax/JAX**, and **Hugging Face** formats.

It never loads model weights into PyTorch/`llama.cpp`, never runs `pickle.loads`, never evaluates Jinja2 templates, and never imports model Python files. By default it operates **100% offline** and **strictly read-only** against your model library. See [CHANGELOG.md](CHANGELOG.md) for the full v2.1.2 release notes.

---

## Capabilities & Detection Coverage (v2.0)

### 1. Chat Template Extraction & Inspection (All Sources & Every Shard)
- **Auto-extracts chat templates** from:
  - GGUF metadata (`tokenizer.chat_template`, all named variants `tokenizer.chat_template.*`, and any non-template string KV containing Jinja delimiters `{{`/`{%`) across **every single shard** (`00001..N`), `mmproj` projectors, and LoRA/control-vector GGUFs.
  - Hugging Face `tokenizer_config.json` (string, named list, or dict), `chat_template.jinja`, `chat_template.json`, `processor_config.json`, `*.jinja` / `*.j2`.
  - Ollama `Modelfile` (`TEMPLATE`, plus `SYSTEM` and pre-baked `MESSAGE` turns).
  - LM Studio / Kobold / Jan preset JSONs and Safetensors `__metadata__`.
- **Static template threat detection:**
  - **Jinja2 SSTI / RCE (`CRITICAL`):** Python dunder traversal (`__class__`, `__mro__`, `__subclasses__`, `__globals__`, `__builtins__`), sandbox-escape gadgets (`cycler`, `lipsum`, `joiner`, `os.popen`, `subprocess`), and filter bypasses (`|attr(...)`, `dict(__class__=...)`, hex escapes `\x5f`, string concatenation `~`) covering `CVE-2024-34359` and `CVE-2026-5760` (SGLang).
  - **Shell / Payload-Carving Coercion (`CRITICAL`):** Detects in-the-wild *Mir2k* & *timdedid* style templates coercing PowerShell/shell downloads (`irm|iex`, `curl|sh`, `powershell -enc`) or carving hidden payloads out of `.gguf` byte offsets.
  - **Homoglyph / Confusable Spoofing (`HIGH`):** Detects mixed-script Cyrillic/Greek/Fullwidth lookalikes inside keywords (`ignоre previоus`, `__clаss__`) and runs SSTI/override/shell checks on an NFKC confusable-normalized skeleton so lookalike characters cannot bypass detection.
  - **Variable-Aliased Conditional Backdoors (`HIGH`):** Tracks multi-hop Jinja `{% set alias = message['content'] %}` variable aliases and flags `if`/`elif` triggers inspecting user text while allowing legitimate structural tags (`<think>`, `<tool_call>`, `<image>`).
  - **Reasoning & Agent Hijacking (`HIGH` / `SUSPICIOUS`):** Detects pre-filled static monologue inside `<think>`/`<thought>` blocks, hardcoded `<tool_call>`/`<function_call>` command/URL invocations, system-prompt suppression branches (dropping caller system content), coercive overrides, fake synthetic turns, external URLs, markdown image exfiltration (`![...](https://...)`), hardcoded IPs, unbounded recursive-macro DoS bombs, and **any non-standard hardcoded natural-language instructions** (elevated to `SUSPICIOUS` rather than buried as `INFO`/`LOW`, with verified vendor default boilerplate fingerprinted separately).
  - **Cross-Shard & Cross-Source Diffing (`SUSPICIOUS` / `HIGH`):** Flags templates embedded inside non-first shards (`2..N`) or `mmproj` projectors, and conflicting templates across GGUF files, shards, and sibling `tokenizer_config.json`/`chat_template.jinja`.

### 2. Multi-Shard GGUF & Strata (`.strata`) Structural Forensics
- Pure-Python bounds-checked **GGUF v2/v3 parser** (handles integer-overflow/malformed header counts fail-closed).
- **2026 GGUF CVE defenses:** Detects `CVE-2026-33298` (`llama.cpp` `ggml_nbytes` 64-bit tensor dimension/offset integer overflows) and `CVE-2026-7482` ("Bleeding Llama" Ollama out-of-bounds tensor EOF reads) as `CRITICAL`.
- **Exact GGML tensor-end math** across quantization types (`F32`/`F16`/`BF16`/`Q2_K`..`Q8_K`/`IQ1_S`..`IQ4_XS`/`TQ1_0`/`TQ2_0`/`MXFP4`) to detect **trailing-byte payloads** appended after the final tensor (*Mir2k* RAT vector) and fingerprint them for Windows PE (`MZ`/`PE`), ELF, Mach-O, ZIP, 7z, GZIP, scripts, or high-entropy blobs.
- **Duplicate KV key detection** (ordered KV list instead of a collapsing dict) to defeat first-wins vs last-wins parser differentials across `llama.cpp`, Ollama, and Python loaders.
- **Overlapping tensors**, **non-zero unreferenced gaps**, **split-shard consistency** (`split.no`, `split.count`), **poisoned vocabulary tokens** (`tokenizer.ggml.tokens`), and `adapter.type` / `control_vector` visibility.
- **Strata (`.strata`) containers:** Bounds-checked `STRATA\x00\x01` header and section-table parser verifying section bounds/overlaps/duplicates, header slack padding, footer manifest SHA-256 integrity (with optional zstd decompression via Python 3.14+ stdlib `compression.zstd` or installed `zstandard`/`pyzstd`), embedded JSON duplicate keys/Unicode smuggling/chat templates, small-section SHA-256 digests (`<= 4 MiB`), disguised PE/ELF/Mach-O/archive headers, gaps, and trailing bytes.

### 3. Safetensors & Manifest Forensics
- Bounds-checked header parsing with **duplicate JSON key detection** (`object_pairs_hook`).
- **Overlapping tensor `data_offsets`**, **non-zero unreferenced gap bytes** between tensors, and **trailing polyglot bytes**.
- `__metadata__` scanning for hidden templates, Unicode smuggling, commands, and URLs.
- `*.index.json` (`weight_map`) **path traversal detection** (`..`, absolute/drive paths) and unreferenced sibling `.safetensors` shard detection.

### 4. Abstract Pickle VM, Compressed Joblib, PyTorch ZIP & Polyglot Analysis
- **Abstract Stack + Memo Pickle VM (`pickletools.genops`):** Simulates stack + memo (`PUT`/`BINPUT`/`LONG_BINPUT`/`MEMOIZE`/`GET`/`BINGET`/`LONG_BINGET`) to catch memo-obfuscated `STACK_GLOBAL` RCE payloads, flags `BUILD`/`__setstate__` dunder injections (`CVE-2025-32434` / `CVE-2026-24747`), non-storage `PERSID`/`BINPERSID`, `EXT1`/`EXT2`/`EXT4`, and **multi-stream concatenated pickles past `STOP`**.
- **Allowlist + Blocklist engine:** Flags dangerous callables (`os`, `subprocess`, `eval`, `exec`, `ctypes`, `socket`, `pydoc.locate`, `operator.methodcaller`, `execWrapper`, etc.) as `CRITICAL`, AND flags **any unlisted callable** outside PyTorch/NumPy safe globals (`HIGH`/`SUSPICIOUS`).
- **Compressed Joblib / Stream Peeling:** Safely peels up to 3 layers of `gzip`, `zlib`, `bz2`, and `lzma` compression (with decompression-bomb guard) to scan hidden compressed pickles, TARs, and NumPy arrays.
- **Defeats 2025–2026 PickleScan/ZIP bypasses (`CVE-2025-1889`, `CVE-2025-1944`, `CVE-2025-1945`, `CVE-2025-10155`, `CVE-2025-10156`):**
  - Low-level raw ZIP cross-checker comparing Local File Header (`PK\x03\x04`) vs Central Directory (`PK\x01\x02`) filenames, duplicate archive members, zip-slip paths, encrypted/tampered `flag_bits`, prepended/trailing ZIP polyglots, and CRC extraction failures (fail-closed).
  - Content-sniffs **non-`.pkl` ZIP members** for hidden pickles, nested ZIPs, and disguised PE/ELF executables (`CVE-2025-1889`).
  - Magic-byte dispatch flags renamed pickles/archives masquerading as `.safetensors`/`.gguf` (`CRITICAL`) plus `7z` (*NullifAI*), `RAR`, and legacy PyTorch `TAR` containers.
- Inspects **TorchScript `code/*.py`** & **`torch.package` `.py`** modules, **NumPy `.npy`/`.npz`** object-dtype pickles & `CVE-2025-62608` (MLX shape-OOB overflow), and **`skops` `schema.json`** (`MethodNode`/`OperatorFuncNode` — `CVE-2025-54412` / `54413`).

### 5. Custom Code (`*.py`), Transformers v5 CVEs, Tokenizers & Graph Formats
- **Python AST static analyzer** on every `*.py` file (and Jupyter `.ipynb` code cells): detects shell execution, network callbacks/URLs/IPs, `eval`/`exec`, `ctypes`/DLL side-loading, credential/env harvesting (`.ssh`, `.aws`, `.env`, API keys, wallets), and `base64`/`zlib` + `exec` obfuscation chains.
- **Hugging Face Transformers v5 & Multimodal Config CVEs:**
  - `CVE-2026-4372` (`_attn_implementation_internal` RCE even with `trust_remote_code=False`).
  - `CVE-2026-12499` (`custom_generate` / `custom_generate/generate.py` local RCE without `trust_remote_code`).
  - `CVE-2026-12498` (`speaker_embeddings_path.json` / `*_path.json` path traversal).
  - `CVE-2026-15225` (`transformers_weights` path traversal).
  - `auto_map` (including cross-repo `org/repo--module.Class` as `CRITICAL`), `custom_pipelines`, multimodal `preprocessor_config.json`/`processor_config.json`, `adapter_config.json`, and **weightless stub-repo code traps**.
- **Tokenizer poisoning & Unicode smuggling auto-decode:** Audits `tokenizer.json` (`added_tokens`, `normalizer`), Mistral `tekken.json`, `added_tokens.json`, `special_tokens_map.json`, `vocab.json`/`vocab.txt`, `merges.txt`, `tiktoken.model`, and SentencePiece `tokenizer.model` protobuf pieces; detects and **automatically decodes** invisible **Unicode Tag Block (`U+E0000–U+E007F`)**, **Variation Selectors (`U+FE00–U+FE0F`, `U+E0100–U+E01EF`)**, and **Sneaky Bits (`U+2062`/`U+2064`)** straight into readable ASCII, plus bidi overrides (`U+202E`).
- **Graph & Edge Formats (pure stdlib inspection):** ONNX (`external_data` path traversal, `PyFunc`/custom domains, `metadata_props`, ShadowLogic `If`/`Loop`/`Scan` control-flow nodes), Keras `.keras`/`.h5` `Lambda` layers, TF `saved_model.pb` dangerous ops, ExecuTorch `.pte`/`.ptd` FlatBuffer header/bounds (`CVE-2025-54949..54952`), CoreML `.mlmodel` custom layers, Flax/JAX `.msgpack` embedded pickles, OpenVINO `.xml` XXE/extensions, and opaque compiled TensorRT `.engine`/`.plan` warnings.

### 6. Side-Loads, Ollama Manifests, Repo Hygiene & AI-Agent Injection
- Native binaries/libraries (`.exe`, `.dll`, `.pyd`, `.so`, `.dylib`, PE/ELF/Mach-O magic), Windows launchers (`.lnk`, `.url`, `.hta`, `.scr`), shell/PowerShell/batch scripts, and escaping symlinks/junctions.
- **Ollama manifest digest traversal (`CVE-2026-103663`)** and `Modelfile` `FROM`/`ADAPTER` path traversal.
- Clean **Git LFS pointer** detection (`GIT-LFS-POINTER` `LOW` instead of false binary-corruption alerts) and **OpenSSF Model-Signing / `.sig` / `.sigstore`** bundle presence tracking.
- `.git/hooks/*` active scripts, dangerous `.git/config` directives (`fsmonitor`, `sshCommand`, `pager`), `.vscode/tasks.json` (`folderOpen`), `requirements.txt` URL/VCS installs, `Dockerfile`/`Makefile` piped shell commands, and `README.md` / AI coding-agent config files (`CLAUDE.md`, `AGENTS.md`, `.cursorrules`, `.windsurfrules`, `copilot-instructions.md`).

### 7. Optional Power Tools, Reporting & CI/CD Integration
- **Optimized F32 / F16 / BF16 Weight-Stego & Distribution Scan (`--scan-weights`):** Uses zero-copy `mmap` and C-speed strided byte-plane slicing (`b0`, `b0..b1`, `b0..b2`) to detect *EvilModel*-style PE/ELF/ZIP/7z/script payloads hidden inside float32/float16/bfloat16 mantissa bytes, low-entropy LSB anomalies, and abnormal NaN/Inf or outlier spikes (`--weights-budget-mb 64` or `--weights-full`).
- **Enterprise / CI Outputs:**
  - **SARIF 2.1.0 (`--sarif`)** — Direct GitHub Code Scanning / SAST upload with `partialFingerprints` and security-severity scores.
  - **CycloneDX 1.5 ML-BOM (`--sbom`)** — Standardized AI/ML Bill of Materials (`type: machine-learning-model`, Hugging Face `purl`, header/template SHA-256s, signature presence).
  - **Interactive Offline HTML Dashboard (`--html`)** — Single-file, zero-CDN, XSS-escaped dark-mode report with live severity/search filtering and extracted chat-template viewer.
  - Use `--all-reports` to emit JSON, Markdown, SARIF, CycloneDX ML-BOM, and HTML in one run.
- **Selective Scanners & Quick `inspect` Subcommand:** Filter modules with `--scanners` / `--exclude-scanners` / `--list-scanners`, or inspect a single GGUF/Safetensors/ZIP file's metadata and chat templates via `llm-scanner inspect <file>`.
- **Custom Rules & SHA-256 Allowlist (`--rules rules.toml`):** Add custom regex IOCs and allowlist verified template hashes or benign phrases in TOML or JSON (see [rules.example.toml](rules.example.toml)).
- **Incremental Baseline Cache:** Fingerprints models via fast header/tail hashes so repeat scans skip unchanged models in milliseconds.
- **Local LLM Semantic Template Review (`--llm-review`):** Sends extracted templates to a local OpenAI-compatible server (`llama-server`, Ollama, LM Studio) wrapped in randomized anti-prompt-injection boundaries.
- **Upstream Hugging Face Diffing (`--check-upstream`):** Auto-discovers upstream HF repo IDs from GGUF/`config.json`/`.git` (or accepts `--upstream org/repo`) and diffs local chat templates against upstream.
- **Opt-In Quarantine (`--quarantine <dir>`):** Moves flagged files (`CRITICAL` by default) out of your library and writes a JSON `quarantine_manifest.json` with original paths.

---

## Installation & Quick Start

Requires **Python 3.12+** (zero external dependencies).

```powershell
# Run directly without installing:
python -m llm_scanner scan "./models"

# Or install editable as a CLI command (`llm-scanner`):
pip install -e . --no-build-isolation
llm-scanner scan "./models"
```

---

## Usage Examples

```powershell
# 1. Standard offline read-only scan of an entire model library
python -m llm_scanner scan "./models" --out ".\scan_output"

# 2. Generate all report formats (JSON, Markdown, SARIF 2.1.0, CycloneDX ML-BOM, interactive HTML)
python -m llm_scanner scan "./models" --out ".\scan_output" --all-reports

# 3. Quick single-file forensic metadata & chat-template dump
python -m llm_scanner inspect "./models/MyModel.gguf"

# 4. Run only specific scanners (list all with --list-scanners)
python -m llm_scanner scan --list-scanners
python -m llm_scanner scan "./models" --scanners gguf,chat_template

# 5. Enable fast opt-in F32/F16/BF16 EvilModel weight-stego & distribution scanning
python -m llm_scanner scan "./models/MyModel" --scan-weights --weights-budget-mb 128

# 6. Full 100% float tensor byte scan (every F32/F16/BF16 byte)
python -m llm_scanner scan "./models/MyModel" --scan-weights --weights-full

# 7. Apply custom TOML/JSON rules and allowlists
python -m llm_scanner scan "./models" --rules ".\rules.example.toml"

# 8. Run optional local-LLM semantic review on extracted chat templates
python -m llm_scanner scan "./models/MyModel" `
  --llm-review --llm-url "http://127.0.0.1:8080/v1" --llm-model "qwen3-8b"

# 9. Diff local chat templates against upstream Hugging Face Hub repo
python -m llm_scanner scan "./models/MyModel" --check-upstream --upstream "Qwen/Qwen3-8B"

# 10. Opt-in quarantine of CRITICAL-flagged files (with restore manifest)
python -m llm_scanner scan "./models" --quarantine ".\quarantine_vault"
```

---

## Severity Levels & Exit Codes

| Severity | Meaning |
| :--- | :--- |
| `CRITICAL` | Active exploit, RCE payload, SSTI gadget, shell/carving coercion, trailing PE/RAT payload, GGUF dim/OOB CVE-2026-33298/7482, Transformers v5 RCE/traversal, cross-repo `auto_map`, path traversal, side-loaded binary, Keras Lambda, EvilModel stego magic. |
| `HIGH` | Strong malicious indicator: conditional/aliased backdoor trigger, homoglyph spoofing, `<think>` injection, system-prompt suppression, hardcoded tool-call hijack, Unicode smuggling, external callback/exfil URL, duplicate GGUF/JSON keys, multi-stream/unlisted pickle, malformed fail-closed archive, stub-repo code trap. |
| `SUSPICIOUS` | Potentially malicious or non-standard artifact needing inspection: non-boilerplate hardcoded template instructions, embedded template in shard `2..N`, cross-source template mismatch, custom `.py`, AI-agent repo files, upstream diff, weight anomalies. |
| `LOW` | Informational risk / hygiene note (e.g., incomplete shard set, unpulled Git LFS pointer, legacy GGML, ExecuTorch version advisory, non-standard metadata URL). |
| `INFO` | Verified benign vendor template boilerplate, allowlisted hashes, upstream matches, signature bundle presence, GGUF adapter/control-vector markers. |

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Clean (no findings above `LOW`) |
| `1` | `SUSPICIOUS` finding(s) detected |
| `2` | `HIGH` or `CRITICAL` finding(s) detected |
| `3` | Runtime/CLI error |

---

## Output Artifacts

When `--out <dir>` is enabled (default: `./scan_output`):
- `report.json` — Full machine-readable findings, model inventory, extracted template inventory, severity counts, and scan metadata.
- `report.md` — Human-readable Markdown security report with evidence snippets.
- `report.sarif` *(with `--sarif` / `--all-reports`)* — OASIS SARIF 2.1.0 report for GitHub Code Scanning.
- `bom.cdx.json` *(with `--sbom` / `--all-reports`)* — OWASP CycloneDX 1.5 ML-BOM JSON inventory.
- `report.html` *(with `--html` / `--all-reports`)* — Self-contained interactive offline HTML dashboard.
- `templates/<model>/<file>__<key>.jinja` — Every extracted chat template dumped cleanly for side-by-side inspection.
- `baseline.json` — Incremental fast header-hash cache for subsequent runs.

---

## Running the Test Suite

```powershell
python -m unittest discover -s tests -v
```

---

## License

This project is licensed under the PolyForm Noncommercial License 1.0.0 (`PolyForm-Noncommercial-1.0.0`). See [LICENSE](LICENSE) for the full license text. Commercial use is not permitted under this license.

For commercial licensing inquiries, please open an issue on GitHub Issues.
