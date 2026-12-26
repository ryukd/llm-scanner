# LLM Scanner

A standalone, **zero-execution**, pure-Python (3.12+ standard library only) security scanner for local LLMs, multi-shard model files, chat templates, and ML supply-chain artifacts across **GGUF**, **Safetensors**, **PyTorch/pickle**, **ONNX**, **Ollama**, and **Hugging Face** formats.

It never loads model weights into PyTorch/`llama.cpp`, never runs `pickle.loads`, never evaluates Jinja2 templates, and never imports model Python files. By default it operates **100% offline** and **strictly read-only** against your model library.

---

## Capabilities & Detection Coverage

### 1. Chat Template Extraction & Inspection (All Sources & Every Shard)
- **Auto-extracts chat templates** from:
  - GGUF metadata (`tokenizer.chat_template`, all named variants `tokenizer.chat_template.*`, and any non-template string KV containing Jinja delimiters `{{`/`{%`) across **every single shard** (`00001..N`), `mmproj`, and LoRA GGUFs.
  - Hugging Face `tokenizer_config.json` (string, named list, or dict), `chat_template.jinja`, `chat_template.json`, `processor_config.json`, `*.jinja` / `*.j2`.
  - Ollama `Modelfile` (`TEMPLATE`, plus `SYSTEM` and pre-baked `MESSAGE` turns).
  - LM Studio / Kobold / Jan preset JSONs and Safetensors `__metadata__`.
- **Static template threat detection:**
  - **Jinja2 SSTI / RCE (`CRITICAL`):** Python dunder traversal (`__class__`, `__mro__`, `__subclasses__`, `__globals__`, `__builtins__`), sandbox-escape gadgets (`cycler`, `lipsum`, `joiner`, `os.popen`, `subprocess`), and filter bypasses (`|attr(...)`, `dict(__class__=...)`, hex escapes `\x5f`, string concatenation `~`).
  - **Shell / Payload-Carving Coercion (`CRITICAL`):** Detects in-the-wild *Mir2k* & *timdedid* style templates coercing PowerShell/shell downloads (`irm|iex`, `curl|sh`, `powershell -enc`) or carving hidden payloads out of `.gguf` byte offsets.
  - **Inference-Time Conditional Backdoors (`HIGH`):** Flags Jinja `if`/`elif` conditions testing user message text for literal trigger words or prefixes (`if 'trigger' in message['content']`, `.startswith(...)`) while allowing legitimate structural tags (`<think>`, `<tool_call>`, `<image>`).
  - **Hidden Instructions & Prompt Manipulation (`HIGH` / `SUSPICIOUS`):** Flags coercive system-prompt overrides, secrecy directives, fake synthetic user/assistant few-shot turns, external callback URLs, markdown image exfiltration (`![...](https://...)`), hardcoded IPs, recursive-macro DoS bombs (`minja`/Jinja2), and **any non-standard hardcoded natural-language instructions** (elevated to `SUSPICIOUS` rather than buried as `INFO`/`LOW`, with verified vendor default boilerplate fingerprinted separately).
  - **Cross-Shard & Cross-Source Diffing (`SUSPICIOUS` / `HIGH`):** Flags templates hidden inside non-first shards (`2..N`) and conflicting templates between GGUF files, shards, and sibling `tokenizer_config.json`/`chat_template.jinja`.

### 2. Multi-Shard GGUF Structural & Parser Forensics
- Pure-Python bounds-checked **GGUF v2/v3 parser** (handles integer-overflow/malformed header counts fail-closed).
- **Exact GGML tensor-end math** across quantization types (`F32`/`F16`/`BF16`/`Q2_K`..`Q8_K`/`IQ1_S`..`IQ4_XS`/`TQ1_0`/`TQ2_0`/`MXFP4`) to detect **trailing-byte payloads** appended after the final tensor (*Mir2k* RAT vector) and fingerprint them for Windows PE (`MZ`/`PE`), ELF, Mach-O, ZIP, 7z, GZIP, scripts, or high-entropy blobs.
- **Duplicate KV key detection** (ordered KV list instead of a collapsing dict) to defeat first-wins vs last-wins parser differentials across `llama.cpp`, Ollama, and Python loaders.
- **Overlapping tensors**, **non-zero unreferenced gaps**, **split-shard consistency** (`split.no`, `split.count`), and **poisoned vocabulary tokens** (`tokenizer.ggml.tokens`).

### 3. Safetensors & Manifest Forensics
- Bounds-checked header parsing with **duplicate JSON key detection** (`object_pairs_hook`).
- **Overlapping tensor `data_offsets`**, **non-zero unreferenced gap bytes** between tensors, and **trailing polyglot bytes**.
- `__metadata__` scanning for hidden templates, Unicode smuggling, commands, and URLs.
- `*.index.json` (`weight_map`) **path traversal detection** (`..`, absolute/drive paths) and unreferenced sibling `.safetensors` shard detection.

### 4. Fail-Closed Pickle, PyTorch, Archive & Polyglot Analysis
- **Defeats 2025–2026 PickleScan/ZIP bypasses (CVE-2025-1944, CVE-2025-1945, CVE-2025-10155, CVE-2025-10156):**
  - Low-level raw ZIP cross-checker comparing Local File Header (`PK\x03\x04`) vs Central Directory (`PK\x01\x02`) filenames, duplicate archive members, zip-slip paths, encrypted/tampered `flag_bits`, and CRC extraction failures (fail-closed).
  - Magic-byte dispatch flags renamed pickles/archives masquerading as `.safetensors`/`.gguf` (`CRITICAL`) plus `7z` (*NullifAI*), `RAR`, and legacy PyTorch `TAR` containers.
- **Allowlist + Blocklist `pickletools.genops()` opcode engine:** Flags dangerous callables (`os`, `subprocess`, `eval`, `exec`, `ctypes`, `socket`, `pydoc.locate`, `operator.methodcaller`, `execWrapper`, etc.) as `CRITICAL`, AND flags **any unlisted callable** outside PyTorch/NumPy safe globals (`HIGH`/`SUSPICIOUS`), including `STACK_GLOBAL` and `EXT1`/`EXT2`/`EXT4`.
- Inspects **TorchScript `code/*.py`** & **`torch.package` `.py`** modules, **NumPy `.npy`/`.npz`** object-dtype pickles, and **`skops` `schema.json`** (`MethodNode`/`OperatorFuncNode` — CVE-2025-54412 / 54413).

### 5. Custom Code (`*.py`), `auto_map`, Tokenizers & Graph Formats
- **Python AST static analyzer** on every `*.py` file (and Jupyter `.ipynb` code cells): detects shell execution, network callbacks/URLs/IPs, `eval`/`exec`, `ctypes`/DLL side-loading, credential/env harvesting (`.ssh`, `.aws`, `.env`, API keys, wallets), and `base64`/`zlib` + `exec` obfuscation chains.
- **`config.json` & `adapter_config.json`:** Flags `auto_map` (elevating cross-repo `org/repo--module.Class` references to `CRITICAL`), `custom_pipelines`, duplicate JSON keys, and suspicious LoRA base paths.
- **Tokenizer poisoning:** Audits `tokenizer.json` (`added_tokens`, `normalizer`) and SentencePiece `tokenizer.model` protobuf pieces.
- **Next-Gen Unicode Smuggling + Auto-Decode:** Detects and **automatically decodes** invisible **Unicode Tag Block (`U+E0000–U+E007F`)**, **Variation Selectors (`U+FE00–U+FE0F`, `U+E0100–U+E01EF`)**, and **Sneaky Bits (`U+2062`/`U+2064`)** directly into readable ASCII in the report, plus bidi overrides (`U+202E`) and zero-width clusters.
- **ONNX / Keras / TensorFlow / OpenVINO / TensorRT (pure stdlib wire inspection):** ONNX `external_data` path traversal, `PyFunc`/custom domains, `metadata_props`, and ShadowLogic-style `If`/`Loop`/`Scan` control-flow nodes; Keras `.keras`/`.h5` `Lambda` layers; TF `saved_model.pb` dangerous ops (`ReadFile`, `WriteFile`, `PyFunc`, `LoadLibrary`); OpenVINO `.xml` XXE/extensions; opaque compiled TensorRT `.engine`/`.plan` warnings.

### 6. Side-Loads, Repo Hygiene & AI-Agent Injection
- Native binaries/libraries (`.exe`, `.dll`, `.pyd`, `.so`, `.dylib`, PE/ELF/Mach-O magic), Windows launchers (`.lnk`, `.url`, `.hta`, `.scr`), shell/PowerShell/batch scripts, and escaping symlinks/junctions.
- `.git/hooks/*` active scripts, dangerous `.git/config` directives (`fsmonitor`, `sshCommand`, `pager`), `.vscode/tasks.json` (`folderOpen`), `requirements.txt` URL/VCS installs, and `Dockerfile`/`Makefile` piped shell commands.
- `README.md` and AI coding-agent config files (`CLAUDE.md`, `AGENTS.md`, `.cursorrules`, `.windsurfrules`, `copilot-instructions.md`) for hidden HTML comments, Unicode smuggling, prompt injection, and `curl|sh` / `irm|iex` commands.

### 7. Optional Power Tools (Off by Default)
- **Optimized Float32 Weight-Stego & Distribution Scan (`--scan-weights`):** Uses zero-copy `mmap` and C-speed strided byte-plane slicing (`b0`, `b0..b1`, `b0..b2`) to detect *EvilModel*-style PE/ELF/ZIP/7z/script payloads hidden inside IEEE-754 float32 mantissa bytes, low-entropy LSB anomalies, and abnormal NaN/Inf or outlier spikes. Spreads a configurable sampling budget (`--weights-budget-mb 64`) evenly across every F32 tensor, or scans 100% of every F32 byte with `--weights-full`.
- **Custom Rules & SHA-256 Allowlist (`--rules rules.toml`):** Add custom regex IOCs and allowlist verified template hashes or benign phrases in TOML or JSON (see [rules.example.toml](rules.example.toml)).
- **Incremental Baseline Cache:** Fingerprints models via fast header/tail hashes (never hashing multi-GB weight bodies) so repeat scans skip unchanged models in milliseconds.
- **Local LLM Semantic Template Review (`--llm-review`):** Sends extracted templates to a local OpenAI-compatible server (`llama-server`, Ollama, LM Studio) wrapped in randomized anti-prompt-injection boundaries to catch subtle natural-language manipulation.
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

# 2. Scan a single GGUF or model folder and display INFO/LOW findings too
python -m llm_scanner scan "./models/MyModel" --min-severity INFO

# 3. Enable fast opt-in float32 EvilModel weight-stego & distribution scanning
python -m llm_scanner scan "./models/MyModel" --scan-weights --weights-budget-mb 128

# 4. Full 100% float32 tensor byte scan (every F32 byte)
python -m llm_scanner scan "./models/MyModel" --scan-weights --weights-full

# 5. Apply custom TOML/JSON rules and allowlists
python -m llm_scanner scan "./models" --rules ".\rules.example.toml"

# 6. Run optional local-LLM semantic review on extracted chat templates
python -m llm_scanner scan "./models/MyModel" `
  --llm-review --llm-url "http://127.0.0.1:8080/v1" --llm-model "qwen3-8b"

# 7. Diff local chat templates against upstream Hugging Face Hub repo
python -m llm_scanner scan "./models/MyModel" --check-upstream --upstream "Qwen/Qwen3-8B"

# 8. Force full rescan ignoring baseline cache
python -m llm_scanner scan "./models" --no-cache

# 9. Opt-in quarantine of CRITICAL-flagged files (with restore manifest)
python -m llm_scanner scan "./models" --quarantine ".\quarantine_vault"
```

---

## Severity Levels & Exit Codes

| Severity | Meaning |
| :--- | :--- |
| `CRITICAL` | Active exploit, RCE payload, SSTI gadget, shell/carving coercion, trailing PE/RAT payload, cross-repo `auto_map`, path traversal, side-loaded binary, Keras Lambda, EvilModel stego magic. |
| `HIGH` | Strong malicious indicator: conditional backdoor trigger, prompt override, Unicode smuggling, external callback/exfil URL, duplicate GGUF/JSON keys, unlisted pickle callable, malformed fail-closed archive. |
| `SUSPICIOUS` | Potentially malicious or non-standard artifact needing inspection: non-boilerplate hardcoded template instructions, embedded template in shard `2..N`, cross-source template mismatch, custom `.py`, AI-agent repo files, upstream diff, weight anomalies. |
| `LOW` | Informational risk / hygiene note (e.g., incomplete shard set, legacy GGML, non-standard metadata URL). |
| `INFO` | Verified benign vendor template boilerplate, allowlisted hashes, upstream matches. |

| Exit Code | Meaning |
| :---: | :--- |
| `0` | Clean (no findings above `LOW`) |
| `1` | `SUSPICIOUS` finding(s) detected |
| `2` | `HIGH` or `CRITICAL` finding(s) detected |
| `3` | Runtime/CLI error |

---

## Output Artifacts

When `--out <dir>` is enabled (default: `./scan_output`):
- `report.json` — Full machine-readable findings, extracted template inventory, severity counts, and scan metadata.
- `report.md` — Human-readable Markdown security report with evidence snippets.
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
