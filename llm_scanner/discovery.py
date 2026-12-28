"""Auto-discovery of LLM model layouts, shard groups, magic bytes, and symlinks."""

from __future__ import annotations

import hashlib
import os
import re
import struct
from pathlib import Path

from .models import FileInfo, ModelUnit

SHARD_RE = re.compile(
    r"^(?P<base>.+?)[-_](?P<idx>\d{4,5})-of-(?P<total>\d{4,5})(?P<ext>\.[^.]+)$",
    re.IGNORECASE,
)
PART_RE = re.compile(
    r"^(?P<base>.+?)\.gguf\.part(?P<idx>\d+)of(?P<total>\d+)$",
    re.IGNORECASE,
)

MODEL_MARKER_FILES = {
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "adapter_config.json",
    "modelfile",
    "params.json",
    "tekken.json",
    "saved_model.pb",
    "model_index.json",
}

EXECUTABLE_EXTS = {
    ".exe",
    ".dll",
    ".pyd",
    ".so",
    ".dylib",
    ".msi",
    ".scr",
    ".com",
    ".cpl",
    ".ocx",
    ".sys",
}

SCRIPT_AND_SHORTCUT_EXTS = {
    ".ps1",
    ".psm1",
    ".psd1",
    ".bat",
    ".cmd",
    ".vbs",
    ".vbe",
    ".wsf",
    ".wsh",
    ".hta",
    ".js",
    ".jse",
    ".sh",
    ".bash",
    ".zsh",
    ".lnk",
    ".url",
    ".reg",
}

PICKLE_EXTS = {".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".dill", ".mar"}
TEXT_CONFIG_EXTS = {
    ".json",
    ".jinja",
    ".j2",
    ".tmpl",
    ".yaml",
    ".yml",
    ".toml",
    ".txt",
    ".md",
    ".cfg",
    ".ini",
    ".xml",
}


def compute_fast_header_hash(path: Path, size: int) -> str:
    """Hash first 64 KiB + last 16 KiB + size so multi-GB weights fingerprint in <1ms."""
    h = hashlib.sha256()
    h.update(str(size).encode("ascii"))
    try:
        with path.open("rb") as fh:
            h.update(fh.read(65536))
            if size > 65536:
                fh.seek(max(65536, size - 16384))
                h.update(fh.read(16384))
    except OSError:
        return ""
    return h.hexdigest()


def _looks_like_safetensors(header: bytes, size: int) -> bool:
    if len(header) < 16 or size < 16:
        return False
    hdr_len = struct.unpack("<Q", header[:8])[0]
    if hdr_len < 2 or hdr_len > 100 * 1024 * 1024 or (8 + hdr_len) > size:
        return False
    rest = header[8:].lstrip()
    return rest.startswith(b"{")


PROTO0_PICKLE_RE = re.compile(
    rb"^(?:c|\(?i)[A-Za-z_][A-Za-z0-9_.]*\r?\n[A-Za-z_][A-Za-z0-9_]*\r?\n"
    rb"(?:p\d+\r?\n|q.|[()NRt}\]]|S['\"]|I-?\d+\r?\n|V[^\r\n]*\r?\n|\x85|\x86|\x87|\x88|\x89|\x94|\x8c)"
)


def _looks_like_pickle(header: bytes) -> bool:
    if len(header) < 2:
        return False
    # Pickle proto 2..5: \x80\x02 .. \x80\x05
    if header[0] == 0x80 and header[1] in (2, 3, 4, 5):
        return True
    # Proto 0/1: GLOBAL ('c') / INST ('i') for ANY module, plus common dict/list starts
    if header.startswith((b"(dp0", b"(lp0", b"}q\x00", b"]q\x00")) or PROTO0_PICKLE_RE.match(header):
        return True
    return False


def _looks_like_tar(header: bytes) -> bool:
    return len(header) >= 265 and header[257:262] == b"ustar"


def _looks_like_git_lfs_pointer(header: bytes, size: int) -> bool:
    return size <= 1024 and header.startswith(b"version https://git-lfs.github.com/spec/v1")


def _looks_like_executorch(header: bytes) -> bool:
    # ExecuTorch .pte / .ptd: 4-byte root offset followed by ET\d\d or FT\d\d at offset 4
    if len(header) < 8:
        return False
    tag = header[4:8]
    return (
        len(tag) == 4
        and tag[:2] in (b"ET", b"FT")
        and 48 <= tag[2] <= 57
        and 48 <= tag[3] <= 57
    )


def _looks_like_zlib(header: bytes) -> bool:
    if len(header) < 2:
        return False
    cmf, flg = header[0], header[1]
    # Standard deflate zlib headers (78 01 / 78 5e / 78 9c / 78 da) passing RFC 1950 checksum
    return (cmf & 0x0F) == 8 and (cmf >> 4) <= 7 and ((cmf << 8) + flg) % 31 == 0


def sniff_file_type(path: Path, size: int) -> tuple[str, str]:
    """Detect file type primarily via magic bytes, falling back to name/extension."""
    ext = path.suffix.lower()
    name_lower = path.name.lower()
    header = b""
    try:
        with path.open("rb") as fh:
            header = fh.read(512)
    except OSError:
        return "unreadable", ""

    magic_hex = header[:16].hex()

    # Unpulled Git LFS pointers (avoid false INVALID-MAGIC alerts on LFS stubs)
    if _looks_like_git_lfs_pointer(header, size):
        return "git_lfs_pointer", magic_hex

    # Exact binary magic signatures first (catches disguised/renamed/Ollama blob files!)
    if header.startswith(b"GGUF"):
        return "gguf", magic_hex
    if header.startswith(b"STRATA\x00\x01"):
        return "strata", magic_hex
    if header.startswith(b"ggml") or header.startswith(b"ggmf") or header.startswith(b"ggjt"):
        return "ggml_legacy", magic_hex
    if header.startswith(b"\x89HDF\r\n\x1a\n"):
        return "hdf5", magic_hex
    if header.startswith(b"\x93NUMPY"):
        return "numpy", magic_hex
    if _looks_like_executorch(header):
        return "executorch", magic_hex
    if header.startswith(b"PK\x03\x04") or header.startswith(b"PK\x05\x06"):
        if ext == ".keras":
            return "keras_zip", magic_hex
        if ext == ".skops":
            return "skops", magic_hex
        if ext == ".npz":
            return "numpy_zip", magic_hex
        return "zip_archive", magic_hex
    if header.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "sevenzip", magic_hex
    if header.startswith(b"Rar!\x1a\x07"):
        return "rar_archive", magic_hex
    if header.startswith(b"\x1f\x8b\x08"):
        return "gzip_archive", magic_hex
    if header.startswith(b"BZh") and len(header) >= 4 and 49 <= header[3] <= 57:
        return "bz2_archive", magic_hex
    if header.startswith(b"\xfd7zXZ\x00"):
        return "lzma_archive", magic_hex
    if _looks_like_tar(header):
        return "tar_archive", magic_hex
    if header.startswith(b"MZ") and len(header) >= 64:
        if ext in EXECUTABLE_EXTS or b"PE\x00\x00" in header or b"This program" in header:
            return "pe_executable", magic_hex
    if header.startswith(b"\x7fELF"):
        return "elf_executable", magic_hex
    if header[:4] in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
        return "macho_executable", magic_hex
    if header.startswith(b"L\x00\x00\x00\x01\x14\x02\x00"):
        return "windows_shortcut", magic_hex
    if _looks_like_pickle(header):
        return "pickle", magic_hex
    if _looks_like_safetensors(header, size):
        return "safetensors", magic_hex
    if _looks_like_zlib(header) and ext in (".joblib", ".pkl", ".pickle", ".z", ".zlib", ".pt", ".pth", ".bin", ".ckpt", ""):
        return "zlib_archive", magic_hex

    # Extension / filename based types
    if ext == ".gguf":
        return "gguf_invalid", magic_hex
    if ext == ".strata":
        return "strata_invalid", magic_hex
    if ext == ".safetensors":
        return "safetensors_invalid", magic_hex
    if ext in (".pte", ".ptd"):
        return "executorch", magic_hex
    if ext == ".msgpack":
        return "flax_msgpack", magic_hex
    if ext in (".sig", ".sigstore", ".asc") or name_lower == "model.sig":
        return "signature_bundle", magic_hex
    if ext == ".onnx":
        return "onnx", magic_hex
    if name_lower == "saved_model.pb":
        return "tf_savedmodel", magic_hex
    if ext == ".pb":
        return "protobuf", magic_hex
    if name_lower.endswith(".model") and "tokenizer" in name_lower:
        return "sentencepiece", magic_hex
    if ext in (".engine", ".plan", ".trt"):
        return "tensorrt_engine", magic_hex
    if ext in (".mlmodel", ".mlpackage"):
        return "coreml", magic_hex
    if ext == ".py":
        return "python", magic_hex
    if ext == ".ipynb":
        return "notebook", magic_hex
    if name_lower == "modelfile" or name_lower.startswith("modelfile."):
        return "modelfile", magic_hex
    if ext in EXECUTABLE_EXTS:
        return "executable", magic_hex
    if ext in SCRIPT_AND_SHORTCUT_EXTS or header.startswith(b"#!"):
        return "script", magic_hex
    if ext in PICKLE_EXTS:
        return "pickle_candidate", magic_hex
    if ext == ".skops":
        return "skops", magic_hex
    if ext in (".h5", ".hdf5"):
        return "hdf5", magic_hex
    if ext == ".keras":
        return "keras_zip", magic_hex
    if ext == ".xml":
        return "xml", magic_hex
    if ext in (".jinja", ".j2", ".tmpl"):
        return "chat_template_file", magic_hex
    if ext == ".json":
        return "json", magic_hex
    if ext == ".md":
        return "markdown", magic_hex
    if ext in TEXT_CONFIG_EXTS or name_lower in ("dockerfile", "makefile", ".cursorrules", ".windsurfrules"):
        return "text_config", magic_hex

    # Check if an extensionless Ollama blob/manifest is JSON or text template
    stripped = header.lstrip()
    if stripped.startswith(b"{") and b'"' in header[:256]:
        if b'"schemaVersion"' in header and b'"layers"' in header:
            return "ollama_manifest", magic_hex
        return "json", magic_hex
    if b"{{" in header or b"{%" in header:
        return "chat_template_file", magic_hex

    return "other", magic_hex


def parse_shard_info(path: Path) -> tuple[str | None, int | None, int | None]:
    m = SHARD_RE.match(path.name)
    if m:
        return m.group("base"), int(m.group("idx")), int(m.group("total"))
    m = PART_RE.match(path.name)
    if m:
        return m.group("base"), int(m.group("idx")), int(m.group("total"))
    return None, None, None


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def inspect_file(path: Path, root_boundary: Path) -> FileInfo:
    is_sym = path.is_symlink()
    sym_target: str | None = None
    sym_escapes = False
    if is_sym:
        try:
            sym_target = os.readlink(path)
            resolved = path.resolve()
            sym_escapes = not _is_within(resolved, root_boundary)
        except OSError:
            sym_escapes = True

    try:
        st = path.stat()
        size = st.st_size
        mtime_ns = st.st_mtime_ns
    except OSError:
        size = 0
        mtime_ns = 0

    detected_type, magic_hex = sniff_file_type(path, size)
    _, shard_idx, shard_total = parse_shard_info(path)
    hdr_hash = compute_fast_header_hash(path, size) if size > 0 else ""

    return FileInfo(
        path=path,
        size=size,
        mtime_ns=mtime_ns,
        detected_type=detected_type,
        magic_hex=magic_hex,
        is_symlink=is_sym,
        symlink_target=sym_target,
        symlink_escapes=sym_escapes,
        header_sha256=hdr_hash,
        shard_index=shard_idx,
        shard_count=shard_total,
    )


def _infer_layout(files: list[FileInfo]) -> str:
    types = {f.detected_type for f in files}
    names = {f.path.name.lower() for f in files}
    if "gguf" in types or "gguf_invalid" in types:
        if any(f.shard_count and f.shard_count > 1 for f in files):
            return "gguf-sharded"
        return "gguf"
    if "strata" in types or "strata_invalid" in types:
        return "strata"
    if "safetensors" in types or "model.safetensors.index.json" in names:
        if "measurement.json" in names:
            return "exl2"
        if "adapter_config.json" in names:
            return "lora-adapter"
        return "huggingface-safetensors"
    if "onnx" in types:
        return "onnx"
    if "tf_savedmodel" in types or "keras_zip" in types or "hdf5" in types:
        return "tensorflow-keras"
    if "modelfile" in types:
        return "ollama"
    if "pickle" in types or "zip_archive" in types or "pickle_candidate" in types:
        return "pytorch-pickle"
    if names & MODEL_MARKER_FILES:
        return "huggingface-config"
    return "generic"


def discover_models(target: Path, follow_symlinks: bool = False) -> list[ModelUnit]:
    """Auto-detect single file, model directory, or recursive library of models."""
    target = target.resolve()
    if target.is_file():
        fi = inspect_file(target, target.parent)
        return [
            ModelUnit(
                name=target.stem,
                root_dir=target.parent,
                layout_type=_infer_layout([fi]),
                files=[fi],
            )
        ]

    # Collect all files grouped by immediate parent directory, keeping .git internals attached to their model dir
    dir_files: dict[Path, list[FileInfo]] = {}
    git_dirs_seen: set[Path] = set()

    for dirpath_str, dirnames, filenames in os.walk(target, followlinks=follow_symlinks):
        dirpath = Path(dirpath_str)

        # Keep .git/hooks and .git/config scannable, skip massive .git/objects packfiles
        if ".git" in dirpath.parts:
            rel_parts = dirpath.parts[dirpath.parts.index(".git") :]
            if len(rel_parts) >= 2 and rel_parts[1] not in ("hooks",):
                dirnames[:] = []
                continue
            model_owner = Path(*dirpath.parts[: dirpath.parts.index(".git")])
            git_dirs_seen.add(model_owner)
            for fname in filenames:
                fpath = dirpath / fname
                if rel_parts == (".git",) and fname.lower() != "config":
                    continue
                dir_files.setdefault(model_owner, []).append(inspect_file(fpath, target))
            continue

        # Skip virtualenv / cache junk if accidentally inside scan root
        dirnames[:] = [
            d for d in dirnames if d not in ("__pycache__", "node_modules", ".venv", "venv")
        ]

        if not filenames:
            continue

        # Attach files inside standard subdirectories (like .vscode, .github, templates, blobs) to parent if parent is a model dir
        owner = dirpath
        if dirpath != target and dirpath.name.lower() in (".vscode", ".github", "blobs", "manifests", "variables", "assets"):
            owner = dirpath.parent
            if owner.name.lower() == "manifests" and owner.parent != target.parent:
                owner = owner.parent

        for fname in filenames:
            fpath = dirpath / fname
            dir_files.setdefault(owner, []).append(inspect_file(fpath, target))

    units: list[ModelUnit] = []
    for owner_dir, files in sorted(dir_files.items()):
        # Special case: a directory containing multiple standalone unrelated single-file GGUFs
        gguf_files = [f for f in files if f.detected_type in ("gguf", "gguf_invalid")]
        non_gguf_markers = [f for f in files if f.path.name.lower() in MODEL_MARKER_FILES]

        if len(gguf_files) > 1 and not non_gguf_markers:
            # Group shards by shared base name; standalone GGUFs stay grouped per base or per file
            shard_groups: dict[str, list[FileInfo]] = {}
            extras: list[FileInfo] = [f for f in files if f not in gguf_files]
            for gf in gguf_files:
                base, idx, total = parse_shard_info(gf.path)
                key = base if (base and total and total > 1) else gf.path.stem
                shard_groups.setdefault(key, []).append(gf)

            # Attach mmproj files to the directory unit or sibling model if there's only 1 non-mmproj group
            non_mmproj_keys = [k for k in shard_groups if "mmproj" not in k.lower()]
            if len(non_mmproj_keys) <= 1:
                rel = owner_dir.relative_to(target) if owner_dir != target else Path(owner_dir.name)
                units.append(
                    ModelUnit(
                        name=str(rel).replace("\\", "/"),
                        root_dir=owner_dir,
                        layout_type=_infer_layout(files),
                        files=sorted(files, key=lambda f: str(f.path)),
                    )
                )
            else:
                # Multiple distinct GGUF models sitting flat in one folder
                mmproj_files = [f for k, flist in shard_groups.items() if "mmproj" in k.lower() for f in flist]
                for key, flist in sorted(shard_groups.items()):
                    if "mmproj" in key.lower():
                        continue
                    rel_prefix = "" if owner_dir == target else str(owner_dir.relative_to(target)).replace("\\", "/") + "/"
                    units.append(
                        ModelUnit(
                            name=f"{rel_prefix}{key}",
                            root_dir=owner_dir,
                            layout_type=_infer_layout(flist),
                            files=sorted(flist, key=lambda f: str(f.path)),
                        )
                    )
                if mmproj_files or extras:
                    rel = owner_dir.relative_to(target) if owner_dir != target else Path(owner_dir.name)
                    units.append(
                        ModelUnit(
                            name=f"{str(rel).replace(chr(92), '/')}/[shared-files]",
                            root_dir=owner_dir,
                            layout_type=_infer_layout(mmproj_files + extras),
                            files=sorted(mmproj_files + extras, key=lambda f: str(f.path)),
                        )
                    )
            continue

        rel = owner_dir.relative_to(target) if owner_dir != target else Path(owner_dir.name)
        units.append(
            ModelUnit(
                name=str(rel).replace("\\", "/"),
                root_dir=owner_dir,
                layout_type=_infer_layout(files),
                files=sorted(files, key=lambda f: str(f.path)),
            )
        )

    return units
