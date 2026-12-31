"""Generate or verify ``manifest.json`` for ``sr-ncnn-vulkan-models``.

Scans ``models/`` for ``.param`` / ``.bin`` pairs (single-pair SR models and
directory-bundled VFI/RIFE models under ``models/rife/<model_name>/``),
computes exact byte sizes and SHA-256 digests, attaches ``task`` (``"sr"`` or
``"vfi"``) and scenario ``tags`` (aligned with ``sr-vulkan/MODELS.md``), merges
optional ``extra_models.json`` registration metadata for non-built-in models,
and preserves per-model integer version numbers whenever a model's weight files
have not changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MODELS_ROOT_REL = "models"
EXTRA_MODELS_FILE = "extra_models.json"
SR_ENGINES = frozenset({"waifu2x", "realcugan", "realsr", "realesrgan"})
VFI_ENGINES = frozenset({"rife"})
VALID_ENGINES = SR_ENGINES | VFI_ENGINES
VALID_RIFE_VERSIONS = frozenset({"v1", "v2", "v3", "v4"})
SR_ONLY_FIELDS = frozenset({"scale", "prepadding", "noise"})
RIFE_ONLY_FIELDS = frozenset({"rife_version", "supports_timestep", "supports_uhd", "padding"})
# Top-level subdirectories under models/ where each model is a directory containing
# one or more .param/.bin pairs (e.g. models/rife/rife-v4.25/flownet.{param,bin}
# or models/rife/rife-v2.3/{flownet,contextnet,fusionnet}.{param,bin}).
DIRECTORY_MODEL_TASKS: dict[str, str] = {
    "rife": "vfi",
}
TAG_ORDER: tuple[str, ...] = (
    "anime",
    "manga",
    "illustration",
    "photo",
    "grayscale",
    "video",
    "vfi",
    "fast",
    "denoise",
    "auto",
)


def _engine_task(engine: str) -> str:
    return "vfi" if engine in VFI_ENGINES else "sr"


def _parse_bool(value: Any, *, field: str, stem: str, source_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"Invalid {field} for {stem!r} in {source_name}: expected boolean, got {value!r}"
        )
    return value


def _parse_int(value: Any, *, field: str, stem: str, source_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Invalid {field} for {stem!r} in {source_name}: expected integer, got {value!r}"
        )
    return value


def normalize_tags(raw_tags: list[str] | tuple[str, ...]) -> list[str]:
    """Deduplicate, lowercase, and canonically order model tags."""
    order_map = {tag: idx for idx, tag in enumerate(TAG_ORDER)}
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in raw_tags:
        slug = str(item or "").strip().lower()
        if slug and slug not in seen:
            seen.add(slug)
            cleaned.append(slug)
    cleaned.sort(key=lambda t: (order_map.get(t, len(order_map)), t))
    return cleaned


def infer_tags_for_stem(stem: str) -> list[str]:
    """Infer scenario tags for a model stem based on ``sr-vulkan/MODELS.md``."""
    lower = stem.strip().replace("\\", "/").strip("/").lower()
    parts = lower.split("/")
    fname = parts[-1]
    tags: list[str] = []

    def _add(*items: str) -> None:
        for item in items:
            if item not in tags:
                tags.append(item)

    if lower.startswith("ani4k/"):
        _add("anime", "video", "fast")
    elif lower.startswith("apisr/"):
        _add("anime", "illustration", "denoise")
    elif lower.startswith("clearreality/"):
        _add("photo", "fast")
    elif lower.startswith("janai/anime/"):
        _add("anime", "video", "fast")
        if "_sd_" in fname:
            _add("denoise")
    elif lower.startswith("janai/illustration/"):
        _add("illustration")
        if "span" in fname:
            _add("fast")
        if "denoise" in fname:
            _add("denoise")
    elif lower.startswith("janai/manga/"):
        _add("manga", "grayscale")
    elif lower.startswith("nmkd/"):
        _add("photo")
    elif lower.startswith("nomos/"):
        _add("photo")
        if "span" in fname:
            _add("fast")
        if "strong" in fname or "webphoto" in fname:
            _add("denoise")
    elif lower.startswith("other/anime/"):
        if "modernspanimation" in fname:
            _add("anime", "video", "fast")
        else:
            _add("anime", "illustration")
    elif lower.startswith("other/manga/"):
        _add("manga", "grayscale")
    elif lower.startswith("other/photo/"):
        _add("photo")
        if "ultrasharp-fp16" in fname:
            _add("illustration")
        if "lite" in fname:
            _add("fast")
    elif lower.startswith("realcugan/models-nose/"):
        _add("anime", "illustration", "fast")
    elif lower.startswith("realcugan/"):
        _add("anime", "illustration")
        if "denoise" in fname and "no-denoise" not in fname:
            _add("denoise")
    elif lower.startswith("realesrgan/"):
        if "animevideov3" in fname:
            _add("anime", "video", "fast")
        elif "x4plus-anime" in fname:
            _add("anime", "illustration", "denoise")
        else:
            _add("photo", "denoise")
    elif lower.startswith("realsr/"):
        _add("photo")
    elif lower.startswith("rife/"):
        _add("video", "vfi")
        if "anime" in fname:
            _add("anime")
        if "lite" in fname or "fast" in fname:
            _add("fast")
    elif lower.startswith("waifu2x/models-upconv_7_photo/"):
        _add("photo", "fast")
        if fname.startswith("noise"):
            _add("denoise")
    elif lower.startswith("waifu2x/models-upconv_7_anime"):
        _add("anime", "fast")
        if fname.startswith("noise"):
            _add("denoise")
    elif lower.startswith("waifu2x/models-cunet/"):
        _add("anime")
        if "scale2.0x" in fname:
            _add("illustration")
        if fname.startswith("noise"):
            _add("denoise")
    elif lower.startswith("waifu2x/"):
        _add("anime")
        if fname.startswith("noise"):
            _add("denoise")

    return normalize_tags(tags)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _load_existing_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _load_extra_models(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must contain a JSON object mapping model stems to metadata")

    normalized: dict[str, dict[str, Any]] = {}
    for raw_stem, meta in raw.items():
        stem = str(raw_stem).strip().replace("\\", "/").strip("/")
        if not stem:
            raise ValueError(f"Empty model stem in {path.name}")
        if not isinstance(meta, dict):
            raise ValueError(f"Metadata for {stem!r} in {path.name} must be a JSON object")

        engine = str(meta.get("engine", "")).strip().lower()
        if engine not in VALID_ENGINES:
            raise ValueError(
                f"Invalid engine for {stem!r} in {path.name}: {engine!r} "
                f"(expected one of {sorted(VALID_ENGINES)})"
            )

        expected_task = _engine_task(engine)
        raw_task = meta.get("task")
        if raw_task is not None:
            task_str = str(raw_task).strip().lower()
            if task_str != expected_task:
                raise ValueError(
                    f"Task mismatch for {stem!r} in {path.name}: "
                    f"task={task_str!r} conflicts with engine={engine!r} (expected {expected_task!r})"
                )

        display_name = str(meta.get("display_name", "") or "").strip() or Path(stem).name
        entry: dict[str, Any] = {
            "display_name": display_name,
            "engine": engine,
        }

        if engine in SR_ENGINES:
            bad_fields = sorted(RIFE_ONLY_FIELDS & set(meta))
            if bad_fields:
                raise ValueError(
                    f"RIFE-only fields {bad_fields} are not allowed for SR engine {engine!r} "
                    f"on {stem!r} in {path.name}"
                )
            scale = _parse_int(meta.get("scale", 0), field="scale", stem=stem, source_name=path.name)
            if scale < 1 or scale > 8:
                raise ValueError(f"Invalid scale for {stem!r} in {path.name}: {scale}")

            prepadding = _parse_int(
                meta.get("prepadding", -1), field="prepadding", stem=stem, source_name=path.name
            )
            if prepadding < -1:
                raise ValueError(f"Invalid prepadding for {stem!r} in {path.name}: {prepadding}")

            noise = _parse_int(meta.get("noise", -1), field="noise", stem=stem, source_name=path.name)
            if noise < -1:
                raise ValueError(f"Invalid noise for {stem!r} in {path.name}: {noise}")

            entry["scale"] = scale
            entry["prepadding"] = prepadding
            entry["noise"] = noise
        elif engine == "rife":
            bad_fields = sorted(SR_ONLY_FIELDS & set(meta))
            if bad_fields:
                raise ValueError(
                    f"SR-only fields {bad_fields} are not allowed for engine 'rife' "
                    f"on {stem!r} in {path.name}"
                )
            rife_version = str(meta.get("rife_version", "") or "").strip().lower()
            if rife_version not in VALID_RIFE_VERSIONS:
                raise ValueError(
                    f"Invalid rife_version for {stem!r} in {path.name}: {rife_version!r} "
                    f"(expected one of {sorted(VALID_RIFE_VERSIONS)})"
                )
            if "supports_timestep" in meta:
                supports_timestep = _parse_bool(
                    meta["supports_timestep"],
                    field="supports_timestep",
                    stem=stem,
                    source_name=path.name,
                )
            else:
                supports_timestep = rife_version == "v4"

            if "supports_uhd" in meta:
                supports_uhd = _parse_bool(
                    meta["supports_uhd"],
                    field="supports_uhd",
                    stem=stem,
                    source_name=path.name,
                )
            else:
                supports_uhd = True

            entry["rife_version"] = rife_version
            entry["supports_timestep"] = supports_timestep
            entry["supports_uhd"] = supports_uhd

            if meta.get("padding") is not None:
                padding = _parse_int(
                    meta["padding"], field="padding", stem=stem, source_name=path.name
                )
                if padding < 0:
                    raise ValueError(f"Invalid padding for {stem!r} in {path.name}: {padding}")
                entry["padding"] = padding

        min_ver = str(meta.get("min_sr_vulkan_version", "") or "").strip()
        if min_ver:
            entry["min_sr_vulkan_version"] = min_ver
        raw_tags = meta.get("tags")
        if raw_tags is not None:
            if not isinstance(raw_tags, list):
                raise ValueError(f"Invalid tags for {stem!r} in {path.name}: expected list")
            cleaned_tags = normalize_tags(raw_tags)
            if cleaned_tags:
                entry["tags"] = cleaned_tags
        normalized[stem] = entry
    return normalized


def _file_signature(files: list[dict[str, Any]]) -> tuple[tuple[str, int, str], ...]:
    return tuple(
        (
            str(entry.get("local_path", "")),
            int(entry.get("size", 0)),
            str(entry.get("sha256", "")),
        )
        for entry in files
    )


def _next_catalog_version(prev_version: str, now_utc: datetime) -> str:
    prefix = now_utc.strftime("%Y.%m.%d")
    if prev_version.startswith(f"{prefix}."):
        suffix = prev_version[len(prefix) + 1 :]
        if suffix.isdigit():
            return f"{prefix}.{int(suffix) + 1}"
    return f"{prefix}.1"


def build_manifest(
    repo_root: Path,
    existing: dict[str, Any] | None = None,
    *,
    extra_models_path: Path | None = None,
) -> dict[str, Any]:
    """Scan ``<repo_root>/models`` and construct a normalized manifest dict."""
    models_root = repo_root / MODELS_ROOT_REL
    if not models_root.is_dir():
        raise FileNotFoundError(f"Models directory not found: {models_root}")

    extra_path = extra_models_path or (repo_root / EXTRA_MODELS_FILE)
    extra_models = _load_extra_models(extra_path)

    prev = existing or {}
    prev_models = prev.get("models")
    if not isinstance(prev_models, dict):
        prev_models = {}

    entries: dict[str, dict[str, Any]] = {}
    missing_pairs: list[str] = []

    param_files = sorted(
        models_root.rglob("*.param"),
        key=lambda p: p.relative_to(models_root).as_posix(),
    )
    seen_bins: set[Path] = set()
    grouped_pairs: dict[str, tuple[str, list[tuple[Path, Path]]]] = {}

    for param_path in param_files:
        bin_path = param_path.with_suffix(".bin")
        if not bin_path.is_file():
            missing_pairs.append(param_path.relative_to(repo_root).as_posix())
            continue
        if b"\r" in param_path.read_bytes():
            raise ValueError(
                f"CR/CRLF line endings detected in {param_path.relative_to(repo_root).as_posix()}; "
                "normalize to LF (e.g. `git add --renormalize . && git checkout -- models`) "
                "so manifest checksums match raw LF blobs in Git."
            )
        seen_bins.add(bin_path.resolve())

        rel_param = param_path.relative_to(models_root)
        top_dir = rel_param.parts[0].lower() if len(rel_param.parts) > 1 else ""
        if top_dir in DIRECTORY_MODEL_TASKS:
            task = DIRECTORY_MODEL_TASKS[top_dir]
            rel_parent = param_path.parent.relative_to(models_root)
            if len(rel_parent.parts) < 2:
                raise ValueError(
                    f"Directory-bundled {task!r} model files must be placed inside a model "
                    f"subdirectory (e.g. {MODELS_ROOT_REL}/{top_dir}/<model_name>/): "
                    f"{param_path.relative_to(repo_root).as_posix()}"
                )
            model_key = rel_parent.as_posix()
        else:
            task = "sr"
            model_key = rel_param.with_suffix("").as_posix()

        bucket = grouped_pairs.get(model_key)
        if bucket is None:
            grouped_pairs[model_key] = (task, [(param_path, bin_path)])
        else:
            bucket[1].append((param_path, bin_path))

    for model_key in sorted(grouped_pairs):
        task, pair_list = grouped_pairs[model_key]
        files: list[dict[str, Any]] = []
        total_size = 0
        for param_path, bin_path in pair_list:
            for file_path in (param_path, bin_path):
                size = file_path.stat().st_size
                total_size += size
                files.append(
                    {
                        "repo_path": file_path.relative_to(repo_root).as_posix(),
                        "local_path": file_path.relative_to(models_root).as_posix(),
                        "size": size,
                        "sha256": _sha256_file(file_path),
                    }
                )

        version = 1
        old_entry = prev_models.get(model_key)
        if isinstance(old_entry, dict):
            old_version = int(old_entry.get("version", 1) or 1)
            old_files = old_entry.get("files")
            if isinstance(old_files, list) and _file_signature(old_files) == _file_signature(files):
                version = old_version
            else:
                version = old_version + 1

        extra_meta = extra_models.get(model_key)
        if extra_meta is not None:
            meta_task = _engine_task(extra_meta["engine"])
            if meta_task != task:
                raise ValueError(
                    f"Model {model_key!r} is detected as task={task!r}, but {extra_path.name} "
                    f"registers it with engine={extra_meta['engine']!r} (task={meta_task!r})"
                )

        if extra_meta is not None and extra_meta.get("tags"):
            tags = list(extra_meta["tags"])
        else:
            tags = infer_tags_for_stem(model_key)

        model_entry: dict[str, Any] = {
            "task": task,
            "version": version,
            "total_size": total_size,
            "tags": tags,
            "files": files,
        }
        if extra_meta is not None:
            reg_block = {k: v for k, v in extra_meta.items() if k != "tags"}
            model_entry["register"] = reg_block
        entries[model_key] = model_entry

    orphan_bins = [
        p.relative_to(repo_root).as_posix()
        for p in sorted(models_root.rglob("*.bin"))
        if p.resolve() not in seen_bins
    ]
    if missing_pairs or orphan_bins:
        details = []
        if missing_pairs:
            details.append(f".param without .bin: {missing_pairs}")
        if orphan_bins:
            details.append(f".bin without .param: {orphan_bins}")
        raise ValueError("Unpaired model files detected: " + "; ".join(details))

    unknown_extra = sorted(set(extra_models) - set(entries))
    if unknown_extra:
        raise ValueError(
            f"Entries in {extra_path.name} not found under {MODELS_ROOT_REL}/: {unknown_extra}"
        )

    unchanged = (
        prev.get("schema_version") == SCHEMA_VERSION
        and prev.get("models_root") == MODELS_ROOT_REL
        and prev_models == entries
        and isinstance(prev.get("catalog_version"), str)
        and isinstance(prev.get("generated_at"), str)
    )
    if unchanged:
        catalog_version = str(prev["catalog_version"])
        generated_at = str(prev["generated_at"])
    else:
        now_utc = datetime.now(timezone.utc)
        catalog_version = _next_catalog_version(str(prev.get("catalog_version", "")), now_utc)
        generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": SCHEMA_VERSION,
        "catalog_version": catalog_version,
        "generated_at": generated_at,
        "models_root": MODELS_ROOT_REL,
        "models": entries,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generating or checking ``manifest.json``."""
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Generate or verify models manifest.json")
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Manifest output path (defaults to <root>/manifest.json)",
    )
    parser.add_argument(
        "--extra-models",
        type=Path,
        default=None,
        help="Optional extra_models.json path (defaults to <root>/extra_models.json)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the existing manifest.json matches files on disk",
    )
    args = parser.parse_args(argv)

    repo_root = args.root.resolve()
    output_path = (args.output or (repo_root / "manifest.json")).resolve()
    extra_path = args.extra_models.resolve() if args.extra_models else None
    existing = _load_existing_manifest(output_path)
    manifest = build_manifest(repo_root, existing=existing, extra_models_path=extra_path)
    rendered = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"

    if args.check:
        if not output_path.is_file():
            print(f"Manifest missing: {output_path}", file=sys.stderr)
            return 1
        with output_path.open("r", encoding="utf-8", newline="") as fh:
            current_text = fh.read()
        if current_text != rendered:
            print(f"Manifest out of date: {output_path}", file=sys.stderr)
            return 1
        print(
            f"Manifest OK: {len(manifest['models'])} models "
            f"(catalog_version={manifest['catalog_version']})"
        )
        return 0

    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)
    print(
        f"Wrote {output_path}: {len(manifest['models'])} models "
        f"(catalog_version={manifest['catalog_version']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
