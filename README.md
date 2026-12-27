# sr-ncnn-vulkan-models

Official ncnn model weights for [sr-vulkan](https://github.com/MoeCodeLab/sr-vulkan) and [sr-ncnn-vulkan-GUI](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI).

## Directory Layout

All `.param` and `.bin` weight pairs live under `models/<model_dir>/<file_name>.{param,bin}`.

## Model Manifest (`manifest.json`)

`manifest.json` records every published model pair's relative path, byte size, SHA-256 checksum, and per-model version number for single-model download and integrity verification in `sr-ncnn-vulkan-GUI`.

After adding or updating model weights under `models/`, regenerate the manifest:

```bash
python scripts/generate_manifest.py
```

To verify `manifest.json` is up to date without modifying it:

```bash
python scripts/generate_manifest.py --check
```

## Publishing Non-Built-In Models (`extra_models.json`)

If you add a new `.param`/`.bin` pair under `models/` that is **not** yet built into `sr-vulkan`, register its parameters in `extra_models.json` keyed by its relative stem under `models/`:

```json
{
  "other/Anime/4x_MyNewModel_fp16": {
    "display_name": "4x MyNewModel (fp16)",
    "engine": "realesrgan",
    "scale": 4,
    "prepadding": 10,
    "noise": -1,
    "min_sr_vulkan_version": "3.1.0",
    "tags": ["anime", "video"]
  }
}
```

Then run `python scripts/generate_manifest.py`. `sr-ncnn-vulkan-GUI` will automatically discover these entries from `manifest.json`, allow one-click download, run the 16×16 CPU isolated smoke test, and hot-register them via `sr_vulkan.registerModel()`.
