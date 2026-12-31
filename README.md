# sr-ncnn-vulkan-models

Official ncnn model weights for [sr-vulkan](https://github.com/MoeCodeLab/sr-ncnn-vulkan) and [sr-ncnn-vulkan-GUI](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI).

## Directory Layout

- **Super-Resolution (`task: "sr"`)**: single `.param` and `.bin` pair per model under `models/<model_dir>/<file_name>.{param,bin}` (manifest key: `<model_dir>/<file_name>`).
- **Frame Interpolation / RIFE (`task: "vfi"`)**: directory-bundled weights under `models/rife/<model_name>/` (manifest key: `rife/<model_name>`). All `.param`/`.bin` pairs inside the model directory are bundled into one entry — supporting both RIFE v4 (`flownet.{param,bin}`) and RIFE v1–v3 (`flownet`, `contextnet`, `fusionnet`).

## Model Manifest (`manifest.json`)

`manifest.json` (`schema_version: 1`) records every published model's `task` (`"sr"` or `"vfi"`), relative file paths, byte sizes, SHA-256 checksums, scenario `tags`, and per-model version number for single-model download and integrity verification in `sr-ncnn-vulkan-GUI`.

After adding or updating model weights under `models/`, regenerate the manifest:

```bash
python scripts/generate_manifest.py
```

To verify `manifest.json` is up to date without modifying it:

```bash
python scripts/generate_manifest.py --check
```

## Publishing Non-Built-In Models (`extra_models.json`)

If you add a new model under `models/` that is **not** yet built into `sr-vulkan`, register its parameters in `extra_models.json` keyed by its manifest key (`<model_dir>/<file_name>` for SR models, or `rife/<model_name>` for RIFE models):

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
  },
  "rife/rife-v4.25": {
    "display_name": "RIFE v4.25",
    "engine": "rife",
    "rife_version": "v4",
    "supports_timestep": true,
    "supports_uhd": true,
    "padding": 64,
    "min_sr_vulkan_version": "3.2.0",
    "tags": ["video", "vfi"]
  }
}
```

RIFE fields:
- `engine`: `"rife"`
- `rife_version`: `"v1"` | `"v2"` | `"v3"` | `"v4"`
- `supports_timestep`: boolean (optional, defaults to `true` for `v4`, `false` otherwise)
- `supports_uhd`: boolean (optional, defaults to `true`)
- `padding`: non-negative integer (optional, e.g. `32` or `64`)

Then run `python scripts/generate_manifest.py`. `sr-ncnn-vulkan-GUI` will automatically discover these entries from `manifest.json`, allow one-click download, run the isolated smoke test, and hot-register them via `sr_vulkan.registerModel()`.
