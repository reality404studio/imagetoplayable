# Phase 0: Environment & Reference Audit

## Execution Mode
- **Local Python + Vite/Three.js Pipeline** (no Google Colab required; reproducible `.ipynb` can be exported in Phase 6).
- **OS**: macOS (local workspace `/Users/rafaela/01_PROJECT_NOW/the wrong man`)
- **Python Environment**: `.venv` (managed by `uv`)

## Installed SDK & Library Versions
- `google-genai`: `3.8.0` (required `>=3.8.0` for Nano Banana 3 Interactions API)
- `numpy`: `2.5.5`
- `pillow`: `13.0.0`
- `opencv-python`: `5.1.0.95`
- `trimesh`: `5.2.3`
- `scipy`: `1.18.1`
- `matplotlib`: `3.11.2`
- `python-dotenv`: `1.2.4`

## Audited Official Cookbook Notebooks
| Notebook | Repository Path | Commit SHA | Commit Date (UTC) |
|---|---|---|---|
| Promptable Visual Perception | `google-gemini/cookbook/quickstarts/Promptable_visual_perception.ipynb` | `c065aec9cf13` | `2026-12-08T17:00:56Z` |
| Get Started Nano Banana | `google-gemini/cookbook/quickstarts/Get_Started_Nano_Banana.ipynb` | `c094b75972b5` | `2026-12-09T10:35:50Z` |

## Verified API Contract
- **Model ID**: `gemini-nano-banana-3`
- **API Version**: `v1beta` (`genai.Client(api_key=..., http_options={"api_version": "v1beta"})`)
- **Endpoint**: `client.interactions.create(...)`
- **Lossless Output**: `response_format={"type": "image", "mime_type": "image/png", "image_size": "1K"|"2K", ...}`
  - Required for masks, Hilbert-encoded metric depth, and camera-space surface normals to avoid JPEG 4:2:0 chroma artifacts.
- **Transparency**: `response_format={..., "background": "transparent"}` for RGBA sprite extraction.
- **Official Decoders Extracted**: `pipeline/official_pvp.py` (verbatim Cell 10, Apache 2.0):
  - `decode_hilbert_depth(...)` — pure-NumPy Hilbert semicircle projection + inverse Barron power transform (returns metric depth in meters)
  - `decode_surface_normals(..., convention="opengl")` — camera-space 3D surface normals (`+X right, +Y up, +Z toward camera`)
  - `decode_binary_mask`, `decode_palette_masks`, `decode_instance_masks`
  - `relight_with_normals(...)` — reference normal-based relighting function

## Security & Budget Guardrails
- `GEMINI_API_KEY` stored exclusively in `.env` (`chmod 600`, gitignored via `.gitignore`). Never printed or committed.
- **Hard Budget Cap**: `$6.50 USD` (~9,000–9,500 KRW, safely under 10,000 KRW ceiling).
- **Hard Call Limit**: `140` live calls.
- **Deterministic SHA-256 Cache**: `data/cache/<hash>/` prevents duplicate charges on repeated runs.
- **Usage Ledger**: `data/api_usage_log.json` logs every live and cached call with latency and cost estimate.
