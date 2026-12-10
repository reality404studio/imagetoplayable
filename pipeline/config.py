"""Project configuration, paths, pricing table, and API budget guardrails."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
CANDIDATES_DIR = DATA_DIR / "candidates"
SCENES_DIR = DATA_DIR / "scenes"
DOCS_DIR = ROOT_DIR / "docs"
USAGE_LOG_PATH = DATA_DIR / "api_usage_log.json"

MODEL_ID = "gemini-nano-banana-3"
API_VERSION = "v1beta"

# Hard budget cap ($11.50 + $3.00 user-approved Omni Video-to-Sprite expansion = $14.50 USD)
MAX_BUDGET_USD = 14.50
MAX_TOTAL_CALLS = 240

OMNI_VIDEO_MODEL_ID = "gemini-omni-1.2-flash"
VIDEO_OUTPUT_TOKEN_PRICE_PER_M = 12.00
VIDEO_FALLBACK_PRICE_PER_SEC = 0.10

# Official Nano Banana 3 standard pay-as-you-go list pricing (USD)
# Output image rates are resolution-mapped; token rates used when usage metadata is returned.
IMAGE_PRICE_USD_BY_SIZE = {
    "1K": 0.0336,
    "2K": 0.0504,
    "4K": 0.1130,
    "8K": 0.3402,
}
INPUT_TOKEN_PRICE_PER_M = 1.50
OUTPUT_TOKEN_PRICE_PER_M = 30.00
THINKING_BUFFER_USD_BY_LEVEL = {
    "minimal": 0.001,
    "medium": 0.005,
    "high": 0.010,
}

# Reference cookbook versions audited in Phase 0
COOKBOOK_VERSIONS = {
    "Promptable_visual_perception.ipynb": {
        "commit": "c065aec9cf13",
        "date": "2026-12-08T17:00:56Z",
    },
    "Get_Started_Nano_Banana.ipynb": {
        "commit": "c094b75972b5",
        "date": "2026-12-09T10:35:50Z",
    },
}
