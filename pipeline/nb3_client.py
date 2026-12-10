"""Cached, budget-guarded Nano Banana 3 Interactions API wrapper.

Rules enforced from guide.md:
- Never log, print, or persist GEMINI_API_KEY.
- Enforce hard budget ceiling (MAX_BUDGET_USD) before every live API call.
- Cache every (model, prompt, input images, response_format, generation_config)
  deterministically via SHA-256 to avoid duplicate paid calls.
- Log every call (live and cached) to data/api_usage_log.json for cost auditing.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from PIL import Image

from pipeline import official_pvp as pvp
from pipeline.config import (
    API_VERSION,
    CACHE_DIR,
    IMAGE_PRICE_USD_BY_SIZE,
    INPUT_TOKEN_PRICE_PER_M,
    MAX_BUDGET_USD,
    MAX_TOTAL_CALLS,
    MODEL_ID,
    OMNI_VIDEO_MODEL_ID,
    OUTPUT_TOKEN_PRICE_PER_M,
    ROOT_DIR,
    THINKING_BUFFER_USD_BY_LEVEL,
    USAGE_LOG_PATH,
    VIDEO_FALLBACK_PRICE_PER_SEC,
    VIDEO_OUTPUT_TOKEN_PRICE_PER_M,
)

load_dotenv(ROOT_DIR / ".env", override=False)


class BudgetExceededError(RuntimeError):
    """Raised when a live API call would exceed the approved budget cap."""


def _get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in .env or environment variables."
        )
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": API_VERSION},
    )


def load_usage_ledger() -> dict[str, Any]:
    if USAGE_LOG_PATH.exists():
        return json.loads(USAGE_LOG_PATH.read_text(encoding="utf-8"))
    return {
        "budget_cap_usd": MAX_BUDGET_USD,
        "max_calls": MAX_TOTAL_CALLS,
        "live_calls": 0,
        "cache_hits": 0,
        "estimated_spent_usd": 0.0,
        "calls": [],
    }


def save_usage_ledger(ledger: dict[str, Any]) -> None:
    USAGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    USAGE_LOG_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _estimate_call_cost(
    image_size: str,
    thinking_level: str | None,
    usage_obj: Any = None,
    image_count: int = 1,
) -> tuple[float, dict[str, Any]]:
    """Estimate USD cost from usage metadata if available, else resolution list price."""
    usage_dict: dict[str, Any] = {}
    if usage_obj is not None:
        for attr in (
            "total_input_tokens",
            "total_output_tokens",
            "total_thought_tokens",
            "total_tokens",
            "input_tokens",
            "output_tokens",
        ):
            val = getattr(usage_obj, attr, None)
            if val is not None:
                usage_dict[attr] = int(val)

    base_img = IMAGE_PRICE_USD_BY_SIZE.get(image_size, 0.0504) * max(1, image_count)
    in_toks = usage_dict.get("total_input_tokens") or usage_dict.get("input_tokens")
    out_toks = usage_dict.get("total_output_tokens") or usage_dict.get("output_tokens")
    thought_toks = usage_dict.get("total_thought_tokens") or 0

    if in_toks is not None and out_toks is not None:
        # Output tokens represent generated image tokens ($30/1M); thought tokens are text/thinking rate (conservative $10/1M).
        tok_cost = (
            (in_toks / 1_000_000.0) * INPUT_TOKEN_PRICE_PER_M
            + (out_toks / 1_000_000.0) * OUTPUT_TOKEN_PRICE_PER_M
            + (thought_toks / 1_000_000.0) * 10.0
        )
        est = max(tok_cost, base_img)
    else:
        tbuf = THINKING_BUFFER_USD_BY_LEVEL.get(thinking_level or "minimal", 0.005)
        est = base_img + tbuf + 0.002  # conservative input + thinking buffer

    return round(est, 6), usage_dict


def _compute_cache_key(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _hash_image(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _extract_images_and_text(interaction: Any) -> tuple[list[bytes], str]:
    text = (getattr(interaction, "output_text", None) or "").strip()
    images: list[bytes] = []

    out_img = getattr(interaction, "output_image", None)
    if out_img is not None and getattr(out_img, "data", None):
        data = out_img.data
        images.append(base64.b64decode(data) if isinstance(data, str) else bytes(data))

    if not images:
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) == "model_output" and getattr(step, "content", None):
                for block in step.content:
                    if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                        data = block.data
                        images.append(
                            base64.b64decode(data) if isinstance(data, str) else bytes(data)
                        )
    return images, text


def call_nano_banana(
    *,
    task_label: str,
    prompt: str,
    input_images: list[Image.Image] | None = None,
    image_size: str = "1K",
    aspect_ratio: str | None = None,
    background: str | None = None,
    thinking_level: str | None = "medium",
    expect_text: bool = False,
    seed: int | None = None,
    model_id: str = MODEL_ID,
    use_cache: bool = True,
    max_retries: int = 2,
    timeout: int = 180,
) -> dict[str, Any]:
    """Execute a cached, budget-guarded Nano Banana 3 interaction."""
    input_images = input_images or []
    img_hashes = [_hash_image(im) for im in input_images]

    image_format: dict[str, Any] = {
        "type": "image",
        "mime_type": "image/png",
        "image_size": image_size,
    }
    if aspect_ratio is not None:
        image_format["aspect_ratio"] = aspect_ratio
    if background is not None:
        image_format["background"] = background

    response_format: Any = (
        [{"type": "text"}, image_format] if expect_text else image_format
    )
    generation_config: dict[str, Any] = {}
    if thinking_level is not None:
        generation_config["thinking_level"] = thinking_level
    if seed is not None:
        generation_config["seed"] = int(seed)

    cache_payload = {
        "model": model_id,
        "prompt": prompt,
        "input_image_hashes": img_hashes,
        "response_format": response_format,
        "generation_config": generation_config,
    }
    cache_key = _compute_cache_key(cache_payload)
    cache_entry_dir = CACHE_DIR / cache_key
    meta_path = cache_entry_dir / "meta.json"

    ledger = load_usage_ledger()

    if use_cache and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out_images: list[Image.Image] = []
        for fname in meta.get("image_files", []):
            with Image.open(cache_entry_dir / fname) as im:
                out_images.append(im.copy())
        ledger["cache_hits"] += 1
        ledger["calls"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "task_label": task_label,
                "cache_key": cache_key,
                "cached": True,
                "model": model_id,
                "image_size": image_size,
                "est_cost_usd": 0.0,
            }
        )
        save_usage_ledger(ledger)
        return {
            "image": out_images[0] if out_images else None,
            "images": out_images,
            "text": meta.get("text", ""),
            "abstained": meta.get("abstained", False),
            "cached": True,
            "cache_key": cache_key,
            "latency_s": 0.0,
            "est_cost_usd": 0.0,
            "interaction_id": meta.get("interaction_id"),
            "usage": meta.get("usage", {}),
        }

    # Budget pre-flight check
    pre_est, _ = _estimate_call_cost(image_size, thinking_level)
    if ledger["estimated_spent_usd"] + pre_est > MAX_BUDGET_USD:
        raise BudgetExceededError(
            f"Budget cap reached: spent=${ledger['estimated_spent_usd']:.4f} + "
            f"est=${pre_est:.4f} > cap=${MAX_BUDGET_USD:.2f}"
        )
    if ledger["live_calls"] + 1 > MAX_TOTAL_CALLS:
        raise BudgetExceededError(
            f"Call limit reached: {ledger['live_calls']} >= {MAX_TOTAL_CALLS}"
        )

    # Build input payload
    if input_images:
        input_blocks: Any = [{"type": "text", "text": prompt}]
        for im in input_images:
            input_blocks.append(pvp.encode_image_for_api(im))
    else:
        input_blocks = prompt

    create_kwargs: dict[str, Any] = {
        "model": model_id,
        "input": input_blocks,
        "response_format": response_format,
        "timeout": timeout,
    }
    if generation_config:
        create_kwargs["generation_config"] = generation_config

    client = _get_client()
    last_exc: Exception | None = None
    interaction = None
    elapsed = 0.0

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(**create_kwargs)
            elapsed = time.perf_counter() - t0
            break
        except Exception as exc:
            last_exc = exc
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            is_permanent_4xx = (
                isinstance(code, int) and 400 <= code < 500 and code != 429
            )
            if attempt < max_retries and not is_permanent_4xx:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise

    if interaction is None:
        raise RuntimeError(f"Interaction failed: {last_exc}")

    raw_images, text = _extract_images_and_text(interaction)
    abstained = "nothing to segment" in text.lower()
    usage_obj = getattr(interaction, "usage", None)
    est_cost, usage_dict = _estimate_call_cost(
        image_size, thinking_level, usage_obj=usage_obj, image_count=max(1, len(raw_images))
    )

    # Save to cache
    cache_entry_dir.mkdir(parents=True, exist_ok=True)
    image_files: list[str] = []
    pil_images: list[Image.Image] = []
    for idx, raw_bytes in enumerate(raw_images):
        fname = f"output_{idx}.png"
        (cache_entry_dir / fname).write_bytes(raw_bytes)
        image_files.append(fname)
        with BytesIO(raw_bytes) as buf, Image.open(buf) as opened:
            pil_images.append(opened.copy())

    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_label": task_label,
        "cache_key": cache_key,
        "model": model_id,
        "prompt": prompt,
        "image_size": image_size,
        "aspect_ratio": aspect_ratio,
        "background": background,
        "thinking_level": thinking_level,
        "seed": seed,
        "text": text,
        "abstained": abstained,
        "image_files": image_files,
        "latency_s": round(elapsed, 3),
        "est_cost_usd": est_cost,
        "usage": usage_dict,
        "interaction_id": getattr(interaction, "id", None),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    ledger["live_calls"] += 1
    ledger["estimated_spent_usd"] = round(ledger["estimated_spent_usd"] + est_cost, 6)
    ledger["calls"].append(
        {
            "timestamp": meta["timestamp"],
            "task_label": task_label,
            "cache_key": cache_key,
            "cached": False,
            "model": model_id,
            "image_size": image_size,
            "thinking_level": thinking_level,
            "latency_s": meta["latency_s"],
            "est_cost_usd": est_cost,
            "usage": usage_dict,
            "image_count": len(pil_images),
            "abstained": abstained,
        }
    )
    save_usage_ledger(ledger)

    return {
        "image": pil_images[0] if pil_images else None,
        "images": pil_images,
        "text": text,
        "abstained": abstained,
        "cached": False,
        "cache_key": cache_key,
        "latency_s": elapsed,
        "est_cost_usd": est_cost,
        "interaction_id": meta["interaction_id"],
        "usage": usage_dict,
    }


def _extract_video_bytes(interaction: Any) -> tuple[bytes | None, str | None, str]:
    text = (getattr(interaction, "output_text", None) or "").strip()
    out_vid = getattr(interaction, "output_video", None)
    if out_vid is not None:
        data = getattr(out_vid, "data", None)
        uri = getattr(out_vid, "uri", None)
        if data:
            raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
            return raw, uri, text
        if uri:
            return None, uri, text
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output" and getattr(step, "content", None):
            for block in step.content:
                if getattr(block, "type", None) == "video":
                    data = getattr(block, "data", None)
                    uri = getattr(block, "uri", None)
                    if data:
                        raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
                        return raw, uri, text
                    if uri:
                        return None, uri, text
    return None, None, text


def call_omni_video(
    *,
    task_label: str,
    prompt: str,
    input_images: list[Image.Image] | None = None,
    duration: str = "4s",
    resolution: str = "720p",
    aspect_ratio: str = "9:16",
    model_id: str = OMNI_VIDEO_MODEL_ID,
    use_cache: bool = True,
    max_retries: int = 1,
    timeout: int = 300,
) -> dict[str, Any]:
    """Execute a cached, budget-guarded Gemini Omni 1.2 Flash video generation interaction."""
    input_images = input_images or []
    img_hashes = [_hash_image(im) for im in input_images]

    response_format: dict[str, Any] = {
        "type": "video",
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "duration": duration,
        "delivery": "inline",
    }

    cache_payload = {
        "model": model_id,
        "prompt": prompt,
        "input_image_hashes": img_hashes,
        "response_format": response_format,
    }
    cache_key = _compute_cache_key(cache_payload)
    cache_entry_dir = CACHE_DIR / cache_key
    meta_path = cache_entry_dir / "meta.json"
    vid_path = cache_entry_dir / "output_0.mp4"

    ledger = load_usage_ledger()
    if use_cache and meta_path.exists() and vid_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ledger["cache_hits"] += 1
        ledger["calls"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "task_label": task_label,
                "cache_key": cache_key,
                "cached": True,
                "model": model_id,
                "duration": duration,
                "resolution": resolution,
                "est_cost_usd": 0.0,
            }
        )
        save_usage_ledger(ledger)
        return {
            "video_path": vid_path,
            "video_bytes": vid_path.read_bytes(),
            "text": meta.get("text", ""),
            "cached": True,
            "cache_key": cache_key,
            "latency_s": 0.0,
            "est_cost_usd": 0.0,
            "interaction_id": meta.get("interaction_id"),
            "usage": meta.get("usage", {}),
        }

    # Budget pre-flight check
    dur_s = float(duration.rstrip("s")) if duration.endswith("s") else 4.0
    pre_est = round(dur_s * VIDEO_FALLBACK_PRICE_PER_SEC, 4)
    if ledger["estimated_spent_usd"] + pre_est > MAX_BUDGET_USD:
        raise BudgetExceededError(
            f"Budget cap reached: spent=${ledger['estimated_spent_usd']:.4f} + "
            f"est=${pre_est:.4f} > cap=${MAX_BUDGET_USD:.2f}"
        )
    if ledger["live_calls"] + 1 > MAX_TOTAL_CALLS:
        raise BudgetExceededError(
            f"Call limit reached: {ledger['live_calls']} >= {MAX_TOTAL_CALLS}"
        )

    if input_images:
        input_blocks: Any = [{"type": "text", "text": prompt}]
        for im in input_images:
            input_blocks.append(pvp.encode_image_for_api(im))
    else:
        input_blocks = prompt

    client = _get_client()
    interaction = None
    elapsed = 0.0
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            interaction = client.interactions.create(
                model=model_id,
                input=input_blocks,
                response_format=response_format,
                timeout=timeout,
            )
            elapsed = time.perf_counter() - t0
            break
        except Exception as exc:
            last_exc = exc
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            is_permanent_4xx = isinstance(code, int) and 400 <= code < 500 and code != 429
            if attempt < max_retries and not is_permanent_4xx:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise

    if interaction is None:
        raise RuntimeError(f"Omni video interaction failed: {last_exc}")

    video_bytes, video_uri, text = _extract_video_bytes(interaction)
    if video_bytes is None and video_uri:
        # Fallback: download via files API if server returned URI instead of inline bytes
        video_bytes = client.files.download(file=video_uri)
    if not video_bytes:
        raise RuntimeError(f"Omni returned no video bytes (uri={video_uri}, text={text[:200]})")

    usage_obj = getattr(interaction, "usage", None)
    usage_dict: dict[str, Any] = {}
    if usage_obj is not None:
        for attr in ("total_input_tokens", "total_output_tokens", "total_thought_tokens", "total_tokens"):
            val = getattr(usage_obj, attr, None)
            if val is not None:
                usage_dict[attr] = int(val)
    in_toks = usage_dict.get("total_input_tokens") or 0
    out_toks = usage_dict.get("total_output_tokens") or 0
    thought_toks = usage_dict.get("total_thought_tokens") or 0
    if out_toks > 0:
        est_cost = round(
            max(
                (in_toks / 1_000_000.0) * INPUT_TOKEN_PRICE_PER_M
                + (out_toks / 1_000_000.0) * VIDEO_OUTPUT_TOKEN_PRICE_PER_M
                + (thought_toks / 1_000_000.0) * 10.0,
                dur_s * 0.07,
            ),
            6,
        )
    else:
        est_cost = round(dur_s * VIDEO_FALLBACK_PRICE_PER_SEC, 6)

    cache_entry_dir.mkdir(parents=True, exist_ok=True)
    vid_path.write_bytes(video_bytes)
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_label": task_label,
        "cache_key": cache_key,
        "model": model_id,
        "prompt": prompt,
        "duration": duration,
        "resolution": resolution,
        "aspect_ratio": aspect_ratio,
        "text": text,
        "video_file": "output_0.mp4",
        "video_bytes_len": len(video_bytes),
        "latency_s": round(elapsed, 3),
        "est_cost_usd": est_cost,
        "usage": usage_dict,
        "interaction_id": getattr(interaction, "id", None),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    ledger["live_calls"] += 1
    ledger["estimated_spent_usd"] = round(ledger["estimated_spent_usd"] + est_cost, 6)
    ledger["calls"].append(
        {
            "timestamp": meta["timestamp"],
            "task_label": task_label,
            "cache_key": cache_key,
            "cached": False,
            "model": model_id,
            "duration": duration,
            "resolution": resolution,
            "latency_s": meta["latency_s"],
            "est_cost_usd": est_cost,
            "usage": usage_dict,
        }
    )
    save_usage_ledger(ledger)

    return {
        "video_path": vid_path,
        "video_bytes": video_bytes,
        "text": text,
        "cached": False,
        "cache_key": cache_key,
        "latency_s": elapsed,
        "est_cost_usd": est_cost,
        "interaction_id": meta["interaction_id"],
        "usage": usage_dict,
    }


def check_api_connectivity() -> dict[str, Any]:
    """Verify API key and v1beta endpoint connectivity without billed image generation."""
    client = _get_client()
    try:
        model_info = client.models.get(model=MODEL_ID)
        return {
            "ok": True,
            "method": "models.get",
            "model_name": getattr(model_info, "name", MODEL_ID),
        }
    except Exception as exc:
        # Fallback: list a single model to distinguish auth error from models.get restriction
        try:
            models = list(client.models.list(config={"page_size": 5}))
            return {
                "ok": True,
                "method": "models.list",
                "sample_models": [getattr(m, "name", str(m)) for m in models[:5]],
                "models_get_note": str(exc),
            }
        except Exception as exc2:
            return {
                "ok": False,
                "error": str(exc2),
                "models_get_error": str(exc),
            }
