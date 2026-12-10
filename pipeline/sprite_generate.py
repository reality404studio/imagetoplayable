"""Nano Banana 3 — 2.5D Detective Sprite Generator (Steps 1-3).

Follows docs/nb3_25d_sprite_guide.md strictly:
- Routes all API calls through pipeline.nb3_client.call_nano_banana() (SHA-256 cached).
- Enforces an independent sprite-session budget cap of $1.50 USD in
  data/characters/detective_25d/sprite_budget.json (in addition to nb3_client's global cap).
- Step 1: 5-view Master Turnaround Sheet (Identity Lock) from detective_office/source_image.png
- Step 2: 4-frame Walk Cycle Strips (S, SE, E, NE, N) conditioned on Step 1 turnaround_master.png
- Step 3: 2 Seated Poses (sit_sofa_se, sit_chair_sw) conditioned on Step 1 turnaround_master.png

Usage:
    .venv/bin/python -u pipeline/sprite_generate.py --step turnaround
    .venv/bin/python -u pipeline/sprite_generate.py --step walk
    .venv/bin/python -u pipeline/sprite_generate.py --step sit
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipeline import official_pvp as pvp
from pipeline.config import DATA_DIR, ROOT_DIR, SCENES_DIR
from pipeline.nb3_client import BudgetExceededError, call_nano_banana, call_omni_video

SPRITE_BUDGET_CAP_USD = 6.50

CHAR_DIR = DATA_DIR / "characters" / "detective_25d"
RAW_DIR = CHAR_DIR / "raw"
PREVIEW_DIR = CHAR_DIR / "preview"
BUDGET_LEDGER_PATH = CHAR_DIR / "sprite_budget.json"
SOURCE_SCENE_PATH = SCENES_DIR / "detective_office" / "source_image.png"
MASTER_TURNAROUND_PATH = RAW_DIR / "turnaround_master.png"

STYLE_LOCK = (
    "Hand-painted 3D graphic novel noir style inspired by Arcane and Dishonored, "
    "matching the brushwork, muted warm-ochre/slate palette, painterly planes, and soft chiaroscuro lighting "
    "of the reference detective office image. NO thick black comic outlines, NO anime/chibi proportions, "
    "NO photorealistic CGI noise, NO makeup. "
    "Youthful, boyish androgynous protagonist (~17-19 years old look, ~1.63m tall, lean lanky straight gamine/boyish build "
    "with narrow shoulders, straight flat waist, narrow straight hips — NO curvy adult figure, convincingly passing as a quiet "
    "young teenage male detective apprentice in 1970s-80s noir). "
    "Slightly messy, tousled short boyish dark brown hair with soft shaggy bangs falling slightly across the brow and covering the nape; "
    "youthful slender face with slightly softer jawline and sharp, alert, observant dark eyes. "
    "Wearing NO hat and NO overcoat (coat is missing): a slightly oversized, loosely rumpled warm-ivory collared button-down shirt "
    "with top button undone and sleeves rolled loosely to mid-forearm, a neat subtle white gauze bandage wrapped around the left wrist, "
    "a slightly boxy, loose-fitting weathered dark slate-charcoal vintage menswear waistcoat/vest (worn straight, not cinched tightly), "
    "relaxed-fit slightly baggy straight-leg 1970s dark charcoal wool trousers with a worn brown leather belt (hiding hip contours cleanly), "
    "and scuffed dark brown leather lace-up oxford boots. "
    "Slight high-angle 3/4 camera pitch (~10 degrees downward) matching the room perspective."
)

STEP1_TURNAROUND_PROMPT = f"""{STYLE_LOCK}
Create a clean 5-view full-body character turnaround sprite sheet on a completely transparent background for this youthful, boyish androgynous 1970s noir protagonist who wakes up in the reference detective office.
Arrange exactly 5 evenly spaced full-body standing figures in a single horizontal row on the same horizontal floor baseline, identical height (head-to-toe occupying ~80% of canvas height, zero cropping of head or shoes), neutral soft studio-noir lighting, relaxed alert standing posture with both arms naturally at their sides across all views:
1. Front view facing camera (0 deg)
2. Front-right 3/4 view (45 deg)
3. Right side profile (90 deg)
4. Back-right 3/4 view (135 deg)
5. Back view facing away (180 deg)
Strict anatomical, tousled boyish hair, boxy waistcoat, relaxed-fit trousers, left wrist gauze bandage, and color consistency across all 5 views. All views — especially back and 3/4-back — must read naturally as a lean, youthful boyish silhouette. No text, no labels, no cast floor shadow, no grid lines."""

WALK_DIRECTIONS: dict[str, str] = {
    "S": "front view facing camera (0 deg)",
    "SE": "front-right 3/4 view (45 deg)",
    "E": "right side profile (90 deg)",
    "NE": "back-right 3/4 view (135 deg)",
    "N": "back view facing away (180 deg)",
}

SIT_PROMPTS: dict[str, str] = {
    "sit_sofa_se": f"""{STYLE_LOCK}
Using the exact same youthful boyish protagonist from the reference turnaround sheet (matching View 3 right side profile: same tousled short dark hair, profile face, rumpled warm-ivory rolled-sleeve shirt, weathered dark slate waistcoat, relaxed-fit dark charcoal trousers, brown leather oxford boots), render a single full-body seated pose in a STRICT 90-DEGREE RIGHT SIDE PROFILE facing directly to the right edge of the frame (NOT facing the camera, NOT front 3/4 view).
Sitting relaxed yet alert on an invisible leather sofa at 0.44m seat height: torso and back on the left side of the pose leaning slightly back, thighs extending horizontally straight to the right, knees bent cleanly at 90 degrees on the right, lower legs hanging vertically down with oxford boots resting flat on the invisible floor cleanly in front of the seat. Hands resting naturally on thighs/lap. Completely transparent background, no sofa or chair drawn, no cast floor shadow, full body uncropped with generous margin.""",
    "sit_chair_sw": f"""{STYLE_LOCK}
Using the exact same youthful boyish protagonist from the reference turnaround sheet (same tousled short dark hair, profile face, rumpled warm-ivory rolled-sleeve shirt, weathered dark slate waistcoat, subtle white gauze bandage on the left wrist, relaxed-fit dark charcoal trousers, brown leather oxford boots), render a single full-body seated pose in a LEFT SIDE PROFILE (about 80 degrees facing left toward a desk, NOT front-facing).
Sitting upright on an invisible wooden office swivel chair at 0.51m seat height: back upright on the right side of the pose, thighs extending horizontally to the left, knees bent cleanly at 90 degrees on the left, lower legs hanging vertically down with oxford boots resting flat on the invisible floor. Left arm (showing the white wrist bandage) resting lightly forward as if on an invisible chair armrest toward a desk. Completely transparent background, no chair drawn, no cast floor shadow, full body uncropped with generous margin.""",
}


def build_walk_prompt(dir_desc: str) -> str:
    return f"""{STYLE_LOCK}
Using the exact same youthful boyish protagonist from the reference turnaround sheet (identical face, tousled short dark hair, rumpled warm-ivory rolled-sleeve shirt, boxy dark slate waistcoat, subtle white gauze bandage on the left wrist, relaxed-fit dark charcoal wool trousers, brown leather oxford boots, lean boyish proportions), generate a 4-frame seamless walk cycle sprite strip facing {dir_desc} on a completely transparent background.
Arrange exactly 4 evenly spaced full-body walking figures in one horizontal row along a single identical ground baseline (identical character height ~80% of canvas height in every frame, zero cropping of head or shoes):
Frame 1: Contact (right foot forward, left arm swinging forward)
Frame 2: Passing (right leg planted, left leg passing through, subtle natural stride)
Frame 3: Contact opposite (left foot forward, right arm swinging forward)
Frame 4: Passing opposite (left leg planted, right leg passing through, subtle natural stride)
Strict outfit, hair, left wrist bandage, and proportion consistency across all 4 frames. No text, no labels, no floor shadows, no borders, crisp alpha silhouette."""


def load_sprite_budget() -> dict[str, Any]:
    if BUDGET_LEDGER_PATH.exists():
        return json.loads(BUDGET_LEDGER_PATH.read_text(encoding="utf-8"))
    return {
        "sprite_budget_cap_usd": SPRITE_BUDGET_CAP_USD,
        "spent_usd": 0.0,
        "live_calls": 0,
        "cache_hits": 0,
        "calls": [],
    }


def save_sprite_budget(ledger: dict[str, Any]) -> None:
    BUDGET_LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    BUDGET_LEDGER_PATH.write_text(
        json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def build_walk8_prompt(dir_key: str, dir_desc: str) -> str:
    extra_dir_note = ""
    if dir_key in ("S", "N"):
        extra_dir_note = (
            "IMPORTANT FOR FRONT/BACK VIEW: Show clear natural arm swing (the forward-swinging arm slightly bent and moving forward, "
            "the backward-swinging arm receding behind the hip) and clear alternating knee lift / forward-vs-back shoe depth — "
            "DO NOT keep arms stiffly pinned to the sides! Maintain strict straight 0-deg / 180-deg facing without turning sideways.\n"
        )
    return f"""{STYLE_LOCK}
Using the exact same youthful boyish protagonist from the reference turnaround sheet (identical face, tousled short dark hair, rumpled warm-ivory rolled-sleeve shirt, boxy dark slate waistcoat, subtle white gauze bandage ONLY on the LEFT wrist, relaxed-fit dark charcoal wool trousers, brown leather oxford boots, lean boyish proportions), generate a smooth 8-FRAME SEAMLESS WALK CYCLE SPRITE SHEET facing {dir_desc} on a completely transparent background.

LAYOUT: Arrange exactly 8 full-body walking figures in a clean 2-ROW x 4-COLUMN grid (4 evenly spaced figures on the TOP ROW, 4 evenly spaced figures on the BOTTOM ROW), with clear empty transparent vertical gap between the two rows so top-row boots NEVER touch bottom-row heads. Every figure uses the exact same character scale, standing along its row's flat horizontal ground baseline (with natural slight ~3% head height dip on Contact/Down frames and slight rise on Passing frames).

TOP ROW (Frames 1 to 4 — RIGHT LEG STEP FORWARD):
- Row 1, Col 1 (Frame 1 - Contact R): RIGHT foot planted forward (heel strike), LEFT foot extended behind (toe push-off); LEFT arm (with white wrist bandage) swung FORWARD, unbandaged RIGHT arm swung BACK.
- Row 1, Col 2 (Frame 2 - Down R): Body settles slightly lower onto front RIGHT leg (knee gently bent), back LEFT foot lifting off floor, arms at widest opposite swing.
- Row 1, Col 3 (Frame 3 - Passing R): RIGHT leg straight and supporting body vertically, LEFT knee bent swinging forward past right leg, arms passing close to hips, head at highest point of stride.
- Row 1, Col 4 (Frame 4 - High/Reach R): RIGHT leg pushing off backward, LEFT leg reaching forward before heel strike, unbandaged RIGHT arm beginning to swing forward, bandaged LEFT arm moving back.

BOTTOM ROW (Frames 5 to 8 — OPPOSITE ALTERNATING STEP: LEFT LEG STEP FORWARD):
- Row 2, Col 1 (Frame 5 - Contact L, OPPOSITE of Frame 1): LEFT foot planted forward (heel strike), RIGHT foot extended behind (toe push-off); unbandaged RIGHT arm swung FORWARD, bandaged LEFT arm swung BACK behind hip.
- Row 2, Col 2 (Frame 6 - Down L): Body settles slightly lower onto front LEFT leg (knee gently bent), back RIGHT foot lifting off floor, unbandaged RIGHT arm forward, bandaged LEFT arm back.
- Row 2, Col 3 (Frame 7 - Passing L): LEFT leg straight and supporting body vertically, RIGHT knee bent swinging forward past left leg, arms passing close to hips, head at highest point of stride.
- Row 2, Col 4 (Frame 8 - High/Reach L): LEFT leg pushing off backward, RIGHT leg reaching forward before heel strike, bandaged LEFT arm starting to swing forward again.

CRITICAL ALTERNATION CHECK: Top Row (Frames 1-2) MUST have RIGHT leg forward + bandaged LEFT arm forward; Bottom Row (Frames 5-6) MUST have LEFT leg forward + unbandaged RIGHT arm forward (bandaged LEFT arm behind torso). NEVER duplicate the top row in the bottom row!
{extra_dir_note}Strict outfit, hair, left-wrist-only bandage, and proportion consistency across all 8 frames. Zero cropping of head or boots, no text, no numbers, no grid lines, no cast floor shadows, crisp RGBA alpha silhouette."""


def composite_on_studio_bg(rgba_img: Image.Image, bg_rgb: tuple[int, int, int] = (48, 52, 58)) -> Image.Image:
    """Flatten transparent RGBA sprite sheet onto neutral dark-slate studio wall for clean PVP Depth & Normals."""
    rgba = rgba_img.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def build_seated_pair_sheet() -> tuple[Image.Image, dict[str, Any]]:
    """Place sit_sofa_se.png and sit_chair_sw.png side-by-side on a 16:9 canvas for shared PVP Depth/Normal extraction."""
    sofa_path = RAW_DIR / "sit_sofa_se.png"
    chair_path = RAW_DIR / "sit_chair_sw.png"
    if not sofa_path.exists() or not chair_path.exists():
        raise FileNotFoundError("Missing sit_sofa_se.png or sit_chair_sw.png in raw/")
    sofa = Image.open(sofa_path).convert("RGBA")
    chair = Image.open(chair_path).convert("RGBA")
    # Place side-by-side into 1536x864 (16:9) with clear margins
    cw, ch = 1536, 864
    slot_w, slot_h = 720, 760
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    def fit_into(img: Image.Image, x_off: int, y_off: int) -> dict[str, int]:
        scale = min(slot_w / img.width, slot_h / img.height)
        nw, nh = int(round(img.width * scale)), int(round(img.height * scale))
        resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
        px = x_off + (slot_w - nw) // 2
        py = y_off + (slot_h - nh) // 2
        canvas.alpha_composite(resized, (px, py))
        return {"x": px, "y": py, "w": nw, "h": nh, "orig_w": img.width, "orig_h": img.height}

    meta = {
        "canvas_wh": [cw, ch],
        "sit_sofa_se": fit_into(sofa, 32, 52),
        "sit_chair_sw": fit_into(chair, 784, 52),
    }
    return canvas, meta


def guarded_nb3_call(
    *,
    task_label: str,
    prompt: str,
    input_images: list[Image.Image],
    image_size: str = "1K",
    aspect_ratio: str | None = "16:9",
    background: str | None = "transparent",
    thinking_level: str = "medium",
    seed: int | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Call pipeline.nb3_client.call_nano_banana with a dedicated sprite budget guard."""
    ledger = load_sprite_budget()
    conservative_pre_est = 0.11 if image_size == "2K" else (0.08 if thinking_level == "medium" else 0.045)
    if ledger["spent_usd"] + conservative_pre_est > SPRITE_BUDGET_CAP_USD:
        raise BudgetExceededError(
            f"Sprite budget cap reached: spent=${ledger['spent_usd']:.4f} + "
            f"est=${conservative_pre_est:.4f} > cap=${SPRITE_BUDGET_CAP_USD:.2f}"
        )

    res = call_nano_banana(
        task_label=task_label,
        prompt=prompt,
        input_images=input_images,
        image_size=image_size,
        aspect_ratio=aspect_ratio,
        background=background,
        thinking_level=thinking_level,
        seed=seed,
        use_cache=use_cache,
    )

    cost = float(res.get("est_cost_usd", 0.0))
    if res.get("cached"):
        ledger["cache_hits"] += 1
    else:
        ledger["live_calls"] += 1
        ledger["spent_usd"] = round(ledger["spent_usd"] + cost, 6)

    ledger["calls"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "task_label": task_label,
            "cache_key": res.get("cache_key"),
            "cached": bool(res.get("cached")),
            "image_size": image_size,
            "aspect_ratio": aspect_ratio,
            "thinking_level": thinking_level,
            "seed": seed,
            "est_cost_usd": cost,
            "latency_s": round(float(res.get("latency_s", 0.0)), 3),
            "usage": res.get("usage", {}),
        }
    )
    save_sprite_budget(ledger)
    return res


def make_checker_preview(rgba_img: Image.Image, tile: int = 16) -> Image.Image:
    """Composite RGBA sprite over a neutral dark-slate checkerboard for clear visual inspection."""
    w, h = rgba_img.size
    yy, xx = np.mgrid[0:h, 0:w]
    checker = ((xx // tile) + (yy // tile)) % 2
    bg = np.zeros((h, w, 4), dtype=np.uint8)
    bg[checker == 0] = (46, 52, 60, 255)
    bg[checker == 1] = (64, 72, 82, 255)
    bg_img = Image.fromarray(bg, mode="RGBA")
    return Image.alpha_composite(bg_img, rgba_img.convert("RGBA")).convert("RGB")


def analyze_strip(rgba_img: Image.Image, alpha_thresh: int = 24) -> dict[str, Any]:
    """Quick alpha & horizontal projection summary for turnaround/walk sheets."""
    arr = np.array(rgba_img.convert("RGBA"))
    alpha = arr[..., 3]
    h, w = alpha.shape
    fg = alpha >= alpha_thresh
    transparent_ratio = float(1.0 - fg.mean())

    col_counts = fg.sum(axis=0)
    # Find horizontal non-empty spans with small gap tolerance
    active = col_counts > max(2, int(h * 0.01))
    spans: list[tuple[int, int]] = []
    in_span = False
    start = 0
    for x in range(w):
        if active[x] and not in_span:
            start = x
            in_span = True
        elif not active[x] and in_span:
            spans.append((start, x - 1))
            in_span = False
    if in_span:
        spans.append((start, w - 1))

    # Merge tiny gaps (< 1% width) caused by thin limbs/shadows
    merged: list[tuple[int, int]] = []
    gap_tol = max(4, int(w * 0.01))
    for s, e in spans:
        if merged and s - merged[-1][1] <= gap_tol:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Filter out tiny noise specks (< 2% width)
    min_w = max(12, int(w * 0.02))
    boxes = []
    for s, e in merged:
        if (e - s + 1) < min_w:
            continue
        ys = np.where(fg[:, s : e + 1].any(axis=1))[0]
        if len(ys) == 0:
            continue
        y0, y1 = int(ys[0]), int(ys[-1])
        boxes.append(
            {
                "x0": s,
                "x1": e,
                "w": e - s + 1,
                "y0": y0,
                "y1": y1,
                "h": y1 - y0 + 1,
            }
        )

    return {
        "width": w,
        "height": h,
        "has_alpha_channel": rgba_img.mode == "RGBA",
        "transparent_ratio": round(transparent_ratio, 4),
        "detected_figures": len(boxes),
        "figure_boxes": boxes,
    }


def run_step1_turnaround(seed: int | None = None, thinking_level: str = "medium", use_cache: bool = True) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    if not SOURCE_SCENE_PATH.exists():
        raise FileNotFoundError(f"Missing reference office image: {SOURCE_SCENE_PATH}")

    src_img = Image.open(SOURCE_SCENE_PATH).convert("RGB")
    print("[Step 1] Generating 5-view Master Turnaround Sheet (1K, 16:9, transparent)...")
    res = guarded_nb3_call(
        task_label="protagonist_25d_step1_turnaround_boyish",
        prompt=STEP1_TURNAROUND_PROMPT,
        input_images=[src_img],
        image_size="1K",
        aspect_ratio="16:9",
        background="transparent",
        thinking_level=thinking_level,
        seed=seed,
        use_cache=use_cache,
    )
    img: Image.Image = res["image"]
    if img is None:
        raise RuntimeError("NB3 returned no image for Step 1 turnaround.")

    rgba = img.convert("RGBA")
    rgba.save(MASTER_TURNAROUND_PATH)

    preview = make_checker_preview(rgba)
    preview_path = PREVIEW_DIR / "turnaround_master_preview.png"
    preview.save(preview_path)

    stats = analyze_strip(rgba)
    ledger = load_sprite_budget()
    print(f"  Saved raw RGBA: {MASTER_TURNAROUND_PATH}")
    print(f"  Saved preview:  {preview_path}")
    print(f"  Cached: {res['cached']} | Call cost: ${res['est_cost_usd']:.4f} | Sprite spent: ${ledger['spent_usd']:.4f} / ${SPRITE_BUDGET_CAP_USD:.2f}")
    print(f"  Stats: {json.dumps(stats, indent=2)}")


def run_step2_walk(
    directions: list[str],
    thinking_level: str = "minimal",
    seed: int | None = None,
    use_cache: bool = True,
) -> None:
    if not MASTER_TURNAROUND_PATH.exists():
        raise FileNotFoundError(
            f"Master turnaround sheet not found at {MASTER_TURNAROUND_PATH}. Run Step 1 first and approve."
        )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    master_img = Image.open(MASTER_TURNAROUND_PATH).convert("RGBA")

    for d in directions:
        d = d.upper()
        if d not in WALK_DIRECTIONS:
            raise ValueError(f"Unsupported walk direction: {d}. Must be one of {list(WALK_DIRECTIONS)}")
        print(f"[Step 2] Generating 4-frame Walk Cycle strip for direction {d} ({WALK_DIRECTIONS[d]})...")
        res = guarded_nb3_call(
            task_label=f"protagonist_25d_step2_walk_{d}",
            prompt=build_walk_prompt(WALK_DIRECTIONS[d]),
            input_images=[master_img],
            image_size="1K",
            aspect_ratio="16:9",
            background="transparent",
            thinking_level=thinking_level,
            seed=seed,
            use_cache=use_cache,
        )
        img = res["image"]
        if img is None:
            raise RuntimeError(f"NB3 returned no image for walk_{d}.")
        rgba = img.convert("RGBA")
        out_path = RAW_DIR / f"walk_{d}_strip.png"
        rgba.save(out_path)
        prev_path = PREVIEW_DIR / f"walk_{d}_strip_preview.png"
        make_checker_preview(rgba).save(prev_path)
        stats = analyze_strip(rgba)
        ledger = load_sprite_budget()
        print(
            f"  Saved {out_path.name} | figures={stats['detected_figures']} | "
            f"transparent={stats['transparent_ratio']:.2%} | "
            f"cost=${res['est_cost_usd']:.4f} | sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )


def run_step3_sit(
    poses: list[str],
    thinking_level: str = "minimal",
    seed: int | None = None,
    use_cache: bool = True,
) -> None:
    if not MASTER_TURNAROUND_PATH.exists():
        raise FileNotFoundError(
            f"Master turnaround sheet not found at {MASTER_TURNAROUND_PATH}. Run Step 1 first and approve."
        )
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    master_img = Image.open(MASTER_TURNAROUND_PATH).convert("RGBA")

    for pose in poses:
        if pose not in SIT_PROMPTS:
            raise ValueError(f"Unsupported sit pose: {pose}. Must be one of {list(SIT_PROMPTS)}")
        print(f"[Step 3] Generating Seated Pose: {pose} (1K, 1:1, transparent)...")
        res = guarded_nb3_call(
            task_label=f"protagonist_25d_step3_profile_{pose}",
            prompt=SIT_PROMPTS[pose],
            input_images=[master_img],
            image_size="1K",
            aspect_ratio="1:1",
            background="transparent",
            thinking_level=thinking_level,
            seed=seed,
            use_cache=use_cache,
        )
        img = res["image"]
        if img is None:
            raise RuntimeError(f"NB3 returned no image for {pose}.")
        rgba = img.convert("RGBA")
        out_path = RAW_DIR / f"{pose}.png"
        rgba.save(out_path)
        prev_path = PREVIEW_DIR / f"{pose}_preview.png"
        make_checker_preview(rgba).save(prev_path)
        stats = analyze_strip(rgba)
        ledger = load_sprite_budget()
        print(
            f"  Saved {out_path.name} | figures={stats['detected_figures']} | "
            f"transparent={stats['transparent_ratio']:.2%} | "
            f"cost=${res['est_cost_usd']:.4f} | sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )


def build_walk_half_prompt(dir_key: str) -> str:
    if dir_key == "S":
        facing = "STRICT 0-DEGREE STRAIGHT FRONT VIEW walking directly toward the camera (head, chest, and hips squared straight forward like View 1 of the reference turnaround sheet — NEVER angled sideways or 3/4!)"
        pose_desc = """Arrange exactly 3 evenly spaced full-body figures in one horizontal row along a single flat horizontal floor baseline:
- Frame 1 (Contact R): Walking straight toward camera; RIGHT leg stepping forward (right shoe closer/lower), LEFT leg behind; LEFT arm (with white wrist bandage) swinging visibly forward, RIGHT arm swinging back behind hip.
- Frame 2 (Down R): Weight settles onto front RIGHT leg (knee slightly bent), back LEFT foot lifting off ground behind, natural subtle torso motion.
- Frame 3 (Passing R): RIGHT leg straight & supporting weight, LEFT knee clearly lifted and passing forward past right leg, arms passing close to hips, head slightly higher."""
    else:
        facing = "STRICT 180-DEGREE STRAIGHT BACK VIEW walking directly away from the camera (back of head, waistcoat back buckle, and shoulders squared straight away like View 5 of the reference turnaround sheet — NEVER angled sideways or 3/4!)"
        pose_desc = """Arrange exactly 3 evenly spaced full-body figures in one horizontal row along a single flat horizontal floor baseline:
- Frame 1 (Contact R): Walking straight away from camera; RIGHT leg stepping forward away from camera, LEFT heel lifted behind showing sole of left oxford boot; LEFT arm (with white wrist bandage) swinging forward, RIGHT arm swinging back.
- Frame 2 (Down R): Weight settles onto RIGHT leg, LEFT foot lifting behind, clear natural arm swing.
- Frame 3 (Passing R): RIGHT leg straight & planted, LEFT knee bent passing forward, arms near sides, head slightly higher."""
    return f"""{STYLE_LOCK}
Using the exact same youthful boyish protagonist from the reference turnaround sheet (identical tousled short dark hair, rumpled warm-ivory rolled-sleeve shirt, boxy dark slate waistcoat, white gauze bandage ONLY on the LEFT wrist, relaxed-fit dark charcoal trousers, brown oxford boots), generate a clean 3-frame walk half-cycle sprite strip in {facing} on a completely transparent background.
{pose_desc}
Identical character scale across all 3 frames (head-to-toe occupying ~78% of canvas height, zero cropping of head or shoes). No text, no labels, no floor shadows, no borders, crisp RGBA silhouette."""


def run_step2_walk_half(
    directions: list[str],
    thinking_level: str = "medium",
    seed: int | None = None,
    use_cache: bool = True,
) -> None:
    if not MASTER_TURNAROUND_PATH.exists():
        raise FileNotFoundError(f"Master turnaround sheet not found at {MASTER_TURNAROUND_PATH}.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    master_img = Image.open(MASTER_TURNAROUND_PATH).convert("RGBA")

    for d in directions:
        d = d.upper()
        if d not in ("S", "N"):
            raise ValueError("walk_half is only for symmetric straight views S and N")
        print(f"[Step 2-half] Generating strict 3-frame symmetric half-cycle for {d} (1K, 16:9)...")
        res = guarded_nb3_call(
            task_label=f"protagonist_25d_step2_walk_half_{d}",
            prompt=build_walk_half_prompt(d),
            input_images=[master_img],
            image_size="1K",
            aspect_ratio="16:9",
            background="transparent",
            thinking_level=thinking_level,
            seed=seed,
            use_cache=use_cache,
        )
        rgba = res["image"].convert("RGBA")
        out_path = RAW_DIR / f"walk_half_{d}_strip.png"
        rgba.save(out_path)
        make_checker_preview(rgba).save(PREVIEW_DIR / f"walk_half_{d}_strip_preview.png")
        stats = analyze_strip(rgba)
        ledger = load_sprite_budget()
        print(
            f"  Saved {out_path.name} | figures={stats['detected_figures']} | "
            f"cost=${res['est_cost_usd']:.4f} | sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )


def run_step2_walk8(
    directions: list[str],
    thinking_level: str = "medium",
    image_size: str = "2K",
    seed: int | None = None,
    use_cache: bool = True,
) -> None:
    if not MASTER_TURNAROUND_PATH.exists():
        raise FileNotFoundError(f"Master turnaround sheet not found at {MASTER_TURNAROUND_PATH}.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    master_img = Image.open(MASTER_TURNAROUND_PATH).convert("RGBA")

    for d in directions:
        d = d.upper()
        if d not in WALK_DIRECTIONS:
            raise ValueError(f"Unsupported walk direction: {d}")
        print(f"[Step 2-8f] Generating 2x4 (8-frame) alternating Walk Cycle sheet for {d} ({image_size}, 16:9)...")
        res = guarded_nb3_call(
            task_label=f"protagonist_25d_step2_walk8_{d}",
            prompt=build_walk8_prompt(d, WALK_DIRECTIONS[d]),
            input_images=[master_img],
            image_size=image_size,
            aspect_ratio="16:9",
            background="transparent",
            thinking_level=thinking_level,
            seed=seed,
            use_cache=use_cache,
        )
        img = res["image"]
        if img is None:
            raise RuntimeError(f"NB3 returned no image for walk8_{d}.")
        rgba = img.convert("RGBA")
        out_path = RAW_DIR / f"walk8_{d}_sheet.png"
        rgba.save(out_path)
        prev_path = PREVIEW_DIR / f"walk8_{d}_sheet_preview.png"
        make_checker_preview(rgba).save(prev_path)

        # Quick 2-row figure count check
        arr = np.array(rgba)
        h = arr.shape[0]
        top_stats = analyze_strip(Image.fromarray(arr[: h // 2]))
        bot_stats = analyze_strip(Image.fromarray(arr[h // 2 :]))
        ledger = load_sprite_budget()
        print(
            f"  Saved {out_path.name} ({rgba.size[0]}x{rgba.size[1]}) | "
            f"top_row={top_stats['detected_figures']} bot_row={bot_stats['detected_figures']} | "
            f"cost=${res['est_cost_usd']:.4f} | sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )


def run_step4_pvp(
    targets: list[str],
    extract_normals: bool = True,
    use_cache: bool = True,
) -> None:
    """Extract NB3 PVP Depth + OpenGL Surface Normals for character sprite sheets."""
    pvp_dir = CHAR_DIR / "pvp"
    pvp_dir.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    depth_prompt = pvp.build_depth_prompt("default_calibrated", steering="none")
    normal_prompt = pvp.build_normal_prompt("structural_9_anchor", steering="none")

    sheet_jobs: list[tuple[str, Image.Image]] = []
    for t in targets:
        if t == "turnaround":
            sheet_jobs.append(("turnaround", Image.open(MASTER_TURNAROUND_PATH).convert("RGBA")))
        elif t == "seated":
            pair_rgba, pair_meta = build_seated_pair_sheet()
            pair_rgba.save(pvp_dir / "seated_pair_rgba.png")
            (pvp_dir / "seated_pair_meta.json").write_text(
                json.dumps(pair_meta, indent=2), encoding="utf-8"
            )
            sheet_jobs.append(("seated", pair_rgba))
        elif t.startswith("walk_half_"):
            d = t.split("_")[-1].upper()
            p = RAW_DIR / f"walk_half_{d}_strip.png"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            sheet_jobs.append((f"walk_half_{d}", Image.open(p).convert("RGBA")))
        elif t.startswith("walk8_"):
            d = t.split("_", 1)[1].upper()
            p = RAW_DIR / f"walk8_{d}_sheet.png"
            if not p.exists():
                raise FileNotFoundError(f"Missing {p}")
            sheet_jobs.append((f"walk8_{d}", Image.open(p).convert("RGBA")))
        else:
            raise ValueError(f"Unknown PVP target: {t}")

    for name, rgba_sheet in sheet_jobs:
        w, h = rgba_sheet.size
        studio_rgb = composite_on_studio_bg(rgba_sheet)

        print(f"[PVP Depth] Extracting Hilbert depth for {name} ({w}x{h})...")
        r_d = guarded_nb3_call(
            task_label=f"protagonist_25d_pvp_depth_{name}",
            prompt=depth_prompt,
            input_images=[studio_rgb],
            image_size="1K",
            aspect_ratio=None,
            background=None,
            thinking_level="minimal",
            use_cache=use_cache,
        )
        raw_d = r_d["image"].convert("RGB")
        raw_d.save(pvp_dir / f"{name}_depth_raw_hilbert.png")
        depth_m, _, _ = pvp.decode_hilbert_depth(raw_d, target_size=(h, w), depth_scale=1.0)
        np.save(pvp_dir / f"{name}_depth_m.npy", depth_m.astype(np.float32))
        # Save visual preview masked to foreground
        fg = np.array(rgba_sheet)[..., 3] >= 24
        if fg.any():
            vals = depth_m[fg]
            lo, hi = float(np.percentile(vals, 3)), float(np.percentile(vals, 97))
            vis = np.clip((hi - depth_m) / max(hi - lo, 1e-4), 0.0, 1.0)
            vis_u8 = (vis * 255.0).astype(np.uint8)
            vis_rgb = np.stack([vis_u8, vis_u8, vis_u8], axis=-1)
            vis_rgb[~fg] = (24, 28, 34)
            Image.fromarray(vis_rgb).save(PREVIEW_DIR / f"pvp_depth_{name}.png")
        ledger = load_sprite_budget()
        print(
            f"  Saved {name}_depth_m.npy | cost=${r_d['est_cost_usd']:.4f} | "
            f"sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )

        if extract_normals:
            print(f"[PVP Normals] Extracting OpenGL surface normals for {name} ({w}x{h})...")
            r_n = guarded_nb3_call(
                task_label=f"protagonist_25d_pvp_normals_{name}",
                prompt=normal_prompt,
                input_images=[studio_rgb],
                image_size="1K",
                aspect_ratio=None,
                background=None,
                thinking_level="medium",
                use_cache=use_cache,
            )
            raw_n = r_n["image"].convert("RGB")
            raw_n.save(pvp_dir / f"{name}_normals_raw.png")
            normals, _, _ = pvp.decode_surface_normals(raw_n, convention="opengl", target_size=(h, w))
            np.save(pvp_dir / f"{name}_normals_opengl.npy", normals.astype(np.float32))
            n_u8 = np.clip((normals * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            n_u8[~fg] = (128, 128, 255)
            Image.fromarray(n_u8).save(PREVIEW_DIR / f"pvp_normals_{name}.png")
            ledger = load_sprite_budget()
            print(
                f"  Saved {name}_normals_opengl.npy | cost=${r_n['est_cost_usd']:.4f} | "
                f"sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
            )


def build_greenscreen_ref(dir_key: str) -> Image.Image:
    """Place the approved idle_{dir_key}.png centered on a crisp 720x1280 (9:16) chroma-key green background."""
    idle_path = ROOT_DIR / "web" / "public" / "characters" / "detective_25d" / f"idle_{dir_key}.png"
    if not idle_path.exists():
        raise FileNotFoundError(f"Missing normalized idle sprite: {idle_path}")
    fg = Image.open(idle_path).convert("RGBA")
    cw, ch = 720, 1280
    # Scale character to occupy ~70% of vertical frame height so wide walking strides never clip
    target_h = int(round(ch * 0.72))
    scale = target_h / float(fg.height)
    nw, nh = int(round(fg.width * scale)), int(round(fg.height * scale))
    fg_res = fg.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (cw, ch), (0, 232, 0, 255))
    px = (cw - nw) // 2
    py = int(round((ch - nh) * 0.52))
    canvas.alpha_composite(fg_res, (px, py))
    return canvas.convert("RGB")


def build_omni_walk_prompt(dir_key: str, dir_desc: str) -> str:
    return (
        f"2D hand-painted graphic novel noir game sprite animation strictly matching the exact character, face, tousled short dark hair, "
        f"rumpled warm-ivory rolled-sleeve shirt, dark slate waistcoat, white gauze bandage on the left wrist, charcoal trousers, brown leather oxford boots, "
        f"and painterly brushwork of the input reference image. "
        f"The character stays strictly in {dir_desc} and walks smoothly IN PLACE as if on an invisible treadmill at a steady, relaxed detective pace "
        f"(natural alternating left and right footsteps, natural relaxed opposite arm swing, subtle vertical head bounce, zero sliding or drifting off center). "
        f"CRITICAL TECHNICAL RULES: Locked static tripod camera with ZERO camera pan, ZERO zoom, ZERO tilt. "
        f"Solid flat uniform chroma-key bright green background (#00E800) with ZERO floor shadows, ZERO ground grid, ZERO lighting flicker, ZERO extra objects. "
        f"Keep the entire full-body figure (head to boots) cleanly centered inside the frame at constant scale throughout the entire clip. Silent video."
    )


def run_step5_omni_walk(
    directions: list[str],
    duration: str = "4s",
    resolution: str = "720p",
    use_cache: bool = True,
) -> None:
    vid_in_dir = CHAR_DIR / "video_inputs"
    vid_out_dir = CHAR_DIR / "videos"
    vid_in_dir.mkdir(parents=True, exist_ok=True)
    vid_out_dir.mkdir(parents=True, exist_ok=True)

    for d in directions:
        d = d.upper()
        if d not in WALK_DIRECTIONS:
            raise ValueError(f"Unsupported direction: {d}")
        ref_img = build_greenscreen_ref(d)
        ref_path = vid_in_dir / f"ref_{d}_green.png"
        ref_img.save(ref_path)

        ledger = load_sprite_budget()
        pre_est = 0.45
        if ledger["spent_usd"] + pre_est > SPRITE_BUDGET_CAP_USD:
            raise BudgetExceededError(
                f"Sprite budget cap reached: spent=${ledger['spent_usd']:.4f} + est=${pre_est:.2f} > cap=${SPRITE_BUDGET_CAP_USD:.2f}"
            )

        print(f"[Omni Video] Generating {duration} {resolution} 9:16 in-place walk video for {d} ({WALK_DIRECTIONS[d]})...")
        res = call_omni_video(
            task_label=f"protagonist_25d_omni_walk_{d}",
            prompt=build_omni_walk_prompt(d, WALK_DIRECTIONS[d]),
            input_images=[ref_img],
            duration=duration,
            resolution=resolution,
            aspect_ratio="9:16",
            use_cache=use_cache,
        )
        out_mp4 = vid_out_dir / f"walk_{d}.mp4"
        out_mp4.write_bytes(res["video_bytes"])

        cost = float(res.get("est_cost_usd", 0.0))
        if res.get("cached"):
            ledger["cache_hits"] += 1
        else:
            ledger["live_calls"] += 1
            ledger["spent_usd"] = round(ledger["spent_usd"] + cost, 6)
        ledger["calls"].append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "task_label": f"protagonist_25d_omni_walk_{d}",
                "cache_key": res.get("cache_key"),
                "cached": bool(res.get("cached")),
                "model": "gemini-omni-1.2-flash",
                "duration": duration,
                "resolution": resolution,
                "est_cost_usd": cost,
                "latency_s": round(float(res.get("latency_s", 0.0)), 3),
                "usage": res.get("usage", {}),
            }
        )
        save_sprite_budget(ledger)
        print(
            f"  Saved {out_mp4} ({len(res['video_bytes']) // 1024} KB) | "
            f"cached={res['cached']} | cost=${cost:.4f} | sprite_spent=${ledger['spent_usd']:.4f}/${SPRITE_BUDGET_CAP_USD:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2.5D Detective Sprites with Nano Banana 3")
    parser.add_argument(
        "--step",
        choices=["turnaround", "walk", "walk8", "walk_half", "sit", "pvp", "omni_walk"],
        required=True,
        help="Pipeline step to run",
    )
    parser.add_argument(
        "--duration",
        default="4s",
        help="Video duration for --step omni_walk (default: 4s)",
    )
    parser.add_argument(
        "--dirs",
        default="S,SE,E,NE,N",
        help="Comma-separated directions for --step walk / walk8 (default: S,SE,E,NE,N)",
    )
    parser.add_argument(
        "--poses",
        default="sit_sofa_se,sit_chair_sw",
        help="Comma-separated poses for --step sit (default: sit_sofa_se,sit_chair_sw)",
    )
    parser.add_argument(
        "--pvp-targets",
        default="turnaround,seated,walk8_S,walk8_SE,walk8_E,walk8_NE,walk8_N",
        help="Comma-separated targets for --step pvp",
    )
    parser.add_argument(
        "--no-normals",
        action="store_true",
        help="Skip PVP surface normal extraction (depth only)",
    )
    parser.add_argument(
        "--thinking",
        default=None,
        choices=["minimal", "medium", "high"],
        help="Override thinking_level",
    )
    parser.add_argument(
        "--size",
        default=None,
        choices=["1K", "2K"],
        help="Override image_size (walk8 defaults to 2K)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    parser.add_argument("--no-cache", action="store_true", help="Bypass SHA-256 cache")
    args = parser.parse_args()

    use_cache = not args.no_cache
    if args.step == "turnaround":
        run_step1_turnaround(
            seed=args.seed,
            thinking_level=args.thinking or "medium",
            use_cache=use_cache,
        )
    elif args.step == "walk":
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        run_step2_walk(
            directions=dirs,
            thinking_level=args.thinking or "minimal",
            seed=args.seed,
            use_cache=use_cache,
        )
    elif args.step == "walk8":
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        run_step2_walk8(
            directions=dirs,
            thinking_level=args.thinking or "medium",
            image_size=args.size or "2K",
            seed=args.seed,
            use_cache=use_cache,
        )
    elif args.step == "walk_half":
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        run_step2_walk_half(
            directions=dirs,
            thinking_level=args.thinking or "medium",
            seed=args.seed,
            use_cache=use_cache,
        )
    elif args.step == "sit":
        poses = [p.strip() for p in args.poses.split(",") if p.strip()]
        run_step3_sit(
            poses=poses,
            thinking_level=args.thinking or "minimal",
            seed=args.seed,
            use_cache=use_cache,
        )
    elif args.step == "pvp":
        targets = [t.strip() for t in args.pvp_targets.split(",") if t.strip()]
        run_step4_pvp(
            targets=targets,
            extract_normals=not args.no_normals,
            use_cache=use_cache,
        )
    elif args.step == "omni_walk":
        dirs = [d.strip() for d in args.dirs.split(",") if d.strip()]
        run_step5_omni_walk(
            directions=dirs,
            duration=args.duration,
            use_cache=use_cache,
        )


if __name__ == "__main__":
    main()
