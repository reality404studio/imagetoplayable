"""Convert Gemini Omni 1.2 Flash green-screen walk videos into seamless 20-frame packed 2.5D sprite atlases.

Pipeline per direction (S, SE, E, NE, N):
1. Decode MP4 frames via OpenCV.
2. Adaptive chroma-key green matting + green spill suppression (despill) + largest-component cleanup + 1px defringing.
3. Uniform-scale foot-pivot normalization (locks foot bottom to pivot_y = 0.96875 while preserving authentic 24fps walk arc).
4. Automatic seamless 1-cycle (L+R) loop detection minimizing boundary pose + velocity error over [0.75s..1.45s].
5. Pack 20 evenly spaced frames into a 4x5 sprite sheet (`walk_{dir}_sheet.png`, 1152x1920)
   plus matched volumetric depth (`walk_{dir}_sheet_depth.png`) & OpenGL normal (`walk_{dir}_sheet_normal.png`) sheets.
6. Update `web/public/characters/detective_25d/atlas.json` with `animations.walk.sheets` metadata.

Usage:
    .venv/bin/python -u pipeline/video_to_sprite.py --dirs E
    .venv/bin/python -u pipeline/video_to_sprite.py --dirs S,SE,E,NE,N
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pipeline.config import DATA_DIR, ROOT_DIR
from pipeline.sprite_postprocess import (
    DEPTH_MAX_HALF_THICKNESS_M,
    cleanup_and_defringe,
    dilate_into_border,
)

CHAR_DIR = DATA_DIR / "characters" / "detective_25d"
VIDEOS_DIR = CHAR_DIR / "videos"
PREVIEW_DIR = CHAR_DIR / "preview"
WEB_OUT_DIR = ROOT_DIR / "web" / "public" / "characters" / "detective_25d"

# Packed cell size: 288x384 (exact 3:4 aspect ratio matching 384x512!) -> 4x5 sheet = 1152x1920 (GPU-friendly <= 2048px!)
CELL_W = 288
CELL_H = 384
CELL_PIVOT_Y = 372  # 372 / 384 = 0.96875 (EXACT same pivot_uv as idle & seated frames!)
CELL_TARGET_H = 345  # 345 / 384 = 460 / 512 (EXACT same world height scale = 1.65m!)
SHEET_COLS = 4
SHEET_ROWS = 5
TARGET_LOOP_FRAMES = SHEET_COLS * SHEET_ROWS  # 20 frames


def chroma_key_frame(bgr: np.ndarray) -> np.ndarray:
    """Adaptive chroma-key green removal + spill suppression + largest-component cleanup -> RGBA uint8."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Estimate exact background green RGB from image borders (top/left/right 16px strips)
    border_samples = np.concatenate(
        [
            rgb[:16, :, :].reshape(-1, 3),
            rgb[:, :16, :].reshape(-1, 3),
            rgb[:, -16:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border_samples, axis=0)  # e.g. [0.02, 0.90, 0.03]

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rb_max = np.maximum(r, b)
    g_excess = g - rb_max  # >0 when green dominates R and B

    # Distance to sampled chroma green in RGB
    bg_dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=-1)

    # HSV check for green hue range (OpenCV H: 0..180, green is ~35..85)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    is_green_hue = (hue >= 30) & (hue <= 92) & (sat >= 45) & (val >= 35)

    # Soft alpha matte: pure green bg -> 0, non-green -> 1
    # Transition band on g_excess in [0.06 .. 0.22]
    alpha = np.ones((h, w), dtype=np.float32)
    green_key = np.clip((0.20 - g_excess) / 0.14, 0.0, 1.0)
    alpha = np.where(is_green_hue, np.minimum(alpha, green_key), alpha)
    alpha = np.where(bg_dist < 0.22, 0.0, alpha)

    # Keep ONLY the largest connected component (the protagonist) + tiny nearby fragments (like detached shoe toe)
    fg_bin = (alpha > 0.25).astype(np.uint8)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_lbl > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_lbl = 1 + int(np.argmax(areas))
        main_area = int(areas[main_lbl - 1])
        keep = labels == main_lbl
        # Also keep any secondary component >= 3% of main area (in case a boot splits slightly)
        for lbl in range(1, num_lbl):
            if lbl != main_lbl and stats[lbl, cv2.CC_STAT_AREA] >= max(250, int(main_area * 0.03)):
                keep |= labels == lbl
        alpha[~keep] = 0.0

    # Slight morphological close on binary mask interior to fill tiny dark specular holes
    fg_u8 = (alpha > 0.5).astype(np.uint8)
    closed = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    alpha = np.where((closed > 0) & (alpha < 0.5), 0.9, alpha)

    # Green spill suppression (despill): remove any green bounce on hair/shirt/trousers edges!
    # Because our protagonist has NO green clothing, clamping G <= max(R, B) * 1.04 + 0.01 eliminates 100% of green halo!
    spill_mask = (g_excess > 0.02) & (alpha > 0.0)
    if spill_mask.any():
        # Replace excess green smoothly while preserving luminance
        g_clamped = np.minimum(g, rb_max * 1.03 + 0.015)
        # Stronger despill near edges (alpha < 0.98) and anywhere green hue leaks
        blend = np.where(alpha < 0.98, 1.0, np.clip((g_excess - 0.02) / 0.08, 0.0, 1.0))
        rgb[..., 1] = g * (1.0 - blend) + g_clamped * blend

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return cleanup_and_defringe(rgba, alpha_cutoff=24, min_component_area=180)


def normalize_video_frames(rgba_frames: list[np.ndarray]) -> tuple[list[np.ndarray], float]:
    """Normalize all extracted video frames onto uniform CELL_W x CELL_H with locked foot pivot & uniform scale."""
    bboxes: list[tuple[int, int, int, int]] = []
    heights: list[int] = []
    for fr in rgba_frames:
        ys, xs = np.where(fr[..., 3] >= 28)
        if len(ys) < 200:
            bboxes.append((0, 0, 1, 1))
            continue
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        bboxes.append((x0, y0, x1, y1))
        heights.append(y1 - y0 + 1)

    if not heights:
        raise RuntimeError("No foreground pixels detected in video frames after chroma keying.")

    # Single uniform scale anchored to 85th-percentile height (tall Passing frames -> CELL_TARGET_H)
    ref_h = float(np.percentile(heights, 85))
    uniform_scale = CELL_TARGET_H / ref_h

    norm_frames: list[np.ndarray] = []
    for fr, (x0, y0, x1, y1) in zip(rgba_frames, bboxes):
        tight = fr[y0 : y1 + 1, x0 : x1 + 1, :]
        th, tw = tight.shape[:2]
        scale = uniform_scale
        if tw * scale > CELL_W - 12:
            scale = (CELL_W - 12) / float(tw)
        if th * scale > CELL_PIVOT_Y - 6:
            scale = (CELL_PIVOT_Y - 6) / float(th)

        nw = max(1, int(round(tw * scale)))
        nh = max(1, int(round(th * scale)))

        # Premultiplied-alpha resize
        tf = tight.astype(np.float32)
        af = tf[..., 3:4] / 255.0
        premul = np.concatenate([tf[..., :3] * af, tf[..., 3:4]], axis=-1)
        res_p = cv2.resize(premul, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
        ra = np.clip(res_p[..., 3], 0.0, 255.0)
        rrgb = np.zeros((nh, nw, 3), dtype=np.float32)
        nz = ra > 1.0
        rrgb[nz] = np.clip(res_p[nz, :3] / (ra[nz, None] / 255.0), 0.0, 255.0)
        res = np.concatenate([rrgb, ra[..., None]], axis=-1).astype(np.uint8)
        res = cleanup_and_defringe(res, alpha_cutoff=24, min_component_area=40)

        rys, rxs = np.where(res[..., 3] >= 28)
        if len(rys) == 0:
            norm_frames.append(np.zeros((CELL_H, CELL_W, 4), dtype=np.uint8))
            continue
        foot_y = int(rys.max())
        head_y = int(rys.min())

        # Stabilize horizontally using upper-55% torso/head median X (prevents swaying during stride!)
        upper_cut = head_y + int((foot_y - head_y) * 0.55)
        upper_xs = rxs[rys <= upper_cut]
        cx = float(np.median(upper_xs)) if len(upper_xs) > 20 else float(np.median(rxs))

        paste_x = int(round((CELL_W / 2.0) - cx))
        paste_y = int(round(CELL_PIVOT_Y - foot_y))
        paste_x = max(2, min(CELL_W - 2 - nw, paste_x))
        paste_y = max(2, min(CELL_H - 2 - nh, paste_y))

        canvas = np.zeros((CELL_H, CELL_W, 4), dtype=np.uint8)
        canvas[paste_y : paste_y + nh, paste_x : paste_x + nw] = res
        norm_frames.append(canvas)

    return norm_frames, uniform_scale


def find_best_walk_loop(norm_frames: list[np.ndarray], fps: float, dir_key: str = "E") -> tuple[int, int, dict[str, Any]]:
    """Find the most seamless 1 full L+R walk cycle [start, start + length) minimizing pose + velocity seam error."""
    n = len(norm_frames)
    # Downsample frames to 48x64 float RGBA for ultra-fast, noise-robust loop matching
    small = np.stack(
        [cv2.resize(f, (48, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 for f in norm_frames],
        axis=0,
    )
    # Weight silhouette alpha + lower-half leg pose heavily so left/right foot polarity MUST match at loop seam!
    weights = np.ones((64, 48, 4), dtype=np.float32)
    weights[32:, :, :] = 2.0  # lower body (legs/boots) gets 2x weight
    weights[:, :, 3] *= 2.5   # alpha silhouette gets strong weight

    # Compute per-frame leg spread (width of bottom 35% of silhouette) for side/3/4 views
    leg_spread = np.zeros(n, dtype=np.float32)
    for i in range(n):
        a_bot = small[i, 40:, :, 3] > 0.3
        xs = np.where(a_bot)[1]
        leg_spread[i] = float(np.percentile(xs, 95) - np.percentile(xs, 5)) if len(xs) > 5 else 0.0

    # Skip initial start-up (~0.75s for S/N which start from idle, ~0.4s for side/3/4)
    skip_sec = 0.75 if dir_key in ("S", "N") else 0.40
    skip_start = min(max(8, int(round(fps * skip_sec))), max(0, n - 32))
    # Require full 2-step (L+R) cycle: ~0.90s .. 1.50s (22..36 frames @ 24fps)
    min_len = max(20, int(round(fps * 0.90)))
    max_len = min(n - skip_start - 3, int(round(fps * 1.55)))

    if max_len <= min_len:
        start = min(skip_start, max(0, n - TARGET_LOOP_FRAMES))
        length = min(TARGET_LOOP_FRAMES, n - start)
        return start, length, {"fallback": True, "fps": fps, "total_frames": n}

    best_score = 1e9
    best_pair = (skip_start, min_len)
    best_diag: dict[str, Any] = {}

    for t0 in range(skip_start, n - min_len - 2):
        for L in range(min_len, min(max_len, n - t0 - 2) + 1):
            t1 = t0 + L
            # Require genuine stride variation (side/3/4 uses horizontal spread; straight S/N uses lower-body pixel motion)
            seg_spread = leg_spread[t0:t1]
            spread_range = float(seg_spread.max() - seg_spread.min())
            if dir_key not in ("S", "N") and spread_range < 2.5:
                continue

            lower_motion = float(np.mean(np.abs(small[t0 + 1 : t1, 32:] - small[t0 : t1 - 1, 32:])))
            min_motion = 0.004 if dir_key in ("S", "N") else 0.008
            if lower_motion < min_motion:
                continue

            # Loop seam pose error + 1-frame velocity continuity error
            err_pose = float(np.mean(np.abs(small[t0] - small[t1]) * weights))
            err_vel = float(np.mean(np.abs(small[t0 + 1] - small[t1 + 1]) * weights))
            err_prev = float(np.mean(np.abs(small[t0 - 1] - small[t1 - 1]) * weights)) if t0 > 0 else err_pose

            # Slight preference toward natural ~1.20s 2-step detective walk cadence when seam errors tie
            dur_s = L / max(fps, 1.0)
            dur_penalty = abs(dur_s - 1.22) * 0.012

            score = err_pose * 0.50 + err_vel * 0.30 + err_prev * 0.20 + dur_penalty
            if score < best_score:
                best_score = score
                best_pair = (t0, L)
                best_diag = {
                    "fps": round(fps, 2),
                    "total_frames": n,
                    "loop_start": t0,
                    "loop_len_raw": L,
                    "loop_duration_s": round(dur_s, 3),
                    "seam_pose_err": round(err_pose, 5),
                    "seam_vel_err": round(err_vel, 5),
                    "lower_motion": round(lower_motion, 5),
                    "leg_spread_range": round(spread_range, 2),
                    "score": round(score, 5),
                }

    return best_pair[0], best_pair[1], best_diag


def synthesize_frame_depth_and_normal(rgba: np.ndarray, dir_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth volumetric depth (L uint8) & OpenGL surface normal (RGB uint8) from RGBA silhouette + shading.

    Gives clean cylindrical 3D body relief (feet clamped >= -0.02m above floor) + responsive T16 normal lighting
    across all 20 video frames at $0.00 extra API cost!
    """
    h, w = rgba.shape[:2]
    fg = rgba[..., 3] >= 28
    depth_u8 = np.full((h, w), 128, dtype=np.uint8)
    norm_u8 = np.zeros((h, w, 3), dtype=np.uint8)
    norm_u8[..., 0] = 128
    norm_u8[..., 1] = 128
    norm_u8[..., 2] = 255

    if not fg.any():
        return depth_u8, norm_u8

    # Smooth Euclidean distance field inside silhouette -> cylindrical 3D body dome!
    dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    max_d = max(float(dist.max()), 1.0)
    # Soft dome profile: sqrt(1 - (1 - d/R)^2) capped at torso radius
    norm_d = np.clip(dist / (max_d * 0.85), 0.0, 1.0)
    dome = np.sqrt(np.clip(1.0 - (1.0 - norm_d) ** 2, 0.0, 1.0))
    dome = cv2.GaussianBlur(dome, (9, 9), 2.2)

    # Combine with subtle luminance micro-relief (cloth folds & highlights)
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
    height_field = dome * 0.82 + gray_smooth * 0.18

    # Map height_field into centered relative forward offset [-0.14m .. +0.16m]
    ys = np.where(fg)[0]
    y0, y1 = int(ys.min()), int(ys.max())
    rel_m = (height_field - 0.45) * 0.30
    # Clamp bottom 16% (boots) >= -0.02m so shoes never sink beneath floor depth buffer
    foot_band = y0 + int((y1 - y0) * 0.84)
    if foot_band < y1:
        yy = np.arange(h, dtype=np.float32)[:, None]
        t_foot = np.clip((yy - foot_band) / max(1.0, float(y1 - foot_band)), 0.0, 1.0)
        rel_m = np.maximum(rel_m, -0.35 * (1.0 - t_foot) + (-0.02) * t_foot)

    enc_d = np.clip(np.round((rel_m / (2.0 * DEPTH_MAX_HALF_THICKNESS_M) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    depth_u8[fg] = enc_d[fg]
    depth_u8 = dilate_into_border(depth_u8, fg, radius=4)

    # Derive smooth OpenGL surface normals from height_field gradients
    gx = cv2.Sobel(height_field, cv2.CV_32F, 1, 0, ksize=5) / 16.0
    gy = cv2.Sobel(height_field, cv2.CV_32F, 0, 1, ksize=5) / 16.0
    nx = -gx * 2.4
    ny = gy * 2.4  # OpenGL +Y is up (opposite image row +y)
    # Subtle facing normal bias for side/3/4 views
    if dir_key == "E":
        nx += 0.18
    elif dir_key in ("SE", "NE"):
        nx += 0.10
    nz = np.full_like(nx, 0.72)
    n_vec = np.stack([nx, ny, nz], axis=-1)
    n_vec /= np.linalg.norm(n_vec, axis=-1, keepdims=True) + 1e-6

    n_enc = np.clip(np.round((n_vec * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    norm_u8[fg] = n_enc[fg]
    norm_u8 = dilate_into_border(norm_u8, fg, radius=4)
    return depth_u8, norm_u8


def pack_sheet(frames: list[np.ndarray], cols: int, rows: int, mode: str) -> Image.Image:
    h, w = frames[0].shape[:2]
    if mode == "RGBA":
        sheet = np.zeros((rows * h, cols * w, 4), dtype=np.uint8)
    elif mode == "L":
        sheet = np.full((rows * h, cols * w), 128, dtype=np.uint8)
    else:
        sheet = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        sheet[..., 0] = 128
        sheet[..., 1] = 128
        sheet[..., 2] = 255

    for idx, fr in enumerate(frames[: cols * rows]):
        r = idx // cols
        c = idx % cols
        sheet[r * h : (r + 1) * h, c * w : (c + 1) * w] = fr
    return Image.fromarray(sheet, mode=mode)


def make_sheet_preview(rgba_sheet: Image.Image, title: str) -> Image.Image:
    w, h = rgba_sheet.size
    scale = 0.5
    nw, nh = int(w * scale), int(h * scale)
    thumb = rgba_sheet.resize((nw, nh), Image.Resampling.LANCZOS)
    yy, xx = np.mgrid[0:nh, 0:nw]
    checker = ((xx // 12) + (yy // 12)) % 2
    bg = np.zeros((nh, nw, 4), dtype=np.uint8)
    bg[checker == 0] = (38, 44, 52, 255)
    bg[checker == 1] = (54, 62, 72, 255)
    out = Image.alpha_composite(Image.fromarray(bg, mode="RGBA"), thumb)
    draw = ImageDraw.Draw(out)
    cw, ch = nw // SHEET_COLS, nh // SHEET_ROWS
    piv_y = int(round(CELL_PIVOT_Y * scale))
    for r in range(SHEET_ROWS):
        y0 = r * ch
        draw.line([(0, y0 + piv_y), (nw, y0 + piv_y)], fill=(235, 75, 75, 200), width=1)
        for c in range(SHEET_COLS):
            x0 = c * cw
            draw.text((x0 + 6, y0 + 6), f"f{r * SHEET_COLS + c:02d}", fill=(245, 235, 200, 255))
    draw.rectangle([0, 0, 260, 22], fill=(15, 18, 24, 220))
    draw.text((6, 5), title, fill=(140, 255, 184, 255))
    return out.convert("RGB")


def process_direction(dir_key: str) -> dict[str, Any]:
    mp4_path = VIDEOS_DIR / f"walk_{dir_key}.mp4"
    if not mp4_path.exists():
        raise FileNotFoundError(f"Missing video: {mp4_path}")

    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    raw_bgrs: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw_bgrs.append(frame)
    cap.release()
    if len(raw_bgrs) < 16:
        raise RuntimeError(f"Video {mp4_path} has too few frames ({len(raw_bgrs)})")

    print(f"[{dir_key}] Decoded {len(raw_bgrs)} frames @ {fps:.1f} fps ({raw_bgrs[0].shape[1]}x{raw_bgrs[0].shape[0]}). Keying...")
    keyed = [chroma_key_frame(b) for b in raw_bgrs]
    norm_frames, u_scale = normalize_video_frames(keyed)
    t0, loop_len, diag = find_best_walk_loop(norm_frames, fps, dir_key=dir_key)
    print(f"[{dir_key}] Best seamless loop: start={t0}, len={loop_len} ({diag.get('loop_duration_s')}s), seam_err={diag.get('seam_pose_err')}")

    # Sample TARGET_LOOP_FRAMES (20) evenly across [t0, t0 + loop_len)
    indices = [t0 + int(round(i * loop_len / float(TARGET_LOOP_FRAMES))) % loop_len for i in range(TARGET_LOOP_FRAMES)]
    loop_rgba = [norm_frames[idx] for idx in indices]

    loop_depth: list[np.ndarray] = []
    loop_normal: list[np.ndarray] = []
    for fr in loop_rgba:
        d_u8, n_u8 = synthesize_frame_depth_and_normal(fr, dir_key)
        loop_depth.append(d_u8)
        loop_normal.append(n_u8)

    WEB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    albedo_name = f"walk_{dir_key}_sheet.png"
    depth_name = f"walk_{dir_key}_sheet_depth.png"
    normal_name = f"walk_{dir_key}_sheet_normal.png"

    sheet_rgba = pack_sheet(loop_rgba, SHEET_COLS, SHEET_ROWS, "RGBA")
    sheet_depth = pack_sheet(loop_depth, SHEET_COLS, SHEET_ROWS, "L")
    sheet_normal = pack_sheet(loop_normal, SHEET_COLS, SHEET_ROWS, "RGB")

    sheet_rgba.save(WEB_OUT_DIR / albedo_name, optimize=True)
    sheet_depth.save(WEB_OUT_DIR / depth_name, optimize=True)
    sheet_normal.save(WEB_OUT_DIR / normal_name, optimize=True)

    prev_path = PREVIEW_DIR / f"omni_walk_{dir_key}_20f_sheet.png"
    make_sheet_preview(sheet_rgba, f"OMNI WALK {dir_key} (20f loop, start={t0}, L={loop_len})").save(prev_path)
    print(f"[{dir_key}] Exported {albedo_name} ({sheet_rgba.size[0]}x{sheet_rgba.size[1]}) | Preview: {prev_path}")

    return {
        "file": albedo_name,
        "depth": depth_name,
        "normal": normal_name,
        "cols": SHEET_COLS,
        "rows": SHEET_ROWS,
        "count": TARGET_LOOP_FRAMES,
        "cell_size": [CELL_W, CELL_H],
        "loop_diag": diag,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Omni walk MP4 clips into 20-frame packed sprite sheets")
    parser.add_argument("--dirs", default="S,SE,E,NE,N", help="Comma-separated directions to process")
    args = parser.parse_args()

    dirs = [d.strip().upper() for d in args.dirs.split(",") if d.strip()]
    atlas_path = WEB_OUT_DIR / "atlas.json"
    if not atlas_path.exists():
        raise FileNotFoundError(f"Missing {atlas_path}. Run sprite_postprocess.py first.")

    atlas = json.loads(atlas_path.read_text(encoding="utf-8"))
    walk_anim = atlas.setdefault("animations", {}).setdefault("walk", {})
    sheets: dict[str, Any] = walk_anim.setdefault("sheets", {})

    for d in dirs:
        if not (VIDEOS_DIR / f"walk_{d}.mp4").exists():
            print(f"[SKIP] Missing {VIDEOS_DIR / f'walk_{d}.mp4'}")
            continue
        sheets[d] = process_direction(d)

    walk_anim["fps"] = 20
    atlas["character_label"] = "Protagonist (2.5D NB3 + Omni 20f Volumetric Sprite)"
    atlas_path.write_text(json.dumps(atlas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nUpdated {atlas_path} with packed 20-frame sheets for: {list(sheets.keys())}")


if __name__ == "__main__":
    main()
