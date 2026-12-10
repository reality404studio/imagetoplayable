"""Post-process Nano Banana 3 raw RGBA sprite sheets + PVP Depth & Surface Normals.

Upgraded v2 pipeline:
1. Supports 8-frame (2x4 grid) walk sheets (`walk8_{dir}_sheet.png`) with automatic fallback to 4-frame strips.
2. UNIFORM SCALE per walk sheet (scales all 8 frames by a single sheet reference height) so natural
   Contact/Down/Passing/High vertical head-arc is preserved without head-size pumping!
3. Foot-pivot locked to exactly y = 496px (pivot_uv = [0.5, 0.96875]) on 384x512 RGBA frames.
4. Paired PVP Depth (`*_depth.png`) & OpenGL Surface Normal (`*_normal.png`) slicing + normalization
   with 3px edge dilation so bilinear filtering near silhouettes never bleeds background depth/normals.
5. Exports normalized PNGs + atlas.json to web/public/characters/detective_25d/
   plus visual QA contact sheets to data/characters/detective_25d/preview/.

Usage:
    .venv/bin/python -u pipeline/sprite_postprocess.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pipeline.config import DATA_DIR, ROOT_DIR

CHAR_DIR = DATA_DIR / "characters" / "detective_25d"
RAW_DIR = CHAR_DIR / "raw"
PVP_DIR = CHAR_DIR / "pvp"
PREVIEW_DIR = CHAR_DIR / "preview"
WEB_OUT_DIR = ROOT_DIR / "web" / "public" / "characters" / "detective_25d"

FRAME_W = 384
FRAME_H = 512
BOTTOM_MARGIN_PX = 16
PIVOT_Y_PX = FRAME_H - BOTTOM_MARGIN_PX  # 496 -> pivot_v = 0.96875
STAND_TARGET_H_PX = 460
WORLD_HEIGHT_M = 1.65
DEPTH_MAX_HALF_THICKNESS_M = 0.35  # 0..255 maps [-0.35m, +0.35m] relative to torso pivot
DIRECTIONS = ["S", "SE", "E", "NE", "N"]


def cleanup_and_defringe(rgba: np.ndarray, alpha_cutoff: int = 20, min_component_area: int = 120) -> np.ndarray:
    """Zero faint alpha noise, remove isolated specks, and defringe edge RGB from nearest opaque pixel."""
    out = rgba.copy()
    alpha = out[..., 3]
    alpha[alpha < alpha_cutoff] = 0

    fg = (alpha > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels > 1:
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] < min_component_area:
                alpha[labels == lbl] = 0
    out[..., 3] = alpha

    opaque_mask = alpha >= 240
    if opaque_mask.any():
        inv_opaque = (~opaque_mask).astype(np.uint8)
        _, indices = cv2.distanceTransformWithLabels(
            inv_opaque, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        opaque_coords = np.argwhere(opaque_mask)
        edge_mask = (alpha > 0) & (~opaque_mask)
        dilated = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=1) > 0
        fix_mask = edge_mask | (dilated & (alpha == 0))
        if fix_mask.any():
            lbls = np.clip(indices[fix_mask] - 1, 0, len(opaque_coords) - 1)
            src_yx = opaque_coords[lbls]
            out[fix_mask, :3] = out[src_yx[:, 0], src_yx[:, 1], :3]

    far_bg = cv2.dilate((alpha > 0).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) == 0
    out[far_bg] = 0
    return out


def slice_row_spans(alpha: np.ndarray, expected_count: int) -> list[tuple[int, int]]:
    """Find exactly expected_count horizontal (x0, x1) spans in a single-row alpha image."""
    h, w = alpha.shape
    fg = alpha >= 24
    col_counts = fg.sum(axis=0)
    active = col_counts > max(2, int(h * 0.008))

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

    gap_tol = max(4, int(w * 0.012))
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= gap_tol:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    min_w = max(14, int(w * 0.02))
    merged = [(s, e) for s, e in merged if (e - s + 1) >= min_w]

    while len(merged) > expected_count:
        gaps = [merged[i + 1][0] - merged[i][1] for i in range(len(merged) - 1)]
        min_idx = int(np.argmin(gaps))
        merged[min_idx : min_idx + 2] = [(merged[min_idx][0], merged[min_idx + 1][1])]

    while len(merged) < expected_count:
        widths = [e - s + 1 for s, e in merged]
        max_idx = int(np.argmax(widths))
        s, e = merged[max_idx]
        span_w = e - s + 1
        lo = s + int(span_w * 0.30)
        hi = s + int(span_w * 0.70)
        valley_x = lo + int(np.argmin(col_counts[lo : hi + 1]))
        merged[max_idx : max_idx + 1] = [(s, max(s, valley_x - 1)), (min(e, valley_x + 1), e)]

    out = []
    for s, e in merged:
        out.append((max(0, s - 2), min(w, e + 3)))
    return out


def find_two_row_split_y(alpha: np.ndarray) -> int:
    """Find optimal horizontal split Y between Top Row and Bottom Row of a 2x4 walk sheet."""
    h, _ = alpha.shape
    row_counts = (alpha >= 24).sum(axis=1)
    lo = int(h * 0.38)
    hi = int(h * 0.62)
    return lo + int(np.argmin(row_counts[lo : hi + 1]))


def load_pvp_maps(name: str, expected_hw: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load PVP metric depth (float32 HxW) and OpenGL normals (float32 HxWx3) if available."""
    h, w = expected_hw
    depth_path = PVP_DIR / f"{name}_depth_m.npy"
    norm_path = PVP_DIR / f"{name}_normals_opengl.npy"

    depth_m = None
    if depth_path.exists():
        d = np.load(depth_path).astype(np.float32)
        if d.shape[:2] != (h, w):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        depth_m = d

    normals = None
    if norm_path.exists():
        n = np.load(norm_path).astype(np.float32)
        if n.shape[:2] != (h, w):
            n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
            n_len = np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
            n = n / n_len
        normals = n

    return depth_m, normals


def encode_relative_depth_crop(
    depth_crop: np.ndarray,
    fg_mask: np.ndarray,
    *,
    target_relief_m: float = 0.24,
    max_half_m: float = DEPTH_MAX_HALF_THICKNESS_M,
) -> np.ndarray:
    """Convert raw PVP metric depth on a figure crop into centered relative forward offset [0..255].

    128 = torso pivot (0.0m offset), >128 = closer to camera (+m), <128 = further from camera (-m).
    """
    h, w = depth_crop.shape
    out = np.full((h, w), 128, dtype=np.uint8)
    if not fg_mask.any():
        return out

    ys, xs = np.where(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max())
    # Pivot depth = median depth of torso/pelvis core (y between 35% and 65% of figure height)
    core_mask = fg_mask.copy()
    core_mask[: y0 + int((y1 - y0) * 0.32), :] = False
    core_mask[y0 + int((y1 - y0) * 0.68) :, :] = False
    pivot_d = float(np.median(depth_crop[core_mask])) if core_mask.any() else float(np.median(depth_crop[fg_mask]))

    # Smaller depth_m = closer to camera -> positive forward offset
    rel_fwd = pivot_d - depth_crop
    fg_vals = rel_fwd[fg_mask]
    p05, p95 = float(np.percentile(fg_vals, 5)), float(np.percentile(fg_vals, 95))
    raw_half_span = max(abs(p05), abs(p95), 1e-4)

    # Gently map the figure's natural PVP relief to target_relief_m (clamped so thin/noisy frames never explode)
    gain = min(target_relief_m / raw_half_span, 2.5)
    rel_scaled = np.clip(rel_fwd * gain, -max_half_m, max_half_m)

    # Prevent far-foot / boot pixels in the bottom 16% of the figure from dipping behind the slanted floor plane!
    foot_band_start = y0 + int((y1 - y0) * 0.84)
    if foot_band_start < y1:
        yy = np.arange(h, dtype=np.float32)[:, None]
        t_foot = np.clip((yy - foot_band_start) / max(1.0, float(y1 - foot_band_start)), 0.0, 1.0)
        # Gradually clamp negative (receding) depth near boots toward >= -0.02m so boots stay crisp above floorboards
        min_allowed = -max_half_m * (1.0 - t_foot) + (-0.02) * t_foot
        rel_scaled = np.maximum(rel_scaled, min_allowed)

    enc = np.clip(np.round((rel_scaled / (2.0 * max_half_m) + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out[fg_mask] = enc[fg_mask]
    return out


def dilate_into_border(arr: np.ndarray, fg_mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Bleed foreground values outward by radius px into transparent margin to avoid bilinear edge seams."""
    if not fg_mask.any():
        return arr
    inv = (~fg_mask).astype(np.uint8)
    _, indices = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    fg_coords = np.argwhere(fg_mask)
    dil = cv2.dilate(fg_mask.astype(np.uint8), np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8), iterations=1) > 0
    fill = dil & (~fg_mask)
    out = arr.copy()
    if fill.any():
        lbls = np.clip(indices[fill] - 1, 0, len(fg_coords) - 1)
        src_yx = fg_coords[lbls]
        out[fill] = arr[src_yx[:, 0], src_yx[:, 1]]
    return out


def normalize_frame_bundle(
    rgba_crop: np.ndarray,
    *,
    depth_crop: np.ndarray | None = None,
    normal_crop: np.ndarray | None = None,
    forced_scale: float | None = None,
    target_h_px: int = STAND_TARGET_H_PX,
    depth_relief_m: float = 0.24,
    canvas_w: int = FRAME_W,
    canvas_h: int = FRAME_H,
    pivot_y_px: int = PIVOT_Y_PX,
    max_w_margin: int = 12,
) -> tuple[Image.Image, Image.Image | None, Image.Image | None, dict[str, Any]]:
    """Normalize RGBA (+ paired PVP depth & normals) onto 384x512 with locked foot pivot."""
    alpha = rgba_crop[..., 3]
    ys, xs = np.where(alpha >= 24)
    if len(ys) == 0:
        raise ValueError("Empty sprite frame after alpha cleanup.")

    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    tight = rgba_crop[y0 : y1 + 1, x0 : x1 + 1, :]
    th, tw = tight.shape[:2]

    if forced_scale is not None:
        scale = forced_scale
    else:
        scale = target_h_px / float(th)

    max_w = canvas_w - 2 * max_w_margin
    if tw * scale > max_w:
        scale = max_w / float(tw)
    max_h = pivot_y_px - 8
    if th * scale > max_h:
        scale = max_h / float(th)

    new_w = max(1, int(round(tw * scale)))
    new_h = max(1, int(round(th * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4

    # Premultiplied-alpha resize for crisp edges
    tight_f = tight.astype(np.float32)
    a_f = tight_f[..., 3:4] / 255.0
    premul = np.concatenate([tight_f[..., :3] * a_f, tight_f[..., 3:4]], axis=-1)
    resized_premul = cv2.resize(premul, (new_w, new_h), interpolation=interp)
    res_a = np.clip(resized_premul[..., 3], 0.0, 255.0)
    res_rgb = np.zeros((new_h, new_w, 3), dtype=np.float32)
    nz = res_a > 1.0
    res_rgb[nz] = np.clip(resized_premul[nz, :3] / (res_a[nz, None] / 255.0), 0.0, 255.0)
    resized = np.concatenate([res_rgb, res_a[..., None]], axis=-1).astype(np.uint8)
    resized = cleanup_and_defringe(resized, alpha_cutoff=20, min_component_area=40)

    r_alpha = resized[..., 3]
    r_fg = r_alpha >= 24
    rys, rxs = np.where(r_fg)
    foot_y = int(rys.max())
    head_y = int(rys.min())

    # Center horizontally by upper torso/head median X (prevents leg/arm swing jitter)
    upper_cut = head_y + int((foot_y - head_y) * 0.58)
    upper_xs = rxs[rys <= upper_cut]
    center_x = float(np.median(upper_xs)) if len(upper_xs) > 20 else float(np.median(rxs))

    paste_x = int(round((canvas_w / 2.0) - center_x))
    paste_y = int(round(pivot_y_px - foot_y))
    if paste_x < 4:
        paste_x = 4
    if paste_x + new_w > canvas_w - 4:
        paste_x = max(4, canvas_w - 4 - new_w)
    if paste_y < 4:
        paste_y = 4

    dst_x0 = max(0, paste_x)
    dst_y0 = max(0, paste_y)
    dst_x1 = min(canvas_w, paste_x + new_w)
    dst_y1 = min(canvas_h, paste_y + new_h)
    src_x0 = dst_x0 - paste_x
    src_y0 = dst_y0 - paste_y
    h_copy = dst_y1 - dst_y0
    w_copy = dst_x1 - dst_x0

    canvas = np.zeros((canvas_h, canvas_w, 4), dtype=np.uint8)
    canvas[dst_y0:dst_y1, dst_x0:dst_x1] = resized[src_y0 : src_y0 + h_copy, src_x0 : src_x0 + w_copy]

    # Paired Depth Map
    depth_img: Image.Image | None = None
    if depth_crop is not None:
        tight_d = depth_crop[y0 : y1 + 1, x0 : x1 + 1]
        res_d = cv2.resize(tight_d, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        enc_d = encode_relative_depth_crop(res_d, r_fg, target_relief_m=depth_relief_m)
        enc_d = dilate_into_border(enc_d, r_fg, radius=4)
        d_canvas = np.full((canvas_h, canvas_w), 128, dtype=np.uint8)
        d_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = enc_d[src_y0 : src_y0 + h_copy, src_x0 : src_x0 + w_copy]
        depth_img = Image.fromarray(d_canvas, mode="L")

    # Paired OpenGL Surface Normal Map
    normal_img: Image.Image | None = None
    if normal_crop is not None:
        tight_n = normal_crop[y0 : y1 + 1, x0 : x1 + 1, :]
        res_n = cv2.resize(tight_n, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        n_len = np.linalg.norm(res_n, axis=-1, keepdims=True) + 1e-6
        res_n = res_n / n_len
        n_u8 = np.clip(np.round((res_n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        n_u8[~r_fg] = (128, 128, 255)
        n_u8 = dilate_into_border(n_u8, r_fg, radius=4)
        n_canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        n_canvas[..., 0] = 128
        n_canvas[..., 1] = 128
        n_canvas[..., 2] = 255
        n_canvas[dst_y0:dst_y1, dst_x0:dst_x1] = n_u8[src_y0 : src_y0 + h_copy, src_x0 : src_x0 + w_copy]
        normal_img = Image.fromarray(n_canvas, mode="RGB")

    c_ys, c_xs = np.where(canvas[..., 3] >= 24)
    metrics = {
        "src_bbox_wh": [tw, th],
        "scale_used": round(scale, 5),
        "final_y_top": int(c_ys.min()),
        "final_y_bottom": int(c_ys.max()),
        "final_height_px": int(c_ys.max() - c_ys.min() + 1),
        "final_x_center": round(float(np.median(c_xs)), 1),
        "has_depth": depth_img is not None,
        "has_normal": normal_img is not None,
    }
    return Image.fromarray(canvas, mode="RGBA"), depth_img, normal_img, metrics


def build_contact_sheet(rows: list[tuple[str, list[Image.Image]]], out_path: Path) -> None:
    """Render checkerboard contact sheet with red foot-pivot line & green head-reference line."""
    max_cols = max(len(imgs) for _, imgs in rows)
    cell_w, cell_h = 144, 192  # compact 0.375x preview scale for 8-column rows
    label_w = 135
    sheet_w = label_w + max_cols * cell_w
    sheet_h = len(rows) * cell_h

    yy, xx = np.mgrid[0:sheet_h, 0:sheet_w]
    checker = ((xx // 10) + (yy // 10)) % 2
    bg = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    bg[checker == 0] = (38, 44, 52, 255)
    bg[checker == 1] = (54, 62, 72, 255)
    bg[:, :label_w] = (20, 24, 30, 255)
    sheet = Image.fromarray(bg, mode="RGBA")
    draw = ImageDraw.Draw(sheet)

    scale_y = cell_h / float(FRAME_H)
    pivot_y_scaled = int(round(PIVOT_Y_PX * scale_y))
    head_y_scaled = int(round((PIVOT_Y_PX - STAND_TARGET_H_PX) * scale_y))

    for r_idx, (label, imgs) in enumerate(rows):
        y_off = r_idx * cell_h
        draw.line([(0, y_off), (sheet_w, y_off)], fill=(90, 100, 115, 255), width=1)
        draw.text((8, y_off + cell_h // 2 - 8), label, fill=(230, 224, 210, 255))
        draw.line(
            [(label_w, y_off + pivot_y_scaled), (sheet_w, y_off + pivot_y_scaled)],
            fill=(235, 75, 75, 220),
            width=1,
        )
        draw.line(
            [(label_w, y_off + head_y_scaled), (sheet_w, y_off + head_y_scaled)],
            fill=(85, 215, 130, 180),
            width=1,
        )
        for c_idx, img in enumerate(imgs):
            x_off = label_w + c_idx * cell_w
            thumb = img.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
            sheet.alpha_composite(thumb, (x_off, y_off))
            cx = x_off + cell_w // 2
            draw.line([(cx, y_off), (cx, y_off + cell_h)], fill=(120, 175, 255, 70), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out_path)


def save_bundle(stem: str, rgba: Image.Image, depth: Image.Image | None, normal: Image.Image | None) -> dict[str, str]:
    rgba_name = f"{stem}.png"
    rgba.save(WEB_OUT_DIR / rgba_name, optimize=True)
    entry: dict[str, str] = {"albedo": rgba_name}
    if depth is not None:
        d_name = f"{stem}_depth.png"
        depth.save(WEB_OUT_DIR / d_name, optimize=True)
        entry["depth"] = d_name
    if normal is not None:
        n_name = f"{stem}_normal.png"
        normal.save(WEB_OUT_DIR / n_name, optimize=True)
        entry["normal"] = n_name
    return entry


def main() -> None:
    WEB_OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"idle": {}, "walk": {}, "sit": {}}
    contact_rows: list[tuple[str, list[Image.Image]]] = []
    frame_maps: dict[str, dict[str, str]] = {}  # albedo_fname -> {depth, normal}

    # 1. Step 1 Turnaround -> Idle 5 directions (with uniform scale across all 5 views)
    turnaround_path = RAW_DIR / "turnaround_master.png"
    raw_turn = cleanup_and_defringe(np.array(Image.open(turnaround_path).convert("RGBA")))
    turn_d, turn_n = load_pvp_maps("turnaround", raw_turn.shape[:2])
    turn_spans = slice_row_spans(raw_turn[..., 3], expected_count=5)

    # Compute uniform reference height across 5 standing views
    turn_heights = []
    for x0, x1 in turn_spans:
        ys = np.where(raw_turn[:, x0:x1, 3] >= 24)[0]
        turn_heights.append(int(ys.max() - ys.min() + 1))
    turn_scale = STAND_TARGET_H_PX / float(np.median(turn_heights))

    idle_imgs: list[Image.Image] = []
    idle_frames_map: dict[str, list[str]] = {}
    for d, (x0, x1) in zip(DIRECTIONS, turn_spans):
        rgba_sl = raw_turn[:, x0:x1, :]
        d_sl = turn_d[:, x0:x1] if turn_d is not None else None
        n_sl = turn_n[:, x0:x1, :] if turn_n is not None else None
        norm_img, d_img, n_img, m = normalize_frame_bundle(
            rgba_sl, depth_crop=d_sl, normal_crop=n_sl, forced_scale=turn_scale, depth_relief_m=0.22
        )
        entry = save_bundle(f"idle_{d}", norm_img, d_img, n_img)
        frame_maps[entry["albedo"]] = {k: v for k, v in entry.items() if k != "albedo"}
        idle_imgs.append(norm_img)
        idle_frames_map[d] = [entry["albedo"]]
        report["idle"][d] = m
        print(f"  [idle_{d}] h={m['final_height_px']}px, y_bot={m['final_y_bottom']}, depth={m['has_depth']}, norm={m['has_normal']}")
    contact_rows.append(("IDLE (5 dirs)", idle_imgs))

    # 2. Step 2 Walk Sheets — synchronized 6-frame alternating cycles across all 5 directions:
    #    - SE, E, NE: 2x4 walk8 sheets taking indices [0, 1, 2, 4, 5, 6] (Contact R, Down R, Passing R, Contact L, Down L, Passing L)
    #      dropping duplicate endpoint Contact frames (3 and 7) to eliminate double-Contact freeze!
    #    - S, N: strict 3-frame walk_half strips [F1=ContactR, F2=PassingR, idle, F0=ContactL, mirror(F2)=PassingL, idle]
    walk_frames_map: dict[str, list[str]] = {}
    idle_bundles_by_dir: dict[str, tuple[Image.Image, Image.Image | None, Image.Image | None]] = {}
    for d, (x0, x1) in zip(DIRECTIONS, turn_spans):
        rgba_sl = raw_turn[:, x0:x1, :]
        d_sl = turn_d[:, x0:x1] if turn_d is not None else None
        n_sl = turn_n[:, x0:x1, :] if turn_n is not None else None
        im_r, im_d, im_n, _ = normalize_frame_bundle(
            rgba_sl, depth_crop=d_sl, normal_crop=n_sl, forced_scale=turn_scale, depth_relief_m=0.22
        )
        idle_bundles_by_dir[d] = (im_r, im_d, im_n)

    def mirror_bundle(
        im_r: Image.Image, im_d: Image.Image | None, im_n: Image.Image | None
    ) -> tuple[Image.Image, Image.Image | None, Image.Image | None]:
        mr = im_r.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        md = im_d.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if im_d is not None else None
        mn = None
        if im_n is not None:
            mn_arr = np.array(im_n.transpose(Image.Transpose.FLIP_LEFT_RIGHT)).copy()
            # Flip X normal component (R channel: 255 - R) when horizontally mirroring OpenGL normals
            mn_arr[..., 0] = 255 - mn_arr[..., 0]
            mn = Image.fromarray(mn_arr, mode="RGB")
        return mr, md, mn

    for d in DIRECTIONS:
        walk_half_path = RAW_DIR / f"walk_half_{d}_strip.png"
        walk8_path = RAW_DIR / f"walk8_{d}_sheet.png"
        walk4_path = RAW_DIR / f"walk_{d}_strip.png"

        if d in ("S", "N") and walk_half_path.exists():
            raw_h = cleanup_and_defringe(np.array(Image.open(walk_half_path).convert("RGBA")))
            h_d, h_n = load_pvp_maps(f"walk_half_{d}", raw_h.shape[:2])
            spans = slice_row_spans(raw_h[..., 3], expected_count=3)
            raw_heights = []
            half_crops = []
            for x0, x1 in spans:
                sl_r = raw_h[:, x0:x1, :]
                sl_d = h_d[:, x0:x1] if h_d is not None else None
                sl_n = h_n[:, x0:x1, :] if h_n is not None else None
                ys = np.where(sl_r[..., 3] >= 24)[0]
                raw_heights.append(int(ys.max() - ys.min() + 1))
                half_crops.append((sl_r, sl_d, sl_n))

            uniform_scale = STAND_TARGET_H_PX / float(max(raw_heights))
            norm_half = []
            for sl_r, sl_d, sl_n in half_crops:
                norm_half.append(
                    normalize_frame_bundle(
                        sl_r, depth_crop=sl_d, normal_crop=sl_n, forced_scale=uniform_scale, depth_relief_m=0.22
                    )
                )
            # In both walk_half_S and walk_half_N:
            # idx 0 = Contact L (left step), idx 1 = Contact R (right step), idx 2 = Passing R
            f_contact_r = norm_half[1][:3]
            f_pass_r = norm_half[2][:3]
            f_idle = idle_bundles_by_dir[d]
            f_contact_l = norm_half[0][:3]
            f_pass_l = mirror_bundle(*norm_half[2][:3])

            seq = [f_contact_r, f_pass_r, f_idle, f_contact_l, f_pass_l, f_idle]
            dir_imgs: list[Image.Image] = []
            dir_fnames: list[str] = []
            report["walk"][d] = []
            for idx, (im_r, im_d, im_n) in enumerate(seq):
                entry = save_bundle(f"walk_{d}_{idx}", im_r, im_d, im_n)
                frame_maps[entry["albedo"]] = {k: v for k, v in entry.items() if k != "albedo"}
                dir_imgs.append(im_r)
                dir_fnames.append(entry["albedo"])
                c_ys = np.where(np.array(im_r)[..., 3] >= 24)[0]
                report["walk"][d].append(
                    {
                        "final_height_px": int(c_ys.max() - c_ys.min() + 1),
                        "final_y_bottom": int(c_ys.max()),
                        "has_depth": im_d is not None,
                        "has_normal": im_n is not None,
                    }
                )
            walk_frames_map[d] = dir_fnames
            contact_rows.append((f"WALK {d} (6f sym)", dir_imgs))
            heights = [x["final_height_px"] for x in report["walk"][d]]
            print(
                f"  [walk_half_{d}] 6f symmetric | heights={heights} | "
                f"depth={report['walk'][d][0]['has_depth']} | norm={report['walk'][d][0]['has_normal']}"
            )

        elif walk8_path.exists():
            raw_w = cleanup_and_defringe(np.array(Image.open(walk8_path).convert("RGBA")))
            w_d, w_n = load_pvp_maps(f"walk8_{d}", raw_w.shape[:2])
            split_y = find_two_row_split_y(raw_w[..., 3])

            crops: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []
            raw_heights = []
            for ry0, ry1 in [(0, split_y), (split_y, raw_w.shape[0])]:
                row_rgba = raw_w[ry0:ry1]
                spans = slice_row_spans(row_rgba[..., 3], expected_count=4)
                for x0, x1 in spans:
                    sl_r = row_rgba[:, x0:x1, :]
                    sl_d = w_d[ry0:ry1, x0:x1] if w_d is not None else None
                    sl_n = w_n[ry0:ry1, x0:x1, :] if w_n is not None else None
                    ys = np.where(sl_r[..., 3] >= 24)[0]
                    raw_heights.append(int(ys.max() - ys.min() + 1))
                    crops.append((sl_r, sl_d, sl_n))

            # Take 6 distinct non-duplicate frames: [0, 1, 2, 4, 5, 6]
            selected_indices = [0, 1, 2, 4, 5, 6]
            selected_heights = [raw_heights[i] for i in selected_indices]
            ref_h = float(np.percentile(selected_heights, 85))
            uniform_scale = STAND_TARGET_H_PX / ref_h

            dir_imgs = []
            dir_fnames = []
            report["walk"][d] = []
            for out_idx, src_idx in enumerate(selected_indices):
                sl_r, sl_d, sl_n = crops[src_idx]
                norm_img, d_img, n_img, m = normalize_frame_bundle(
                    sl_r, depth_crop=sl_d, normal_crop=sl_n, forced_scale=uniform_scale, depth_relief_m=0.24
                )
                entry = save_bundle(f"walk_{d}_{out_idx}", norm_img, d_img, n_img)
                frame_maps[entry["albedo"]] = {k: v for k, v in entry.items() if k != "albedo"}
                dir_imgs.append(norm_img)
                dir_fnames.append(entry["albedo"])
                report["walk"][d].append(m)
            walk_frames_map[d] = dir_fnames
            contact_rows.append((f"WALK {d} (6f alt)", dir_imgs))
            heights = [x["final_height_px"] for x in report["walk"][d]]
            print(
                f"  [walk8_{d}] 6f clean cycle [0,1,2,4,5,6] scale={uniform_scale:.3f} | heights={heights} | "
                f"depth={report['walk'][d][0]['has_depth']} | norm={report['walk'][d][0]['has_normal']}"
            )
        elif walk4_path.exists():
            raw_w = cleanup_and_defringe(np.array(Image.open(walk4_path).convert("RGBA")))
            spans = slice_row_spans(raw_w[..., 3], expected_count=4)
            dir_imgs = []
            dir_fnames = []
            report["walk"][d] = []
            for idx, (x0, x1) in enumerate(spans):
                norm_img, _, _, m = normalize_frame_bundle(raw_w[:, x0:x1, :], target_h_px=STAND_TARGET_H_PX)
                entry = save_bundle(f"walk_{d}_{idx}", norm_img, None, None)
                dir_imgs.append(norm_img)
                dir_fnames.append(entry["albedo"])
                report["walk"][d].append(m)
            walk_frames_map[d] = dir_fnames
            contact_rows.append((f"WALK4 {d} (4f)", dir_imgs))

    # 3. Step 3 Seated Poses (paired with PVP depth/normal extracted on seated_pair_rgba)
    seated_meta_path = PVP_DIR / "seated_pair_meta.json"
    seated_pair_d: np.ndarray | None = None
    seated_pair_n: np.ndarray | None = None
    seated_meta: dict[str, Any] = {}
    if seated_meta_path.exists():
        seated_meta = json.loads(seated_meta_path.read_text(encoding="utf-8"))
        cw, ch = seated_meta["canvas_wh"]
        seated_pair_d, seated_pair_n = load_pvp_maps("seated", (ch, cw))

    sit_specs = [
        # (raw_name, anim_key, target_h, offset_x, offset_y, offset_z, relief_m)
        ("sit_sofa_se", "sit_sofa", int(round(STAND_TARGET_H_PX * 0.81)), 0.14, 0.02, 0.0, 0.30),
        ("sit_chair_sw", "sit_chair", int(round(STAND_TARGET_H_PX * 0.83)), -0.02, 0.05, 0.16, 0.24),
    ]
    sit_imgs: list[Image.Image] = []
    sit_anims: dict[str, Any] = {}
    for raw_name, anim_key, target_h, seat_offset_x, seat_offset_y, seat_offset_z, relief_m in sit_specs:
        raw_path = RAW_DIR / f"{raw_name}.png"
        if not raw_path.exists():
            continue
        raw_sit = cleanup_and_defringe(np.array(Image.open(raw_path).convert("RGBA")))
        sh, sw = raw_sit.shape[:2]

        s_d: np.ndarray | None = None
        s_n: np.ndarray | None = None
        if raw_name in seated_meta:
            box = seated_meta[raw_name]
            bx, by, bw, bh = box["x"], box["y"], box["w"], box["h"]
            if seated_pair_d is not None:
                s_d = cv2.resize(seated_pair_d[by : by + bh, bx : bx + bw], (sw, sh), interpolation=cv2.INTER_LINEAR)
            if seated_pair_n is not None:
                s_n = cv2.resize(seated_pair_n[by : by + bh, bx : bx + bw, :], (sw, sh), interpolation=cv2.INTER_LINEAR)
                s_n = s_n / (np.linalg.norm(s_n, axis=-1, keepdims=True) + 1e-6)

        norm_img, d_img, n_img, m = normalize_frame_bundle(
            raw_sit, depth_crop=s_d, normal_crop=s_n, target_h_px=target_h, depth_relief_m=relief_m
        )
        entry = save_bundle(raw_name, norm_img, d_img, n_img)
        frame_maps[entry["albedo"]] = {k: v for k, v in entry.items() if k != "albedo"}
        sit_imgs.append(norm_img)
        report["sit"][anim_key] = m
        sit_anims[anim_key] = {
            "fps": 1,
            "seat_offset_x_m": seat_offset_x,
            "seat_offset_y_m": seat_offset_y,
            "seat_offset_z_m": seat_offset_z,
            "frames": {"default": [entry["albedo"]]},
        }
        print(
            f"  [{anim_key}] h={m['final_height_px']}px, y_bot={m['final_y_bottom']}, "
            f"depth={m['has_depth']}, norm={m['has_normal']}"
        )
    if sit_imgs:
        contact_rows.append(("SIT (Profile)", sit_imgs))

    # 4. Write upgraded atlas.json
    plane_height_m = round(WORLD_HEIGHT_M * (FRAME_H / float(STAND_TARGET_H_PX)), 4)
    has_pvp_depth = any("depth" in v for v in frame_maps.values())
    has_pvp_normal = any("normal" in v for v in frame_maps.values())
    walk_frame_count = max((len(v) for v in walk_frames_map.values()), default=4)

    atlas = {
        "character_id": "detective_25d",
        "character_label": "Protagonist (2.5D NB3 Volumetric Sprite)",
        "world_height_m": WORLD_HEIGHT_M,
        "stand_height_px": STAND_TARGET_H_PX,
        "plane_height_m": plane_height_m,
        "frame_size": [FRAME_W, FRAME_H],
        "pivot_uv": [0.5, round(PIVOT_Y_PX / float(FRAME_H), 6)],
        "depth_max_half_thickness_m": DEPTH_MAX_HALF_THICKNESS_M,
        "has_pvp_depth": has_pvp_depth,
        "has_pvp_normal": has_pvp_normal,
        "stride_cycle_m": 1.32,  # 1 full L+R cycle = 1.32m (0.66m/step -> matches 1.65m height)
        "directions": DIRECTIONS,
        "mirror_map": {"SW": "SE", "W": "E", "NW": "NE"},
        "frame_maps": frame_maps,
        "animations": {
            "idle": {
                "fps": 2,
                "frames": idle_frames_map,
            },
            "walk": {
                "fps": 9 if walk_frame_count >= 6 else 7,
                "frames": walk_frames_map,
            },
            **sit_anims,
        },
    }
    atlas_path = WEB_OUT_DIR / "atlas.json"
    atlas_path.write_text(json.dumps(atlas, indent=2, ensure_ascii=False), encoding="utf-8")

    contact_path = PREVIEW_DIR / "normalized_contact_sheet.png"
    build_contact_sheet(contact_rows, contact_path)

    # Save Albedo | PVP Depth | PVP Normal QA triptych for key poses
    qa_samples = ["idle_S.png", "idle_E.png", "walk_E_0.png", "sit_sofa_se.png", "sit_chair_sw.png"]
    qa_rows: list[tuple[str, list[Image.Image]]] = []
    for fname in qa_samples:
        p_alb = WEB_OUT_DIR / fname
        if not p_alb.exists():
            continue
        aux = frame_maps.get(fname, {})
        imgs_row = [Image.open(p_alb).convert("RGBA")]
        if "depth" in aux and (WEB_OUT_DIR / aux["depth"]).exists():
            d_im = Image.open(WEB_OUT_DIR / aux["depth"]).convert("RGB")
            d_rgba = np.dstack([np.array(d_im), np.array(imgs_row[0])[..., 3]])
            imgs_row.append(Image.fromarray(d_rgba, mode="RGBA"))
        if "normal" in aux and (WEB_OUT_DIR / aux["normal"]).exists():
            n_im = Image.open(WEB_OUT_DIR / aux["normal"]).convert("RGB")
            n_rgba = np.dstack([np.array(n_im), np.array(imgs_row[0])[..., 3]])
            imgs_row.append(Image.fromarray(n_rgba, mode="RGBA"))
        qa_rows.append((fname.replace(".png", ""), imgs_row))
    if qa_rows:
        build_contact_sheet(qa_rows, PREVIEW_DIR / "pvp_qa_sheet.png")

    (CHAR_DIR / "postprocess_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nExported atlas: {atlas_path} (walk_frames={walk_frame_count}, pvp_depth={has_pvp_depth}, pvp_normal={has_pvp_normal})")
    print(f"Contact sheet:  {contact_path}")


if __name__ == "__main__":
    main()
