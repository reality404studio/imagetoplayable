#!/usr/bin/env python3
"""
Render a 16-second 30 FPS showcase video (MP4 + SNS GIF) for PROJECT: THE WRONG MAN.
Uses 100% real Nano Banana 3 outputs (source image, metric depth, OpenGL normals,
instance/semantic masks, 3D occluded behind-desk NavMesh, auto seating anchors,
and 20-frame packed 2.5D detective sprite sheets with per-pixel Z-buffer occlusion).
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
WEB_SCENE = ROOT / "web" / "public" / "scenes" / "detective_office"
CHAR_DIR = ROOT / "web" / "public" / "characters" / "detective_25d"
OUT_DIR = ROOT / "social"

W, H = 1280, 720
FPS = 30
CHAR_HEIGHT_M = 1.63
PLANE_HEIGHT_M = CHAR_HEIGHT_M * (512.0 / 460.0)
PIVOT_V = 0.96875


def smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def load_grid(rows: list[str] | list[list[int]]) -> np.ndarray:
    if isinstance(rows[0], str):
        return np.array([[1 if ch == "1" else 0 for ch in r] for r in rows], dtype=np.uint8)
    return np.array(rows, dtype=np.uint8)


def astar_path(grid: np.ndarray, nm: dict[str, Any], start_xz: tuple[float, float], goal_xz: tuple[float, float]) -> list[tuple[float, float]]:
    h_g, w_g = grid.shape
    x_min, z_min, cell = nm["x_min"], nm["z_min"], nm["cell_size_m"]

    def w2g(wx: float, wz: float) -> tuple[int, int]:
        c = int(round((wx - x_min) / cell - 0.5))
        r = int(round((wz - z_min) / cell - 0.5))
        return max(0, min(w_g - 1, c)), max(0, min(h_g - 1, r))

    def g2w(c: int, r: int) -> tuple[float, float]:
        return x_min + (c + 0.5) * cell, z_min + (r + 0.5) * cell

    def nearest_walk(c0: int, r0: int) -> tuple[int, int]:
        if grid[r0, c0]:
            return c0, r0
        ys, xs = np.nonzero(grid)
        d2 = (xs - c0) ** 2 + (ys - r0) ** 2
        i = int(np.argmin(d2))
        return int(xs[i]), int(ys[i])

    sc, sr = nearest_walk(*w2g(*start_xz))
    gc, gr = nearest_walk(*w2g(*goal_xz))

    pq: list[tuple[float, int, int]] = [(0.0, sc, sr)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {(sc, sr): 0.0}
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (1, 1, 1.414)]

    while pq:
        _, cx, cy = heapq.heappop(pq)
        if (cx, cy) == (gc, gr):
            break
        cur_g = g_score[(cx, cy)]
        for dx, dy, cost in nbrs:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w_g and 0 <= ny < h_g and grid[ny, nx]:
                ng = cur_g + cost
                if ng < g_score.get((nx, ny), 1e18):
                    g_score[(nx, ny)] = ng
                    came[(nx, ny)] = (cx, cy)
                    h_val = math.hypot(gc - nx, gr - ny)
                    heapq.heappush(pq, (ng + h_val, nx, ny))

    pts_g = [(gc, gr)]
    cur = (gc, gr)
    while cur in came:
        cur = came[cur]
        pts_g.append(cur)
    pts_g.reverse()
    pts_w = [g2w(c, r) for c, r in pts_g]

    # Smooth path with 5 iterations of Chaikin-style corner smoothing while preserving endpoints
    if len(pts_w) >= 4:
        arr = np.array(pts_w, dtype=np.float64)
        for _ in range(6):
            sm = arr.copy()
            sm[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
            arr = sm
        pts_w = [(float(p[0]), float(p[1])) for p in arr]
    return pts_w


def sample_polyline(pts: list[tuple[float, float]], frac: float) -> tuple[float, float, float, float]:
    """Return (x, z, yaw_rad, total_dist_m) at normalized progress frac in [0, 1]."""
    arr = np.array(pts, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    target = max(0.0, min(total, frac * total))
    idx = int(np.searchsorted(cum, target, side="right")) - 1
    idx = max(0, min(len(seg_lens) - 1, idx))
    t_seg = (target - cum[idx]) / max(seg_lens[idx], 1e-6)
    pos = arr[idx] * (1.0 - t_seg) + arr[idx + 1] * t_seg
    # Smooth lookahead tangent for yaw (avoids jitter)
    la_target = min(total, target + 0.18)
    la_idx = int(np.searchsorted(cum, la_target, side="right")) - 1
    la_idx = max(0, min(len(seg_lens) - 1, la_idx))
    la_t = (la_target - cum[la_idx]) / max(seg_lens[la_idx], 1e-6)
    la_pos = arr[la_idx] * (1.0 - la_t) + arr[la_idx + 1] * la_t
    dx, dz = la_pos[0] - pos[0], la_pos[1] - pos[1]
    if math.hypot(dx, dz) < 1e-4:
        dx, dz = diffs[idx, 0], diffs[idx, 1]
    yaw = math.atan2(dx, dz)
    return float(pos[0]), float(pos[1]), float(yaw), target


def select_sprite_dir(yaw_rad: float, wx: float, wz: float, cam_pos: np.ndarray) -> tuple[str, bool]:
    vx = cam_pos[0] - wx
    vz = cam_pos[2] - wz
    vn = math.hypot(vx, vz) + 1e-8
    vx /= vn
    vz /= vn
    fx, fz = math.sin(yaw_rad), math.cos(yaw_rad)
    dot_front = fx * vx + fz * vz
    dot_right = fx * vz - fz * vx
    rel_deg = math.degrees(math.atan2(dot_right, dot_front))
    sector_centers = [0, 45, 90, 135, 180, -135, -90, -45]
    sector_dirs = ["S", "SE", "E", "NE", "N", "NE", "E", "SE"]
    sector_flips = [False, False, False, False, False, True, True, True]
    best_i = 0
    best_d = 999.0
    for i, sc in enumerate(sector_centers):
        d = abs(((rel_deg - sc + 540.0) % 360.0) - 180.0)
        if d < best_d:
            best_d = d
            best_i = i
    return sector_dirs[best_i], sector_flips[best_i]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sj = json.load(open(WEB_SCENE / "scene.json"))
    nm = json.load(open(WEB_SCENE / "navmesh.json"))
    atlas = json.load(open(CHAR_DIR / "atlas.json"))

    # --- Load base room & perception maps at exact 1280x720 ---
    rgb_pil = Image.open(WEB_SCENE / "source_image.webp").convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
    rgb_np = np.array(rgb_pil, dtype=np.uint8)

    drg = np.array(Image.open(WEB_SCENE / "depth_rg8_15m.png").convert("RGB"))
    depth_small = ((drg[..., 0].astype(np.float32) * 256.0 + drg[..., 1].astype(np.float32)) / 65535.0) * 15.0
    depth_720 = cv2.resize(depth_small, (W, H), interpolation=cv2.INTER_LINEAR)

    # Camera projection calibrated to 1280x720
    intr0 = sj["camera_intrinsics"]
    sx, sy = W / intr0["width"], H / intr0["height"]
    fx, fy = intr0["fx"] * sx, intr0["fy"] * sy
    cx, cy = intr0["cx"] * sx, intr0["cy"] * sy
    R_c2w = np.array(sj["camera_pose"]["R_cam_to_world"], dtype=np.float64)
    cam_pos = np.array(sj["camera_pose"]["position"], dtype=np.float64)

    def proj(pw: np.ndarray) -> tuple[float, float, float]:
        pc = R_c2w.T @ (pw - cam_pos)
        z = float(-pc[2])
        u = float(cx + (pc[0] / max(z, 1e-4)) * fx)
        v = float(cy - (pc[1] / max(z, 1e-4)) * fy)
        return u, v, z

    # --- Prebuild the 4 crisp NB3 perception map layers (1280x720 uint8 RGB) ---
    # 1. T01 Metric Depth (Inferno)
    d_norm = np.clip(1.0 - (depth_720 - 1.4) / (7.6 - 1.4), 0.0, 1.0)
    map_depth = cv2.cvtColor(cv2.applyColorMap((d_norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    # 2. T07 Surface Normals
    map_normals = np.array(
        Image.open(WEB_SCENE / "normals_opengl_rgb.png").convert("RGB").resize((W, H), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )

    # 3. T02/T03 Instance + Semantic Masks overlaid cleanly on dimmed RGB
    furn_m = cv2.resize(np.array(Image.open(WEB_SCENE / "mask_instance_furn.png").convert("L")), (W, H), interpolation=cv2.INTER_NEAREST)
    prop_m = cv2.resize(np.array(Image.open(WEB_SCENE / "mask_instance_props.png").convert("L")), (W, H), interpolation=cv2.INTER_NEAREST)
    pal_f = np.array([
        [0, 0, 0], [52, 152, 219], [235, 134, 42], [241, 196, 15],
        [155, 89, 182], [231, 76, 60], [26, 188, 156], [232, 67, 147],
        [46, 204, 113], [243, 156, 18],
    ], dtype=np.float32)
    pal_p = np.array([
        [0, 0, 0], [255, 220, 80], [90, 230, 255], [255, 130, 180],
        [120, 255, 160], [255, 175, 70], [180, 150, 255],
    ], dtype=np.float32)
    m3 = rgb_np.astype(np.float32) * 0.42
    mf = furn_m > 0
    m3[mf] = m3[mf] * 0.35 + pal_f[furn_m[mf] % len(pal_f)] * 0.65
    mp = prop_m > 0
    m3[mp] = m3[mp] * 0.25 + pal_p[prop_m[mp] % len(pal_p)] * 0.75
    map_masks = np.clip(m3, 0, 255).astype(np.uint8)

    # 4. T05/T09 Walkable Floor + 3D Occluded Behind-Desk Corridor + T11 Seating Anchors!
    nav_vis_grid = load_grid(nm["grid_nav_visible_only"])
    nav_occ_grid = load_grid(nm["grid_inferred_occluded"])
    nav_act_grid = load_grid(nm["grid_nav_active"])
    m4_img = Image.fromarray((rgb_np.astype(np.float32) * 0.56).astype(np.uint8)).convert("RGBA")
    ov_nav = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov_nav)
    x_min, z_min, cell = nm["x_min"], nm["z_min"], nm["cell_size_m"]

    def draw_floor_grid(grid: np.ndarray, fill_rgba: tuple[int, int, int, int], respect_depth: bool) -> None:
        rs, cs = np.nonzero(grid)
        for r, c in zip(rs[::1], cs[::1]):
            x0 = x_min + c * cell
            z0 = z_min + r * cell
            corners = [
                proj(np.array([x0, 0.0, z0])),
                proj(np.array([x0 + cell, 0.0, z0])),
                proj(np.array([x0 + cell, 0.0, z0 + cell])),
                proj(np.array([x0, 0.0, z0 + cell])),
            ]
            if any(pt[2] < 0.4 for pt in corners):
                continue
            if respect_depth:
                um = int(round(sum(pt[0] for pt in corners) * 0.25))
                vm = int(round(sum(pt[1] for pt in corners) * 0.25))
                zm = sum(pt[2] for pt in corners) * 0.25
                if 0 <= um < W and 0 <= vm < H and depth_720[vm, um] < zm - 0.14:
                    continue
            od.polygon([(pt[0], pt[1]) for pt in corners], fill=fill_rgba)

    # Visible walkable floor (emerald) + 3D occluded behind-desk corridor (glowing X-ray cyan!)
    draw_floor_grid(nav_vis_grid, (42, 224, 138, 122), respect_depth=True)
    draw_floor_grid(nav_occ_grid, (56, 214, 255, 135), respect_depth=False)

    # Highlight T11 Auto Seating Anchors (sofa + swivel chair) with warm amber rings
    for seat in sj["navigation_mesh"]["seating_anchors"]:
        sc = np.array(seat["seat_center"], dtype=np.float64)
        su, sv, _ = proj(sc)
        od.ellipse([su - 26, sv - 13, su + 26, sv + 13], fill=(245, 185, 70, 95), outline=(255, 212, 110, 245), width=3)
        od.ellipse([su - 6, sv - 4, su + 6, sv + 4], fill=(255, 238, 170, 255))

    m4_img.alpha_composite(ov_nav)
    map_navmesh = np.array(m4_img.convert("RGB"), dtype=np.uint8)

    # --- Load 2.5D detective sprite sheets + idle + sit_chair ---
    sheets: dict[str, tuple[np.ndarray, int, int, int]] = {}
    for dkey, spec in atlas["animations"]["walk"]["sheets"].items():
        sh_arr = np.array(Image.open(CHAR_DIR / spec["file"]).convert("RGBA"))
        sheets[dkey] = (sh_arr, spec["cols"], spec["rows"], spec["count"])
    idles: dict[str, np.ndarray] = {}
    for dkey, flist in atlas["animations"]["idle"]["frames"].items():
        idles[dkey] = np.array(Image.open(CHAR_DIR / flist[0]).convert("RGBA"))
    sit_chair_arr = np.array(Image.open(CHAR_DIR / "sit_chair_sw.png").convert("RGBA"))

    # --- Build REAL A* paths on navmesh.json ---
    seat_chair = [s for s in sj["navigation_mesh"]["seating_anchors"] if s["seat_id"] == "seat_02"][0]
    chair_approach = (float(seat_chair["approach_point"][0]), float(seat_chair["approach_point"][2]))
    chair_center = np.array(seat_chair["seat_center"], dtype=np.float64)
    # Path A: Front-right -> around desk -> ALL THE WAY BEHIND THE DESK (between desk & bookshelf!)
    # Let's check behind-desk walkable cell around x=-0.65, z=-5.05
    p_start = (0.85, -2.35)
    p_behind_mid = (0.35, -4.95)
    p_behind_left = (-0.85, -4.95)
    path_a1 = astar_path(nav_act_grid, nm, p_start, p_behind_mid)
    path_a2 = astar_path(nav_act_grid, nm, p_behind_mid, p_behind_left)
    path_behind = path_a1 + path_a2[1:]
    # Path B: Walk back from behind the desk directly to the swivel chair approach point!
    path_to_chair = astar_path(nav_act_grid, nm, p_behind_left, chair_approach)
    print(f"Path A (behind desk): {len(path_behind)} pts, start={path_behind[0]} -> end={path_behind[-1]}")
    print(f"Path B (to swivel chair): {len(path_to_chair)} pts, start={path_to_chair[0]} -> end={path_to_chair[-1]}")

    # --- Fonts (100% ASCII-safe crisp macOS system fonts) ---
    f_step = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14, index=1)
    f_head = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 22, index=1)
    f_pill = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15, index=1)
    f_end_title = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia Bold.ttf", 62)
    f_end_sub = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 24, index=0)
    f_end_meta = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 17, index=1)

    def get_walk_frame(dkey: str, flip: bool, dist_m: float) -> np.ndarray:
        sh, cols, rows, cnt = sheets[dkey]
        phase = ((dist_m / 1.32) % 1.0 + 1.0) % 1.0
        idx = int(phase * cnt) % cnt
        col = idx % cols
        row = idx // cols
        cw = sh.shape[1] // cols
        ch = sh.shape[0] // rows
        cell_arr = sh[row * ch : (row + 1) * ch, col * cw : (col + 1) * cw]
        if flip:
            cell_arr = cell_arr[:, ::-1, :]
        return cell_arr

    def composite_character(
        frame_rgb: np.ndarray,
        wx: float,
        wy: float,
        wz: float,
        sprite_rgba: np.ndarray,
        is_seated: bool = False,
        depth_bias: float = 0.06,
    ) -> np.ndarray:
        uf, vf, zf = proj(np.array([wx, wy, wz], dtype=np.float64))
        _, vt, _ = proj(np.array([wx, wy + CHAR_HEIGHT_M, wz], dtype=np.float64))
        char_px = max(24.0, vf - vt)
        sp_h = int(round(char_px * (512.0 / 460.0)))
        sp_w = int(round(sp_h * (sprite_rgba.shape[1] / sprite_rgba.shape[0])))
        sp_res = cv2.resize(sprite_rgba, (sp_w, sp_h), interpolation=cv2.INTER_AREA)

        out = frame_rgb.copy()

        # Contact + directional cast shadow on floor (when standing/walking)
        if not is_seated:
            sh_mask = np.zeros((H, W), dtype=np.float32)
            rx, ry = max(8, int(sp_w * 0.25)), max(3, int(sp_w * 0.075))
            cv2.ellipse(sh_mask, (int(round(uf)), int(round(vf))), (rx, ry), 0, 0, 360, 0.58, -1)
            poly = np.array([
                [uf - rx * 0.5, vf],
                [uf + rx * 0.5, vf],
                [uf + sp_w * 0.55, vf + sp_h * 0.10],
                [uf + sp_w * 0.18, vf + sp_h * 0.14],
            ], dtype=np.int32)
            cv2.fillConvexPoly(sh_mask, poly, 0.34)
            sh_mask = cv2.GaussianBlur(sh_mask, (17, 17), 0)
            sh_mask[depth_720 < (zf - 0.12)] = 0.0
            a3 = sh_mask[..., None]
            tint = np.array([10.0, 7.0, 5.0], dtype=np.float32)
            out = np.clip(out.astype(np.float32) * (1.0 - a3) + tint * a3, 0, 255).astype(np.uint8)

        px0 = int(round(uf - sp_w * 0.5))
        py0 = int(round(vf - sp_h * PIVOT_V))
        x0, y0 = max(0, px0), max(0, py0)
        x1, y1 = min(W, px0 + sp_w), min(H, py0 + sp_h)
        if x1 <= x0 or y1 <= y0:
            return out
        sx0, sy0 = x0 - px0, y0 - py0
        sub_sp = sp_res[sy0 : sy0 + (y1 - y0), sx0 : sx0 + (x1 - x0)].copy()
        sub_d = depth_720[y0:y1, x0:x1]
        # Per-pixel Z-buffer test against real NB3 metric depth!
        sub_sp[sub_d < (zf - depth_bias), 3] = 0
        alpha = sub_sp[..., 3:4].astype(np.float32) / 255.0
        bg = out[y0:y1, x0:x1].astype(np.float32)
        fg = sub_sp[..., :3].astype(np.float32)
        out[y0:y1, x0:x1] = np.clip(fg * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        return out

    def draw_hud(frame_rgb: np.ndarray, step_tag: str, headline: str, bottom_pill: str | None = None) -> np.ndarray:
        img = Image.fromarray(frame_rgb).convert("RGBA")
        draw = ImageDraw.Draw(img)

        # Top-left clean dark glass header bar
        sb = draw.textbbox((0, 0), step_tag, font=f_step)
        hb = draw.textbbox((0, 0), headline, font=f_head)
        box_w = max(sb[2] - sb[0], hb[2] - hb[0]) + 40
        draw.rounded_rectangle([24, 22, 24 + box_w, 86], radius=8, fill=(8, 10, 15, 212), outline=(214, 163, 84, 195), width=2)
        draw.text((42, 30), step_tag, font=f_step, fill=(214, 163, 84, 255))
        draw.text((42, 50), headline, font=f_head, fill=(246, 242, 232, 255))

        # Top-right subtle brand chip
        brand = "THE WRONG MAN  |  ZERO 3D MODELING"
        bb = draw.textbbox((0, 0), brand, font=f_step)
        bw = bb[2] - bb[0]
        draw.rounded_rectangle([W - bw - 50, 22, W - 24, 52], radius=6, fill=(8, 10, 15, 195), outline=(120, 130, 145, 120), width=1)
        draw.text((W - bw - 37, 29), brand, font=f_step, fill=(208, 214, 222, 240))

        # Optional bottom-center action callout pill
        if bottom_pill:
            pb = draw.textbbox((0, 0), bottom_pill, font=f_pill)
            pw = pb[2] - pb[0]
            px = (W - pw) // 2
            draw.rounded_rectangle([px - 22, H - 62, px + pw + 22, H - 24], radius=19, fill=(8, 10, 15, 220), outline=(214, 163, 84, 225), width=2)
            draw.text((px, H - 52), bottom_pill, font=f_pill, fill=(246, 224, 174, 255))

        return np.array(img.convert("RGB"), dtype=np.uint8)

    def swipe_composite(left_img: np.ndarray, right_img: np.ndarray, x_cut: int) -> np.ndarray:
        x_cut = max(0, min(W, x_cut))
        out = right_img.copy()
        if x_cut > 0:
            out[:, :x_cut] = left_img[:, :x_cut]
        if 4 < x_cut < W - 4:
            # Glowing golden scanner beam
            glow_w = 24
            x0 = max(0, x_cut - glow_w)
            x1 = min(W, x_cut + glow_w)
            xs = np.arange(x0, x1, dtype=np.float32)
            g = np.exp(-((xs - x_cut) / 7.5) ** 2)[None, :, None]
            beam_col = np.array([245.0, 198.0, 102.0], dtype=np.float32)
            out[:, x0:x1] = np.clip(out[:, x0:x1].astype(np.float32) * (1.0 - g * 0.65) + beam_col * (g * 0.85), 0, 255).astype(np.uint8)
            out[:, max(0, x_cut - 1) : min(W, x_cut + 2)] = np.array([255, 242, 200], dtype=np.uint8)
        return out

    # --- Timeline (16.0s = 480 frames @ 30fps) ---
    TOTAL_FRAMES = int(16.0 * FPS)  # 480
    sit_off = atlas["animations"]["sit_chair"]
    seat_ox = float(sit_off.get("seat_offset_x_m", -0.02))
    seat_oy = float(sit_off.get("seat_offset_y_m", 0.05))
    seat_oz = float(sit_off.get("seat_offset_z_m", 0.16))

    def render_frame(fi: int) -> np.ndarray:
        t = fi / FPS

        # ACT 1: 0.0 - 2.0s  Pure 2D Illustration
        if t < 2.0:
            return draw_hud(
                rgb_np,
                "STEP 1 / 3  |  INPUT",
                "1 Static 2D Illustration (Zero 3D Modeling)",
                "No Blender  |  No 3D Mesh  |  Only Nano Banana 3 API",
            )

        # ACT 2: 2.0 - 6.8s  Four smooth NB3 perception map scanner sweeps (1.2s each)
        if t < 6.8:
            sweeps = [
                (rgb_np, map_depth, "STEP 2 / 3  |  NANO BANANA 3", "T01  Metric Depth Map Extracted", "Per-pixel real-world distance in meters"),
                (map_depth, map_normals, "STEP 2 / 3  |  NANO BANANA 3", "T07  Surface Normals Extracted", "3D surface orientation for lighting & floor flatness"),
                (map_normals, map_masks, "STEP 2 / 3  |  NANO BANANA 3", "T02/03  Instance & Semantic Masks", "Every furniture & clue segmented automatically"),
                (map_masks, map_navmesh, "STEP 2 / 3  |  NANO BANANA 3", "T05/09  Behind-Desk NavMesh + Auto Seats", "Green: Visible Floor  |  Cyan: 3D Inferred Behind-Desk Corridor"),
            ]
            local = t - 2.0
            si = min(3, int(local / 1.2))
            st = (local - si * 1.2) / 1.2
            prev_m, next_m, tag, head, pill = sweeps[si]
            # Sweep completes in first 62% of segment, holds cleanly for 38%
            x_cut = int(round(W * smoothstep(st / 0.62)))
            comp = swipe_composite(next_m, prev_m, x_cut)
            return draw_hud(comp, tag, head, pill)

        # ACT 3A: 6.8 - 7.35s  Clean wipe back to RGB with detective spawned
        if t < 7.35:
            st = (t - 6.8) / 0.55
            wx, wz = path_behind[0]
            base_det = composite_character(rgb_np, wx, 0.0, wz, idles["NE"])
            x_cut = int(round(W * smoothstep(st)))
            comp = swipe_composite(base_det, map_navmesh, x_cut)
            return draw_hud(
                comp,
                "STEP 3 / 3  |  LIVE 60 FPS PLAYABLE",
                "Walk Behind Desk & Sit in Chair — Zero 3D Models",
                "163cm 2.5D Sprite  +  Per-Pixel AI Depth Buffer",
            )

        # ACT 3B: 7.35 - 11.15s  Walk around chair & ALL THE WAY BEHIND THE DESK!
        if t < 11.15:
            frac = smoothstep((t - 7.35) / 3.80)
            wx, wz, yaw, dist_m = sample_polyline(path_behind, frac)
            dkey, flip = select_sprite_dir(yaw, wx, wz, cam_pos)
            sp = get_walk_frame(dkey, flip, dist_m)
            comp = composite_character(rgb_np, wx, 0.0, wz, sp, is_seated=False, depth_bias=0.05)
            pill = (
                "PASSING BEHIND DESK  |  Per-Pixel Depth Occlusion"
                if wz < -3.7
                else "Following Auto-Compiled A* NavMesh..."
            )
            return draw_hud(comp, "STEP 3 / 3  |  LIVE 60 FPS PLAYABLE", "Walking Behind the Desk (3D Inferred Corridor)", pill)

        # ACT 3C: 11.15 - 13.15s  Walk back out from behind desk to Swivel Chair!
        if t < 13.15:
            frac = smoothstep((t - 11.15) / 2.00)
            wx, wz, yaw, dist_m = sample_polyline(path_to_chair, frac)
            dkey, flip = select_sprite_dir(yaw, wx, wz, cam_pos)
            sp = get_walk_frame(dkey, flip, dist_m)
            comp = composite_character(rgb_np, wx, 0.0, wz, sp, is_seated=False, depth_bias=0.05)
            return draw_hud(comp, "STEP 3 / 3  |  LIVE 60 FPS PLAYABLE", "Approaching Auto-Detected Swivel Chair", "T11 Auto Seating Anchor  (seat_02)")

        # ACT 3D: 13.15 - 14.55s  Sit smoothly into the Swivel Chair!
        if t < 14.55:
            st = ease_out_cubic((t - 13.15) / 0.55)
            ax, az = path_to_chair[-1]
            # Target world seat pos matching detectiveCharacter.ts seated placement
            tx = float(chair_center[0]) + seat_ox
            ty = seat_oy
            tz = float(chair_center[2]) + seat_oz
            wx = ax * (1.0 - st) + tx * st
            wy = 0.0 * (1.0 - st) + ty * st
            wz = az * (1.0 - st) + tz * st
            sp = sit_chair_arr if st >= 0.35 else idles["SE"][:, ::-1, :]
            # Slightly tighter depth bias when seated so chair armrest/desk overlap cleanly
            comp = composite_character(rgb_np, wx, wy, wz, sp, is_seated=(st >= 0.35), depth_bias=0.14)
            return draw_hud(comp, "STEP 3 / 3  |  LIVE 60 FPS PLAYABLE", "Seated in Swivel Chair — Zero Manual Placement", "All Geometry & Anchors Compiled from 1 2D Image")

        # ACT 4: 14.55 - 16.0s  Sleek Noir Closing Card over seated detective
        st = smoothstep((t - 14.55) / 0.45)
        tx = float(chair_center[0]) + seat_ox
        ty = seat_oy
        tz = float(chair_center[2]) + seat_oz
        seated = composite_character(rgb_np, tx, ty, tz, sit_chair_arr, is_seated=True, depth_bias=0.14)
        blurred = cv2.GaussianBlur(seated, (21, 21), 0)
        bg = np.clip(seated.astype(np.float32) * (1.0 - st * 0.78) + blurred.astype(np.float32) * (st * 0.25), 0, 255).astype(np.uint8)
        bg = np.clip(bg.astype(np.float32) * (1.0 - st * 0.65), 0, 255).astype(np.uint8)

        img = Image.fromarray(bg).convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        alpha = int(255 * st)
        if alpha > 5:
            def centered(text: str, y: int, font: ImageFont.FreeTypeFont, col: tuple[int, int, int]) -> None:
                bb = d.textbbox((0, 0), text, font=font)
                tw = bb[2] - bb[0]
                d.text(((W - tw) // 2, y), text, font=font, fill=(*col, alpha))

            centered("ZERO 3D MODELING  |  NANO BANANA 3", 218, f_pill, (214, 163, 84))
            centered("THE WRONG MAN", 262, f_end_title, (248, 241, 224))
            centered("1 Static 2D Illustration  ->  Playable Escape Room", 352, f_end_sub, (226, 220, 208))
            centered("Per-Pixel Depth  |  Behind-Desk NavMesh  |  Auto Seating  |  $6.70 API", 408, f_end_meta, (165, 186, 202))
            url_txt = "PLAY LIVE:  imagetoplayable.reality404studio.workers.dev"
            ub = d.textbbox((0, 0), url_txt, font=f_end_meta)
            uw = ub[2] - ub[0]
            ux = (W - uw) // 2
            d.rounded_rectangle([ux - 24, 466, ux + uw + 24, 512], radius=8, fill=(214, 163, 84, int(235 * st)))
            d.text((ux, 478), url_txt, font=f_end_meta, fill=(14, 12, 10, alpha))
        img.alpha_composite(ov)
        return np.array(img.convert("RGB"), dtype=np.uint8)

    if args.keyframes_only:
        # Render 4 diagnostic keyframes into a 2x2 grid for instant visual inspection
        kf_times = [2.6, 6.2, 9.8, 14.0]  # Depth sweep, NavMesh corridor, Behind desk occlusion, Seated in chair
        panels = [Image.fromarray(render_frame(int(ts * FPS))).resize((640, 360), Image.Resampling.LANCZOS) for ts in kf_times]
        grid = Image.new("RGB", (1280, 720))
        grid.paste(panels[0], (0, 0))
        grid.paste(panels[1], (640, 0))
        grid.paste(panels[2], (0, 360))
        grid.paste(panels[3], (640, 360))
        out_kf = OUT_DIR / "keyframes_check.png"
        grid.save(out_kf)
        print(f"Saved keyframes check: {out_kf}")
        return

    # --- Full 480-frame 30 FPS H.264 MP4 encode via ffmpeg pipe ---
    mp4_path = OUT_DIR / "the_wrong_man_showcase.mp4"
    gif_path = OUT_DIR / "the_wrong_man_showcase.gif"

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(TOTAL_FRAMES):
        frame = render_frame(fi)
        proc.stdin.write(frame.tobytes())
        if (fi + 1) % 120 == 0 or fi == TOTAL_FRAMES - 1:
            print(f"  rendered {fi + 1}/{TOTAL_FRAMES} frames ({(fi + 1)/FPS:.1f}s)")
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg MP4 failed: {err.decode()}")
    print(f"Saved MP4: {mp4_path} ({mp4_path.stat().st_size / (1024 * 1024):.2f} MB)")

    # --- Crisp SNS-optimized 2-pass palette GIF (768x432 @ 15 FPS, crisp colors, reasonable MB for X/Threads/blog!) ---
    gif_cmd = [
        "ffmpeg", "-y", "-i", str(mp4_path),
        "-vf", "fps=15,scale=768:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(gif_path),
    ]
    res = subprocess.run(gif_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg GIF failed: {res.stderr}")
    print(f"Saved GIF: {gif_path} ({gif_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
