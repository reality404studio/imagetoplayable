"""
Phase 3: Automated Spatial Compiler (Image + NB3 Perception -> 3D Scene + NavMesh + Seating + Web Assets)

Strictly adheres to guide.md principles:
- Zero hardcoded object coordinates (fully generalizable to T18 second room).
- Compares optical-axis Z vs Euclidean ray distance depth conventions before back-projection.
- Preserves raw AI outputs separately from geometry-filtered/postprocessed outputs.
- Records source_method and manually_corrected=False on every compiled object and anchor.
- Zero Nano Banana 3 API calls ($0 cost).

Usage:
    .venv/bin/python -u pipeline/phase3_compile.py --scene detective_office
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
SCENES_DIR = ROOT / "data" / "scenes"
WEB_PUBLIC_SCENES = ROOT / "web" / "public" / "scenes"


# ---------------------------------------------------------------------------
# Coordinate & Camera Math (OpenGL Right-Handed: +X right, +Y up, -Z forward)
# ---------------------------------------------------------------------------

def make_intrinsics(w: int, h: int, vfov_deg: float) -> dict[str, float]:
    fy = (h * 0.5) / math.tan(math.radians(vfov_deg) * 0.5)
    fx = fy  # square pixels
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    hfov_deg = math.degrees(2.0 * math.atan((w * 0.5) / fx))
    return {
        "width": int(w),
        "height": int(h),
        "fx": float(fx),
        "fy": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "vfov_deg": float(vfov_deg),
        "hfov_deg": float(hfov_deg),
        "aspect": float(w) / float(h),
    }


def backproject_points(
    u: np.ndarray,
    v: np.ndarray,
    depth_m: np.ndarray,
    intr: dict[str, float],
    convention: str = "optical_axis_z",
) -> np.ndarray:
    """Back-project pixel coordinates (u, v) and depth_m into OpenGL camera space (N, 3)."""
    xn = (u - intr["cx"]) / intr["fx"]
    yn = -(v - intr["cy"]) / intr["fy"]  # +Y up in OpenGL camera space
    zn = -np.ones_like(xn, dtype=np.float64)

    if convention == "optical_axis_z":
        x = xn * depth_m
        y = yn * depth_m
        z = -depth_m
    elif convention == "euclidean_ray":
        norm = np.sqrt(xn * xn + yn * yn + 1.0)
        scale = depth_m / norm
        x = xn * scale
        y = yn * scale
        z = zn * scale
    else:
        raise ValueError(f"Unknown depth convention: {convention}")

    return np.stack([x, y, z], axis=-1)


def fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Fit plane n·p + d = 0 (||n||=1, n_y > 0) to 3D points. Returns (n, d, rms)."""
    centroid = np.median(pts, axis=0)
    # Trim extreme 3% outliers by radial distance for robust plane fit
    diffs = pts - centroid
    dists = np.linalg.norm(diffs, axis=1)
    keep = dists <= np.percentile(dists, 97)
    pts_in = pts[keep]
    mean = pts_in.mean(axis=0)
    _, _, vh = np.linalg.svd(pts_in - mean, full_matrices=False)
    n = vh[-1]
    if n[1] < 0:
        n = -n
    n = n / np.linalg.norm(n)
    # Plane: n · (p - mean) = 0  =>  n · p + d = 0, d = -n · mean
    d = float(-np.dot(n, mean))
    # Iterative IRLS / trim residuals > 3*MAD once to prevent furniture edge contamination
    res = pts @ n + d
    mad = float(np.median(np.abs(res))) + 1e-6
    inliers = np.abs(res) <= max(3.5 * 1.4826 * mad, 0.08)
    if inliers.sum() >= 200:
        pts_in2 = pts[inliers]
        mean2 = pts_in2.mean(axis=0)
        _, _, vh2 = np.linalg.svd(pts_in2 - mean2, full_matrices=False)
        n = vh2[-1]
        if n[1] < 0:
            n = -n
        n = n / np.linalg.norm(n)
        d = float(-np.dot(n, mean2))
        res = pts_in2 @ n + d
    rms = float(np.sqrt(np.mean(res * res)))
    return n, d, rms


def rotation_matrix_to_quaternion_xyzw(R: np.ndarray) -> list[float]:
    """Convert 3x3 proper rotation matrix R to [x, y, z, w] quaternion (Three.js convention)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q = q / np.linalg.norm(q)
    return [float(v) for v in q]


def build_cam_to_world_frame(n_floor_cam: np.ndarray, cam_height_m: float) -> dict[str, Any]:
    """
    Construct right-handed world frame where:
    - World +Y aligns with n_floor_cam (floor lies on Y_world = 0)
    - World -Z aligns with horizontal projection of camera forward (0, 0, -1)
    - Camera origin is at world (0, cam_height_m, 0)
    Returns R_cam_to_world (3x3) such that P_world = R_cam_to_world @ P_cam + cam_pos.
    """
    u_y = n_floor_cam / np.linalg.norm(n_floor_cam)
    f_cam = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    f_horiz = f_cam - np.dot(f_cam, u_y) * u_y
    f_horiz = f_horiz / np.linalg.norm(f_horiz)
    u_z = -f_horiz  # world +Z expressed in cam space
    u_x = np.cross(u_y, u_z)
    u_x = u_x / np.linalg.norm(u_x)
    # Re-orthogonalize u_z
    u_z = np.cross(u_x, u_y)
    u_z = u_z / np.linalg.norm(u_z)

    R_cam_to_world = np.vstack([u_x, u_y, u_z])  # det = +1
    assert abs(np.linalg.det(R_cam_to_world) - 1.0) < 1e-6

    # Camera forward in world space
    cam_forward_world = R_cam_to_world @ f_cam
    pitch_down_deg = float(math.degrees(math.asin(np.clip(-cam_forward_world[1], -1.0, 1.0))))
    cam_right_world = R_cam_to_world @ np.array([1.0, 0.0, 0.0])
    roll_deg = float(math.degrees(math.asin(np.clip(cam_right_world[1], -1.0, 1.0))))

    quat_xyzw = rotation_matrix_to_quaternion_xyzw(R_cam_to_world)
    return {
        "position": [0.0, float(cam_height_m), 0.0],
        "R_cam_to_world": [[float(x) for x in row] for row in R_cam_to_world],
        "quaternion_xyzw": quat_xyzw,
        "pitch_down_deg": pitch_down_deg,
        "roll_deg": roll_deg,
        "coordinate_system": "right_handed_opengl_y_up_meters_floor_y0",
    }


def fit_plane_ransac(
    pts: np.ndarray,
    inlier_thresh: float = 0.08,
    iters: int = 80,
) -> tuple[np.ndarray, float, float]:
    """Robust 3-point RANSAC plane fit + SVD refit on inliers (rejects window/doorframe outliers)."""
    n = len(pts)
    if n < 24:
        return fit_plane_svd(pts)
    rng = np.random.default_rng(123)
    best_inliers = None
    best_cnt = -1
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        v = np.cross(p1 - p0, p2 - p0)
        vn = float(np.linalg.norm(v))
        if vn < 1e-5:
            continue
        nv = v / vn
        inl = np.abs((pts - p0) @ nv) < inlier_thresh
        cnt = int(inl.sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
    if best_inliers is None or best_cnt < 12:
        return fit_plane_svd(pts)
    return fit_plane_svd(pts[best_inliers])


def calibrate_camera(
    depth_m: np.ndarray,
    normals_opengl: np.ndarray,
    walkable_mask: np.ndarray,
    semantic_floor_mask: np.ndarray | None,
    semantic_wall_mask: np.ndarray | None = None,
    seatable_mask: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, Any], dict[str, Any]]:
    """
    Sweep vertical FOV and compare optical_axis_z vs euclidean_ray conventions
    using Manhattan-world indoor orthogonality (Floor ⊥ Left Wall ⊥ Right Wall)
    combined with floor planarity (SVD RMS) and T07 floor normal agreement.
    """
    h, w = depth_m.shape
    floor_mask = walkable_mask.copy()
    if semantic_floor_mask is not None and (walkable_mask & semantic_floor_mask).sum() > 2000:
        floor_mask = walkable_mask & semantic_floor_mask

    # Erode slightly to exclude boundary depth-bleed pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    floor_core = cv2.erode(floor_mask.astype(np.uint8), kernel) > 0
    if floor_core.sum() < 1000:
        floor_core = floor_mask

    valid_floor = floor_core & np.isfinite(depth_m) & (depth_m > 0.5) & (depth_m < 12.0)
    ys, xs = np.nonzero(valid_floor)
    rng = np.random.default_rng(42)
    if len(xs) > 15000:
        idx = rng.choice(len(xs), size=15000, replace=False)
        xs_s, ys_s = xs[idx].astype(np.float64), ys[idx].astype(np.float64)
    else:
        xs_s, ys_s = xs.astype(np.float64), ys.astype(np.float64)
    d_s = depth_m[ys_s.astype(int), xs_s.astype(int)].astype(np.float64)

    # Optional Manhattan wall samples (supports BOTH 2-wall corner rooms AND 3-wall straight-on rooms!)
    wall_planes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    wall_t07_normals: dict[str, np.ndarray] = {}
    if semantic_wall_mask is not None:
        wall_valid = semantic_wall_mask & np.isfinite(depth_m) & (depth_m > 1.0) & (depth_m < 11.0)
        wall_masks = {
            "L": wall_valid & (normals_opengl[..., 0] > 0.35) & (np.abs(normals_opengl[..., 1]) < 0.30),
            "R": wall_valid & (normals_opengl[..., 0] < -0.35) & (np.abs(normals_opengl[..., 1]) < 0.30),
            "B": wall_valid & (np.abs(normals_opengl[..., 0]) < 0.25) & (normals_opengl[..., 2] > 0.80) & (np.abs(normals_opengl[..., 1]) < 0.30),
        }
        for wkey, wmask in wall_masks.items():
            if wmask.sum() >= 1000:
                sy, sx = np.nonzero(wmask)
                si = rng.choice(len(sx), size=min(8000, len(sx)), replace=False)
                wall_planes[wkey] = (
                    sx[si].astype(np.float64),
                    sy[si].astype(np.float64),
                    depth_m[sy[si], sx[si]].astype(np.float64),
                )
                nt = np.median(normals_opengl[sy[si], sx[si]], axis=0).astype(np.float64)
                wall_t07_normals[wkey] = nt / (np.linalg.norm(nt) + 1e-8)
    has_manhattan_walls = (
        ("L" in wall_planes and "R" in wall_planes)
        or ("B" in wall_planes and ("L" in wall_planes or "R" in wall_planes))
    )
    # Check if L and R are opposite parallel walls (3-wall view) vs perpendicular corner (2-wall view) using T07 normals!
    lr_are_parallel = False
    if "L" in wall_t07_normals and "R" in wall_t07_normals:
        t07_lr_deg = float(math.degrees(math.acos(np.clip(np.dot(wall_t07_normals["L"], wall_t07_normals["R"]), -1.0, 1.0))))
        lr_are_parallel = t07_lr_deg > 130.0

    # Optional T05 seatable_surfaces samples for ergonomic human-scale disambiguation
    # (chairs/sofas/beds worldwide sit ~0.44-0.46m off the floor; breaks 1-point perspective FOV flatness)
    seat_samples = None
    if seatable_mask is not None:
        valid_seat = seatable_mask & np.isfinite(depth_m) & (depth_m > 0.5) & (depth_m < 10.0)
        if valid_seat.sum() >= 500:
            sy, sx = np.nonzero(valid_seat)
            si = rng.choice(len(sx), size=min(4000, len(sx)), replace=False)
            seat_samples = (
                sx[si].astype(np.float64),
                sy[si].astype(np.float64),
                depth_m[sy[si], sx[si]].astype(np.float64),
            )

    # T07 median floor normal in OpenGL camera space
    n_floor_samples = normals_opengl[ys_s.astype(int), xs_s.astype(int)]
    n_valid = np.linalg.norm(n_floor_samples, axis=1) > 0.5
    n_floor_t07 = np.median(n_floor_samples[n_valid], axis=0)
    n_floor_t07 = n_floor_t07 / np.linalg.norm(n_floor_t07)
    t07_pitch_deg = float(math.degrees(math.atan2(n_floor_t07[2], n_floor_t07[1])))

    sweep_results = []
    best_score = float("inf")
    best_entry = None

    for conv in ("optical_axis_z", "euclidean_ray"):
        for vfov in range(34, 73, 1):
            intr = make_intrinsics(w, h, float(vfov))
            pts = backproject_points(xs_s, ys_s, d_s, intr, convention=conv)
            n_fit, d_fit, rms = fit_plane_svd(pts)
            cam_h = float(d_fit)
            cos_ang = float(np.clip(np.dot(n_fit, n_floor_t07), -1.0, 1.0))
            ang_err_deg = float(math.degrees(math.acos(cos_ang)))
            fit_pitch_deg = float(math.degrees(math.atan2(n_fit[2], n_fit[1])))

            walls_angle_deg = None
            lf_angle_deg = None
            rf_angle_deg = None
            manhattan_err_deg = 0.0
            t07_wall_err_deg = 0.0
            if has_manhattan_walls:
                fitted_w: dict[str, np.ndarray] = {}
                t07_w_errs = []
                for wkey, (wx, wy, wd) in wall_planes.items():
                    nw, _, _ = fit_plane_ransac(backproject_points(wx, wy, wd, intr, convention=conv))
                    if np.dot(nw, wall_t07_normals[wkey]) < 0:
                        nw = -nw
                    fitted_w[wkey] = nw
                    t07_w_errs.append(float(math.degrees(math.acos(np.clip(np.dot(nw, wall_t07_normals[wkey]), -1.0, 1.0)))))
                t07_wall_err_deg = float(np.mean(t07_w_errs)) if t07_w_errs else 0.0

                err_terms = []
                if "L" in fitted_w:
                    lf_angle_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["L"], n_fit)), 0.0, 1.0))))
                    err_terms.append(abs(lf_angle_deg - 90.0))
                if "R" in fitted_w:
                    rf_angle_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["R"], n_fit)), 0.0, 1.0))))
                    err_terms.append(abs(rf_angle_deg - 90.0))
                if "L" in fitted_w and "R" in fitted_w and not lr_are_parallel:
                    walls_angle_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["L"], fitted_w["R"])), 0.0, 1.0))))
                    err_terms.append(abs(walls_angle_deg - 90.0))
                elif "B" in fitted_w:
                    bf_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["B"], n_fit)), 0.0, 1.0))))
                    err_terms.append(abs(bf_deg - 90.0))
                    if "L" in fitted_w:
                        bl_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["B"], fitted_w["L"])), 0.0, 1.0))))
                        walls_angle_deg = bl_deg
                        err_terms.append(abs(bl_deg - 90.0))
                    if "R" in fitted_w:
                        br_deg = float(math.degrees(math.acos(np.clip(abs(np.dot(fitted_w["B"], fitted_w["R"])), 0.0, 1.0))))
                        walls_angle_deg = br_deg if walls_angle_deg is None else 0.5 * (walls_angle_deg + br_deg)
                        err_terms.append(abs(br_deg - 90.0))
                manhattan_err_deg = float(sum(err_terms))

            height_penalty = 0.0
            if cam_h < 1.1:
                height_penalty = (1.1 - cam_h) * 0.5
            elif cam_h > 2.2:
                height_penalty = (cam_h - 2.2) * 0.5

            # Ergonomic seat-height prior (~0.45m) to resolve 1-point perspective FOV flatness without hardcoding
            seat_height_err = 0.0
            if seat_samples is not None:
                s_pts = backproject_points(seat_samples[0], seat_samples[1], seat_samples[2], intr, convention=conv)
                # Signed height above floor plane: n_fit · p + d_fit
                s_heights = s_pts @ n_fit + d_fit
                seat_med_m = float(np.median(s_heights))
                seat_height_err = abs(seat_med_m - 0.45)

            # Scale-invariant relative floor flatness (prevents small-FOV shrinkage bias AND rejects curved euclidean_ray)
            rel_rms = rms / max(cam_h, 0.5)
            if has_manhattan_walls:
                score = (
                    rel_rms * 30.0
                    + 0.04 * manhattan_err_deg
                    + 0.015 * ang_err_deg
                    + 0.02 * t07_wall_err_deg
                    + 2.5 * seat_height_err
                    + height_penalty
                )
            else:
                score = rel_rms * 30.0 + 0.04 * ang_err_deg + 2.5 * seat_height_err + height_penalty

            entry = {
                "convention": conv,
                "vfov_deg": float(vfov),
                "plane_rms_m": rms,
                "t07_normal_angle_err_deg": ang_err_deg,
                "fit_pitch_deg": fit_pitch_deg,
                "cam_height_m": cam_h,
                "walls_angle_deg": walls_angle_deg,
                "lf_angle_deg": lf_angle_deg,
                "rf_angle_deg": rf_angle_deg,
                "manhattan_err_deg": manhattan_err_deg,
                "n_fit": n_fit.tolist(),
                "score": score,
            }
            sweep_results.append(entry)
            if score < best_score:
                best_score = score
                best_entry = entry

    assert best_entry is not None
    best_by_conv = {}
    for conv in ("optical_axis_z", "euclidean_ray"):
        c_rows = [r for r in sweep_results if r["convention"] == conv]
        best_by_conv[conv] = min(c_rows, key=lambda r: r["score"])

    intr_best = make_intrinsics(w, h, best_entry["vfov_deg"])
    intr_best["depth_convention"] = best_entry["convention"]
    pose_best = build_cam_to_world_frame(
        np.array(best_entry["n_fit"], dtype=np.float64),
        best_entry["cam_height_m"],
    )

    diag = {
        "selected_convention": best_entry["convention"],
        "selected_vfov_deg": best_entry["vfov_deg"],
        "selected_plane_rms_m": best_entry["plane_rms_m"],
        "selected_t07_angle_err_deg": best_entry["t07_normal_angle_err_deg"],
        "selected_cam_height_m": best_entry["cam_height_m"],
        "selected_walls_angle_deg": best_entry["walls_angle_deg"],
        "selected_lf_angle_deg": best_entry["lf_angle_deg"],
        "selected_rf_angle_deg": best_entry["rf_angle_deg"],
        "has_manhattan_walls": has_manhattan_walls,
        "t07_floor_normal_cam": [float(v) for v in n_floor_t07],
        "t07_pitch_deg": t07_pitch_deg,
        "best_by_convention": best_by_conv,
        "sweep": sweep_results,
    }
    return intr_best, pose_best, diag


# ---------------------------------------------------------------------------
# A* Pathfinding on 2D NavMesh Grid (for verification + anchor checks)
# ---------------------------------------------------------------------------

def astar_grid(
    walkable: np.ndarray,
    start_rc: tuple[int, int],
    goal_rc: tuple[int, int],
) -> list[tuple[int, int]] | None:
    """8-connected A* on boolean walkable[row, col] grid."""
    rows, cols = walkable.shape
    sr, sc = start_rc
    gr, gc = goal_rc
    if not (0 <= sr < rows and 0 <= sc < cols and walkable[sr, sc]):
        return None
    if not (0 <= gr < rows and 0 <= gc < cols and walkable[gr, gc]):
        return None

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142),
    ]
    open_heap = [(math.hypot(gr - sr, gc - sc), 0.0, sr, sc)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score = {(sr, sc): 0.0}
    closed = set()

    while open_heap:
        _, g, r, c = heapq.heappop(open_heap)
        if (r, c) in closed:
            continue
        if (r, c) == (gr, gc):
            path = [(r, c)]
            while (r, c) in came_from:
                r, c = came_from[(r, c)]
                path.append((r, c))
            path.reverse()
            return path
        closed.add((r, c))
        for dr, dc, step in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and walkable[nr, nc]:
                # Prevent corner cutting on diagonals
                if dr != 0 and dc != 0:
                    if not (walkable[r + dr, c] and walkable[r, c + dc]):
                        continue
                ng = g + step
                if ng < g_score.get((nr, nc), float("inf")):
                    g_score[(nr, nc)] = ng
                    came_from[(nr, nc)] = (r, c)
                    f = ng + math.hypot(gr - nr, gc - nc)
                    heapq.heappush(open_heap, (f, ng, nr, nc))
    return None


def nearest_walkable_xz(
    walkable: np.ndarray,
    x_min: float,
    z_min: float,
    cell_size: float,
    target_xz: tuple[float, float],
    prefer_dir_xz: tuple[float, float] | None = None,
    min_dist_m: float = 0.0,
    max_dist_m: float = 2.5,
) -> tuple[float, float] | None:
    """Find nearest walkable cell center in XZ world coordinates."""
    rows, cols = walkable.shape
    rr, cc = np.nonzero(walkable)
    if len(rr) == 0:
        return None
    xs = x_min + (cc + 0.5) * cell_size
    zs = z_min + (rr + 0.5) * cell_size
    dx = xs - target_xz[0]
    dz = zs - target_xz[1]
    dist = np.hypot(dx, dz)

    mask = (dist >= min_dist_m) & (dist <= max_dist_m)
    if prefer_dir_xz is not None:
        pnorm = math.hypot(prefer_dir_xz[0], prefer_dir_xz[1]) + 1e-8
        px, pz = prefer_dir_xz[0] / pnorm, prefer_dir_xz[1] / pnorm
        dot = (dx * px + dz * pz) / (dist + 1e-8)
        pref_mask = mask & (dot > 0.25)
        if pref_mask.any():
            mask = pref_mask

    if not mask.any():
        mask = np.ones_like(dist, dtype=bool)

    idx_candidates = np.nonzero(mask)[0]
    best_i = idx_candidates[int(np.argmin(dist[idx_candidates]))]
    return float(xs[best_i]), float(zs[best_i])


# ---------------------------------------------------------------------------
# Main Compilation Pipeline
# ---------------------------------------------------------------------------

def load_binary_mask(path: Path, expected_hw: tuple[int, int]) -> np.ndarray:
    if path.suffix == ".npy":
        m = np.load(path)
        m = m.astype(bool)
    else:
        im = Image.open(path).convert("L")
        m = np.array(im) > 127
    if m.shape != expected_hw:
        m = cv2.resize(m.astype(np.uint8), (expected_hw[1], expected_hw[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m


def compute_flying_pixel_mask(depth_m: np.ndarray, grad_thresh_m_per_px: float = 0.12) -> np.ndarray:
    """Detect depth-discontinuity silhouette pixels ('flying pixels') to exclude from 3D rasterization."""
    gx = np.abs(cv2.Sobel(depth_m, cv2.CV_32F, 1, 0, ksize=3)) / 8.0
    gy = np.abs(cv2.Sobel(depth_m, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    grad = np.hypot(gx, gy)
    # Scale threshold slightly with depth (farther pixels cover larger world step)
    adaptive_thresh = np.maximum(grad_thresh_m_per_px, depth_m * 0.035)
    return grad > adaptive_thresh


def compile_scene(scene_id: str, char_radius_m: float = 0.20, cell_size_m: float = 0.05) -> None:
    t0 = time.time()
    scene_dir = SCENES_DIR / scene_id
    out_compiled = scene_dir / "compiled"
    out_web = WEB_PUBLIC_SCENES / scene_id
    out_compiled.mkdir(parents=True, exist_ok=True)
    out_web.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 3 Spatial Compiler: {scene_id} ===")

    # 1. Load source image + depth + normals
    src_img_path = scene_dir / "source_image.png"
    src_img = Image.open(src_img_path).convert("RGB")
    W, H = src_img.size
    print(f"[1/6] Loaded source_image: {W}x{H}")

    depth_m = np.load(scene_dir / "t01_depth" / "depth_m.npy").astype(np.float32)
    assert depth_m.shape == (H, W), f"Depth shape mismatch {depth_m.shape} vs {(H, W)}"

    normals_opengl = np.load(scene_dir / "t07_normals" / "normals_opengl.npy").astype(np.float32)
    assert normals_opengl.shape == (H, W, 3)

    depth_derived_normals_path = scene_dir / "t07_normals" / "depth_derived_normals.npy"
    has_depth_normals = depth_derived_normals_path.exists()

    # Load semantic & reasoning masks
    sem_id_map = np.load(scene_dir / "t03_semantic" / "semantic_id_map.npy")
    with open(scene_dir / "t03_semantic" / "segments.json") as f:
        sem_meta = json.load(f)
    sem_id_to_label = {int(s["id"]): s["label"] for s in sem_meta["segments"]}
    floor_sem_ids = [sid for sid, lbl in sem_id_to_label.items() if "floor" in lbl.lower()]
    sem_floor_mask = np.isin(sem_id_map, floor_sem_ids) if floor_sem_ids else None
    wall_sem_ids = [sid for sid, lbl in sem_id_to_label.items() if "wall" in lbl.lower()]
    sem_wall_mask = np.isin(sem_id_map, wall_sem_ids) if wall_sem_ids else None

    reasoning_dir = scene_dir / "t05_reasoning"
    reasoning_masks: dict[str, np.ndarray] = {}
    for sub in sorted(reasoning_dir.iterdir()):
        if sub.is_dir() and (sub / "mask.npy").exists():
            reasoning_masks[sub.name] = load_binary_mask(sub / "mask.npy", (H, W))
    print(f"      Loaded {len(reasoning_masks)} reasoning masks: {list(reasoning_masks.keys())}")

    referring_dir = scene_dir / "t04_referring"
    referring_masks: dict[str, np.ndarray] = {}
    if referring_dir.exists():
        for sub in sorted(referring_dir.iterdir()):
            if sub.is_dir() and (sub / "mask.npy").exists():
                referring_masks[sub.name] = load_binary_mask(sub / "mask.npy", (H, W))

    # Load instance masks (furniture + props)
    inst_furn_map = np.load(scene_dir / "t02_instance" / "furniture_and_room" / "instance_id_map.npy")
    with open(scene_dir / "t02_instance" / "furniture_and_room" / "segments.json") as f:
        inst_furn_meta = json.load(f)

    inst_props_path = scene_dir / "t02_instance" / "props_and_clues" / "instance_id_map.npy"
    if inst_props_path.exists():
        inst_props_map = np.load(inst_props_path)
        with open(scene_dir / "t02_instance" / "props_and_clues" / "segments.json") as f:
            inst_props_meta = json.load(f)
    else:
        inst_props_map = np.zeros((H, W), dtype=np.int32)
        inst_props_meta = {"segments": []}

    # Optional human-readable display labels (strictly cosmetic, never used in geometry)
    optional_labels_path = scene_dir / "optional_labels.json"
    optional_labels: dict[str, dict[str, Any]] = {}
    if optional_labels_path.exists():
        with open(optional_labels_path) as f:
            optional_labels = json.load(f)

    # 2. Camera Calibration (optical_axis_z vs euclidean_ray + Manhattan FOV sweep + ergonomic seat scale prior)
    walkable_ai = reasoning_masks["walkable_floor"]
    intr, pose, calib_diag = calibrate_camera(
        depth_m,
        normals_opengl,
        walkable_ai,
        sem_floor_mask,
        sem_wall_mask,
        reasoning_masks.get("seatable_surfaces"),
    )
    R_c2w = np.array(pose["R_cam_to_world"], dtype=np.float64)
    cam_pos = np.array(pose["position"], dtype=np.float64)
    conv = intr["depth_convention"]

    print(
        f"[2/6] Camera Calibrated: conv={conv}, vfov={intr['vfov_deg']:.1f}deg, "
        f"hfov={intr['hfov_deg']:.1f}deg, cam_height={cam_pos[1]:.3f}m, "
        f"pitch={pose['pitch_down_deg']:.2f}deg, floor_RMS={calib_diag['selected_plane_rms_m']:.4f}m, "
        f"T07_err={calib_diag['selected_t07_angle_err_deg']:.2f}deg"
    )
    for cname, crow in calib_diag["best_by_convention"].items():
        print(
            f"      conv comparison [{cname}]: vfov={crow['vfov_deg']:.0f}deg, "
            f"RMS={crow['plane_rms_m']:.4f}m, T07_err={crow['t07_normal_angle_err_deg']:.2f}deg, "
            f"cam_h={crow['cam_height_m']:.3f}m"
        )

    # 3. Full-frame (2x strided = 1360x765) 3D World Back-projection
    stride = 2
    hs, ws = H // stride, W // stride
    u_grid, v_grid = np.meshgrid(
        np.arange(0, W, stride, dtype=np.float64)[:ws],
        np.arange(0, H, stride, dtype=np.float64)[:hs],
    )
    d_sub = depth_m[::stride, ::stride][:hs, :ws].astype(np.float64)
    n_cam_sub = normals_opengl[::stride, ::stride][:hs, :ws].astype(np.float64)
    flying_full = compute_flying_pixel_mask(depth_m)
    flying_sub = flying_full[::stride, ::stride][:hs, :ws]

    pts_cam = backproject_points(u_grid, v_grid, d_sub, intr, convention=conv)
    pts_world = np.einsum("ij,hwj->hwi", R_c2w, pts_cam) + cam_pos[None, None, :]
    n_world = np.einsum("ij,hwj->hwi", R_c2w, n_cam_sub)
    # Normalize n_world
    n_norms = np.linalg.norm(n_world, axis=-1, keepdims=True) + 1e-8
    n_world = n_world / n_norms

    # 4. T09 Automated NavMesh & Collision Geometry
    walk_ai_sub = walkable_ai[::stride, ::stride][:hs, :ws]
    sem_floor_sub = sem_floor_mask[::stride, ::stride][:hs, :ws] if sem_floor_mask is not None else walk_ai_sub

    y_world = pts_world[..., 1]
    slope_deg = np.degrees(np.arccos(np.clip(n_world[..., 1], -1.0, 1.0)))

    # Geometric verification of AI walkable floor:
    # height within [-0.28, +0.28]m of floor plane, slope <= 28 deg, depth < 12m, non-flying
    walk_geom_sub = (
        walk_ai_sub
        & (~flying_sub)
        & np.isfinite(d_sub)
        & (d_sub > 0.6)
        & (d_sub < 12.0)
        & (np.abs(y_world) <= 0.28)
        & (slope_deg <= 28.0)
    )
    # Also compute floor-semantic + geom for comparison
    sem_floor_geom_sub = (
        sem_floor_sub
        & (~flying_sub)
        & np.isfinite(d_sub)
        & (d_sub > 0.6)
        & (d_sub < 12.0)
        & (np.abs(y_world) <= 0.28)
        & (slope_deg <= 28.0)
    )

    ai_walk_px = int(walk_ai_sub.sum())
    geom_walk_px = int(walk_geom_sub.sum())
    kept_ratio = geom_walk_px / max(ai_walk_px, 1)
    print(f"[3/6] T09 Walkable Floor Filter: AI={ai_walk_px} px -> Depth+Normal verified={geom_walk_px} px ({kept_ratio*100:.1f}%)")

    # Build 2D XZ occupancy grid
    wx_floor = pts_world[walk_geom_sub, 0]
    wz_floor = pts_world[walk_geom_sub, 2]
    x_min = float(np.floor((wx_floor.min() - 0.6) / cell_size_m) * cell_size_m)
    x_max = float(np.ceil((wx_floor.max() + 0.6) / cell_size_m) * cell_size_m)
    z_min = float(np.floor((wz_floor.min() - 0.6) / cell_size_m) * cell_size_m)
    z_max = float(np.ceil((wz_floor.max() + 0.6) / cell_size_m) * cell_size_m)
    grid_w = int(round((x_max - x_min) / cell_size_m))
    grid_h = int(round((z_max - z_min) / cell_size_m))

    def rasterize_xz(mask_sub: np.ndarray, min_count: int = 1) -> np.ndarray:
        wx = pts_world[mask_sub, 0]
        wz = pts_world[mask_sub, 2]
        ci = np.floor((wx - x_min) / cell_size_m).astype(np.int32)
        ri = np.floor((wz - z_min) / cell_size_m).astype(np.int32)
        inb = (ci >= 0) & (ci < grid_w) & (ri >= 0) & (ri < grid_h)
        counts = np.zeros((grid_h, grid_w), dtype=np.int32)
        np.add.at(counts, (ri[inb], ci[inb]), 1)
        return counts >= min_count

    grid_walk_raw = rasterize_xz(walk_geom_sub, min_count=1)
    grid_sem_floor = rasterize_xz(sem_floor_geom_sub, min_count=1)

    # Close small perspective sampling pinholes in far floor (radius=1 cell = 5cm)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grid_walk_closed = cv2.morphologyEx(grid_walk_raw.astype(np.uint8), cv2.MORPH_CLOSE, close_k) > 0

    # Obstacles: non-walkable pixels between shin height (0.08m) and character head height (1.85m)
    # Exclude flying pixels so desk silhouette doesn't drop false obstacles behind the desk!
    obstacle_sub = (
        (~walk_ai_sub)
        & (~flying_sub)
        & np.isfinite(d_sub)
        & (d_sub > 0.5)
        & (d_sub < 10.5)
        & (y_world >= 0.08)
        & (y_world <= 1.85)
    )
    grid_obstacle = rasterize_xz(obstacle_sub, min_count=4)
    # Remove single isolated obstacle specks
    grid_obstacle = ndimage.binary_opening(grid_obstacle, structure=np.ones((2, 2)))

    # Walkable minus obstacles (Visible-Only baseline for honest A/B comparison)
    grid_walk_clear_visible = grid_walk_closed & (~grid_obstacle)

    # 4B. 3D Visibility-Shadow Occluded Floor Inference (Generalizable, Zero Hardcoding)
    # Seal small interior voids inside individual furniture footprints (e.g., hollow under-desk kneehole)
    # using per-instance 2D convex hulls AFTER rejecting stray boundary-bleed specks (keeps robust core only).
    grid_obstacle_sealed = grid_obstacle.copy()
    inst_furn_sub = inst_furn_map[::stride, ::stride][:hs, :ws]
    for seg in inst_furn_meta.get("segments", []):
        sid = int(seg["id"])
        fm = (inst_furn_sub == sid) & obstacle_sub
        if fm.sum() < 60:
            continue
        # Clip stray mask-bleed pixels (e.g. desk edge bleeding onto back wall) using robust 4th-96th percentile XZ
        f_pts_w = pts_world[fm]
        x_lo, x_hi = np.percentile(f_pts_w[:, 0], [4, 96])
        z_lo, z_hi = np.percentile(f_pts_w[:, 2], [4, 96])
        fm_core = fm & (pts_world[..., 0] >= x_lo) & (pts_world[..., 0] <= x_hi) & (pts_world[..., 2] >= z_lo) & (pts_world[..., 2] <= z_hi)
        f_grid = rasterize_xz(fm_core, min_count=3)
        f_grid = ndimage.binary_opening(f_grid, structure=np.ones((2, 2)))
        # Keep only the largest connected footprint component of this furniture item
        fc_lbl, fc_n = ndimage.label(f_grid, structure=np.ones((3, 3)))
        if fc_n == 0:
            continue
        sizes = [(cid, int((fc_lbl == cid).sum())) for cid in range(1, fc_n + 1)]
        best_cid = max(sizes, key=lambda t: t[1])[0]
        f_main = fc_lbl == best_cid
        f_ys, f_xs = np.nonzero(f_main)
        if len(f_xs) >= 10:
            f_pts = np.stack([f_xs, f_ys], axis=-1).astype(np.int32)
            f_hull = cv2.convexHull(f_pts)
            hull_mask = np.zeros((grid_h, grid_w), dtype=np.uint8)
            cv2.fillConvexPoly(hull_mask, f_hull, 1)
            # Only seal compact furniture footprints (< 3.5 m²) so walls/room borders never seal floor
            if (hull_mask > 0).sum() * (cell_size_m ** 2) < 3.5:
                grid_obstacle_sealed |= (hull_mask > 0)
    # Close tiny 15cm cracks inside obstacle silhouettes
    obs_close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grid_obstacle_sealed = cv2.morphologyEx(grid_obstacle_sealed.astype(np.uint8), cv2.MORPH_CLOSE, obs_close_k) > 0

    # Compute 2D Convex Hull of camera-visible verified floor (Room Floor Interior Envelope)
    vis_ys, vis_xs = np.nonzero(grid_walk_closed)
    grid_floor_hull = np.zeros((grid_h, grid_w), dtype=bool)
    if len(vis_xs) >= 20:
        vis_pts = np.stack([vis_xs, vis_ys], axis=-1).astype(np.int32)
        room_hull = cv2.convexHull(vis_pts)
        hull_u8 = np.zeros((grid_h, grid_w), dtype=np.uint8)
        cv2.fillConvexPoly(hull_u8, room_hull, 1)
        grid_floor_hull = hull_u8 > 0

    # Candidate occluded floor cells: inside room floor hull, not already visible, not inside any furniture/wall footprint
    cand_mask = grid_floor_hull & (~grid_walk_closed) & (~grid_obstacle_sealed)
    grid_inferred_occluded = np.zeros((grid_h, grid_w), dtype=bool)
    c_rows, c_cols = np.nonzero(cand_mask)
    if len(c_rows) > 0:
        # Project candidate 3D floor points (x, 0.0, z) back into calibrated camera
        cx_w = x_min + (c_cols + 0.5) * cell_size_m
        cz_w = z_min + (c_rows + 0.5) * cell_size_m
        p_floor_w = np.stack([cx_w, np.zeros_like(cx_w), cz_w], axis=-1)
        p_floor_cam = (p_floor_w - cam_pos[None, :]) @ R_c2w  # R_c2w.T @ (p_w - cam_pos)
        z_floor = -p_floor_cam[:, 2]  # optical-axis Z distance to floor tile
        in_front = z_floor > 0.5
        u_proj = intr["cx"] + (p_floor_cam[:, 0] / np.maximum(z_floor, 1e-4)) * intr["fx"]
        v_proj = intr["cy"] - (p_floor_cam[:, 1] / np.maximum(z_floor, 1e-4)) * intr["fy"]
        ui = np.round(u_proj).astype(np.int32)
        vi = np.round(v_proj).astype(np.int32)
        in_img = in_front & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        valid_idx = np.nonzero(in_img)[0]
        if len(valid_idx) > 0:
            d_measured = depth_m[vi[valid_idx], ui[valid_idx]]
            # Proven occluded by foreground geometry if measured surface is >0.18m closer than this floor tile
            is_occluded = np.isfinite(d_measured) & (d_measured < (z_floor[valid_idx] - 0.18))
            occ_idx = valid_idx[is_occluded]
            grid_inferred_occluded[c_rows[occ_idx], c_cols[occ_idx]] = True

    # Clean tiny noisy specks in inferred occluded floor
    grid_inferred_occluded = ndimage.binary_opening(grid_inferred_occluded, structure=np.ones((2, 2)))
    grid_walk_clear = (grid_walk_closed | grid_inferred_occluded) & (~grid_obstacle_sealed)

    # Helper to compute inflated connected NavMesh
    def build_nav_from_clear(clear_grid: np.ndarray, req_r: float) -> tuple[np.ndarray, float]:
        inf_c = max(1, int(round(req_r / cell_size_m)))
        rk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inf_c + 1, 2 * inf_c + 1))
        nw = (~clear_grid).astype(np.uint8)
        nav = ~(cv2.dilate(nw, rk) > 0)
        lbl, num = ndimage.label(nav, structure=np.ones((3, 3)))
        areas = sorted([(c, float((lbl == c).sum()) * (cell_size_m ** 2)) for c in range(1, num + 1)], key=lambda x: x[1], reverse=True)
        nav_main = (lbl == areas[0][0]) if areas else nav

        # Adaptive narrow corridor check (0.14m) if r=0.20m pinches off a major >=0.35m² zone
        nc = max(1, int(round(0.14 / cell_size_m)))
        rkn = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * nc + 1, 2 * nc + 1))
        nav_n = ~(cv2.dilate(nw, rkn) > 0)
        lbl_n, num_n = ndimage.label(nav_n, structure=np.ones((3, 3)))
        areas_n = sorted([(c, float((lbl_n == c).sum()) * (cell_size_m ** 2)) for c in range(1, num_n + 1)], key=lambda x: x[1], reverse=True)
        if len(areas) >= 2 and areas[1][1] >= 0.35 and len(areas_n) >= 1 and areas_n[0][1] > areas[0][1] + 0.35:
            return (lbl_n == areas_n[0][0]), 0.14
        return nav_main, req_r

    nav_visible_only, vis_radius = build_nav_from_clear(grid_walk_clear_visible, char_radius_m)
    active_nav, used_char_radius = build_nav_from_clear(grid_walk_clear, char_radius_m)
    # Keep only inferred cells that actually survive obstacle inflation in active_nav
    grid_inferred_nav = active_nav & (~nav_visible_only)

    print(
        f"      NavMesh Grid: {grid_w}x{grid_h} ({cell_size_m*100:.0f}cm/cell), "
        f"visible_only(r={vis_radius:.2f}m)={nav_visible_only.sum()*cell_size_m**2:.2f}m², "
        f"inferred_occluded_raw={grid_inferred_occluded.sum()*cell_size_m**2:.2f}m², "
        f"active_unified(r={used_char_radius:.2f}m)={active_nav.sum()*cell_size_m**2:.2f}m² "
        f"(+{grid_inferred_nav.sum()*cell_size_m**2:.2f}m² inferred corridor)"
    )

    # Pick automatic A* verification waypoints (front-most, back-most, left-most, right-most walkable cells)
    rr_nav, cc_nav = np.nonzero(active_nav)
    astar_tests = []
    if len(rr_nav) > 10:
        idx_front = int(np.argmax(rr_nav))   # largest Z (closest to camera, since Z is negative)
        idx_back = int(np.argmin(rr_nav))    # most negative Z (deepest in room)
        idx_left = int(np.argmin(cc_nav))    # most negative X
        idx_right = int(np.argmax(cc_nav))   # largest X
        test_pairs = [
            ("front_to_back", (int(rr_nav[idx_front]), int(cc_nav[idx_front])), (int(rr_nav[idx_back]), int(cc_nav[idx_back]))),
            ("left_to_right", (int(rr_nav[idx_left]), int(cc_nav[idx_left])), (int(rr_nav[idx_right]), int(cc_nav[idx_right]))),
        ]
        for tname, s_rc, g_rc in test_pairs:
            path_rc = astar_grid(active_nav, s_rc, g_rc)
            if path_rc is not None:
                path_xz = [
                    [float(x_min + (c + 0.5) * cell_size_m), float(z_min + (r + 0.5) * cell_size_m)]
                    for r, c in path_rc
                ]
                length_m = sum(
                    math.hypot(path_xz[i + 1][0] - path_xz[i][0], path_xz[i + 1][1] - path_xz[i][1])
                    for i in range(len(path_xz) - 1)
                )
                astar_tests.append({"name": tname, "success": True, "waypoints": len(path_xz), "length_m": round(length_m, 3), "path_xz": path_xz})
                print(f"      A* test [{tname}]: PASS ({len(path_xz)} cells, {length_m:.2f}m)")
            else:
                astar_tests.append({"name": tname, "success": False, "waypoints": 0, "length_m": 0.0, "path_xz": []})
                print(f"      A* test [{tname}]: FAIL")

    # 5. T11 Automated Seating Anchors (Reasoning seatable_surfaces + Depth + Normal + Backrest)
    seating_anchors = []
    if "seatable_surfaces" in reasoning_masks:
        seat_mask_full = reasoning_masks["seatable_surfaces"]
        seat_mask_sub = seat_mask_full[::stride, ::stride][:hs, :ws]
        # Split seatable pixels by parent furniture instance FIRST so visually overlapping seats
        # (e.g., a chair in front of a bed in 2D image space) never merge into one floating anchor!
        min_seat_px = int(hs * ws * 0.0008)
        inst_furn_sub = inst_furn_map[::stride, ::stride][:hs, :ws]

        grouped_seats: dict[int, np.ndarray] = {}
        for fid in sorted(int(v) for v in np.unique(inst_furn_sub) if int(v) > 0):
            ov = seat_mask_sub & (inst_furn_sub == fid)
            if int(ov.sum()) >= min_seat_px:
                grouped_seats[fid] = ov

        # Also preserve any large orphan seatable blobs not covered by a furniture instance
        orphan_mask = seat_mask_sub & (inst_furn_sub == 0)
        if int(orphan_mask.sum()) >= min_seat_px:
            occ, on = ndimage.label(orphan_mask)
            orphan_idx = -1
            for cid in range(1, on + 1):
                cm = occ == cid
                if int(cm.sum()) >= min_seat_px:
                    grouped_seats[orphan_idx] = cm
                    orphan_idx -= 1

        # Precompute walkable XZ coordinates for open-side disambiguation
        nav_rr, nav_cc = np.nonzero(active_nav)
        nav_xs = x_min + (nav_cc + 0.5) * cell_size_m
        nav_zs = z_min + (nav_rr + 0.5) * cell_size_m

        for parent_furn_id, cmask in sorted(grouped_seats.items()):
            px_cnt = int(cmask.sum())
            valid_c = cmask & (~flying_sub) & np.isfinite(d_sub) & (d_sub < 12.0)
            if valid_c.sum() < 30:
                valid_c = cmask
            pts_c_all = pts_world[valid_c]
            n_c_all = n_world[valid_c]

            # Isolate true upward-facing horizontal top seat surface (n_world.y > 0.45) in [0.28, 0.80]m
            # so vertical chair legs, backrests, and draped vertical bedsheets never drag seat_height down!
            upward_pan_sel = (n_c_all[:, 1] > 0.45) & (pts_c_all[:, 1] >= 0.28) & (pts_c_all[:, 1] <= 0.80)
            if int(upward_pan_sel.sum()) >= 35:
                pts_c = pts_c_all[upward_pan_sel]
                n_c = n_c_all[upward_pan_sel]
            else:
                pan_sel = (pts_c_all[:, 1] >= 0.28) & (pts_c_all[:, 1] <= 0.65)
                if int(pan_sel.sum()) >= 35:
                    pts_c = pts_c_all[pan_sel]
                    n_c = n_c_all[pan_sel]
                else:
                    pts_c = pts_c_all
                    n_c = n_c_all

            seat_center = np.median(pts_c, axis=0)
            seat_height = float(seat_center[1])
            seat_normal = np.median(n_c, axis=0)
            seat_normal = seat_normal / (np.linalg.norm(seat_normal) + 1e-8)
            normal_tilt_deg = float(math.degrees(math.acos(np.clip(seat_normal[1], -1.0, 1.0))))

            # Compute open-walkable direction from seat center (average direction to nearby walkable floor)
            vec_to_walkable = None
            if len(nav_xs) > 0:
                dists_w = np.hypot(nav_xs - seat_center[0], nav_zs - seat_center[2])
                near_w = dists_w <= min(float(np.percentile(dists_w, 15)) + 0.4, 1.6)
                if near_w.sum() >= 5:
                    w_cent_x = float(np.mean(nav_xs[near_w]))
                    w_cent_z = float(np.mean(nav_zs[near_w]))
                    vw = np.array([w_cent_x - seat_center[0], 0.0, w_cent_z - seat_center[2]])
                    if np.linalg.norm(vw) > 0.05:
                        vec_to_walkable = vw / np.linalg.norm(vw)

            # Determine seat span to distinguish wide sofas/beds against walls vs compact chairs
            seat_span_xz = float(np.hypot(
                np.percentile(pts_c[:, 0], 92) - np.percentile(pts_c[:, 0], 8),
                np.percentile(pts_c[:, 2], 92) - np.percentile(pts_c[:, 2], 8),
            ))

            # Compute facing direction via backrest centroid strictly above seat pan within parent furniture
            # (do NOT subtract cmask, since T05 seatable_surfaces often covers the entire chair including backrest!)
            backrest_found = False
            backrest_center = None
            facing_vec = None
            if parent_furn_id > 0:
                parent_mask = (inst_furn_sub == parent_furn_id) & (~flying_sub) & np.isfinite(d_sub) & (d_sub < 12.0)
                upper_mask = parent_mask & (y_world > seat_height + 0.12)
                if upper_mask.sum() >= 35:
                    b_pts = pts_world[upper_mask]
                    # For wide sofas/beds (span > 1.05m), compute principal long axis from the FULL parent furniture
                    # footprint (so deep beds whose rear duvet exceeds 0.58m still align along their true long axis),
                    # face perpendicular toward the open walkable floor, and place deep beds on their open side edge!
                    if seat_span_xz > 1.05 and vec_to_walkable is not None:
                        p_all_pts = pts_world[parent_mask]
                        p_all_xz = p_all_pts[:, [0, 2]] - np.median(p_all_pts[:, [0, 2]], axis=0)
                        cov = np.cov(p_all_xz.T)
                        eigvals, eigvecs = np.linalg.eigh(cov)
                        long_axis = eigvecs[:, -1]
                        perp = np.array([-long_axis[1], long_axis[0]], dtype=np.float64)
                        perp /= np.linalg.norm(perp) + 1e-8
                        if perp[0] * vec_to_walkable[0] + perp[1] * vec_to_walkable[2] < 0:
                            perp = -perp
                        facing_vec = np.array([perp[0], 0.0, perp[1]], dtype=np.float64)
                        # If the wide surface is very deep along facing (e.g. a double bed > 0.95m deep),
                        # seat the character cleanly along its accessible open-room edge so legs reach the floor.
                        proj_p = (pts_c[:, 0] - seat_center[0]) * perp[0] + (pts_c[:, 2] - seat_center[2]) * perp[1]
                        depth_span = float(np.percentile(proj_p, 92) - np.percentile(proj_p, 8))
                        if depth_span > 0.95:
                            edge_pts = pts_c[proj_p >= float(np.percentile(proj_p, 65))]
                            if len(edge_pts) >= 25:
                                seat_center = np.median(edge_pts, axis=0)
                                seat_height = float(seat_center[1])
                        rel_xz = b_pts[:, [0, 2]] - seat_center[[0, 2]]
                        rear_pts = b_pts[(rel_xz[:, 0] * perp[0] + rel_xz[:, 1] * perp[1]) < 0.0]
                        backrest_center = np.median(rear_pts, axis=0) if len(rear_pts) >= 20 else np.median(b_pts, axis=0)
                        backrest_found = True
                    else:
                        y_cut = float(np.percentile(b_pts[:, 1], 55))
                        tall_pts = b_pts[b_pts[:, 1] >= y_cut]
                        if len(tall_pts) >= 25:
                            b_pts = tall_pts
                        backrest_center = np.median(b_pts, axis=0)
                        f_xz = np.array([seat_center[0] - backrest_center[0], 0.0, seat_center[2] - backrest_center[2]])
                        fn = float(np.linalg.norm(f_xz))
                        if fn > 0.04:
                            facing_vec = f_xz / fn
                            backrest_found = True

            # Find nearest walkable approach point
            # For wide sofas, approach directly from the front (along facing_vec).
            # For compact desk chairs (which may face a desk), approach from nearest open walkable floor.
            pref_dir = (float(facing_vec[0]), float(facing_vec[2])) if (facing_vec is not None and seat_span_xz > 1.05) else None
            approach_xz = nearest_walkable_xz(
                active_nav, x_min, z_min, cell_size_m,
                (float(seat_center[0]), float(seat_center[2])),
                prefer_dir_xz=pref_dir,
                min_dist_m=0.25,
                max_dist_m=1.8,
            )
            if facing_vec is None and approach_xz is not None:
                f_xz = np.array([approach_xz[0] - seat_center[0], 0.0, approach_xz[1] - seat_center[2]])
                facing_vec = f_xz / (np.linalg.norm(f_xz) + 1e-8)
            if facing_vec is None:
                facing_vec = np.array([0.0, 0.0, 1.0])

            facing_yaw_rad = float(math.atan2(facing_vec[0], facing_vec[2]))

            ys_c, xs_c = np.nonzero(cmask)
            img_xy = [float(np.median(xs_c) * stride), float(np.median(ys_c) * stride)]

            seat_rec = {
                "seat_id": f"seat_{len(seating_anchors)+1:02d}",
                "parent_object_id": f"furn_{parent_furn_id:02d}" if parent_furn_id > 0 else None,
                "seat_center": [float(v) for v in seat_center],
                "seat_height_m": seat_height,
                "seat_span_xz_m": round(seat_span_xz, 3),
                "surface_normal": [float(v) for v in seat_normal],
                "surface_normal_tilt_deg": normal_tilt_deg,
                "facing_direction": [float(v) for v in facing_vec],
                "facing_yaw_rad": facing_yaw_rad,
                "approach_point": [float(approach_xz[0]), 0.0, float(approach_xz[1])] if approach_xz else None,
                "backrest_detected": backrest_found,
                "backrest_center": [float(v) for v in backrest_center] if backrest_center is not None else None,
                "image_xy": img_xy,
                "area_px_full": int(px_cnt * stride * stride),
                "source_method": "ai_reasoning_seatable+depth_normal+parent_backrest_geometry",
                "manually_corrected": False,
            }
            seating_anchors.append(seat_rec)
            print(
                f"[4/6] T11 Seat {seat_rec['seat_id']} (parent={seat_rec['parent_object_id']}): "
                f"pos=({seat_center[0]:.2f}, {seat_height:.2f}, {seat_center[2]:.2f})m, "
                f"span={seat_span_xz:.2f}m, tilt={normal_tilt_deg:.1f}deg, backrest={backrest_found}, "
                f"facing=({facing_vec[0]:.2f}, {facing_vec[2]:.2f}), approach={approach_xz}"
            )

    # 6. Build Unified Object Catalog (guide.md Section 8 Schema)
    objects_list = []
    collision_boxes = []

    props_union_sub = inst_props_map[::stride, ::stride][:hs, :ws] > 0
    sem_sub = sem_id_map[::stride, ::stride][:hs, :ws]

    def build_object_records(
        id_map: np.ndarray,
        meta: dict[str, Any],
        prefix: str,
        subtract_props: bool,
    ) -> None:
        id_map_sub = id_map[::stride, ::stride][:hs, :ws]
        for seg in meta.get("segments", []):
            sid = int(seg["id"])
            obj_id = f"{prefix}_{sid:02d}"
            raw_m_sub = id_map_sub == sid
            clean_m_sub = raw_m_sub & (~props_union_sub) if subtract_props else raw_m_sub
            if clean_m_sub.sum() < 20:
                clean_m_sub = raw_m_sub

            valid_m = clean_m_sub & (~flying_sub) & np.isfinite(d_sub) & (d_sub < 14.0)
            if valid_m.sum() < 15:
                valid_m = raw_m_sub & np.isfinite(d_sub)
            pts = pts_world[valid_m]
            if len(pts) == 0:
                continue

            # Robust 3D position & AABB (5th-95th percentile avoids outlier spikes)
            pos_med = np.median(pts, axis=0)
            p_lo = np.percentile(pts, 5, axis=0)
            p_hi = np.percentile(pts, 95, axis=0)
            dims = np.maximum(p_hi - p_lo, 0.03)

            n_med = np.median(n_world[valid_m], axis=0)
            n_med = n_med / (np.linalg.norm(n_med) + 1e-8)

            # Dominant semantic category from T03
            sem_vals = sem_sub[clean_m_sub]
            sem_vals = sem_vals[sem_vals > 0]
            dom_sem = sem_id_to_label.get(int(np.bincount(sem_vals).argmax()), "unknown") if len(sem_vals) > 0 else "unknown"

            # Affordance overlaps from T05 Reasoning masks
            aff_scores: dict[str, float] = {}
            aff_list: list[str] = []
            area_c = max(int(clean_m_sub.sum()), 1)
            for rname, rmask in reasoning_masks.items():
                rm_sub = rmask[::stride, ::stride][:hs, :ws]
                inter = int((clean_m_sub & rm_sub).sum())
                ratio = inter / area_c
                if ratio >= 0.05:
                    aff_scores[rname] = round(ratio, 4)
                if ratio >= 0.15 or (rname == "seatable_surfaces" and inter > 250):
                    aff_list.append(rname)

            # Referring overlaps from T04
            ref_matches = []
            for rname, rmask in referring_masks.items():
                rm_sub = rmask[::stride, ::stride][:hs, :ws]
                inter = int((raw_m_sub & rm_sub).sum())
                union = max(int((raw_m_sub | rm_sub).sum()), 1)
                iou = inter / union
                if iou >= 0.20 or (inter / area_c) >= 0.35:
                    ref_matches.append({"name": rname, "iou": round(iou, 3)})

            # Nearest walkable stand anchor
            stand_xz = nearest_walkable_xz(
                active_nav, x_min, z_min, cell_size_m,
                (float(pos_med[0]), float(pos_med[2])),
                min_dist_m=0.15,
                max_dist_m=3.5,
            )
            stand_yaw = 0.0
            if stand_xz is not None:
                stand_yaw = float(math.atan2(pos_med[0] - stand_xz[0], pos_med[2] - stand_xz[1]))

            # Attached seat anchors (if any)
            attached_seats = [s for s in seating_anchors if s["parent_object_id"] == obj_id]

            opt = optional_labels.get(obj_id, {})
            display_name = opt.get("display_name", f"{dom_sem}_{obj_id}")
            display_name_source = "scene_annotation" if "display_name" in opt else "auto_semantic"

            obj_rec = {
                "object_id": obj_id,
                "group": "furniture" if prefix == "furn" else "prop",
                "raw_instance_id": sid,
                "display_name": display_name,
                "display_name_source": display_name_source,
                "category": dom_sem,
                "mask": {
                    "map_file": "mask_instance_furn.png" if prefix == "furn" else "mask_instance_props.png",
                    "id_value": sid,
                    "color_hex": seg["color_hex"],
                    "area_px": seg["area_px"],
                    "bbox_xyxy": seg["bbox_xyxy"],
                    "bbox_yxyx_norm_1000": seg["bbox_yxyx_norm_1000"],
                    "interior_xy": seg["interior_xy"],
                },
                "sprite": None,
                "mesh": {
                    "type": "depth_submesh_runtime",
                    "bbox_min": [float(v) for v in p_lo],
                    "bbox_max": [float(v) for v in p_hi],
                },
                "position": [float(v) for v in pos_med],
                "orientation": [float(v) for v in n_med],
                "dimensions": [float(v) for v in dims],
                "affordances": aff_list,
                "affordance_scores": aff_scores,
                "referring_matches": ref_matches,
                "interaction_anchors": {
                    "stand_point": [float(stand_xz[0]), 0.0, float(stand_xz[1])] if stand_xz else None,
                    "stand_yaw_rad": stand_yaw,
                    "seat_anchors": attached_seats,
                },
                "available_states": ["default"],
                "linked_view": None,
                "clue_id": opt.get("clue_id", None),
                "source_method": "ai_instance_seg+depth_backproj+t03_semantic+t05_reasoning",
                "manually_corrected": False,
            }
            objects_list.append(obj_rec)

            # Furniture resting on or near floor gets a simplified 3D collision AABB
            if prefix == "furn" and p_lo[1] < 0.8 and dims[0] > 0.15 and dims[2] > 0.15:
                collision_boxes.append({
                    "object_id": obj_id,
                    "display_name": display_name,
                    "bbox_min": [float(v) for v in p_lo],
                    "bbox_max": [float(v) for v in p_hi],
                    "source_method": "ai_instance_seg+depth_aabb",
                    "manually_corrected": False,
                })

    build_object_records(inst_furn_map, inst_furn_meta, "furn", subtract_props=True)
    build_object_records(inst_props_map, inst_props_meta, "prop", subtract_props=False)
    print(f"[5/6] Compiled {len(objects_list)} objects ({len(collision_boxes)} collision boxes).")

    # Detect light source candidates automatically (or from props with lamp/high luminance)
    light_sources = []
    # Find brightest prop inside room (high mean luminance in source image)
    src_np = np.array(src_img, dtype=np.float32) / 255.0
    lum = 0.2126 * src_np[..., 0] + 0.7152 * src_np[..., 1] + 0.0722 * src_np[..., 2]
    best_lamp = None
    best_lamp_lum = 0.0
    for o in objects_list:
        if o["group"] == "prop":
            m_prop = inst_props_map == o["raw_instance_id"]
            if m_prop.sum() > 500:
                l_p90 = float(np.percentile(lum[m_prop], 90))
                if l_p90 > best_lamp_lum:
                    best_lamp_lum = l_p90
                    best_lamp = o
    if best_lamp is not None:
        light_sources.append({
            "light_id": "desk_lamp",
            "object_id": best_lamp["object_id"],
            "type": "point",
            "position": best_lamp["position"],
            "color_hex": "#8cffb8",
            "intensity": 2.4,
            "range_m": 4.5,
            "enabled_default": True,
            "source_method": "auto_brightest_prop_depth_3d",
        })

    # 7. Export Web-Ready Textures & JSONs to web/public/scenes/<scene_id>/
    web_w, web_h = 1360, 765
    rgb_w, rgb_h = 1920, 1080
    print(f"[6/6] Exporting web assets to {out_web} (RGB {rgb_w}x{rgb_h}, data maps {web_w}x{web_h})...")

    # High-res RGB (WebP lossless-ish quality 92)
    src_img.resize((rgb_w, rgb_h), Image.Resampling.LANCZOS).save(out_web / "source_image.webp", quality=92)

    # RG8 16-bit metric depth map (0..15.0m -> 0..65535 -> R=hi8, G=lo8, B=255)
    max_depth_m = 15.0
    d_web = cv2.resize(depth_m, (web_w, web_h), interpolation=cv2.INTER_NEAREST)
    d_clamped = np.clip(np.nan_to_num(d_web, nan=max_depth_m), 0.0, max_depth_m)
    d_u16 = np.round((d_clamped / max_depth_m) * 65535.0).astype(np.uint16)
    rg8 = np.zeros((web_h, web_w, 3), dtype=np.uint8)
    rg8[..., 0] = (d_u16 >> 8).astype(np.uint8)
    rg8[..., 1] = (d_u16 & 0xFF).astype(np.uint8)
    rg8[..., 2] = 255
    Image.fromarray(rg8).save(out_web / "depth_rg8_15m.png", compress_level=6)

    # Hilbert raw depth visualization (for debug overlay)
    raw_hilbert_path = scene_dir / "t01_depth" / "raw_hilbert.png"
    if raw_hilbert_path.exists():
        Image.open(raw_hilbert_path).convert("RGB").resize((web_w, web_h), Image.Resampling.BILINEAR).save(
            out_web / "depth_vis.webp", quality=90
        )

    # OpenGL Normals RGB (nearest/bilinear safe, save lossless PNG)
    n_rgb_path = scene_dir / "t07_normals" / "normals_opengl_rgb.png"
    Image.open(n_rgb_path).convert("RGB").resize((web_w, web_h), Image.Resampling.BILINEAR).save(
        out_web / "normals_opengl_rgb.png", compress_level=6
    )

    if has_depth_normals:
        dn_rgb_path = scene_dir / "t07_normals" / "depth_derived_normals_rgb.png"
        if dn_rgb_path.exists():
            Image.open(dn_rgb_path).convert("RGB").resize((web_w, web_h), Image.Resampling.BILINEAR).save(
                out_web / "normals_depth_rgb.png", compress_level=6
            )

    # Nearest-neighbor ID maps (single-channel L8 PNGs)
    def save_id_map(arr: np.ndarray, fname: str) -> None:
        resized = cv2.resize(arr.astype(np.uint8), (web_w, web_h), interpolation=cv2.INTER_NEAREST)
        Image.fromarray(resized).save(out_web / fname, compress_level=6)

    save_id_map(inst_furn_map, "mask_instance_furn.png")
    save_id_map(inst_props_map, "mask_instance_props.png")
    save_id_map(sem_id_map, "mask_semantic.png")

    reasoning_web_files: dict[str, str] = {}
    for rname, rmask in reasoning_masks.items():
        fname = f"mask_reasoning_{rname}.png"
        save_id_map(rmask.astype(np.uint8) * 255, fname)
        reasoning_web_files[rname] = fname

    # Save navmesh.json
    navmesh_data = {
        "scene_id": scene_id,
        "coordinate_system": "world_xz_meters_y0",
        "cell_size_m": cell_size_m,
        "x_min": x_min,
        "z_min": z_min,
        "width": grid_w,
        "height": grid_h,
        "character_radius_requested_m": char_radius_m,
        "character_radius_used_m": used_char_radius,
        "stats": {
            "ai_walkable_px": ai_walk_px,
            "geom_verified_walkable_px": geom_walk_px,
            "geom_kept_ratio": round(kept_ratio, 4),
            "raw_walkable_area_m2": round(float(grid_walk_raw.sum()) * cell_size_m ** 2, 3),
            "semantic_floor_area_m2": round(float(grid_sem_floor.sum()) * cell_size_m ** 2, 3),
            "visible_only_navmesh_area_m2": round(float(nav_visible_only.sum()) * cell_size_m ** 2, 3),
            "inferred_occluded_area_m2": round(float(grid_inferred_nav.sum()) * cell_size_m ** 2, 3),
            "active_navmesh_area_m2": round(float(active_nav.sum()) * cell_size_m ** 2, 3),
            "obstacle_area_m2": round(float(grid_obstacle_sealed.sum()) * cell_size_m ** 2, 3),
        },
        # Row-major strings of '0'/'1' (compact & instant to parse in TS)
        "grid_nav_active": ["".join("1" if v else "0" for v in row) for row in active_nav],
        "grid_nav_visible_only": ["".join("1" if v else "0" for v in row) for row in nav_visible_only],
        "grid_inferred_occluded": ["".join("1" if v else "0" for v in row) for row in grid_inferred_nav],
        "grid_walk_raw": ["".join("1" if v else "0" for v in row) for row in grid_walk_raw],
        "grid_semantic_floor": ["".join("1" if v else "0" for v in row) for row in grid_sem_floor],
        "grid_obstacle": ["".join("1" if v else "0" for v in row) for row in grid_obstacle_sealed],
        "astar_verification": astar_tests,
        "source_method": "ai_reasoning_walkable+depth_normal_plane_filter+3d_visibility_shadow_occluded_inference+obstacle_inflation",
        "manually_corrected": False,
    }
    with open(out_web / "navmesh.json", "w") as f:
        json.dump(navmesh_data, f)
    with open(out_compiled / "navmesh.json", "w") as f:
        json.dump(navmesh_data, f)

    # Save scene.json (strictly matching guide.md Section 8 schema)
    scene_data = {
        "scene_id": scene_id,
        "source_image": "source_image.webp",
        "image_size": [W, H],
        "web_rgb_size": [rgb_w, rgb_h],
        "web_data_size": [web_w, web_h],
        "camera_intrinsics": intr,
        "camera_pose": pose,
        "depth_map": {
            "file": "depth_rg8_15m.png",
            "vis_file": "depth_vis.webp",
            "encoding": "rg8_uint16_normalized",
            "max_depth_m": max_depth_m,
        },
        "depth_convention": conv,
        "normal_map": {
            "file": "normals_opengl_rgb.png",
            "depth_derived_file": "normals_depth_rgb.png" if has_depth_normals else None,
            "space": "camera_opengl_plus_x_right_plus_y_up_plus_z_toward_viewer",
        },
        "semantic_masks": {
            "file": "mask_semantic.png",
            "classes": sem_meta["segments"],
        },
        "instance_map": {
            "furniture_file": "mask_instance_furn.png",
            "props_file": "mask_instance_props.png",
            "furniture_count": len(inst_furn_meta.get("segments", [])),
            "props_count": len(inst_props_meta.get("segments", [])),
        },
        "affordance_masks": reasoning_web_files,
        "navigation_mesh": {
            "file": "navmesh.json",
            "area_m2": navmesh_data["stats"]["active_navmesh_area_m2"],
            "character_radius_m": used_char_radius,
            "seating_anchors": seating_anchors,
        },
        "collision_geometry": {
            "boxes": collision_boxes,
        },
        "objects": objects_list,
        "linked_views": [],
        "light_sources": light_sources,
        "extraction_metadata": {
            "compiled_at_unix": int(time.time()),
            "compiler_script": "pipeline/phase3_compile.py",
            "api_calls_used_in_phase3": 0,
            "calibration_summary": {
                k: v for k, v in calib_diag.items() if k != "sweep"
            },
        },
    }
    # Preserve existing Phase 4/5 extensions (linked_views, decomposed_layers, room_states, clue_assets, object sprites/states)
    existing_scene_path = out_web / "scene.json"
    if existing_scene_path.exists():
        prev = json.loads(existing_scene_path.read_text(encoding="utf-8"))
        for keep_key in ("linked_views", "decomposed_layers", "room_states", "clue_assets"):
            if keep_key in prev:
                scene_data[keep_key] = prev[keep_key]
        prev_objs = {o["object_id"]: o for o in prev.get("objects", [])}
        for o in scene_data["objects"]:
            po = prev_objs.get(o["object_id"])
            if po:
                for ok in ("sprite", "available_states", "linked_view"):
                    if po.get(ok) is not None:
                        o[ok] = po[ok]

    with open(out_web / "scene.json", "w") as f:
        json.dump(scene_data, f, indent=2)
    with open(out_compiled / "scene.json", "w") as f:
        json.dump(scene_data, f, indent=2)

    # 8. Generate Visual Diagnostics PNGs for Phase 3 Verification
    _save_calibration_plot(calib_diag, out_compiled / "diagnostics_calibration.png")
    _save_topdown_plot(
        grid_walk_raw, grid_obstacle_sealed, active_nav, grid_inferred_nav,
        x_min, z_min, cell_size_m,
        collision_boxes, seating_anchors, astar_tests,
        out_compiled / "diagnostics_topdown.png",
    )
    _save_seating_and_objects_overlay(
        src_img, intr, R_c2w, cam_pos, seating_anchors, objects_list,
        out_compiled / "diagnostics_seating_3d.png",
    )

    elapsed = time.time() - t0
    print(f"=== Done in {elapsed:.2f}s! Outputs in {out_compiled} & {out_web} ===")


def _save_calibration_plot(calib_diag: dict[str, Any], out_path: Path) -> None:
    cols = 3 if calib_diag.get("has_manhattan_walls") else 2
    fig, axes = plt.subplots(1, cols, figsize=(5.5 * cols, 4.5), dpi=130)
    for conv, color in (("optical_axis_z", "#22c55e"), ("euclidean_ray", "#f97316")):
        rows = [r for r in calib_diag["sweep"] if r["convention"] == conv]
        vfovs = [r["vfov_deg"] for r in rows]
        rms = [r["plane_rms_m"] for r in rows]
        ang = [r["t07_normal_angle_err_deg"] for r in rows]
        axes[0].plot(vfovs, rms, label=conv, color=color, linewidth=2)
        axes[1].plot(vfovs, ang, label=conv, color=color, linewidth=2)
        if cols == 3:
            m_err = [r["manhattan_err_deg"] for r in rows]
            axes[2].plot(vfovs, m_err, label=conv, color=color, linewidth=2)

    sel_vfov = calib_diag["selected_vfov_deg"]
    for ax in axes:
        ax.axvline(sel_vfov, color="#3b82f6", linestyle="--", label=f"Selected vFOV={sel_vfov:.0f}°")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_xlabel("Vertical FOV (deg)")
    axes[0].set_ylabel("Floor Plane RMS Residual (m)")
    axes[0].set_title("Depth Convention vs Floor Planarity")
    axes[1].set_ylabel("Angle Error vs T07 AI Floor Normal (deg)")
    axes[1].set_title("Depth-Fitted vs T07 Direct Normal")
    if cols == 3:
        axes[2].set_ylabel("Sum |angle - 90°| (Wall-Wall + Wall-Floor)")
        axes[2].set_title("Manhattan Room Orthogonality Error")
    w_str = f" | Walls={calib_diag['selected_walls_angle_deg']:.1f}°" if calib_diag.get("selected_walls_angle_deg") else ""
    fig.suptitle(
        f"Camera Calibration: {calib_diag['selected_convention']} | vFOV={sel_vfov:.0f}° | "
        f"CamH={calib_diag['selected_cam_height_m']:.2f}m | RMS={calib_diag['selected_plane_rms_m']:.4f}m{w_str}",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _save_topdown_plot(
    grid_walk_raw: np.ndarray,
    grid_obstacle: np.ndarray,
    active_nav: np.ndarray,
    inferred_nav: np.ndarray,
    x_min: float,
    z_min: float,
    cell_size: float,
    collision_boxes: list[dict[str, Any]],
    seating_anchors: list[dict[str, Any]],
    astar_tests: list[dict[str, Any]],
    out_path: Path,
) -> None:
    gh, gw = active_nav.shape
    x_max = x_min + gw * cell_size
    z_max = z_min + gh * cell_size

    img = np.zeros((gh, gw, 3), dtype=np.float32)
    img[:] = [0.10, 0.11, 0.14]  # dark background
    img[grid_walk_raw] = [0.20, 0.45, 0.32]   # raw walkable floor (dark green)
    img[active_nav] = [0.22, 0.82, 0.48]      # visible inflated navmesh (bright green)
    img[inferred_nav] = [0.22, 0.72, 0.92]    # 3D visibility-shadow inferred corridor (cyan-blue!)
    img[grid_obstacle] = [0.82, 0.25, 0.25]   # sealed obstacles (red)

    fig, ax = plt.subplots(figsize=(9, 8), dpi=140)
    # origin='lower' puts z_min (back of room, negative Z) at bottom? Better: put back of room (negative Z) at TOP!
    # So origin='upper' puts row 0 (z_min, most negative Z = back wall) at TOP and z_max (near camera) at BOTTOM!
    ax.imshow(img, extent=[x_min, x_max, z_max, z_min], origin="upper", interpolation="nearest")

    # Camera origin
    ax.scatter([0.0], [0.0], c="cyan", s=90, marker="^", zorder=10, label="Camera (0, 0)")

    # Collision boxes
    for box in collision_boxes:
        bx0, _, bz0 = box["bbox_min"]
        bx1, _, bz1 = box["bbox_max"]
        rect = plt.Rectangle((bx0, bz0), bx1 - bx0, bz1 - bz0, fill=False, edgecolor="#fbbf24", linewidth=1.3, linestyle="--")
        ax.add_patch(rect)
        ax.text((bx0 + bx1) / 2, (bz0 + bz1) / 2, box["object_id"], color="#fde68a", fontsize=7, ha="center", va="center")

    # Seating anchors + facing arrows + approach points
    for s in seating_anchors:
        sx, _, sz = s["seat_center"]
        fx, _, fz = s["facing_direction"]
        ax.scatter([sx], [sz], c="#a855f7", s=80, zorder=11, edgecolors="white")
        ax.arrow(sx, sz, fx * 0.55, fz * 0.55, head_width=0.10, color="#e879f9", zorder=12, linewidth=2)
        ax.text(sx, sz - 0.12, f"{s['seat_id']} (h={s['seat_height_m']:.2f}m)", color="#f5d0fe", fontsize=8, ha="center", fontweight="bold")
        if s["approach_point"]:
            apx, _, apz = s["approach_point"]
            ax.scatter([apx], [apz], c="#38bdf8", s=50, marker="x", zorder=11)
            ax.plot([sx, apx], [sz, apz], color="#38bdf8", linestyle=":", linewidth=1.5)

    # A* test paths
    path_colors = ["#ffffff", "#facc15"]
    for idx, t in enumerate(astar_tests):
        if t["success"] and t["path_xz"]:
            px = [p[0] for p in t["path_xz"]]
            pz = [p[1] for p in t["path_xz"]]
            ax.plot(px, pz, color=path_colors[idx % len(path_colors)], linewidth=2.2, label=f"A* {t['name']} ({t['length_m']:.2f}m)")

    ax.set_xlabel("World X (m) — Left / Right")
    ax.set_ylabel("World Z (m) — Back (-Z) at Top, Camera (0) at Bottom")
    ax.set_title("T09 Top-Down NavMesh, Obstacles, A* Paths & T11 Seating Anchors")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _project_world_to_pixel(
    p_world: np.ndarray,
    intr: dict[str, float],
    R_c2w: np.ndarray,
    cam_pos: np.ndarray,
) -> tuple[float, float] | None:
    p_cam = R_c2w.T @ (p_world - cam_pos)
    if p_cam[2] >= -0.05:
        return None
    u = intr["cx"] + (p_cam[0] / (-p_cam[2])) * intr["fx"]
    v = intr["cy"] - (p_cam[1] / (-p_cam[2])) * intr["fy"]
    return float(u), float(v)


def _save_seating_and_objects_overlay(
    src_img: Image.Image,
    intr: dict[str, float],
    R_c2w: np.ndarray,
    cam_pos: np.ndarray,
    seating_anchors: list[dict[str, Any]],
    objects_list: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(14, 8), dpi=120)
    ax.imshow(src_img)

    # Draw object 2D labels + depths
    for o in objects_list:
        ix, iy = o["mask"]["interior_xy"]
        pos = o["position"]
        color = "#38bdf8" if o["group"] == "furniture" else "#facc15"
        ax.scatter([ix], [iy], c=color, s=28, edgecolors="black", linewidths=0.7)
        ax.text(
            ix + 8, iy - 6,
            f"{o['object_id']} ({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}m)",
            color="white", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.65, edgecolor=color, linewidth=0.7),
        )

    # Draw T11 seating anchors projected back onto image
    for s in seating_anchors:
        sc = np.array(s["seat_center"])
        uv_s = _project_world_to_pixel(sc, intr, R_c2w, cam_pos)
        if uv_s:
            ax.scatter([uv_s[0]], [uv_s[1]], c="#d946ef", s=140, marker="*", edgecolors="white", zorder=12)
            # Facing arrow in 3D projected to 2D
            tip = sc + np.array(s["facing_direction"]) * 0.65
            uv_t = _project_world_to_pixel(tip, intr, R_c2w, cam_pos)
            if uv_t:
                ax.annotate(
                    "", xy=uv_t, xytext=uv_s,
                    arrowprops=dict(arrowstyle="->", color="#f0abfc", lw=3),
                    zorder=13,
                )
            ax.text(
                uv_s[0], uv_s[1] - 28,
                f"{s['seat_id']} h={s['seat_height_m']:.2f}m",
                color="#fdf4ff", fontsize=9, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#701a75", alpha=0.85),
                zorder=14,
            )
        if s["approach_point"]:
            ap = np.array(s["approach_point"])
            uv_a = _project_world_to_pixel(ap, intr, R_c2w, cam_pos)
            if uv_a:
                ax.scatter([uv_a[0]], [uv_a[1]], c="#22d3ee", s=90, marker="X", edgecolors="black", zorder=12)
                if uv_s:
                    ax.plot([uv_s[0], uv_a[0]], [uv_s[1], uv_a[1]], color="#22d3ee", linestyle="--", lw=2, zorder=11)

    ax.axis("off")
    ax.set_title("Compiled 3D Objects & T11 Seating Anchors (Projected Back Through Calibrated Camera)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="detective_office")
    parser.add_argument("--char-radius", type=float, default=0.20)
    parser.add_argument("--cell-size", type=float, default=0.05)
    args = parser.parse_args()
    compile_scene(args.scene, char_radius_m=args.char_radius, cell_size_m=args.cell_size)


if __name__ == "__main__":
    main()
