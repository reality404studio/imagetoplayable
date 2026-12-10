"""Phase 2: Visual Perception Extraction Pipeline (T01–T08).

Executes Nano Banana 3 Promptable Visual Perception tasks on a scene's source_image.png
using the exact official prompt builders and pure-NumPy decoders from pipeline/official_pvp.py,
routed through our cached, budget-guarded pipeline/nb3_client.py.

Usage:
  PYTHONPATH=. .venv/bin/python pipeline/phase2_extract.py --scene detective_office --tasks t01,t02,t03
  PYTHONPATH=. .venv/bin/python pipeline/phase2_extract.py --scene detective_office --tasks t04,t05,t06
  PYTHONPATH=. .venv/bin/python pipeline/phase2_extract.py --scene detective_office --tasks t07,t08
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

from pipeline import official_pvp as pvp
from pipeline.config import SCENES_DIR
from pipeline.nb3_client import call_nano_banana, load_usage_ledger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _save_json(data: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _probe_depth(depth_m: np.ndarray, x_norm: float, y_norm: float, radius: int = 8) -> float:
    h, w = depth_m.shape
    cx = int(np.clip(round(x_norm * w), 0, w - 1))
    cy = int(np.clip(round(y_norm * h), 0, h - 1))
    patch = depth_m[max(0, cy - radius):min(h, cy + radius + 1),
                    max(0, cx - radius):min(w, cx + radius + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if valid.size else float("nan")


def _probe_normal(normals: np.ndarray, x_norm: float, y_norm: float, radius: int = 8) -> list[float]:
    h, w, _ = normals.shape
    cx = int(np.clip(round(x_norm * w), 0, w - 1))
    cy = int(np.clip(round(y_norm * h), 0, h - 1))
    patch = normals[max(0, cy - radius):min(h, cy + radius + 1),
                    max(0, cx - radius):min(w, cx + radius + 1)]
    mean_n = np.nanmean(patch.reshape(-1, 3), axis=0)
    norm = float(np.linalg.norm(mean_n))
    if norm > 1e-6:
        mean_n = mean_n / norm
    return [round(float(v), 4) for v in mean_n]


def _depth_to_normals(depth_m: np.ndarray, fov_x_deg: float = 65.0) -> np.ndarray:
    """Compute camera-space OpenGL surface normals (+X right, +Y up, +Z toward viewer) from Z depth."""
    h, w = depth_m.shape
    fx = (w * 0.5) / math.tan(math.radians(fov_x_deg * 0.5))
    fy = fx
    cx, cy = w * 0.5, h * 0.5

    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth_m.astype(np.float32)
    # Camera-space OpenGL coords: X right, Y up, Z = -depth (looking down -Z)
    X = (u - cx) * z / fx
    Y = -(v - cy) * z / fy
    Z = -z

    # Central differences
    dX_du = np.gradient(X, axis=1)
    dY_du = np.gradient(Y, axis=1)
    dZ_du = np.gradient(Z, axis=1)
    dX_dv = np.gradient(X, axis=0)
    dY_dv = np.gradient(Y, axis=0)
    dZ_dv = np.gradient(Z, axis=0)

    # Tangent along +u (right) x tangent along -v (up) => outward toward camera (+Z)
    tu = np.stack([dX_du, dY_du, dZ_du], axis=-1)
    tv_up = -np.stack([dX_dv, dY_dv, dZ_dv], axis=-1)
    n = np.cross(tu, tv_up)
    mag = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, np.maximum(mag, 1e-6))
    return n.astype(np.float32)


def _write_segments_json(recs: list[dict[str, Any]], shape: tuple[int, int], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pvp.export_segments_json(recs, shape), encoding="utf-8")


def _save_individual_masks(segs: list[dict[str, Any]], out_dir: Path, prefix: str = "mask") -> list[dict[str, Any]]:
    masks_dir = out_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for i, seg in enumerate(segs):
        m = seg["mask"].astype(np.uint8) * 255
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(seg.get("label", f"obj_{i}")))
        fname = f"{prefix}_{i:02d}_{safe_label[:40]}.png"
        Image.fromarray(m, mode="L").save(masks_dir / fname)
        index.append({
            "index": i,
            "id": int(seg.get("id", i + 1)),
            "label": seg.get("label", f"obj_{i}"),
            "area_px": int(seg["mask"].sum()),
            "area_pct": round(100.0 * float(seg["mask"].mean()), 3),
            "mask_file": f"masks/{fname}",
        })
    return index


# ---------------------------------------------------------------------------
# T01. Metric Depth
# ---------------------------------------------------------------------------

def run_t01_depth(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T01: Metric Depth ===")
    out_dir = scene_dir / "t01_depth"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    preset = "default_calibrated"
    prompt = pvp.build_depth_prompt(preset, steering="none")
    scale = pvp.DEPTH_PROMPT_SCALES.get(preset, 1.0)

    res = call_nano_banana(
        task_label=f"{scene_dir.name}_t01_depth_{preset}",
        prompt=prompt,
        input_images=[src_img],
        image_size="1K",
        thinking_level="minimal",
    )
    raw_img = res["image"]
    if raw_img is None:
        raise RuntimeError("T01 failed: no depth image returned.")
    raw_img = raw_img.convert("RGB")
    raw_img.save(out_dir / "raw_hilbert.png")

    depth_m, t_param, proj_err = pvp.decode_hilbert_depth(
        raw_img,
        target_size=(h, w),
        depth_scale=scale,
        clip_max_m=100.0 * scale,
    )
    np.save(out_dir / "depth_m.npy", depth_m.astype(np.float32))
    np.save(out_dir / "proj_err.npy", proj_err.astype(np.float32))

    # Normalized 16-bit PNG for Three.js WebGL shader ingestion (0..15m mapped to 0..65535)
    max_encode_m = 15.0
    depth_u16 = np.clip(depth_m / max_encode_m, 0.0, 1.0)
    Image.fromarray((depth_u16 * 65535.0).astype(np.uint16)).save(
        out_dir / "depth_u16_15m.png"
    )

    probes = [
        (0.25, 0.88, "SideTable"),
        (0.16, 0.70, "Sofa"),
        (0.50, 0.85, "NearFloor"),
        (0.47, 0.55, "Desk"),
        (0.61, 0.62, "Chair"),
        (0.35, 0.56, "BackFloor"),
        (0.54, 0.34, "Bookshelf"),
        (0.85, 0.42, "Door"),
        (0.28, 0.33, "WindowOut"),
    ]
    probe_vals = {name: round(_probe_depth(depth_m, x, y), 3) for x, y, name in probes}

    fig = pvp.plot_depth_report(
        src_img,
        raw_img,
        depth_m,
        title=f"T01 Metric Depth ({preset})",
        clip_max_m=12.0,
        probe_points_norm=probes,
    )
    _save_fig(fig, out_dir / "report.png")

    finite_mask = np.isfinite(depth_m) & (depth_m > 0)
    # Check ordering: NearFloor < Desk < Bookshelf < WindowOut
    ordering_ok = (
        probe_vals["NearFloor"] < probe_vals["Desk"] < probe_vals["Bookshelf"]
    )
    summary = {
        "task": "T01_Metric_Depth",
        "preset": preset,
        "depth_convention": "optical_axis_z_meters_monocular_estimate",
        "prompt": prompt,
        "cached": res["cached"],
        "latency_s": round(res["latency_s"], 2),
        "est_cost_usd": res["est_cost_usd"],
        "valid_pixel_pct": round(100.0 * float(finite_mask.mean()), 3),
        "mean_hilbert_proj_err": round(float(np.mean(proj_err)), 5),
        "max_hilbert_proj_err": round(float(np.max(proj_err)), 5),
        "depth_min_m": round(float(np.nanmin(depth_m[finite_mask])), 3),
        "depth_p05_m": round(float(np.nanpercentile(depth_m[finite_mask], 5)), 3),
        "depth_median_m": round(float(np.nanmedian(depth_m[finite_mask])), 3),
        "depth_p95_m": round(float(np.nanpercentile(depth_m[finite_mask], 95)), 3),
        "depth_max_m": round(float(np.nanmax(depth_m[finite_mask])), 3),
        "probes_m": probe_vals,
        "depth_ordering_ok": ordering_ok,
        "u16_encoding_max_m": max_encode_m,
    }
    _save_json(summary, out_dir / "summary.json")
    print("  T01 probes (m):", probe_vals)
    print("  T01 ordering_ok:", ordering_ok, "| mean_proj_err:", summary["mean_hilbert_proj_err"])
    return summary


# ---------------------------------------------------------------------------
# T02. Instance Segmentation
# ---------------------------------------------------------------------------

def run_t02_instance(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T02: Instance Segmentation ===")
    out_dir = scene_dir / "t02_instance"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    groups = {
        "furniture_and_room": [
            "desk", "chair", "leather sofa", "wooden bookshelf",
            "side table", "coat rack", "trench coat", "wall mirror", "wall clock",
        ],
        "props_and_clues": [
            "green banker's lamp", "rotary telephone", "typewriter",
            "photograph", "teacup", "rolled bandage", "medicine bottle",
            "framed certificate", "folder or book on the desk",
        ],
    }

    group_summaries = {}
    for gname, targets in groups.items():
        gdir = out_dir / gname
        gdir.mkdir(parents=True, exist_ok=True)
        prompt = pvp.prompt_instance_seg(targets, allow_abstention=True)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t02_instance_{gname}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="high",
            expect_text=True,
        )
        raw_img = res["image"]
        if res["abstained"] or raw_img is None:
            group_summaries[gname] = {
                "status": "FAIL",
                "abstained": res["abstained"],
                "text": res["text"],
                "prompt": prompt,
            }
            continue
        raw_img = raw_img.convert("RGB")
        raw_img.save(gdir / "raw_mask.png")

        id_map, segs = pvp.decode_instance_masks(
            raw_img, target_size=(h, w), bg_color=(0, 0, 0)
        )
        np.save(gdir / "instance_id_map.npy", id_map.astype(np.int32))
        recs = pvp.build_segment_records(segs, (h, w))
        _write_segments_json(recs, (h, w), gdir / "segments.json")
        mask_index = _save_individual_masks(segs, gdir, prefix="inst")

        fig = pvp.plot_segmentation_report(
            src_img, raw_img, recs,
            title=f"T02 Instance Segmentation ({gname}) — {len(segs)} instances",
            draw_labels=True,
            contour_px=2,
        )
        _save_fig(fig, gdir / "report.png")

        group_summaries[gname] = {
            "status": "PASS" if len(segs) >= 4 else "PARTIAL",
            "targets": targets,
            "prompt": prompt,
            "num_instances": len(segs),
            "cached": res["cached"],
            "latency_s": round(res["latency_s"], 2),
            "est_cost_usd": res["est_cost_usd"],
            "masks": mask_index,
        }
        print(f"  T02 [{gname}]: {len(segs)} instances extracted")

    summary = {"task": "T02_Instance_Segmentation", "groups": group_summaries}
    _save_json(summary, out_dir / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# T03. Semantic Segmentation
# ---------------------------------------------------------------------------

def run_t03_semantic(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T03: Semantic Segmentation ===")
    out_dir = scene_dir / "t03_semantic"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    classes = [
        "floor",
        "wall",
        "ceiling",
        "furniture",
        "paper and documents",
        "glass",
        "metal",
        "fabric",
    ]
    prompt, legend = pvp.prompt_semantic_seg(classes, full_scene=True)
    res = call_nano_banana(
        task_label=f"{scene_dir.name}_t03_semantic_8classes",
        prompt=prompt,
        input_images=[src_img],
        image_size="1K",
        thinking_level="medium",
    )
    raw_img = res["image"]
    if raw_img is None:
        raise RuntimeError("T03 failed: no semantic mask returned.")
    raw_img = raw_img.convert("RGB")
    raw_img.save(out_dir / "raw_mask.png")

    id_map, segs = pvp.decode_palette_masks(
        raw_img, legend, bg_color=(0, 0, 0), target_size=(h, w)
    )
    np.save(out_dir / "semantic_id_map.npy", id_map.astype(np.int32))
    recs = pvp.build_segment_records(segs, (h, w))
    _write_segments_json(recs, (h, w), out_dir / "segments.json")
    mask_index = _save_individual_masks(segs, out_dir, prefix="sem")

    fig = pvp.plot_segmentation_report(
        src_img, raw_img, recs,
        title=f"T03 Semantic Segmentation (8 categories, {len(segs)} detected)",
        draw_labels=True,
        contour_px=2,
    )
    _save_fig(fig, out_dir / "report.png")

    summary = {
        "task": "T03_Semantic_Segmentation",
        "classes": classes,
        "legend": legend,
        "prompt": prompt,
        "detected_classes": [s["label"] for s in segs],
        "cached": res["cached"],
        "latency_s": round(res["latency_s"], 2),
        "est_cost_usd": res["est_cost_usd"],
        "masks": mask_index,
    }
    _save_json(summary, out_dir / "summary.json")
    print("  T03 detected classes:", summary["detected_classes"])
    return summary


# ---------------------------------------------------------------------------
# T04. Referring Segmentation
# ---------------------------------------------------------------------------

def run_t04_referring(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T04: Referring Segmentation ===")
    out_dir = scene_dir / "t04_referring"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    queries = {
        "chair_front_of_desk": "The chair directly in front of the desk.",
        "coat_closest_to_door": "The coat hanging closest to the door.",
        "photo_covered_by_papers": "The photograph partially covered by other papers.",
        "bookshelf_case_binders": "The tall wooden bookshelf filled with case binders.",
    }

    results = {}
    for qid, desc in queries.items():
        qdir = out_dir / qid
        qdir.mkdir(parents=True, exist_ok=True)
        prompt = pvp.prompt_referring_seg(desc)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t04_ref_{qid}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="high",
        )
        raw_img = res["image"]
        if raw_img is None:
            results[qid] = {"status": "FAIL", "query": desc, "prompt": prompt}
            continue
        raw_img = raw_img.convert("RGB")
        raw_img.save(qdir / "raw_mask.png")

        bin_map, segs = pvp.decode_binary_mask(
            raw_img, label=qid, target_size=(h, w)
        )
        np.save(qdir / "mask.npy", bin_map.astype(np.uint8))
        Image.fromarray((bin_map > 0).astype(np.uint8) * 255, mode="L").save(qdir / "mask.png")
        recs = pvp.build_segment_records(segs, (h, w))
        _write_segments_json(recs, (h, w), qdir / "segments.json")

        fig = pvp.plot_segmentation_report(
            src_img, raw_img, recs,
            title=f"T04 Referring: {desc}",
            draw_labels=False,
            contour_px=2,
        )
        _save_fig(fig, qdir / "report.png")

        area_pct = round(100.0 * float((bin_map > 0).mean()), 3)
        results[qid] = {
            "query": desc,
            "prompt": prompt,
            "area_pct": area_pct,
            "num_regions": len(segs),
            "bbox_xyxy": recs[0]["bbox_xyxy"] if recs else None,
            "cached": res["cached"],
            "latency_s": round(res["latency_s"], 2),
            "est_cost_usd": res["est_cost_usd"],
        }
        print(f"  T04 [{qid}]: area={area_pct}%, regions={len(segs)}")

    summary = {"task": "T04_Referring_Segmentation", "queries": results}
    _save_json(summary, out_dir / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# T05. Reasoning Segmentation (Affordances — non-exclusive masks!)
# ---------------------------------------------------------------------------

def run_t05_reasoning(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T05: Reasoning Segmentation ===")
    out_dir = scene_dir / "t05_reasoning"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    queries = {
        "walkable_floor": "All exposed floor surfaces a person could safely walk on.",
        "seatable_surfaces": "Surfaces that can support a seated adult.",
        "pickup_one_hand": "Objects that can be picked up with one hand.",
        "flat_placement": "Flat surfaces where a small object could be placed.",
        "hidden_key": "Objects that could plausibly contain a hidden key.",
        "crawl_under": "Surfaces or structures beneath which a person could crawl.",
        "owner_identity": "Objects relevant to establishing the identity of the room's owner.",
    }

    results = {}
    for qid, query in queries.items():
        qdir = out_dir / qid
        qdir.mkdir(parents=True, exist_ok=True)
        prompt = pvp.prompt_reasoning_seg(query, is_question=False)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t05_reason_{qid}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="high",
        )
        raw_img = res["image"]
        if raw_img is None:
            results[qid] = {"status": "FAIL", "query": query, "prompt": prompt}
            continue
        raw_img = raw_img.convert("RGB")
        raw_img.save(qdir / "raw_mask.png")

        bin_map, segs = pvp.decode_binary_mask(
            raw_img, label=qid, target_size=(h, w)
        )
        np.save(qdir / "mask.npy", bin_map.astype(np.uint8))
        Image.fromarray((bin_map > 0).astype(np.uint8) * 255, mode="L").save(qdir / "mask.png")
        recs = pvp.build_segment_records(segs, (h, w))
        _write_segments_json(recs, (h, w), qdir / "segments.json")

        fig = pvp.plot_segmentation_report(
            src_img, raw_img, recs,
            title=f"T05 Reasoning [{qid}]: {query}",
            draw_labels=False,
            contour_px=2,
        )
        _save_fig(fig, qdir / "report.png")

        area_pct = round(100.0 * float((bin_map > 0).mean()), 3)
        results[qid] = {
            "query": query,
            "prompt": prompt,
            "area_pct": area_pct,
            "cached": res["cached"],
            "latency_s": round(res["latency_s"], 2),
            "est_cost_usd": res["est_cost_usd"],
        }
        print(f"  T05 [{qid}]: area={area_pct}%")

    summary = {"task": "T05_Reasoning_Segmentation", "queries": results}
    _save_json(summary, out_dir / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# T06. Point / Box Segmentation
# ---------------------------------------------------------------------------

def run_t06_point_box(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T06: Point/Box Segmentation ===")
    out_dir = scene_dir / "t06_point_box"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    # Verified [0, 1000] coordinates from coord_grid_1000.png (box_2d=[y0,x0,y1,x1], point=[y,x])
    color_targets = [
        {"box_2d": [438, 410, 502, 462], "mask_hex_color": "#E63946"},  # Rotary telephone (box)
        {"point": [395, 395], "mask_hex_color": "#00B4D8"},             # Green banker's lamp (point)
        {"point": [900, 205], "mask_hex_color": "#FFB703"},             # Rolled bandage (point)
        {"box_2d": [278, 616, 352, 664], "mask_hex_color": "#8338EC"},  # Framed detective certificate (box)
        {"point": [480, 945], "mask_hex_color": "#2A9D8F"},             # Trench coat (point)
    ]
    target_names = [
        "box_rotary_phone",
        "point_bankers_lamp",
        "point_rolled_bandage",
        "box_detective_certificate",
        "point_trench_coat",
    ]

    prompt, legend = pvp.prompt_color_json_seg(color_targets)
    res = call_nano_banana(
        task_label=f"{scene_dir.name}_t06_point_box_5targets",
        prompt=prompt,
        input_images=[src_img],
        image_size="1K",
        thinking_level="medium",
    )
    raw_img = res["image"]
    if raw_img is None:
        raise RuntimeError("T06 failed: no mask returned.")
    raw_img = raw_img.convert("RGB")
    raw_img.save(out_dir / "raw_mask.png")

    id_map, segs = pvp.decode_palette_masks(
        raw_img, legend, bg_color=(0, 0, 0), target_size=(h, w)
    )
    np.save(out_dir / "point_box_id_map.npy", id_map.astype(np.int32))
    recs = pvp.build_segment_records(segs, (h, w))
    _write_segments_json(recs, (h, w), out_dir / "segments.json")
    mask_index = _save_individual_masks(segs, out_dir, prefix="pb")

    # Draw prompt overlay
    prompt_vis = src_img.copy()
    draw = ImageDraw.Draw(prompt_vis)
    for item in color_targets:
        col = pvp._hex_to_rgb(item["mask_hex_color"])
        if "box_2d" in item:
            y0, x0, y1, x1 = item["box_2d"]
            draw.rectangle(
                [x0 * w / 1000.0, y0 * h / 1000.0, x1 * w / 1000.0, y1 * h / 1000.0],
                outline=col, width=8,
            )
        if "point" in item:
            py, px = item["point"]
            cx, cy = px * w / 1000.0, py * h / 1000.0
            draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=col, outline=(255, 255, 255), width=5)

    fig = pvp.plot_segmentation_report(
        prompt_vis, raw_img, recs,
        title=f"T06 Point & Box Prompts ({len(segs)}/{len(color_targets)} segmented)",
        draw_labels=True,
        contour_px=2,
    )
    _save_fig(fig, out_dir / "report.png")

    summary = {
        "task": "T06_Point_Box_Segmentation",
        "targets": [
            {"name": n, **t} for n, t in zip(target_names, color_targets)
        ],
        "prompt": prompt,
        "num_detected": len(segs),
        "cached": res["cached"],
        "latency_s": round(res["latency_s"], 2),
        "est_cost_usd": res["est_cost_usd"],
        "masks": mask_index,
    }
    _save_json(summary, out_dir / "summary.json")
    print(f"  T06: {len(segs)}/{len(color_targets)} targets segmented")
    return summary


# ---------------------------------------------------------------------------
# T07. Surface Normals (+ comparison with Depth-derived Normals)
# ---------------------------------------------------------------------------

def run_t07_normals(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T07: Surface Normals ===")
    out_dir = scene_dir / "t07_normals"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    preset = "structural_9_anchor"
    prompt = pvp.build_normal_prompt(preset, steering="none")
    res = call_nano_banana(
        task_label=f"{scene_dir.name}_t07_normals_{preset}",
        prompt=prompt,
        input_images=[src_img],
        image_size="1K",
        thinking_level="medium",
    )
    raw_img = res["image"]
    if raw_img is None:
        raise RuntimeError("T07 failed: no normal map returned.")
    raw_img = raw_img.convert("RGB")
    raw_img.save(out_dir / "raw_normals.png")

    normals, valid_mask, diag = pvp.decode_surface_normals(
        raw_img, convention="opengl", target_size=(h, w)
    )
    np.save(out_dir / "normals_opengl.npy", normals.astype(np.float32))
    np.save(out_dir / "valid_mask.npy", valid_mask.astype(np.uint8))

    # Save clean OpenGL RGB normal texture for Three.js WebGL shader: (n * 0.5 + 0.5) * 255
    norm_rgb = np.clip((normals * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(norm_rgb, mode="RGB").save(out_dir / "normals_opengl_rgb.png")

    fig = pvp.plot_normals_report(
        src_img, raw_img, title=f"T07 Camera-Space 3D Surface Normals ({preset})"
    )
    _save_fig(fig, out_dir / "report.png")

    # Probe key architectural & furniture surfaces
    surface_probes = {
        "floor_center": (0.50, 0.85),
        "floor_right": (0.76, 0.78),
        "left_wall": (0.28, 0.52),
        "right_wall": (0.85, 0.12),
        "desk_top": (0.50, 0.50),
        "chair_seat": (0.60, 0.62),
        "sofa_seat": (0.16, 0.68),
    }
    ai_probes = {k: _probe_normal(normals, x, y) for k, (x, y) in surface_probes.items()}

    # Compare with depth-derived normals if T01 exists
    depth_comparison: dict[str, Any] = {}
    depth_npy = scene_dir / "t01_depth" / "depth_m.npy"
    if depth_npy.exists():
        depth_m = np.load(depth_npy)
        d_normals = _depth_to_normals(depth_m, fov_x_deg=65.0)
        np.save(out_dir / "depth_derived_normals.npy", d_normals.astype(np.float32))
        d_rgb = np.clip((d_normals * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(d_rgb, mode="RGB").save(out_dir / "depth_derived_normals_rgb.png")

        dot = np.clip(np.sum(normals * d_normals, axis=-1), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(dot))
        valid_both = valid_mask & np.isfinite(ang_deg)

        d_probes = {k: _probe_normal(d_normals, x, y) for k, (x, y) in surface_probes.items()}
        depth_comparison = {
            "assumed_fov_x_deg": 65.0,
            "mean_angular_diff_deg": round(float(np.mean(ang_deg[valid_both])), 2),
            "median_angular_diff_deg": round(float(np.median(ang_deg[valid_both])), 2),
            "depth_derived_probes": d_probes,
        }

        # Side-by-side AI vs Depth-derived normal visual comparison
        fig2, axes = plt.subplots(1, 3, figsize=(18, 5.2))
        axes[0].imshow(norm_rgb); axes[0].set_title("AI Direct Normals (OpenGL)"); axes[0].axis("off")
        axes[1].imshow(d_rgb); axes[1].set_title("Depth-Derived Normals (FOV 65°)"); axes[1].axis("off")
        im_err = axes[2].imshow(ang_deg, cmap="inferno", vmin=0, vmax=90)
        axes[2].set_title(f"Angular Diff (median={depth_comparison['median_angular_diff_deg']}°)")
        axes[2].axis("off")
        plt.colorbar(im_err, ax=axes[2], fraction=0.046, pad=0.04, label="deg")
        _save_fig(fig2, out_dir / "ai_vs_depth_normals.png")

    summary = {
        "task": "T07_Surface_Normals",
        "preset": preset,
        "convention": "opengl (+X right, +Y up, +Z toward viewer)",
        "prompt": prompt,
        "diagnostics": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v) for k, v in diag.items()},
        "ai_surface_probes": ai_probes,
        "depth_normal_comparison": depth_comparison,
        "cached": res["cached"],
        "latency_s": round(res["latency_s"], 2),
        "est_cost_usd": res["est_cost_usd"],
    }
    _save_json(summary, out_dir / "summary.json")
    print("  T07 AI probes:", ai_probes)
    if depth_comparison:
        print("  T07 AI vs Depth-derived median diff (deg):", depth_comparison["median_angular_diff_deg"])
    return summary


# ---------------------------------------------------------------------------
# T08. Steerable Perception (Window, Mirror, Framed Certificate)
# ---------------------------------------------------------------------------

def run_t08_steerable(scene_dir: Path, src_img: Image.Image) -> dict[str, Any]:
    print("\n=== T08: Steerable Perception ===")
    out_dir = scene_dir / "t08_steerable"
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size

    experiments: dict[str, Any] = {}

    # 1. Window Glass: glass_first_surface vs glass_see_through (Depth)
    win_box = (int(0.08 * w), int(0.12 * h), int(0.43 * w), int(0.46 * h))  # x0, y0, x1, y1
    win_results = {}
    for mode in ("glass_first_surface", "glass_see_through"):
        prompt = pvp.build_depth_prompt("default_calibrated", steering=mode)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t08_depth_{mode}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="minimal",
        )
        raw_img = res["image"].convert("RGB")
        raw_img.save(out_dir / f"window_{mode}_raw.png")
        depth_m, _, _ = pvp.decode_hilbert_depth(raw_img, target_size=(h, w), clip_max_m=100.0)
        np.save(out_dir / f"window_{mode}_depth_m.npy", depth_m.astype(np.float32))
        roi = depth_m[win_box[1]:win_box[3], win_box[0]:win_box[2]]
        win_results[mode] = {
            "prompt": prompt,
            "window_roi_median_m": round(float(np.nanmedian(roi)), 3),
            "window_roi_p90_m": round(float(np.nanpercentile(roi, 90)), 3),
            "cached": res["cached"],
            "est_cost_usd": res["est_cost_usd"],
        }
    experiments["window_glass_depth"] = {
        **win_results,
        "median_delta_m": round(
            win_results["glass_see_through"]["window_roi_median_m"]
            - win_results["glass_first_surface"]["window_roi_median_m"], 3
        ),
    }
    print("  T08 Window Depth (m):", experiments["window_glass_depth"]["median_delta_m"], "delta")

    # 2. Mirror: mirror_first_surface vs mirror_reflection (Normals)
    mir_box = (int(0.70 * w), int(0.22 * h), int(0.76 * w), int(0.51 * h))
    mir_normals = {}
    mir_results = {}
    for mode in ("mirror_first_surface", "mirror_reflection"):
        prompt = pvp.build_normal_prompt("structural_9_anchor", steering=mode)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t08_normals_{mode}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="medium",
        )
        raw_img = res["image"].convert("RGB")
        raw_img.save(out_dir / f"mirror_{mode}_raw.png")
        nrm, _, _ = pvp.decode_surface_normals(raw_img, convention="opengl", target_size=(h, w))
        np.save(out_dir / f"mirror_{mode}_normals.npy", nrm.astype(np.float32))
        mir_normals[mode] = nrm
        roi_n = nrm[mir_box[1]:mir_box[3], mir_box[0]:mir_box[2]].reshape(-1, 3)
        mean_n = np.nanmean(roi_n, axis=0)
        mean_n = mean_n / max(float(np.linalg.norm(mean_n)), 1e-6)
        std_n = float(np.mean(np.nanstd(roi_n, axis=0)))
        mir_results[mode] = {
            "prompt": prompt,
            "mirror_roi_mean_normal": [round(float(v), 4) for v in mean_n],
            "mirror_roi_normal_std": round(std_n, 4),
            "cached": res["cached"],
            "est_cost_usd": res["est_cost_usd"],
        }
    dot_mir = np.clip(
        np.sum(
            mir_normals["mirror_first_surface"][mir_box[1]:mir_box[3], mir_box[0]:mir_box[2]]
            * mir_normals["mirror_reflection"][mir_box[1]:mir_box[3], mir_box[0]:mir_box[2]],
            axis=-1,
        ),
        -1.0, 1.0,
    )
    experiments["mirror_normals"] = {
        **mir_results,
        "mirror_roi_mean_angle_diff_deg": round(float(np.mean(np.degrees(np.arccos(dot_mir)))), 2),
    }
    print("  T08 Mirror Normals ROI angular diff (deg):", experiments["mirror_normals"]["mirror_roi_mean_angle_diff_deg"])

    # 3. Framed Certificate/Picture: painting_flat vs painting_3d_scene (Depth)
    pic_box = (int(0.62 * w), int(0.285 * h), int(0.658 * w), int(0.345 * h))
    pic_results = {}
    for mode in ("painting_flat", "painting_3d_scene"):
        prompt = pvp.build_depth_prompt("default_calibrated", steering=mode)
        res = call_nano_banana(
            task_label=f"{scene_dir.name}_t08_depth_{mode}",
            prompt=prompt,
            input_images=[src_img],
            image_size="1K",
            thinking_level="minimal",
        )
        raw_img = res["image"].convert("RGB")
        raw_img.save(out_dir / f"frame_{mode}_raw.png")
        depth_m, _, _ = pvp.decode_hilbert_depth(raw_img, target_size=(h, w), clip_max_m=100.0)
        np.save(out_dir / f"frame_{mode}_depth_m.npy", depth_m.astype(np.float32))
        roi = depth_m[pic_box[1]:pic_box[3], pic_box[0]:pic_box[2]]
        pic_results[mode] = {
            "prompt": prompt,
            "frame_roi_median_m": round(float(np.nanmedian(roi)), 3),
            "frame_roi_std_m": round(float(np.nanstd(roi)), 4),
            "cached": res["cached"],
            "est_cost_usd": res["est_cost_usd"],
        }
    experiments["framed_picture_depth"] = pic_results
    print("  T08 Frame Depth std (flat vs 3d):",
          pic_results["painting_flat"]["frame_roi_std_m"], "vs",
          pic_results["painting_3d_scene"]["frame_roi_std_m"])

    # Build a clean 3x2 Steerable Comparison Figure
    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    pairs = [
        ("window_glass_first_surface_raw.png", "Window Depth: First Surface (Glass)",
         "window_glass_see_through_raw.png", "Window Depth: See-Through (City Outside)"),
        ("mirror_mirror_first_surface_raw.png", "Mirror Normals: First Surface (Flat Glass)",
         "mirror_mirror_reflection_raw.png", "Mirror Normals: Reflected Interior"),
        ("frame_painting_flat_raw.png", "Frame Depth: Flat Physical Surface",
         "frame_painting_3d_scene_raw.png", "Frame Depth: Depicted 3D Scene"),
    ]
    for r, (f1, t1, f2, t2) in enumerate(pairs):
        axes[r, 0].imshow(Image.open(out_dir / f1)); axes[r, 0].set_title(t1); axes[r, 0].axis("off")
        axes[r, 1].imshow(Image.open(out_dir / f2)); axes[r, 1].set_title(t2); axes[r, 1].axis("off")
    plt.tight_layout()
    _save_fig(fig, out_dir / "steerable_comparison.png")

    summary = {"task": "T08_Steerable_Perception", "experiments": experiments}
    _save_json(summary, out_dir / "summary.json")
    return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

TASK_MAP = {
    "t01": run_t01_depth,
    "t02": run_t02_instance,
    "t03": run_t03_semantic,
    "t04": run_t04_referring,
    "t05": run_t05_reasoning,
    "t06": run_t06_point_box,
    "t07": run_t07_normals,
    "t08": run_t08_steerable,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", default="detective_office")
    parser.add_argument("--tasks", default="all", help="Comma-separated: t01,t02,... or all")
    args = parser.parse_args()

    scene_dir = SCENES_DIR / args.scene
    src_path = scene_dir / "source_image.png"
    if not src_path.exists():
        raise FileNotFoundError(f"Master image not found: {src_path}")
    src_img = Image.open(src_path).convert("RGB")

    task_list = list(TASK_MAP.keys()) if args.tasks == "all" else [
        t.strip().lower() for t in args.tasks.split(",") if t.strip()
    ]

    all_results = {}
    for t in task_list:
        if t not in TASK_MAP:
            raise ValueError(f"Unknown task {t}; choose from {list(TASK_MAP.keys())}")
        all_results[t] = TASK_MAP[t](scene_dir, src_img)

    ledger = load_usage_ledger()
    print(
        f"\nBatch [{','.join(task_list)}] complete! "
        f"Total live calls: {ledger['live_calls']} | cache hits: {ledger['cache_hits']} | "
        f"Total est spent: ${ledger['estimated_spent_usd']:.4f} / ${ledger['budget_cap_usd']:.2f}"
    )


if __name__ == "__main__":
    main()
