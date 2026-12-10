"""
Phase 6 — T18 Generalization Experiment on a Structurally Different Second Room (`motel_room_408`)

Strict guide.md T18 rules:
- Structurally distinct layout from `detective_office` (different door wall, furniture layout, camera angle, lighting).
- ZERO hardcoded object coordinates and ZERO optional_labels.json (100% automatic compilation).
- Runs the identical official PVP extraction + phase3_compile.py spatial compiler unchanged.
- Logs exact automation metrics, calibration quality, NavMesh + 3D visibility-shadow inference, seating anchors,
  and honest failures/limitations compared to `detective_office`.

Usage:
    .venv/bin/python -u -m pipeline.phase6_t18_generalize
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pipeline import official_pvp as pvp
from pipeline.config import SCENES_DIR
from pipeline.nb3_client import call_nano_banana, load_usage_ledger
from pipeline.phase2_extract import _depth_to_normals, _write_segments_json
from pipeline.phase3_compile import compile_scene

SCENE_ID = "motel_room_408"

ROOM_408_PROMPT = (
    "Hand-painted 3D graphic novel noir interior inspired by Arcane and Dishonored, "
    "clean physical 3D planes, rich brushed wood and fabric textures, soft chiaroscuro lighting, "
    "NO thick black comic outlines, NO people, NO characters, NO text overlays or watermarks.\n"
    "A moody 1970s American noir motel room (Room 408) at rainy night, 16:9 wide 3/4 eye-level camera angle "
    "with plenty of open exposed wooden plank floor in the center and foreground:\n"
    "- LEFT WALL: closed weathered wooden motel exit door with brass chain lock near the front-left, "
    "and a tall wooden dresser with a warm vintage bedside table lamp glowing softly amber.\n"
    "- BACK WALL: wide rainy motel window with half-open faded curtains showing dim cyan-red neon motel sign glow in the wet night outside.\n"
    "- CENTER-RIGHT: a round wooden bistro/motel table with two distinct wooden chairs facing each other (clear seats and backrests, clear floor space all around the table so a person could walk behind it).\n"
    "- RIGHT-BACK CORNER: an unmade vintage double bed with rumpled olive-grey blanket and pillows against the right wall.\n"
    "- ON THE TABLE: an open leather suitcase or briefcase, a vintage rotary phone, an ashtray, and a crumpled motel keycard/paper.\n"
    "Clear foreground, midground, and background depth separation; crisp architectural floor-wall corners; no humans."
)


def _save_binary_task(out_dir: Path, src_img: Image.Image, prompt: str, label: str, task_label: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = src_img.size
    res = call_nano_banana(
        task_label=task_label,
        prompt=prompt,
        input_images=[src_img],
        image_size="1K",
        aspect_ratio="16:9",
        thinking_level="minimal",
        expect_text=True,
    )
    raw = res["image"].convert("RGB")
    raw.save(out_dir / "raw_mask.png")
    bin_map, segs = pvp.decode_binary_mask(raw, label=label, target_size=(h, w))
    mask = bin_map > 0
    np.save(out_dir / "mask.npy", mask.astype(bool))
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(out_dir / "mask.png")
    recs = pvp.build_segment_records(segs, (h, w))
    _write_segments_json(recs, (h, w), out_dir / "segments.json")
    area_pct = round(100.0 * float(mask.mean()), 3)
    return {"area_pct": area_pct, "cost_usd": res["est_cost_usd"], "cached": res["cached"], "latency_s": round(res["latency_s"], 2)}


def run_t18() -> None:
    t0 = time.time()
    scene_dir = SCENES_DIR / SCENE_ID
    scene_dir.mkdir(parents=True, exist_ok=True)

    ledger_before = load_usage_ledger()
    print(f"=== Phase 6 T18 Generalization: {SCENE_ID} | Spent before: ${ledger_before['estimated_spent_usd']:.4f} / ${ledger_before['budget_cap_usd']:.2f} ===")

    # 1. Generate Master Image for Second Room (1K 16:9)
    print("\n[T18 1/6] Generating Room 408 master image ...")
    gen_res = call_nano_banana(
        task_label=f"T18_{SCENE_ID}_master",
        prompt=ROOM_408_PROMPT,
        input_images=[],
        image_size="1K",
        aspect_ratio="16:9",
        thinking_level="medium",
    )
    src_img = gen_res["image"].convert("RGB")
    src_img.save(scene_dir / "source_image.png")
    W, H = src_img.size
    print(f"      Master saved ({W}x{H}), cost=${gen_res['est_cost_usd']:.4f}, cached={gen_res['cached']}")

    # 2. T01 Metric Depth
    print("\n[T18 2/6] Extracting T01 Metric Depth ...")
    d_dir = scene_dir / "t01_depth"
    d_dir.mkdir(parents=True, exist_ok=True)
    d_prompt = pvp.build_depth_prompt("default_calibrated", steering="none")
    d_res = call_nano_banana(
        task_label=f"T18_{SCENE_ID}_t01_depth",
        prompt=d_prompt,
        input_images=[src_img],
        image_size="1K",
        aspect_ratio="16:9",
        thinking_level="minimal",
    )
    raw_hilbert = d_res["image"].convert("RGB")
    raw_hilbert.save(d_dir / "raw_hilbert.png")
    depth_m, _t_param, proj_err = pvp.decode_hilbert_depth(raw_hilbert, target_size=(H, W))
    np.save(d_dir / "depth_m.npy", depth_m.astype(np.float32))
    np.save(d_dir / "proj_err.npy", proj_err.astype(np.float32))
    print(f"      Depth median={float(np.median(depth_m)):.2f}m, hilbert_err={float(np.mean(proj_err)):.5f}, cost=${d_res['est_cost_usd']:.4f}")

    # 3. T07 Surface Normals
    print("\n[T18 3/6] Extracting T07 Surface Normals ...")
    n_dir = scene_dir / "t07_normals"
    n_dir.mkdir(parents=True, exist_ok=True)
    n_prompt = pvp.build_normal_prompt("structural_9_anchor", steering="none")
    n_res = call_nano_banana(
        task_label=f"T18_{SCENE_ID}_t07_normals",
        prompt=n_prompt,
        input_images=[src_img],
        image_size="1K",
        aspect_ratio="16:9",
        thinking_level="minimal",
    )
    raw_norm = n_res["image"].convert("RGB")
    raw_norm.save(n_dir / "raw_normals.png")
    normals_gl, valid_n, _diag = pvp.decode_surface_normals(raw_norm, convention="opengl", target_size=(H, W))
    np.save(n_dir / "normals_opengl.npy", normals_gl.astype(np.float32))
    np.save(n_dir / "valid_mask.npy", valid_n.astype(bool))
    n_rgb = np.clip((normals_gl * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(n_rgb).save(n_dir / "normals_opengl_rgb.png")
    # Depth-derived normals for T07/T16 comparison
    dn = _depth_to_normals(depth_m, fov_x_deg=80.0)
    np.save(n_dir / "depth_derived_normals.npy", dn.astype(np.float32))
    dn_rgb = np.clip((dn * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(dn_rgb).save(n_dir / "depth_derived_normals_rgb.png")
    print(f"      Normals valid={100.0*float(valid_n.mean()):.2f}%, cost=${n_res['est_cost_usd']:.4f}")

    # 4. T02 Instance Segmentation (furniture + props)
    print("\n[T18 4/6] Extracting T02 Instance Segmentation (furniture + props) ...")
    inst_specs = [
        ("furniture_and_room", ["bed", "table", "chair", "wooden dresser", "exit door", "armchair", "nightstand"]),
        ("props_and_clues", ["table lamp", "rotary telephone", "briefcase or suitcase", "ashtray", "papers or keycard", "bottle or cup"]),
    ]
    inst_counts = {}
    for subname, target_list in inst_specs:
        idir = scene_dir / "t02_instance" / subname
        idir.mkdir(parents=True, exist_ok=True)
        iprompt = pvp.prompt_instance_seg(target_list, allow_abstention=True)
        ires = call_nano_banana(
            task_label=f"T18_{SCENE_ID}_t02_{subname}",
            prompt=iprompt,
            input_images=[src_img],
            image_size="1K",
            aspect_ratio="16:9",
            thinking_level="minimal",
            expect_text=True,
        )
        raw_m = ires["image"].convert("RGB")
        raw_m.save(idir / "raw_mask.png")
        id_map, segs = pvp.decode_instance_masks(raw_m, target_size=(H, W), bg_color=(0, 0, 0))
        np.save(idir / "instance_id_map.npy", id_map.astype(np.int32))
        recs = pvp.build_segment_records(segs, (H, W))
        _write_segments_json(recs, (H, W), idir / "segments.json")
        inst_counts[subname] = len(segs)
        print(f"      {subname}: {len(segs)} instances, cost=${ires['est_cost_usd']:.4f}")

    # 5. T03 Semantic Segmentation
    print("\n[T18 5/6] Extracting T03 Semantic Segmentation ...")
    s_dir = scene_dir / "t03_semantic"
    s_dir.mkdir(parents=True, exist_ok=True)
    sem_classes = ["floor", "wall", "ceiling", "furniture", "paper and documents", "glass", "metal", "fabric"]
    sprompt, sem_legend = pvp.prompt_semantic_seg(sem_classes, full_scene=True)
    sres = call_nano_banana(
        task_label=f"T18_{SCENE_ID}_t03_semantic",
        prompt=sprompt,
        input_images=[src_img],
        image_size="1K",
        aspect_ratio="16:9",
        thinking_level="minimal",
    )
    raw_sem = sres["image"].convert("RGB")
    raw_sem.save(s_dir / "raw_mask.png")
    sem_id_map, sem_segs = pvp.decode_palette_masks(raw_sem, sem_legend, bg_color=(0, 0, 0), target_size=(H, W))
    np.save(s_dir / "semantic_id_map.npy", sem_id_map.astype(np.int32))
    sem_recs = pvp.build_segment_records(sem_segs, (H, W))
    _write_segments_json(sem_recs, (H, W), s_dir / "segments.json")
    print(f"      Semantic classes decoded: {len(sem_segs)}/8, cost=${sres['est_cost_usd']:.4f}")

    # 6. T05 Reasoning Segmentation (7 core affordances — identical prompts to detective_office!)
    print("\n[T18 6/6] Extracting T05 Reasoning Segmentation (7 affordances) ...")
    reasoning_prompts = {
        "walkable_floor": "All exposed floor surfaces a person could safely walk on.",
        "seatable_surfaces": "Surfaces that can support a seated adult (chair seats, armchair cushions, bed edge).",
        "pickup_one_hand": "Objects that can be picked up with one hand.",
        "flat_placement": "Flat surfaces where a small object could be placed.",
        "hidden_key": "Objects or spots that could plausibly conceal a hidden key.",
        "crawl_under": "Surfaces or furniture structures beneath which a person could crawl or look under.",
        "owner_identity": "Objects relevant to establishing who stayed in or owns this room.",
    }
    r_stats = {}
    for rname, rdesc in reasoning_prompts.items():
        rprompt = pvp.prompt_reasoning_seg(rdesc, is_question=False)
        r_stats[rname] = _save_binary_task(
            scene_dir / "t05_reasoning" / rname,
            src_img,
            rprompt,
            rname,
            f"T18_{SCENE_ID}_t05_{rname}",
        )
        print(f"      {rname:18s}: {r_stats[rname]['area_pct']:6.3f}% | cost=${r_stats[rname]['cost_usd']:.4f}")

    # 7. Run UNMODIFIED Automated Spatial Compiler (phase3_compile.py) — ZERO hardcoding, ZERO optional_labels.json!
    print("\n[T18 COMPILE] Running identical phase3_compile.py on motel_room_408 (0 hardcoded coords) ...")
    compile_scene(SCENE_ID, char_radius_m=0.20, cell_size_m=0.05)

    # 8. Build Side-by-Side T18 Generalization Comparison Sheet (detective_office vs motel_room_408)
    det_scene = json.loads((SCENES_DIR / "detective_office" / "compiled" / "scene.json").read_text())
    det_nav = json.loads((SCENES_DIR / "detective_office" / "compiled" / "navmesh.json").read_text())
    r408_scene = json.loads((scene_dir / "compiled" / "scene.json").read_text())
    r408_nav = json.loads((scene_dir / "compiled" / "navmesh.json").read_text())

    ledger_after = load_usage_ledger()
    batch_cost = round(ledger_after["estimated_spent_usd"] - ledger_before["estimated_spent_usd"], 5)

    comparison = {
        "task": "T18_Second_Room_Generalization",
        "scene_id": SCENE_ID,
        "batch_cost_usd": batch_cost,
        "elapsed_s": round(time.time() - t0, 1),
        "hardcoded_coordinates": 0,
        "optional_labels_used": False,
        "detective_office": {
            "vfov_deg": det_scene["camera_intrinsics"]["vfov_deg"],
            "depth_convention": det_scene["depth_convention"],
            "floor_rms_m": det_scene["extraction_metadata"]["calibration_summary"]["selected_plane_rms_m"],
            "walls_angle_deg": det_scene["extraction_metadata"]["calibration_summary"].get("selected_walls_angle_deg"),
            "cam_height_m": det_scene["camera_pose"]["position"][1],
            "visible_navmesh_m2": det_nav["stats"].get("visible_only_navmesh_area_m2"),
            "unified_navmesh_m2": det_nav["stats"]["active_navmesh_area_m2"],
            "seating_anchors": len(det_scene["navigation_mesh"]["seating_anchors"]),
            "objects_compiled": len(det_scene["objects"]),
            "collision_boxes": len(det_scene["collision_geometry"]["boxes"]),
            "astar_all_pass": all(t["success"] for t in det_nav["astar_verification"]),
        },
        "motel_room_408": {
            "vfov_deg": r408_scene["camera_intrinsics"]["vfov_deg"],
            "depth_convention": r408_scene["depth_convention"],
            "floor_rms_m": r408_scene["extraction_metadata"]["calibration_summary"]["selected_plane_rms_m"],
            "walls_angle_deg": r408_scene["extraction_metadata"]["calibration_summary"].get("selected_walls_angle_deg"),
            "cam_height_m": r408_scene["camera_pose"]["position"][1],
            "visible_navmesh_m2": r408_nav["stats"].get("visible_only_navmesh_area_m2"),
            "unified_navmesh_m2": r408_nav["stats"]["active_navmesh_area_m2"],
            "seating_anchors": len(r408_scene["navigation_mesh"]["seating_anchors"]),
            "objects_compiled": len(r408_scene["objects"]),
            "collision_boxes": len(r408_scene["collision_geometry"]["boxes"]),
            "astar_all_pass": all(t["success"] for t in r408_nav["astar_verification"]),
            "reasoning_areas_pct": {k: v["area_pct"] for k, v in r_stats.items()},
        },
    }
    (scene_dir / "compiled" / "t18_summary.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # Visual 2x2 summary sheet for Room 408
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=120)
    axes[0, 0].imshow(src_img)
    axes[0, 0].set_title(f"Room 408 Source ({W}x{H}) — Zero Hardcoding")
    axes[0, 1].imshow(raw_hilbert)
    axes[0, 1].set_title(f"T01 Metric Depth (err={float(np.mean(proj_err)):.4f}, vFOV={r408_scene['camera_intrinsics']['vfov_deg']:.0f}°)")
    axes[1, 0].imshow(Image.open(scene_dir / "compiled" / "diagnostics_topdown.png"))
    axes[1, 0].set_title(f"T09 Top-Down NavMesh ({r408_nav['stats']['active_navmesh_area_m2']:.2f} m²) & A* Paths")
    axes[1, 1].imshow(Image.open(scene_dir / "compiled" / "diagnostics_seating_3d.png"))
    axes[1, 1].set_title(f"T11 Auto Seating ({len(r408_scene['navigation_mesh']['seating_anchors'])} anchors) & {len(r408_scene['objects'])} Auto Objects")
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(f"T18 Generalization Test: {SCENE_ID} (Batch Cost: ${batch_cost:.4f} | 0 Hardcoded Coords)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(scene_dir / "compiled" / "t18_report.png")
    plt.close(fig)

    print(f"\n=== T18 Generalization Complete in {comparison['elapsed_s']}s | Cost: ${batch_cost:.4f} | Total: ${ledger_after['estimated_spent_usd']:.4f}/${ledger_after['budget_cap_usd']:.2f} ===")


if __name__ == "__main__":
    run_t18()
