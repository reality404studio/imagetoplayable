"""Phase 1b: Generate Hand-Painted 3D Graphic Novel Noir master candidates (Style #2).

Produces two 2K 16:9 candidates:
  - style2_a_restyle.png: Restyles proven Candidate A layout into Hand-Painted 3D Noir
  - style2_b_native.png: Fresh native Hand-Painted 3D Noir composition from text
"""

from __future__ import annotations

import json
from PIL import Image

from pipeline.config import CANDIDATES_DIR
from pipeline.nb3_client import call_nano_banana, load_usage_ledger

STYLE_2_GRAMMAR = (
    "Stylized hand-painted 3D graphic novel noir art direction (inspired by Arcane, Dishonored, "
    "and painterly 3D adventure game backgrounds): true physical 3D perspective and realistic "
    "architectural proportions, clean sculpted planar forms, visible expressive hand-painted "
    "brushwork textures on wood, leather, plaster, and glass, crisp directional chiaroscuro "
    "lighting with subtle painted edge highlights and grounded contact shadows. "
    "NO thick black comic ink outlines, NO flat 2D cel-shading, NO anime look, NO glossy plastic CGI. "
    "Warm amber tungsten glow from the green glass banker's lamp contrasting against deep cool "
    "slate-blue rainy night light outside the window. "
    "Completely empty room with NO people, NO characters, NO UI, NO text overlays, NO borders."
)

RESTYLE_PROMPT = (
    f"Transform this exact detective office scene into {STYLE_2_GRAMMAR} "
    "Preserve the exact camera angle, true 3D perspective, room proportions, wide unobstructed "
    "wooden floorboards, walkable corridors in front of and behind the desk, visible open space "
    "under the desk, and every single object in its exact position: worn leather sofa, side table "
    "with two teacups/medicine bottle/rolled bandage, wooden desk with drawers, green banker's lamp, "
    "black rotary phone, typewriter, scattered photographs and folders, angled wooden swivel chair, "
    "tall bookshelf, analog wall clock, framed detective certificate, frosted-glass entrance door, "
    "tall wall mirror with accurate room reflection, wooden coat rack with hanging tan trench coat, "
    "and large rainy window with half-open Venetian blinds looking out onto the wet 1970s city street. "
    "Make every plane and silhouette cleaner and more painterly while keeping depth cues, "
    "perspectives, and contact shadows physically accurate."
)

NATIVE_PROMPT = (
    f"{STYLE_2_GRAMMAR} "
    "A spacious 1970s-1980s detective office viewed from a slightly elevated 3/4 wide-angle corner "
    "perspective, showing abundant exposed worn hardwood floorboards across the center, foreground, "
    "and walkable walkways both in front of and behind the desk. "
    "Layout with crisp, non-overlapping silhouettes: "
    "- Foreground left: a weathered brown leather sofa angled into the room, with a small wooden side "
    "table beside it holding a rolled white bandage, amber medicine bottle, and two used ceramic teacups. "
    "- Center midground: a solid oak executive desk positioned well clear of the walls so a character "
    "can walk around both front and back, with clearly defined wooden drawers and an unmistakable open "
    "empty kneehole underneath. On top sit a glowing green banker's lamp, black vintage rotary telephone, "
    "vintage mechanical typewriter, manila case folders, and several black-and-white photographs partially "
    "overlapping papers. "
    "- Beside the desk: a wooden swivel detective chair pulled slightly back and angled cleanly so its "
    "seat surface and slatted backrest direction are unmistakable. "
    "- Back-left wall: a large multi-pane rain-streaked glass window with half-drawn Venetian blinds "
    "revealing a moody cool-blue rainy 1970s city street and wet brick buildings outside. "
    "- Back-center wall: a tall wooden bookshelf packed with case binders, books, and archive boxes, "
    "with a round analog wall clock and small framed detective license on the plaster wall beside it. "
    "- Right wall: a wooden office entrance door with frosted glass upper panel, a large vertical "
    "framed wall mirror clearly reflecting the warm desk lamp and typewriter, and a freestanding "
    "wooden coat rack holding a tan trench coat right beside the door."
)


def main() -> None:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    cand_a_img = Image.open(CANDIDATES_DIR / "candidate_a.png").convert("RGB")

    outputs = []

    print("Generating style2_a_restyle (Hand-Painted 3D Noir restyle of Candidate A)...")
    res_a = call_nano_banana(
        task_label="phase1_style2_a_restyle",
        prompt=RESTYLE_PROMPT,
        input_images=[cand_a_img],
        image_size="2K",
        aspect_ratio="16:9",
        thinking_level="medium",
        seed=197821,
    )
    if res_a["image"] is None:
        raise RuntimeError(f"style2_a_restyle returned no image: {res_a.get('text')}")
    out_a = CANDIDATES_DIR / "style2_a_restyle.png"
    res_a["image"].save(out_a)
    outputs.append(("style2_a_restyle", out_a, res_a))
    print(f"  Saved {out_a} ({res_a['image'].size}), est_cost=${res_a['est_cost_usd']:.4f}")

    print("Generating style2_b_native (Native Hand-Painted 3D Noir)...")
    res_b = call_nano_banana(
        task_label="phase1_style2_b_native",
        prompt=NATIVE_PROMPT,
        image_size="2K",
        aspect_ratio="16:9",
        thinking_level="medium",
        seed=197822,
    )
    if res_b["image"] is None:
        raise RuntimeError(f"style2_b_native returned no image: {res_b.get('text')}")
    out_b = CANDIDATES_DIR / "style2_b_native.png"
    res_b["image"].save(out_b)
    outputs.append(("style2_b_native", out_b, res_b))
    print(f"  Saved {out_b} ({res_b['image'].size}), est_cost=${res_b['est_cost_usd']:.4f}")

    meta = [
        {
            "id": name,
            "path": str(path),
            "size": list(res["image"].size),
            "cached": res["cached"],
            "latency_s": round(res["latency_s"], 2),
            "est_cost_usd": res["est_cost_usd"],
        }
        for name, path, res in outputs
    ]
    (CANDIDATES_DIR / "style2_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ledger = load_usage_ledger()
    print(
        f"\nDone! Total live calls: {ledger['live_calls']} | "
        f"Total est spent: ${ledger['estimated_spent_usd']:.4f} / ${ledger['budget_cap_usd']:.2f}"
    )


if __name__ == "__main__":
    main()
