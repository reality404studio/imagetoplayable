"""Phase 1: Generate 3 master detective office image candidates (16:9, 2K).

Follows guide.md Sections 4.1, 4.2, 4.3, 4.4 and Phase 1.
Outputs:
  data/candidates/candidate_a.png
  data/candidates/candidate_b.png
  data/candidates/candidate_c.png
  data/candidates/contact_sheet.png
  data/candidates/prompts.json
"""

from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw

from pipeline.config import CANDIDATES_DIR
from pipeline.nb3_client import call_nano_banana, load_usage_ledger

COMMON_CONSTRAINTS = (
    "Photorealistic 1970s-1980s analog film noir detective office interior, shot on 35mm film, "
    "static cinematic composition with realistic lighting and crisp architectural geometry. "
    "Warm amber interior lighting from a glowing green glass banker's lamp contrasting against "
    "cool blue rainy night light coming through a large window. "
    "Completely empty room with NO people, NO characters, NO hands, NO silhouettes of people. "
    "NO UI, NO floating text overlays, NO watermarks, NO borders, NO highlights. "
    "Clear silhouette separation between every piece of furniture and generous unobstructed "
    "hardwood floorboards so a person could walk freely around the room and both in front of "
    "and behind the desk. Every object must look physically grounded with realistic shadows."
)

CANDIDATES = [
    {
        "id": "candidate_a",
        "title": "A: Classic Diagonal 3/4 Corner",
        "seed": 197801,
        "prompt": (
            f"{COMMON_CONSTRAINTS} "
            "Camera: slightly elevated 3/4 wide-angle corner view looking diagonally across the spacious room, "
            "showing plenty of exposed worn wooden floorboards in the center, foreground, and hallways between furniture. "
            "Layout: "
            "- Foreground left: a worn brown leather sofa facing toward the room center, with a small wooden side table "
            "next to it holding a white rolled bandage, small amber medicine bottle, and two used ceramic teacups. "
            "- Center midground: a solid vintage oak executive desk angled slightly, positioned with wide walkable floor "
            "space BOTH in front of and behind the desk; its drawers on the right side and the open empty kneehole "
            "underneath the desk are clearly visible. On top of the desk sit a glowing green banker's lamp, a black "
            "vintage rotary telephone, a classic mechanical typewriter, manila folders, and a few scattered black-and-white "
            "photographs partially overlapping papers without excessive clutter. "
            "- Beside the desk: a wooden swivel detective chair pulled slightly back and angled so its leather seat cushion "
            "and wooden backrest orientation are unmistakably clear. "
            "- Back-left wall: a large rain-streaked glass window with half-open Venetian blinds revealing a cool blue "
            "rainy 1970s city street and distant brick buildings outside. "
            "- Back-center wall: a tall wooden bookshelf filled with case binders, old books, and archive boxes, alongside "
            "a vintage analog wall clock and a framed detective license. "
            "- Right wall: a medium framed rectangular wall mirror clearly reflecting the warm lamp and opposite wall, "
            "and next to it a wooden office entrance door with a frosted glass upper pane and a freestanding wooden "
            "coat rack holding a tan trench coat hanging closest to the door."
        ),
    },
    {
        "id": "candidate_b",
        "title": "B: Deep Noir Perspective (Strong Fore/Mid/Background)",
        "seed": 197802,
        "prompt": (
            f"{COMMON_CONSTRAINTS} "
            "Camera: cinematic eye-to-chest height 3/4 perspective shot creating strong foreground, midground, and "
            "background depth separation, with a wide unobstructed strip of dark hardwood floor stretching from "
            "the foreground all the way to the back wall. "
            "Layout: "
            "- Left midground: a weathered dark-brown leather sofa against the left wall, with a small side table "
            "bearing bandages, a first-aid tin, and two ceramic teacups. Above the sofa hangs a framed wall mirror "
            "angled cleanly so both the mirror frame and the reflected interior of the office are clearly visible. "
            "- Center-right midground: a vintage mahogany desk set well away from the walls so there is clear walking "
            "space all around it (front and back). Its side drawers and the open space underneath the desk are clearly "
            "visible from the camera. On the desk rest an illuminated green banker's lamp, a black rotary telephone, "
            "scattered vintage photographs, case files, and a vintage typewriter. A wooden desk chair sits slightly "
            "pulled out and angled in front-right of the desk with its seat surface and backrest clearly visible. "
            "- Back-left wall: a wooden office entrance door with frosted glass upper panel and a wooden coat rack "
            "standing right next to the door with a dark wool overcoat and a tan trench coat hanging on it. "
            "- Back-center wall: a large tall window with Venetian blinds partially raised, looking out onto a misty "
            "cool-blue rainy 1970s alley and streetlamps outside. "
            "- Far right wall: a tall wooden bookshelf packed with labeled files and books, with a round analog wall "
            "clock mounted above."
        ),
    },
    {
        "id": "candidate_c",
        "title": "C: High-Clarity Adventure Framing (Maximum Floor & Prop Separation)",
        "seed": 197803,
        "prompt": (
            f"{COMMON_CONSTRAINTS} "
            "Camera: clean elevated 3/4 point-and-click adventure camera angle (about 2.2 meters high looking gently "
            "downward across the room), maximizing open hardwood floor visibility and crisp, non-overlapping silhouettes "
            "for every single prop and piece of furniture. "
            "Layout: "
            "- Foreground right: an aged cognac leather sofa angled cleanly into the room, paired with a low side table "
            "holding bandages, a medicine bottle, and two teacups. "
            "- Center-left midground: a classic 1970s wooden detective desk placed in the middle of the floor with generous "
            "walkable space on all four sides, clearly showing its closed wooden drawers and the open kneehole space "
            "beneath the desk. Neatly spaced on the desk surface are a lit green banker's lamp, a black rotary phone, "
            "loose vintage photographs (one partially tucked under papers), a typewriter, and folders. A wooden chair "
            "with a clear flat seat and slatted backrest stands slightly pulled away from the desk at a readable angle. "
            "- Left wall: a tall wooden bookshelf stuffed with case dossiers and books, and beside it a clean rectangular "
            "framed wall mirror reflecting the room's warm glow. "
            "- Back wall: a wide multi-pane rain-streaked glass window with half-drawn Venetian blinds looking out onto "
            "a cool blue nocturnal 1970s cityscape, with an analog wall clock mounted on the wall beside the window. "
            "- Back-right wall: a dark wood office entrance door with a translucent frosted glass window, and immediately "
            "beside the door a wooden coat stand holding a worn tan trench coat."
        ),
    },
]


def make_contact_sheet(paths: list[tuple[str, Path]], out_path: Path) -> None:
    thumbs = []
    thumb_w = 960
    for label, p in paths:
        im = Image.open(p).convert("RGB")
        h = int(im.height * (thumb_w / im.width))
        im = im.resize((thumb_w, h), Image.Resampling.LANCZOS)
        thumbs.append((label, im))

    pad = 24
    header_h = 44
    total_w = thumb_w + pad * 2
    total_h = pad + sum(im.height + header_h + pad for _, im in thumbs)
    sheet = Image.new("RGB", (total_w, total_h), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)

    y = pad
    for label, im in thumbs:
        draw.text((pad, y + 10), label, fill=(235, 235, 235))
        sheet.paste(im, (pad, y + header_h))
        y += header_h + im.height + pad

    sheet.save(out_path)


def main() -> None:
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    results_meta = []
    saved_paths: list[tuple[str, Path]] = []

    for cand in CANDIDATES:
        print(f"Generating {cand['id']} ({cand['title']})...")
        res = call_nano_banana(
            task_label=f"phase1_{cand['id']}",
            prompt=cand["prompt"],
            image_size="2K",
            aspect_ratio="16:9",
            thinking_level="medium",
            seed=cand["seed"],
        )
        img = res["image"]
        if img is None:
            raise RuntimeError(f"No image returned for {cand['id']}: {res.get('text')}")

        out_path = CANDIDATES_DIR / f"{cand['id']}.png"
        img.save(out_path)
        saved_paths.append((f"{cand['title']} ({img.width}x{img.height})", out_path))
        results_meta.append(
            {
                "id": cand["id"],
                "title": cand["title"],
                "seed": cand["seed"],
                "path": str(out_path),
                "size": [img.width, img.height],
                "cached": res["cached"],
                "latency_s": round(res["latency_s"], 2),
                "est_cost_usd": res["est_cost_usd"],
                "prompt": cand["prompt"],
            }
        )
        print(
            f"  Saved {out_path} ({img.width}x{img.height}), "
            f"cached={res['cached']}, latency={res['latency_s']:.1f}s, "
            f"est_cost=${res['est_cost_usd']:.4f}"
        )

    sheet_path = CANDIDATES_DIR / "contact_sheet.png"
    make_contact_sheet(saved_paths, sheet_path)
    (CANDIDATES_DIR / "prompts.json").write_text(
        json.dumps(results_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ledger = load_usage_ledger()
    print(
        f"\nDone! Contact sheet: {sheet_path}\n"
        f"Total live calls: {ledger['live_calls']} | "
        f"Total est spent: ${ledger['estimated_spent_usd']:.4f} / ${ledger['budget_cap_usd']:.2f}"
    )


if __name__ == "__main__":
    main()
