"""Generate 3 crisp environmental-storytelling clue close-ups (Option 2, ~3 calls @ 1K minimal ≈ $0.12)."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image

from pipeline.nb3_client import call_nano_banana, load_usage_ledger
from pipeline.phase4_expand import STYLE_ANCHOR

SCENE_DIR = Path("data/scenes/detective_office")
WEB_DIR = Path("web/public/scenes/detective_office")


def main() -> None:
    out_raw = SCENE_DIR / "t15_clues"
    out_web = WEB_DIR / "clues"
    out_raw.mkdir(parents=True, exist_ok=True)
    out_web.mkdir(parents=True, exist_ok=True)

    src_master = Image.open(SCENE_DIR / "source_image.png").convert("RGB")
    src_desk = Image.open(SCENE_DIR / "t13_novel_views" / "view_desk_seated" / "rgb.png").convert("RGB")
    src_coat = Image.open(SCENE_DIR / "t14_layers" / "sprite_coat.png").convert("RGB")

    # Crop around certificate on wall for exact wood frame & plaster reference
    W, H = src_master.size
    cert_crop = src_master.crop((int(W * 0.57), int(H * 0.23), int(W * 0.71), int(H * 0.40)))

    specs = [
        {
            "id": "coat_tag",
            "transparent": True,
            "ref": src_coat,
            "filename": "clue_coat_tag.png",
            "prompt": (
                f"{STYLE_ANCHOR}\n"
                "Generate a close-up flat-lay of two weathered 1970s paper items pulled from a detective's trench coat pocket, "
                "arranged neatly overlapping on a 100% transparent background:\n"
                "1. An aged cream cardstock business card printed in classic dark serif ink reading clearly: "
                "'ARTHUR VANCE' / 'PRIVATE INVESTIGATOR' / 'ROOM 408'.\n"
                "2. A small manila dry-cleaner paper tag tied with thin twine, stamped clearly in faded blue ink: "
                "'SPARE COAT — A. VANCE'.\n"
                "Slightly worn edges, subtle damp stain on one corner, crisp painterly 3D noir texture, zero background."
            ),
        },
        {
            "id": "typewriter_page",
            "transparent": False,
            "ref": src_desk,
            "filename": "clue_typewriter_page.webp",
            "prompt": (
                f"{STYLE_ANCHOR}\n"
                "Generate a dramatic close-up macro view looking down at the yellowed paper sheet rolled inside the black vintage mechanical typewriter "
                "from this reference detective desk, warmly lit by the green banker's lamp glow from the left.\n"
                "Visible dark typewriter metal roller, typebars, and yellowed paper bearing crisp, slightly uneven black Courier typewriter ink "
                "that stops abruptly mid-sentence (leaving the carriage parked at the last letter):\n"
                "'NOV 14 - CASE #78-11\n"
                "Found the witness injured in the rain.\n"
                "Dressed his wound. Remembers nothing.\n"
                "Men outside do not know his face -\n"
                "only his coat. If I wear it out to draw'\n"
                "Exact hand-painted 3D graphic novel noir brushwork, crisp legible vintage typewriter lettering, moody chiaroscuro lighting."
            ),
        },
        {
            "id": "license_closeup",
            "transparent": False,
            "ref": cert_crop,
            "filename": "clue_license_closeup.webp",
            "prompt": (
                f"{STYLE_ANCHOR}\n"
                "Generate a clear straight-on close-up view of this exact framed detective license hanging on the weathered peeling plaster office wall.\n"
                "Dark aged oak wooden frame with slightly dusty glass catching soft cool rainlight; inside is an official 1970s ivory parchment certificate "
                "with an embossed faded gold seal at the bottom and crisp vintage serif printing reading clearly:\n"
                "'STATE LICENSE'\n"
                "'PRIVATE INVESTIGATOR'\n"
                "'ARTHUR VANCE'\n"
                "'OFFICE ROOM 408'\n"
                "'ISSUED 1974'\n"
                "Exact hand-painted 3D graphic novel noir style matching the wall plaster and frame of the reference crop."
            ),
        },
    ]

    before = load_usage_ledger()["estimated_spent_usd"]
    results = {}
    for s in specs:
        print(f"[Clue Asset] Generating {s['id']} ...")
        res = call_nano_banana(
            task_label=f"Phase5_clue_{s['id']}",
            prompt=s["prompt"],
            input_images=[s["ref"]],
            image_size="1K",
            aspect_ratio="4:3",
            background="transparent" if s["transparent"] else None,
            thinking_level="minimal",
        )
        img = res["image"].convert("RGBA" if s["transparent"] else "RGB")
        raw_path = out_raw / f"{s['id']}.png"
        web_path = out_web / s["filename"]
        img.save(raw_path)
        if s["transparent"]:
            img.save(web_path)
        else:
            img.save(web_path, quality=92)
        results[s["id"]] = {
            "web": f"clues/{s['filename']}",
            "transparent": s["transparent"],
            "cost_usd": res["est_cost_usd"],
            "cached": res["cached"],
        }
        print(f"      Saved {web_path} ({img.size}), cost=${res['est_cost_usd']:.4f}")

    # Register under scene.json -> clue_assets
    for sp in (WEB_DIR / "scene.json", SCENE_DIR / "compiled" / "scene.json"):
        data = json.loads(sp.read_text(encoding="utf-8"))
        data["clue_assets"] = results
        sp.write_text(json.dumps(data, indent=2), encoding="utf-8")

    after = load_usage_ledger()
    print(f"Done! Batch cost=${after['estimated_spent_usd'] - before:.4f} | Total=${after['estimated_spent_usd']:.4f}/${after['budget_cap_usd']:.2f}")


if __name__ == "__main__":
    main()
