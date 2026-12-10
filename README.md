# PROJECT: THE WRONG MAN — Image-to-Playable-Room Prototype & Technical Validation

![THE WRONG MAN — 1 Static 2D Illustration to Playable Escape Room](social/the_wrong_man_showcase.gif)

An experimental prototype and scientific benchmark testing whether **Nano Banana 3 (`gemini-nano-banana-3`)** visual perception (Metric Depth, Surface Normals, Instance/Semantic/Referring/Reasoning/Point-Box/Steerable Segmentation) + image generation/editing can automate 3D game map authoring from a single static 2D image.

Includes:
1. **Playable Noir Escape Room (`THE WRONG MAN`)** — pure environmental storytelling (zero dialogue, zero narration, zero clue counters), procedural Web Audio soundscape, 22+ interactive mask-backed objects, 2-tab `ITEMS` / `CLUES` evidence tray, 2.5D painterly sprite detective, and ringing-phone ending.
2. **Interactive WebGL2 Technical Sandbox** — real-time A/B verification of all **T01–T18** experiments at **52–60 FPS** (`detective_office` + zero-hardcode second room `motel_room_408`).
3. **Full Automated Python Pipeline & Reproducible Colab Notebook**.

## Live Demo (Cloudflare Workers)

- **Playable Escape Room (`detective_office`)**: https://imagetoplayable.reality404studio.workers.dev/
- **T18 Second-Room Generalization (`motel_room_408`)**: https://imagetoplayable.reality404studio.workers.dev/?scene=motel_room_408

Deployed automatically via Cloudflare Workers Static Assets + Workers Builds (`web/wrangler.jsonc`, root directory `/web`).

---

## Quick Start (Local macOS / Linux)

### 1. Run the Web Game & Technical Sandbox (`$0` API cost — precompiled scenes included!)
```bash
cd web
npm install
npm run dev
```
Open **`http://localhost:5173/`**:
- **Game Mode (default)**: Click anywhere on the noir intro screen to wake on the sofa. Click objects to investigate, open the drawer, flip the photograph, look under the desk for the hidden brass key, and unlock the door to escape.
- **Technical Sandbox (`Tab` or top-right button)**: Toggle all T01–T07 masks, `Visible vs 3D Inferred Corridor` NavMesh, T10 per-pixel depth buffer vs 2D foreground cutout, T11 seating anchors, T12 Dolly Zoom & Discontinuity Culling, T13 novel views, T14 raw vs ROI-composited inpainting, T16 normal relighting + Lamp-OFF pseudo-albedo, T17 semantic query, T06 `[0,1000]` inspector, and the **Scene Switcher (`Detective Office` ↔ `Motel Room 408 (T18)`)**.

### 2. Re-Run or Extend the Python Pipeline (Optional — Requires `GEMINI_API_KEY`)
```bash
# Create Python 3.12 virtual environment and install dependencies
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python "google-genai>=3.8.0" numpy pillow opencv-python trimesh scipy matplotlib python-dotenv

# Add your key (never committed; .env is gitignored)
cp .env.example .env
# Edit .env -> GEMINI_API_KEY=your_key_here

# Re-run spatial compiler locally ($0 API cost)
.venv/bin/python -u pipeline/phase3_compile.py --scene detective_office

# Re-run perception / expansion / T18 generalization (all calls SHA-256 cached in data/cache/)
.venv/bin/python -u -m pipeline.phase2_extract --tasks t01,t02,t03,t04,t05,t06,t07,t08
.venv/bin/python -u -m pipeline.phase4_expand --tasks t13,t14,t15,t16
.venv/bin/python -u -m pipeline.phase6_t18_generalize
```

### 3. Google Colab Notebook
Open [`notebooks/the_wrong_man_pipeline.ipynb`](notebooks/the_wrong_man_pipeline.ipynb) in Google Colab and configure `GEMINI_API_KEY` in **Colab Secrets**.

---

## Repository Structure

```text
├── guide.md                              # Original project specification (T01–T18)
├── pipeline/
│   ├── config.py                         # Paths, pricing table, hard USD/call budget cap
│   ├── official_pvp.py                   # Official Google PVP cookbook decoders (Apache 2.0)
│   ├── nb3_client.py                     # SHA-256 cached, budget-guarded NB3 client & ledger
│   ├── phase1_master.py / phase1_style2.py  # Master image generation (Style #2)
│   ├── phase2_extract.py                 # T01–T08 perception extraction & visual reports
│   ├── phase3_compile.py                 # Manhattan calibration, 3D occluded-floor NavMesh, T11 seating
│   ├── phase4_expand.py                  # T13 novel views, T14 RGBA/inpainting, T15 states, T16 audit
│   ├── phase5_clues.py                   # Option 2 high-res environmental clue close-ups
│   └── phase6_t18_generalize.py          # T18 zero-hardcode second room (motel_room_408)
├── web/                                  # Vite + TypeScript + Three.js WebGL2 application
│   ├── src/
│   │   ├── main.ts                       # Engine loop, T12 camera rig, Sandbox & Mode orchestration
│   │   ├── roomBackdrop.ts               # Pixel-exact gl_FragDepth + 3D displaced mesh + T16 relighting
│   │   ├── novelViewRenderer.ts          # T13 2.5D depth-relief parallax shader
│   │   ├── roomComposite.ts              # Offscreen 1920x1080 multi-state ROI compositor
│   │   ├── navMesh.ts                    # A* pathfinding + string-pull smoothing
│   │   ├── detectiveCharacter.ts         # 2.5D painterly sprite & 3D procedural character controller
│   │   ├── gameMode.ts                   # Pure environmental storytelling escape-room loop
│   │   ├── clueRegistry.ts               # 23-clue catalog & 2-tab ITEMS / CLUES evidence tray
│   │   ├── audioEngine.ts                # Procedural Web Audio noir soundscape & SFX
│   │   ├── debugOverlays.ts              # NavMesh/collision/seating/3D submesh visualizers
│   │   └── t17Query.ts                   # Semantic natural-language object query engine
│   └── public/scenes/
│       ├── detective_office/             # Main compiled scene + views + layers + states + clues
│       └── motel_room_408/               # T18 zero-hardcode second room compiled assets
├── notebooks/
│   └── the_wrong_man_pipeline.ipynb      # Reproducible Google Colab notebook
├── data/
│   ├── api_usage_log.json                # Complete API usage & USD cost ledger
│   └── scenes/{detective_office,motel_room_408}/  # Raw + decoded + diagnostic outputs
└── docs/
    ├── final_validation_report.md        # Complete T01–T18 experimental report & A/B tables
    ├── spatial_schema.md                 # Coordinate systems, optical-axis Z proof & JSON schemas
    ├── prompts_catalog.md                # Full prompt collection across Phases 1–6
    ├── interaction_design_map.md         # 22-object environmental storytelling design map
    ├── nb3_25d_sprite_guide.md           # Standalone NB3 2.5D character sprite production guide
    └── environment_audit.md              # Phase 0 SDK & cookbook version audit
```

---

## Technical Validation Highlights (T01–T18)

- **16 PASS / 2 PARTIAL (T08 framed flat certificate; T18 back-facing chair recall) / 0 FAIL / 0 BLOCKED**
- **Camera & Depth Proof**: Verified Nano Banana 3 Hilbert depth uses **pinhole optical-axis Z** (`6.1 mm` floor RMS on `detective_office`, `6.4 mm` on `motel_room_408`, vs `30–100 mm` curved error under Euclidean ray).
- **3D Visibility-Shadow Occluded Floor Inference**: Automatically reconstructs camera-occluded walkable corridors behind furniture (`+4.33 m²` behind desk in `detective_office` → `10.82 m²` 360° loop; `+3.91 m²` behind table in `motel_room_408` → `8.49 m²`), with zero hardcoded coordinates.
- **T14 & T16 Findings**: True transparent RGBA extraction preserves thin coiled cords (`<0.5%` semi-transparent fringe) with `40.8–42.5 dB` raw background inpaint PSNR; using a T15 AI Lamp-OFF pseudo-albedo base cuts T16 real-time relighting double-lighting desk error **2.4×** (`0.110 → 0.046 MAE`).
- **Total API Cost**: **`$6.70 USD`** across all project phases + 2.5D sprite sheets + T18 second-room generalization (see [`docs/final_validation_report.md`](docs/final_validation_report.md)).
