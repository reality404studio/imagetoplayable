# Image Generation & Visual Perception Prompt Catalog

**Project:** PROJECT: THE WRONG MAN  
**Model:** `gemini-nano-banana-3` (`google-genai >= 3.8.0`, `api_version="v1beta"`, `client.interactions.create`)  
**Official Cookbook Reference:** `Promptable_visual_perception.ipynb` (`c065aec9cf13`), `Get_Started_Nano_Banana.ipynb` (`c094b75972b5`)

---

## 1. Master Image Generation (Phase 1)

### Style Anchor (`STYLE_ANCHOR`)
```text
Hand-painted 3D graphic novel noir style inspired by Arcane and Dishonored, strictly matching the brushwork, muted warm-ochre/slate color palette, weathered wood grain, peeling plaster walls, green banker's lamp glow, rainy window lighting, and clean physical 3D planes of the reference detective office image. NO thick black comic outlines, NO photorealistic CGI noise, NO text watermarks.
```

### Approved Master Scene (`detective_office` — `style2_b_native.png`, 2K `2720×1530`, 16:9)
- Script: [pipeline/phase1_style2.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/phase1_style2.py)
- Prompt summary: 1970s–1980s analog detective office, 3/4 wide eye-level camera, hand-painted 3D graphic novel noir (Arcane/Dishonored painterly planes, NO thick black outlines), exposed wooden floorboards, worn Chesterfield leather sofa + side table (rolled bandage, medicine bottle, two teacups) on front-left, oak desk with green banker's lamp / black rotary phone / typewriter / case folder + partially covered B&W photo in center, wooden swivel chair facing desk, bookshelf + wall clock + framed detective license on back wall, tall wall mirror + frosted-glass exit door + wooden coat rack with beige trench coat on right, rain-streaked venetian-blind windows on left. Zero characters, zero UI/text overlays.

---

## 2. Visual Perception Extraction Prompts (Phase 2, T01–T08)

All perception prompts are generated directly via official cookbook builders in [pipeline/official_pvp.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/official_pvp.py) (Apache 2.0 verbatim extraction):

| Task | Builder Function | Prompt Configuration / Targets |
|---|---|---|
| **T01 Metric Depth** | `pvp.build_depth_prompt("default_calibrated", steering="none")` | Continuous Hilbert rainbow metric scale `0m` (black) → `∞` (white), `1K` lossless PNG |
| **T02 Instance Seg (Furniture)** | `pvp.prompt_instance_seg(targets, allow_abstention=True)` | `["desk", "chair", "leather sofa", "wooden bookshelf", "side table", "coat rack", "trench coat", "wall mirror", "wall clock"]` |
| **T02 Instance Seg (Props)** | `pvp.prompt_instance_seg(targets, allow_abstention=True)` | `["green banker's lamp", "rotary telephone", "typewriter", "photograph", "teacup", "rolled bandage", "medicine bottle", "framed certificate", "folder or book on the desk"]` |
| **T03 Semantic Seg** | `pvp.prompt_semantic_seg(classes, full_scene=True)` | `["floor", "wall", "ceiling", "furniture", "paper and documents", "glass", "metal", "fabric"]` |
| **T04 Referring Seg** | `pvp.prompt_referring_seg(desc)` | 1) `"The chair directly in front of the desk."`<br>2) `"The coat hanging closest to the door."`<br>3) `"The photograph partially covered by other papers."`<br>4) `"The case binders and folders stored on the wooden bookshelf."` |
| **T05 Reasoning Seg (7×)** | `pvp.prompt_reasoning_seg(query, is_question=False)` | 1) `"All exposed floor surfaces a person could safely walk on."`<br>2) `"Surfaces that can support a seated adult."`<br>3) `"Objects that can be picked up with one hand."`<br>4) `"Flat surfaces where a small object could be placed."`<br>5) `"Objects that could plausibly contain a hidden key."`<br>6) `"Surfaces or structures beneath which a person could crawl."`<br>7) `"Objects relevant to establishing the identity of the room's owner."` |
| **T06 Point/Box Seg** | `pvp.prompt_color_json_seg(color_targets)` | Zero-text `[0, 1000]` coordinates: Rotary phone box `[438,410,502,462]`, Banker's lamp point `[395,395]`, Rolled bandage point `[900,205]`, Framed certificate box `[278,616,352,664]`, Trench coat point `[480,945]` |
| **T07 Surface Normals** | `pvp.build_normal_prompt("structural_9_anchor", steering="none")` | 9-anchor OpenGL camera-space RGB encoding (`+X right, +Y up, +Z toward viewer`) |
| **T08 Steerable Perception** | `build_depth_prompt(..., steering=...)` / `build_normal_prompt(..., steering=...)` | Window: `glass_first_surface` vs `glass_see_through`; Mirror: `mirror_first_surface` vs `mirror_reflection`; Framed certificate: `painting_flat` vs `painting_3d_scene` |

---

## 3. Spatial Expansion & Environmental Clues (Phase 4 & 5, T13–T15)

All prompts implemented in [pipeline/phase4_expand.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/phase4_expand.py) and [pipeline/phase5_clues.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/phase5_clues.py):

- **T13 Novel Views (4× RGB + 4× 1K Hilbert Depth)**:
  - `view_desk_seated`: First-person eye-level view seated in swivel chair looking across oak desk (conditioned on master `source_image.png`).
  - `view_under_desk`: Low crouching view beneath desk kneehole revealing tarnished brass key taped to upper desk rail.
  - `view_window_exterior`: Close-up peering through rain-streaked venetian blinds onto wet 1970s alley, parked dark sedan, and shadowy trench-coated figure looking up.
  - `view_open_drawer`: Angled top-down view into open oak desk drawer revealing case files, motel matchbook, crumpled receipt, fountain pen, and torn photo corner.
- **T14 Object Layer Decomposition (3× `background="transparent"` RGBA + 3× Clean Background Inpainting)**:
  - Targets: `photo` (`prop_10`/`prop_05`), `coat` (`furn_07`), `phone` (`prop_06`), conditioned on tight context crops for sprites and 1K master image for pixel-aligned background removal.
- **T15 Object State Changes**:
  - `state_drawer_open`, `state_door_open` (revealing dim 1970s corridor), `state_photo_backside` (`"NOV 1978 / Rm 408 - Check under the desk. He is not you."`), `sprite_key` (RGBA), `state_under_desk_key_taken`, `state_lamp_off` (pseudo-albedo base for T16), `state_desk_seated_no_photo` (causality sync in seated desk view).
- **Option 2 High-Res Readable Clues (`phase5_clues.py`)**:
  - `clue_coat_tag.png` (RGBA business card `"ARTHUR VANCE / PRIVATE INVESTIGATOR / ROOM 408"` + `"SPARE COAT — A. VANCE"`), `clue_typewriter_page.webp` (abruptly interrupted `"NOV 14 - CASE #78-11"` report), `clue_license_closeup.webp` (framed `"STATE LICENSE / ARTHUR VANCE / OFFICE ROOM 408"`).

---

## 4. Second-Room Generalization (Phase 6, T18 — `motel_room_408`)

- Script: [pipeline/phase6_t18_generalize.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/phase6_t18_generalize.py)
- Prompt summary: Structurally opposite 3-wall 1970s noir motel room (`Room 408`) — exit door & dresser on left wall, neon-lit rainy window on back wall, round bistro table with two wooden chairs & open briefcase/phone in center-right, unmade double bed in right-back corner, open plank floor. Uses the exact same PVP extraction prompts and unmodified `phase3_compile.py` with **0 hardcoded coordinates**.
