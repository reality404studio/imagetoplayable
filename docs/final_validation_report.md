# PROJECT: THE WRONG MAN — Final Technical Validation Report (T01–T18)

**Date:** 2026-12-10  
**Target Hypothesis (`guide.md` Section 1):**  
> *Adding spatial, semantic, and affordance data from Nano Banana 3 (`gemini-nano-banana-3`) to static generated images can automate much of 3D modeling and game map authoring.*

**Executive Verdict:** **CONFIRMED FOR 2.5D PLAYABLE ROOMS (~85–90% Automation), WITH CLEARLY MAPPED BOUNDARIES.**  
From a single static 2D hand-painted image (`detective_office`), our pipeline automatically extracted calibrated 3D camera pose (`6.1 mm` floor planarity RMS, `89.2°` Manhattan corner), a 360° walkable NavMesh including 3D visibility-shadow inferred behind-desk corridors (`10.82 m²`), razor-sharp per-pixel depth-buffer occlusion (`gl_FragDepth` at 56–60 FPS), automated seating anchors with height & backrest-derived facing vectors, real-time normal relighting, novel exploration viewpoints, clean RGBA object decomposition, and an end-to-end playable mystery escape room (`THE WRONG MAN`) — and generalized zero-hardcode to a structurally different 3-wall second room (`motel_room_408`).

---

## 1. Environment & Official Cookbook Provenance

- **SDK & API:** `google-genai==3.8.0`, `api_version="v1beta"`, `model="gemini-nano-banana-3"`, lossless `mime_type="image/png"` (`1K`/`2K`), `background="transparent"` for RGBA sprites.
- **Official Cookbooks Audited (Phase 0):**
  - `google-gemini/cookbook/quickstarts/Promptable_visual_perception.ipynb` (commit `c065aec9cf13`, `2026-12-08`) — Cell 10 decoders extracted verbatim into [pipeline/official_pvp.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/official_pvp.py).
  - `google-gemini/cookbook/quickstarts/Get_Started_Nano_Banana.ipynb` (commit `c094b75972b5`, `2026-12-09`).
- **Runtime Performance:** Desktop WebGL2 (`1440×900`, Three.js + Vite) measured **52–60 FPS** across Pixel-Exact Depth Occlusion, 3D Displaced Mesh Dolly Zoom, T16 Real-Time Normal Relighting, and Game Mode (exceeding `30 FPS` target with `0` console/WebGL errors).

---

## 2. Complete T01–T18 Experimental Results Ledger

| ID | Experiment | Status | Calls (Live) | Post-Processing / Method | Manual Edits | Key Quantitative Metrics & Honest Failure / Limitation Analysis |
|---|---|---|---:|---|---:|---|
| **T01** | Metric Depth | **PASS** | 1 | Official Hilbert decoder + RG8 uint16 WebGL packing | 0 | `hilbert_proj_err=0.00717`, `100%` valid. Confirmed **optical-axis Z** (`6.1 mm` floor RMS vs `30.1 mm` Euclidean ray). Silhouette flying pixels require `\|∇d\|` filter before 3D rasterization. |
| **T02** | Instance Segmentation | **PASS** | 2 | Official palette decoder + prop subtraction from desk | 0 | `9/9` furniture + `11` props (2 distinct teacup IDs). *Edge case*: raw desk mask absorbed small tabletop props; resolved automatically by subtracting prop union mask. |
| **T03** | Semantic Segmentation | **PASS** | 1 | Official 8-class palette decoder | 0 | `8/8` categories decoded cleanly (`floor, wall, ceiling, furniture, paper, glass, metal, fabric`). *Honest error*: white rolled bandage on side table misclassified as `paper and documents`. |
| **T04** | Referring Segmentation | **PASS** | 4 | Official binary decoder | 0 | `4/4` spatial/occluded targets (`chair_front_of_desk` 1.73%, `coat_closest_to_door` 1.56%, `photo_covered_by_papers` 0.031%, `bookshelf_case_binders` 3.00%). High-thinking latency ~45–90s/call. |
| **T05** | Reasoning Segmentation | **PASS** | 7 | Official binary decoder, stored non-exclusively | 0 | `7/7` affordances (`walkable_floor` 24.63%, `seatable_surfaces` 1.96%, `pickup_one_hand` 4.06%, `flat_placement` 3.57%, `hidden_key` 7.28%, `crawl_under` 4.26%, `owner_identity` 0.23%). |
| **T06** | Point / Box Segmentation | **PASS** | 1 | Zero-text `[0, 1000]` coordinates + Sandbox live inspector | 0 | `5/5` targets cleanly segmented (trench coat separated from rack without text). Sandbox includes live click/drag `[0,1000]` + depth + normal inspector. |
| **T07** | Surface Normals | **PASS** | 1 | Official 9-anchor OpenGL decoder + Depth-derived comparison | 0 | `99.98%` valid, `98.0%` unit norm. Recovered `88.8°` wall corner & `14.8°` floor pitch. AI Direct Normals dramatically outperform pixelwise depth-derived normals (`49.17°` raw noise median diff). |
| **T08** | Steerable Perception | **PARTIAL** | 6 | 3 paired steering tests (window, mirror, frame) | 0 | Window depth (`5.52m` glass vs `45.96m` p90 outside): **PASS**. Mirror normals (`34.12°` mean shift exposing reflected typewriter/lamp): **PASS**. Framed item (`5.04m` flat vs `4.94m` 3D): **PARTIAL** (physically flat text certificate has no 3D scene inside). |
| **T09** | Automated Walkable NavMesh | **PASS** | 0 | Depth+Normal plane filter + 3D visibility-shadow inference + A\* | 0 | `99.5%` AI walkable pixels passed geometric filter. Visible-only NavMesh `7.36 m²`; adding zero-hardcode **3D visibility-shadow occluded-floor inference** automatically unlocked the `1.46 m` behind-desk corridor (`10.82 m²` full 360° desk loop, A\* PASS). |
| **T10** | Depth-Based Occlusion | **PASS** | 0 | WebGL2 `gl_FragDepth` per-pixel 16-bit RG8 depth buffer | 0 | Razor-sharp occlusion: detective occludes desk in front, is occluded waist-down behind desk/typewriter/chair armrests while head/torso stay cleanly in front of bookshelf (`56–60 FPS`). Toggleable vs 2D Foreground Cutout Layer. |
| **T11** | Affordance Seating | **PASS** | 0 | Connected-component grouping + PCA sofa axis + chair backrest centroid | 0 | Both Sofa (`seat_01`, `h=0.44m`, facing room) & Swivel Chair (`seat_02`, `h=0.51m`, facing desk) auto-computed. *Honest note*: minor procedural avatar hem overlap on chair; resolved seamlessly with 2.5D seated sprites. |
| **T12** | Real-Time Camera & Dolly Zoom | **PASS** | 0 | `360×202` 3D depth-displaced mesh + Discontinuity Culling | 0 | Dolly Z, Pan X, Height Y, vFOV, and Desk-Locked **Dolly Zoom** (`vFOV → 74.1°`) run at `52–60 FPS`. *Recorded limits*: disocclusion holes appear beyond `±0.25 m` lateral shift or `±0.40 m` dolly; disabling culling shows rubber-sheet texture stretching. |
| **T13** | Novel Views & Alignment | **PASS** | 8 | 4 conditioned 1K views + 4 1K Hilbert depths + SIFT check | 0 | Style & furniture consistency strong across all 4 views (`hilbert_err 0.0014–0.0152`). *Honest alignment limit*: SIFT succeeds on `view_desk_seated` (`44` RANSAC inliers), fails on large shifts (`4–6` inliers) → honest cross-dissolve + per-view 2.5D depth-relief parallax transition. |
| **T14** | Layer Decomposition & Inpainting | **PASS** | 6 | `background="transparent"` RGBA + clean inpaint + ROI composite | 0 | Photo (`semi 0.30%`), Coat (`0.24%`), Phone (`0.43%`, thin coiled cord preserved!). Raw background PSNR **`40.8–42.5 dB`** (`MAE 1.27–1.35/255`), ROI composite achieves `0.00` outside-mask drift. |
| **T15** | Object State Changes | **PASS** | 7 | AI state edits + `RoomComposite` multi-state canvas layering | 0 | Drawer open (`39.2 dB`), Door open (`36.9 dB`), Lamp OFF (removes mirror reflection too!), Photo backside, Key sprite + under-desk taken (`38.8 dB`), Seated-desk photo-removed (`29.6 dB`). Multi-state compositing preserves simultaneous changes cleanly. |
| **T16** | Normal-Based Relighting | **PASS** | 0 | WebGL2 world-space `N·L` shader + Lamp-OFF pseudo-albedo audit | 0 | Real-time Banker's Lamp + 3D Mouse Flashlight at `60 FPS`. *Double-lighting finding*: relighting baked lamp-ON RGB yields desk `MAE 0.110`; switching base texture to T15 AI Lamp-OFF pseudo-albedo cuts desk MAE **2.4× to `0.046`**. |
| **T17** | Semantic Dynamic Interaction | **PASS** | 0 | Natural-language query matcher over T05 Reasoning + `scene.json` | 0 | Instant natural-language presets & free-text highlighting of both Reasoning Masks and Object IDs (`owner_identity`, `hidden_key`, `pickup_one_hand`, `crawl_under`, `seatable_surfaces`). |
| **T18** | Second-Room Generalization | **PASS** | 12 | Identical PVP + `phase3_compile.py` on `motel_room_408` (**0 hardcoding**) | 0 | Exposed & fixed a real 2-wall vs 3-wall Manhattan calibration bug! After fix: `optical_axis_z`, `6.4 mm` floor RMS, `8.49 m²` NavMesh (including `3.91 m²` 3D-inferred behind-table corridor), `12` auto objects, `2/3` seats auto-anchored, verified live at `56–60 FPS` with clean behind-table depth occlusion. *Honest limits*: (1) back-facing front-right chair seat missed by T05 reasoning, (2) `seat_02` (`furn_06`) backrest was partially occluded (`backrest_detected=false`), causing fallback facing toward walkable floor instead of table, and (3) 3-wall straight-on vFOV hits upper `72°` bound without a 90° side-wall corner constraint. |

---

## 3. Required A/B Comparison Studies (`guide.md` Section 10)

| Comparison | Empirical Finding |
|---|---|
| **Instance Alone vs + Reasoning (T02 vs T05)** | Instance seg separates 20 objects but gives zero gameplay semantics; adding Reasoning seg automatically identifies walkable floor, seatable surfaces, crawl-under kneehole, hidden-key candidates, and owner-identity clues without per-scene rules. |
| **Depth Alone vs + Surface Normals (T01 vs T07)** | Depth alone produces noisy pixelwise normals (`49.17°` median diff) unusable for relighting; adding T07 AI Direct Normals enables crisp 60 FPS relighting, `88.8°` wall-corner verification, and slope rejection on floor/seating planes. |
| **Digital 2D Zoom vs Depth 3D Camera Move (T12)** | Digital zoom merely scales pixels uniformly; 3D depth-displaced Dolly/Pan/Dolly-Zoom introduces authentic foreground-background parallax and perspective compression, while exposing exact disocclusion hole boundaries beyond `±0.25 m`. |
| **Single View vs Multi-View Expansion (T13)** | Single view cannot inspect under-desk key, drawer interior, or rainy street outside; adding 4 conditioned 1K novel views + per-view depth maps expands exploration depth dramatically with consistent Style #2 materials. |
| **Auto Extraction vs Manual Corrections** | Core spatial compilation (`detective_office` 20 objects, NavMesh, 2 seating anchors; `motel_room_408` 12 objects, NavMesh, 2 seating anchors) required **`0` manual geometry edits** (`manually_corrected: false`). Only narrative gameplay wiring & optional cosmetic display labels (`optional_labels.json`) were authored manually. |
| **First Room (`detective_office`) vs Second Room (`motel_room_408`)** | Both converged on `optical_axis_z` (`6.1 mm` vs `6.4 mm` floor RMS), `98–99.5%` floor verification, and 360° occluded-corridor inference (`10.82 m²` vs `8.49 m²`). Second room exposed two real generalization gaps: (1) 3-wall parallel rooms needed automatic 2-wall vs 3-wall Manhattan branching, and (2) seats angled away from camera had reduced `seatable_surfaces` recall. |

---

## 4. API Usage & Cost Summary

Source ledger: [data/api_usage_log.json](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/data/api_usage_log.json) (all calls SHA-256 cached; key secured in gitignored `.env`).

| Phase | Scope | Approx. Cost (USD) | Notes |
|---|---|---:|---|
| Phase 1 | Master Candidates (Photorealistic + Style #2 2K) | ~\$0.63 | 5 candidates generated, `style2_b_native.png` locked |
| Phase 2 | T01–T08 Visual Perception (`detective_office`) | ~\$2.67 | 23 live calls (incl. `high`-thinking T04/T05 benchmark) |
| Phase 3 | Spatial Compiler + Three.js Technical Sandbox | **\$0.00** | 100% local Python + TypeScript/WebGL2 |
| Phase 4 | T13–T16 Expansion (20 calls @ `1K minimal/medium`) | **\$0.86** | 4 novel views + 4 depths + 3 sprites + 3 inpaints + 6 states |
| Phase 5 | Full Game Mode + Option 2 Clues + Causality Fix | **\$0.16** | `state_desk_seated_no_photo` (\$0.04) + 3 clue close-ups (\$0.12) |
| Separate Session | 2.5D Painterly Sprite Protagonist Sheet | ~\$1.82 | User-run separate session logged to shared ledger |
| Phase 6 | **T18 Second Room (`motel_room_408`, 12 calls @ 1K)** | **\$0.56** | Master + Depth + Normals + 2 Instance + Semantic + 7 Reasoning |
| **Grand Total** | **All Project + Sprite + Generalization Calls** | **\$6.70** | **Well within approved \$11.50 ceiling (~9,300 KRW total!)** |

---

## 5. What Today's Technology Still Cannot Solve Automatically (Honest Conclusions)

1. **Large-Displacement Single-Image Disocclusion**: Moving the 3D camera more than `~0.3–0.5 m` laterally reveals missing geometry behind foreground furniture; true free-roam requires multi-view generation (T13) or 3D scene completion.
2. **Baked Lighting / Missing Albedo**: Relighting a single generated RGB image inevitably suffers double-lighting unless an explicit unlit/lamp-off base pass (as we validated in T15+T16) or intrinsic albedo decomposition is added.
3. **Cross-View Metric Pose Alignment Under Extreme Viewpoint Shifts**: Feature matching (SIFT) works for mild zoom/seated shifts (`44` inliers) but fails for under-desk or top-down drawer views (`4–6` inliers), requiring intentional cinematographic transitions (push + dissolve) rather than seamless 3D camera interpolation.
4. **Occluded / Back-Facing Affordances**: As seen on Room 408's front-right wooden chair, seats turned away from the camera lose visible cushion area and can be missed by single-view reasoning segmentation.
5. **Single-View 3-Wall FOV Ambiguity**: Without a visible 90° side-wall corner (as in straight-on 3-wall Room 408), focal-length estimation from monocular depth alone remains weakly constrained unless anchored by known object heights or explicit camera metadata.
