# Spatial Schema & Coordinate System Documentation

**Project:** PROJECT: THE WRONG MAN (Image-to-Playable-Room Technical Validation)  
**Compiler:** [pipeline/phase3_compile.py](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/pipeline/phase3_compile.py)  
**Target Schema Reference:** `guide.md` Section 8 (`Scene` & `Object`)

---

## 1. Coordinate Systems & Units

All compiled 3D spatial quantities use **meters (`m`)** and **right-handed OpenGL conventions**:

| Frame | Origin | `+X` | `+Y` | `+Z` | Notes |
|---|---|---|---|---|---|
| **Image Pixel (`u, v`)** | Top-left `(0, 0)` | Right (`0..W-1`) | Down (`0..H-1`) | — | Master resolution `2720×1530` |
| **Normalized Prompt (`y, x`)** | Top-left `(0, 0)` | Right (`0..1000`) | Down (`0..1000`) | — | Nano Banana 3 `[y, x]` / `[ymin, xmin, ymax, xmax]` |
| **Camera Space (OpenGL)** | Optical center `(0, 0, 0)` | Right | Up | Behind camera (`-Z` forward) | Matches T07 `normals_opengl.npy` |
| **World Space (Three.js)** | Directly below camera on floor `(0, 0, 0)` | Right | Up (`Y = 0` is fitted floor plane) | Backward (`-Z` into the room) | Camera positioned at `(0, cam_height_m, 0)` |

### Depth Convention Verification (`optical_axis_z` vs `euclidean_ray`)
Before back-projection, `phase3_compile.py` evaluates both depth conventions across `vFOV ∈ [34°, 72°]` against:
1. **Floor Planarity (SVD RMS residual)** over eroded `walkable_floor ∩ semantic_floor` pixels.
2. **Manhattan Room Orthogonality** (`|∠Walls - 90°| + |∠LeftWall,Floor - 90°| + |∠RightWall,Floor - 90°|`) using T03 wall pixels split by T07 horizontal normal sign.
3. **T07 Direct Floor Normal Consistency**.

#### `detective_office` Empirical Result
| Depth Convention | Best `vFOV` | Floor Plane RMS | Wall-Wall Angle | Cam Height | Verdict |
|---|---:|---:|---:|---:|---|
| **`optical_axis_z`** | **54.0°** (`hFOV 84.3°`) | **0.0061 m (6.1 mm)** | **89.2°** | **1.408 m** | **Selected** |
| `euclidean_ray` | 39.0° | 0.0301 m (30.1 mm) | ~108° (Manhattan err 56°+) | 0.879 m | Rejected (spherical bowl distortion) |

This quantitatively confirms Nano Banana 3 Hilbert Metric Depth follows **pinhole optical-axis Z depth**:
$$P_{\text{cam}} = \left(\frac{u - c_x}{f_x} d,\; -\frac{v - c_y}{f_y} d,\; -d\right)$$
$$P_{\text{world}} = R_{\text{cam}\to\text{world}}\, P_{\text{cam}} + \begin{bmatrix}0 \\ h_{\text{cam}} \\ 0\end{bmatrix}$$

---

## 2. Web Depth Encoding (`depth_rg8_15m.png`)

Browsers downsample 16-bit grayscale PNGs to 8-bit (`256` levels = `~6 cm` steps over `15 m`) when decoded through HTML canvas/ImageBitmap. To preserve lossless 16-bit precision (`0.23 mm` step) in WebGL2:
- Depth `d ∈ [0, 15.0 m]` is quantized to `uint16` (`0..65535`).
- Packed into 8-bit RGB PNG (`1360×765`): `R = (u16 >> 8) & 0xFF`, `G = u16 & 0xFF`, `B = 255`.
- Sampled strictly with `THREE.NearestFilter` and `THREE.NoColorSpace` (never linear-filtered across byte boundaries).
- Decoded in GLSL/TypeScript via: `d_m = ((R * 256.0 + G) / 65535.0) * max_depth_m`.

---

## 3. `scene.json` Schema (`guide.md` Section 8)

Each compiled scene directory (`web/public/scenes/<scene_id>/` and `data/scenes/<scene_id>/compiled/`) exports:

```jsonc
{
  "scene_id": "detective_office",
  "source_image": "source_image.webp",
  "image_size": [2720, 1530],
  "web_rgb_size": [1920, 1080],
  "web_data_size": [1360, 765],
  "camera_intrinsics": { "fx", "fy", "cx", "cy", "vfov_deg", "hfov_deg", "aspect", "depth_convention" },
  "camera_pose": { "position", "R_cam_to_world", "quaternion_xyzw", "pitch_down_deg", "roll_deg", "coordinate_system" },
  "depth_map": { "file", "vis_file", "encoding", "max_depth_m" },
  "depth_convention": "optical_axis_z",
  "normal_map": { "file", "depth_derived_file", "space" },
  "semantic_masks": { "file", "classes": [...] },
  "instance_map": { "furniture_file", "props_file", "furniture_count", "props_count" },
  "affordance_masks": { "<reasoning_name>": "mask_reasoning_<name>.png" },
  "navigation_mesh": { "file": "navmesh.json", "area_m2", "character_radius_m", "seating_anchors": [...] },
  "collision_geometry": { "boxes": [...] },
  "objects": [ /* Object records */ ],
  "linked_views": [],
  "light_sources": [...],
  "extraction_metadata": { "compiled_at_unix", "compiler_script", "api_calls_used_in_phase3", "calibration_summary" }
}
```

### `Object` Record Provenance
Every object and seating anchor records:
- `source_method`: exact pipeline stage (`ai_instance_seg+depth_backproj+t03_semantic+t05_reasoning`, `ai_reasoning_seatable+depth_normal+parent_backrest_geometry`, etc.)
- `manually_corrected`: `false` for pure automated compilation (flipped to `true` only if a human override is applied, keeping the raw auto output preserved for A/B comparison).
- `display_name_source`: `"scene_annotation"` (optional cosmetic label from `optional_labels.json`, never used in geometry) vs `"auto_semantic"` (100% automatic fallback for T18 generalization).

---

## 4. `navmesh.json` Schema (T09)

- 2D top-down occupancy grid over world `XZ` (`cell_size_m = 0.05`, `width × height` row-major strings of `'0'`/`'1'`).
- Stores **four separate grids** for transparent A/B evaluation in the Technical Sandbox:
  1. `grid_nav_active`: final obstacle-inflated, connected walkable NavMesh (`7.36 m²` on `detective_office` at `r = 0.14 m` adaptive pinch clearance).
  2. `grid_walk_raw`: Depth+Normal verified AI walkable floor before obstacle subtraction/inflation (`13.79 m²`).
  3. `grid_semantic_floor`: T03 Semantic `floor` + Depth/Normal filter (for Instance/Semantic vs Reasoning comparison).
  4. `grid_obstacle`: non-walkable pixels in `Y ∈ [0.08, 1.85] m` after silhouette flying-pixel rejection (`|∇d| > max(0.12, 0.035·d)`).
- `astar_verification`: automated end-to-end A* connectivity test paths (`front_to_back`, `left_to_right`).
