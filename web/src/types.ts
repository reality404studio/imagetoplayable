import type * as THREE from 'three';

export type Vec2 = [number, number];
export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];
export type Mat3Rows = [Vec3, Vec3, Vec3];

export type ReasoningMaskKey =
  | 'walkable_floor'
  | 'seatable_surfaces'
  | 'pickup_one_hand'
  | 'flat_placement'
  | 'hidden_key'
  | 'crawl_under'
  | 'owner_identity';

export type ViewLayerMode =
  | 'rgb'
  | 'depth'
  | 'normals_ai'
  | 'normals_depth'
  | 'instance_furn'
  | 'instance_props'
  | 'semantic'
  | 'reasoning';

export type BackdropMode = 'auto' | 'pixel_depth' | 'mesh_3d' | 'wireframe';
export type OcclusionMode = 'depth_buffer' | 'cutout' | 'none';
export type NavOverlayMode = 'off' | 'active' | 'visible_only' | 'inferred' | 'raw' | 'semantic' | 'diff';
export type CharacterState =
  | 'idle'
  | 'walking'
  | 'approaching_seat'
  | 'sitting_down'
  | 'seated'
  | 'standing_up';

export type CharacterRenderStyle = '3d_block' | '25d_sprite';

export type SpriteDirection5 = 'S' | 'SE' | 'E' | 'NE' | 'N';

export interface PackedSpriteSheetSpec {
  file: string;
  depth?: string;
  normal?: string;
  cols: number;
  rows: number;
  count: number;
  cell_size?: [number, number];
}

export interface SpriteAnimationSpec {
  fps: number;
  seat_offset_x_m?: number;
  seat_offset_y_m?: number;
  seat_offset_z_m?: number;
  frames: Record<string, string[]>;
  sheets?: Record<string, PackedSpriteSheetSpec>;
}

export interface SpriteAtlasManifest {
  character_id: string;
  character_label?: string;
  world_height_m: number;
  stand_height_px?: number;
  plane_height_m?: number;
  frame_size: [number, number];
  pivot_uv: [number, number];
  depth_max_half_thickness_m?: number;
  has_pvp_depth?: boolean;
  has_pvp_normal?: boolean;
  stride_cycle_m?: number;
  directions: SpriteDirection5[];
  mirror_map: Record<string, SpriteDirection5>;
  frame_maps?: Record<string, { depth?: string; normal?: string }>;
  animations: {
    idle: SpriteAnimationSpec;
    walk: SpriteAnimationSpec;
    sit_sofa?: SpriteAnimationSpec;
    sit_chair?: SpriteAnimationSpec;
  };
}

export type NovelViewId =
  | 'master'
  | 'view_desk_seated'
  | 'view_under_desk'
  | 'view_window_exterior'
  | 'view_open_drawer';

export type RoomBgStateId =
  | 'master'
  | 'no_photo'
  | 'no_coat'
  | 'no_phone'
  | 'drawer_open'
  | 'door_open';

export type LampBaseMode = 'lamp_on' | 'lamp_off';
export type DrawerState = 'closed' | 'open';
export type DoorState = 'locked' | 'unlocked' | 'open';
export type PhotoState = 'on_desk' | 'in_hand_front' | 'in_hand_back';
export type KeyState = 'hidden' | 'acquired';
export type SpriteInspectId = 'photo' | 'coat' | 'phone' | 'key' | 'coat_tag';

export interface ClueAssetEntry {
  web: string;
  transparent: boolean;
  cost_usd: number;
  cached?: boolean;
}

export interface LinkedView {
  view_id: Exclude<NovelViewId, 'master'>;
  title: string;
  anchor_object_id: string;
  rgb_web: string;
  depth_rg8_web: string;
  depth_vis_web: string;
  image_size: Vec2;
  depth_stats_m?: {
    min: number;
    median: number;
    p95: number;
    mean_hilbert_err: number;
  };
  feature_alignment?: {
    kp_master: number;
    kp_novel: number;
    good_matches: number;
    ransac_inliers: number;
    homography_reliable: boolean;
  };
  transition_mode: string;
  source_method: string;
  manually_corrected: boolean;
}

export interface AlphaMetrics {
  mode: string;
  size: Vec2;
  has_true_transparency: boolean;
  opaque_pct: number;
  transparent_pct: number;
  semi_edge_pct: number;
  content_bbox_xyxy: [number, number, number, number];
}

export interface InpaintDriftMetrics {
  bg_mae_255: number;
  bg_psnr_db: number;
  target_roi_mae_255: number;
}

export interface DecomposedLayer {
  layer_id: 'photo' | 'coat' | 'phone';
  object_id: string;
  title: string;
  sprite_web: string;
  bg_removed_composited_web: string;
  bg_removed_raw_web: string;
  alpha_metrics: AlphaMetrics;
  raw_inpaint_drift: InpaintDriftMetrics;
  source_method: string;
  manually_corrected: boolean;
}

export interface RoomStatesData {
  drawer_open: {
    web: string;
    raw_web: string;
    drift: InpaintDriftMetrics;
    method: string;
  };
  door_open: {
    web: string;
    raw_web: string;
    drift: InpaintDriftMetrics;
    method: string;
  };
  photo_backside: {
    web: string;
    alpha: AlphaMetrics;
    method: string;
  };
  key: {
    sprite_web: string;
    alpha: AlphaMetrics;
    under_desk_taken_web: string;
    under_desk_drift: InpaintDriftMetrics;
    method: string;
  };
  lamp_off: {
    web: string;
    global_diff: InpaintDriftMetrics;
    method: string;
  };
  desk_seated_no_photo?: {
    web: string;
    global_diff: InpaintDriftMetrics;
    cost_usd: number;
    method: string;
  };
}

export interface CameraIntrinsics {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  vfov_deg: number;
  hfov_deg: number;
  aspect: number;
  depth_convention: 'optical_axis_z' | 'euclidean_ray';
}

export interface CameraPose {
  position: Vec3;
  R_cam_to_world: Mat3Rows;
  quaternion_xyzw: Vec4;
  pitch_down_deg: number;
  roll_deg: number;
  coordinate_system: string;
}

export interface SemanticClassInfo {
  id: number;
  label: string;
  color_rgb: Vec3;
  color_hex: string;
  area_px: number;
  area_frac: number;
  bbox_xyxy: [number, number, number, number];
  bbox_yxyx_norm_1000: [number, number, number, number];
  interior_xy: Vec2;
}

export interface SeatingAnchor {
  seat_id: string;
  parent_object_id: string;
  seat_center: Vec3;
  seat_height_m: number;
  seat_span_xz_m: number;
  surface_normal: Vec3;
  surface_normal_tilt_deg: number;
  facing_direction: Vec3;
  facing_yaw_rad: number;
  approach_point: Vec3;
  backrest_detected: boolean;
  backrest_center: Vec3 | null;
  image_xy: Vec2;
  area_px_full: number;
  source_method: string;
  manually_corrected: boolean;
}

export interface CollisionBox {
  object_id: string;
  display_name: string;
  bbox_min: Vec3;
  bbox_max: Vec3;
  source_method: string;
  manually_corrected: boolean;
}

export interface ObjectMaskInfo {
  map_file: string;
  id_value: number;
  color_hex: string;
  area_px: number;
  bbox_xyxy: [number, number, number, number];
  bbox_yxyx_norm_1000: [number, number, number, number];
  interior_xy: Vec2;
}

export interface ReferringMatch {
  name: string;
  iou: number;
}

export interface SceneObject {
  object_id: string;
  group: 'furniture' | 'prop';
  raw_instance_id: number;
  display_name: string;
  display_name_source: string;
  category: string;
  mask: ObjectMaskInfo;
  sprite: string | null;
  mesh: {
    type: string;
    bbox_min: Vec3;
    bbox_max: Vec3;
  };
  position: Vec3;
  orientation: Vec3;
  dimensions: Vec3;
  affordances: string[];
  affordance_scores: Record<string, number>;
  referring_matches: ReferringMatch[];
  interaction_anchors: {
    stand_point: Vec3;
    stand_yaw_rad: number;
    seat_anchors: SeatingAnchor[];
  };
  available_states: string[];
  linked_view: string | null;
  clue_id: string | null;
  source_method: string;
  manually_corrected: boolean;
}

export interface LightSourceData {
  light_id: string;
  object_id: string | null;
  type: string;
  position: Vec3;
  color_hex: string;
  intensity: number;
  range_m: number;
  enabled_default: boolean;
  source_method: string;
}

export interface CalibrationSummary {
  selected_convention: string;
  selected_vfov_deg: number;
  selected_plane_rms_m: number;
  selected_t07_angle_err_deg: number;
  selected_cam_height_m: number;
  selected_walls_angle_deg: number;
  selected_lf_angle_deg: number;
  selected_rf_angle_deg: number;
  has_manhattan_walls: boolean;
}

export interface SceneData {
  scene_id: string;
  source_image: string;
  image_size: Vec2;
  web_rgb_size: Vec2;
  web_data_size: Vec2;
  camera_intrinsics: CameraIntrinsics;
  camera_pose: CameraPose;
  depth_map: {
    file: string;
    vis_file: string;
    encoding: string;
    max_depth_m: number;
  };
  depth_convention: 'optical_axis_z' | 'euclidean_ray';
  normal_map: {
    file: string;
    depth_derived_file: string;
    space: string;
  };
  semantic_masks: {
    file: string;
    classes: SemanticClassInfo[];
  };
  instance_map: {
    furniture_file: string;
    props_file: string;
    furniture_count: number;
    props_count: number;
  };
  affordance_masks: Record<ReasoningMaskKey, string>;
  navigation_mesh: {
    file: string;
    area_m2: number;
    character_radius_m: number;
    seating_anchors: SeatingAnchor[];
  };
  collision_geometry: {
    boxes: CollisionBox[];
  };
  objects: SceneObject[];
  linked_views: LinkedView[];
  decomposed_layers?: DecomposedLayer[];
  room_states?: RoomStatesData;
  clue_assets?: Record<string, ClueAssetEntry>;
  light_sources: LightSourceData[];
  extraction_metadata?: {
    compiled_at_unix?: number;
    compiler_script?: string;
    api_calls_used_in_phase3?: number;
    calibration_summary?: CalibrationSummary;
  };
}

export interface NavMeshData {
  scene_id: string;
  coordinate_system: string;
  cell_size_m: number;
  x_min: number;
  z_min: number;
  width: number;
  height: number;
  character_radius_requested_m: number;
  character_radius_used_m: number;
  stats: {
    ai_walkable_px: number;
    geom_verified_walkable_px: number;
    geom_kept_ratio: number;
    raw_walkable_area_m2: number;
    semantic_floor_area_m2: number;
    visible_only_navmesh_area_m2?: number;
    inferred_occluded_area_m2?: number;
    active_navmesh_area_m2: number;
    obstacle_area_m2: number;
  };
  grid_nav_active: string[];
  grid_nav_visible_only?: string[];
  grid_inferred_occluded?: string[];
  grid_walk_raw: string[];
  grid_semantic_floor: string[];
  grid_obstacle: string[];
  astar_verification: Array<{
    name: string;
    success: boolean;
    waypoints: number;
    length_m: number;
    path_xz: Vec2[];
  }>;
  source_method: string;
  manually_corrected: boolean;
}

export interface LoadedTextures {
  sourceRgb: THREE.Texture;
  depthRg8: THREE.Texture;
  depthVis: THREE.Texture;
  normalsAi: THREE.Texture;
  normalsDepth: THREE.Texture;
  maskInstanceFurn: THREE.Texture;
  maskInstanceProps: THREE.Texture;
  maskSemantic: THREE.Texture;
  reasoning: Record<ReasoningMaskKey, THREE.Texture>;
}

export interface RelightingState {
  enabled: boolean;
  lampEnabled: boolean;
  lampPosition: Vec3;
  lampColor: string;
  lampIntensity: number;
  lampRange: number;
  flashlightEnabled: boolean;
  flashlightPosition: Vec3;
  flashlightColor: string;
  flashlightIntensity: number;
  useDepthNormals: boolean;
  ambient: number;
}

export interface CameraRigState {
  dollyZ: number;
  panX: number;
  heightY: number;
  vfovDeg: number;
  dollyZoomDelta: number;
  digitalZoom: number;
  digitalZoomEnabled: boolean;
  demoMode: 'none' | 'dolly_zoom' | 'parallax';
}

export interface T06PointSample {
  u: number;
  v: number;
  normY: number;
  normX: number;
  fullPxX: number;
  fullPxY: number;
  dataPxX: number;
  dataPxY: number;
  depthM: number;
  worldPos: Vec3;
  normalAi: Vec3;
  normalDepth: Vec3;
  normalAngleDiffDeg: number;
  semantic: SemanticClassInfo | null;
  object: SceneObject | null;
  affordancesActive: ReasoningMaskKey[];
}

export interface T06BoxSample {
  ymin: number;
  xmin: number;
  ymax: number;
  xmax: number;
  meanDepthM: number;
  minDepthM: number;
  maxDepthM: number;
  objects: Array<{ object: SceneObject; coverageFrac: number }>;
  affordances: Array<{ key: ReasoningMaskKey; coverageFrac: number }>;
}

export interface T17QueryResult {
  query: string;
  reasoningKey: ReasoningMaskKey | null;
  matchedObjects: SceneObject[];
  furnBitmask: number;
  propBitmask: number;
  summary: string;
}
