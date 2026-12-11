import * as THREE from 'three';
import { AudioEngine } from './audioEngine';
import { DebugOverlays } from './debugOverlays';
import { DetectiveCharacter } from './detectiveCharacter';
import { GameModeController, type AppMode, type GameActionId } from './gameMode';
import { NavMesh } from './navMesh';
import { NovelViewRenderer } from './novelViewRenderer';
import { RoomBackdrop } from './roomBackdrop';
import { RoomComposite } from './roomComposite';
import { loadSceneBundle, REASONING_LABELS, type LoadedScene } from './sceneLoader';
import { runSemanticQuery, T17_PRESETS } from './t17Query';
import type {
  BackdropMode,
  CameraRigState,
  CharacterRenderStyle,
  DoorState,
  DrawerState,
  KeyState,
  LampBaseMode,
  NavOverlayMode,
  NovelViewId,
  OcclusionMode,
  PhotoState,
  ReasoningMaskKey,
  RelightingState,
  RoomBgStateId,
  SceneObject,
  SeatingAnchor,
  SpriteInspectId,
  T06BoxSample,
  T06PointSample,
  T17QueryResult,
  ViewLayerMode,
} from './types';

function mustEl<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing required DOM element #${id}`);
  return el as T;
}

interface SandboxAPI {
  ready: boolean;
  getState: () => Record<string, unknown>;
  walkTo: (x: number, z: number) => boolean;
  sitOn: (seatId: string) => boolean;
  standUp: () => void;
  setCharacterStyle: (style: CharacterRenderStyle) => void;
  setLayer: (mode: ViewLayerMode, opacity?: number, reasoningKey?: ReasoningMaskKey) => void;
  setOcclusionMode: (mode: OcclusionMode) => void;
  setBackdropMode: (mode: BackdropMode) => void;
  setDiscontinuityCulling: (enabled: boolean) => void;
  setNavOverlay: (mode: NavOverlayMode) => void;
  setCollisionVisible: (visible: boolean) => void;
  setSeatingVisible: (visible: boolean) => void;
  setLabelsVisible: (visible: boolean) => void;
  setSelectedObjectMesh: (objectId: string | null, isolate?: boolean) => void;
  setRelighting: (partial: Partial<RelightingState>) => void;
  setCamera: (partial: Partial<CameraRigState>) => void;
  resetCamera: () => void;
  runT17Query: (query: string) => T17QueryResult;
  inspectPointUV: (u: number, v: number) => T06PointSample;
  inspectBoxUV: (u0: number, v0: number, u1: number, v1: number) => T06BoxSample;
  setGamePreview: (enabled: boolean) => void;
  // Phase 4 T13-T16 helpers
  setNovelView: (viewId: NovelViewId, showDepth?: boolean) => Promise<void>;
  setRoomBgState: (bgState: RoomBgStateId, rawInpaint?: boolean) => Promise<void>;
  setLampBaseMode: (mode: LampBaseMode) => Promise<void>;
  setDrawerState: (state: DrawerState) => Promise<void>;
  setDoorState: (state: DoorState) => Promise<void>;
  setPhotoState: (state: PhotoState) => Promise<void>;
  setKeyState: (state: KeyState) => Promise<void>;
  inspectSprite: (spriteId: SpriteInspectId | null, photoBackside?: boolean) => void;
  // Phase 5 Game Mode helpers
  setAppMode: (mode: AppMode) => void;
  wakeUp: () => void;
  getGameState: () => Record<string, unknown>;
  triggerObjectAction: (action: GameActionId) => void;
}

declare global {
  interface Window {
    __SANDBOX__?: SandboxAPI;
  }
}

async function bootstrap(): Promise<void> {
  const stageEl = mustEl<HTMLDivElement>('stage-16x9');
  const stageInnerEl = mustEl<HTMLDivElement>('stage-inner');
  const canvas = mustEl<HTMLCanvasElement>('gl-canvas');
  const labelsLayer = mustEl<HTMLDivElement>('labels-layer');
  const loadingOverlay = mustEl<HTMLDivElement>('loading-overlay');
  const loadingText = mustEl<HTMLDivElement>('loading-text');

  // Read scene ID from URL param (?scene=motel_room_408)
  const sceneId = new URLSearchParams(window.location.search).get('scene') || 'detective_office';
  const isMainGameScene = sceneId === 'detective_office';
  loadingText.textContent = `Loading ${sceneId} scene & depth maps...`;

  // Load compiled assets
  let loaded: LoadedScene;
  try {
    loaded = await loadSceneBundle(sceneId);
  } catch (err) {
    loadingText.textContent = `Load error (${sceneId}): ${err instanceof Error ? err.message : String(err)}`;
    throw err;
  }

  const navMesh = new NavMesh(loaded.navmeshData);
  const intr = loaded.scene.camera_intrinsics;

  const findGridCentroidXZ = (grid: Uint8Array): [number, number] | null => {
    let sumX = 0;
    let sumZ = 0;
    let count = 0;
    for (let r = 0; r < navMesh.height; r++) {
      const off = r * navMesh.width;
      for (let c = 0; c < navMesh.width; c++) {
        if (grid[off + c] === 1) {
          const [wx, wz] = navMesh.gridToWorld(c, r);
          sumX += wx;
          sumZ += wz;
          count++;
        }
      }
    }
    if (count === 0) return null;
    return [sumX / count, sumZ / count];
  };

  // WebGL2 Renderer
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.autoClear = false;
  renderer.setClearColor(0x06070a, 1);

  // Camera initialized to exact calibrated intrinsics & pose
  const camera = new THREE.PerspectiveCamera(intr.vfov_deg, 16 / 9, 0.08, 100.0);
  camera.position.copy(loaded.baseCamPos);
  camera.quaternion.copy(loaded.baseCamQuat);
  camera.updateProjectionMatrix();

  // Three clean render passes for T10 Depth Buffer vs Foreground Cutout vs None
  const roomScene = new THREE.Scene();
  const foregroundScene = new THREE.Scene();
  const cutoutScene = new THREE.Scene();

  const roomBackdrop = new RoomBackdrop(loaded);
  roomScene.add(roomBackdrop.group);
  cutoutScene.add(roomBackdrop.cutoutGroup);

  const novelViewRenderer = new NovelViewRenderer(loaded);
  const audioEngine = new AudioEngine();
  const roomComposite = new RoomComposite(loaded);

  // Spawn Detective on open walkable floor (dynamic for generalized T18 scenes)
  const defaultSpawnTarget: [number, number] = isMainGameScene
    ? [-0.15, -2.65]
    : findGridCentroidXZ(navMesh.visibleOnly) ??
      navMesh.data.astar_verification?.[0]?.path_xz?.[0] ?? [0.0, -2.5];
  const spawnSnap =
    navMesh.findNearestWalkable(defaultSpawnTarget[0], defaultSpawnTarget[1]) ?? {
      x: defaultSpawnTarget[0],
      z: defaultSpawnTarget[1],
    };
  const detective = new DetectiveCharacter(spawnSnap.x, spawnSnap.z, 0.22);
  detective.setSceneObjects(loaded.scene.objects);
  foregroundScene.add(detective.group);

  let characterStyle: CharacterRenderStyle = '25d_sprite';
  const segCharStyle = mustEl<HTMLDivElement>('seg-char-style');
  const syncCharStyleControls = (): void => {
    detective.setRenderStyle(characterStyle);
    segCharStyle.querySelectorAll<HTMLButtonElement>('[data-char-style]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.charStyle === characterStyle);
    });
  };
  const setCharacterStyle = (style: CharacterRenderStyle): void => {
    characterStyle = style;
    syncCharStyleControls();
  };
  const spriteLoadPromise = detective.loadSpriteAtlas('/characters/detective_25d').then((ok) => {
    if (ok) {
      characterStyle = '25d_sprite';
      syncCharStyleControls();
    } else {
      characterStyle = '3d_block';
      syncCharStyleControls();
    }
    return ok;
  });

  // Character lighting synced with T16 relighting
  const charHemiLight = new THREE.HemisphereLight(0x9fb8d8, 0x3b3128, 0.95);
  const charKeyLight = new THREE.DirectionalLight(0xffe7c2, 1.05);
  charKeyLight.position.set(1.2, 3.2, 1.5);
  const charRimLight = new THREE.DirectionalLight(0x7dd3fc, 0.45);
  charRimLight.position.set(-2.5, 2.0, -4.5);

  const defaultLight = loaded.scene.light_sources[0];
  const charLampLight = new THREE.PointLight(
    defaultLight ? defaultLight.color_hex : '#8cffb8',
    0,
    defaultLight ? defaultLight.range_m : 4.5,
    1.6
  );
  if (defaultLight) charLampLight.position.set(...defaultLight.position);

  const charFlashLight = new THREE.PointLight(0xffe9c4, 0, 4.2, 1.6);
  foregroundScene.add(charHemiLight, charKeyLight, charRimLight, charLampLight, charFlashLight);

  // Debug Overlays
  const walkToWorld = (x: number, z: number): boolean => {
    const [cx, cz] = detective.getPositionXZ();
    const path = navMesh.findPath(cx, cz, x, z);
    if (path.length === 0) return false;
    detective.walkAlongPath(path);
    return true;
  };

  const sitOnSeatById = (seatId: string): boolean => {
    const seat = loaded.scene.navigation_mesh.seating_anchors.find((s) => s.seat_id === seatId);
    if (!seat) return false;
    const [cx, cz] = detective.getPositionXZ();
    const path = navMesh.findPath(cx, cz, seat.approach_point[0], seat.approach_point[2]);
    detective.sitOnSeat(seat, path);
    return true;
  };

  const debugOverlays = new DebugOverlays(loaded, navMesh, labelsLayer, (obj: SceneObject) => {
    // Clicking an object label walks to its stand_point (or sits if seatable)
    if (obj.interaction_anchors.seat_anchors.length > 0) {
      sitOnSeatById(obj.interaction_anchors.seat_anchors[0].seat_id);
    } else {
      const [sx, , sz] = obj.interaction_anchors.stand_point;
      walkToWorld(sx, sz);
    }
  });
  foregroundScene.add(debugOverlays.group);

  // Application State
  let viewLayer: ViewLayerMode = 'rgb';
  let layerOpacity = 0.82;
  let reasoningKey: ReasoningMaskKey = 'walkable_floor';
  let backdropMode: BackdropMode = 'auto';
  let occlusionMode: OcclusionMode = 'depth_buffer';
  let discontinuityCulling = true;
  let collisionVisible = false;
  let seatingVisible = false;
  let labelsVisible = false;
  let gamePreview = false;
  let t06Enabled = false;
  let t17Result: T17QueryResult | null = null;

  // Phase 4 State (T13 Novel Views, T14 Layers, T15 Object States, T16 Lamp-OFF Base)
  let activeNovelView: NovelViewId = 'master';
  let novelViewShowDepth = false;
  let roomBgState: RoomBgStateId = 'master';
  let compareRawInpaint = false;
  let lampBaseMode: LampBaseMode = 'lamp_on';
  let drawerState: DrawerState = 'closed';
  let doorState: DoorState = 'locked';
  let photoState: PhotoState = 'on_desk';
  let keyState: KeyState = 'hidden';
  let coatRemoved = false;
  let phoneRemoved = false;
  let activeSpriteModal: SpriteInspectId | null = null;
  let spriteModalPhotoBack = false;
  let spriteModalChecker = false;
  let rgbLoadToken = 0;
  let viewSwitchToken = 0;

  const relightState: RelightingState = {
    enabled: false,
    lampEnabled: defaultLight ? defaultLight.enabled_default : true,
    lampPosition: defaultLight ? [...defaultLight.position] : [0, 1.4, -3.0],
    lampColor: defaultLight ? defaultLight.color_hex : '#8cffb8',
    lampIntensity: defaultLight ? defaultLight.intensity : 2.4,
    lampRange: defaultLight ? defaultLight.range_m : 4.5,
    flashlightEnabled: false,
    flashlightPosition: [0, 1.0, -3.0],
    flashlightColor: '#ffe9c4',
    flashlightIntensity: 2.8,
    useDepthNormals: false,
    ambient: 0.24,
  };

  const baseVfov = intr.vfov_deg;
  const cameraRig: CameraRigState = {
    dollyZ: 0,
    panX: 0,
    heightY: 0,
    vfovDeg: baseVfov,
    dollyZoomDelta: 0,
    digitalZoom: 1.0,
    digitalZoomEnabled: false,
    demoMode: 'none',
  };

  // Precomputed camera basis & desk anchor for T12 Dolly Zoom
  const deskTarget = new THREE.Vector3(...loaded.getDeskCenter());
  const baseForward = new THREE.Vector3(0, 0, -1).applyQuaternion(loaded.baseCamQuat).normalize();
  const baseRight = new THREE.Vector3(1, 0, 0).applyQuaternion(loaded.baseCamQuat).normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const baseToDesk = new THREE.Vector3().subVectors(deskTarget, loaded.baseCamPos);
  const deskBaseDist = baseToDesk.length();
  const dirToDesk = baseToDesk.clone().normalize();
  const baseTanHalfV = Math.tan(THREE.MathUtils.degToRad(baseVfov) * 0.5);

  let demoClock = 0;

  // DOM References
  const hudFps = mustEl<HTMLSpanElement>('hud-fps');
  const hudRenderer = mustEl<HTMLSpanElement>('hud-renderer');
  const hudCharState = mustEl<HTMLSpanElement>('hud-char-state');
  const sidebarFpsPill = mustEl<HTMLSpanElement>('sidebar-fps-pill');
  const telRenderer = mustEl<HTMLElement>('tel-renderer');
  const telCharState = mustEl<HTMLElement>('tel-char-state');
  const telCharPos = mustEl<HTMLElement>('tel-char-pos');
  const telNavArea = mustEl<HTMLElement>('tel-nav-area');
  const telPlaneRms = mustEl<HTMLElement>('tel-plane-rms');
  const telManual = mustEl<HTMLElement>('tel-manual');
  const btnGamePreview = mustEl<HTMLButtonElement>('btn-game-preview');

  const layerButtonsWrap = mustEl<HTMLDivElement>('layer-mode-buttons');
  const selReasoning = mustEl<HTMLSelectElement>('sel-reasoning');
  const rngLayerOpacity = mustEl<HTMLInputElement>('rng-layer-opacity');
  const valLayerOpacity = mustEl<HTMLSpanElement>('val-layer-opacity');

  const selNavOverlay = mustEl<HTMLSelectElement>('sel-nav-overlay');
  const chkCollision = mustEl<HTMLInputElement>('chk-collision');
  const chkSeating = mustEl<HTMLInputElement>('chk-seating');
  const chkLabels = mustEl<HTMLInputElement>('chk-labels');
  const selOcclusion = mustEl<HTMLSelectElement>('sel-occlusion');

  const selBackdrop = mustEl<HTMLSelectElement>('sel-backdrop');
  const chkDiscontinuity = mustEl<HTMLInputElement>('chk-discontinuity');
  const chkDigitalZoom = mustEl<HTMLInputElement>('chk-digital-zoom');
  const rngDigitalZoom = mustEl<HTMLInputElement>('rng-digital-zoom');
  const valDigitalZoom = mustEl<HTMLSpanElement>('val-digital-zoom');
  const selObjectMesh = mustEl<HTMLSelectElement>('sel-object-mesh');
  const chkIsolateObject = mustEl<HTMLInputElement>('chk-isolate-object');

  const rngDolly = mustEl<HTMLInputElement>('rng-dolly');
  const valDolly = mustEl<HTMLSpanElement>('val-dolly');
  const rngPan = mustEl<HTMLInputElement>('rng-pan');
  const valPan = mustEl<HTMLSpanElement>('val-pan');
  const rngHeight = mustEl<HTMLInputElement>('rng-height');
  const valHeight = mustEl<HTMLSpanElement>('val-height');
  const rngVfov = mustEl<HTMLInputElement>('rng-vfov');
  const valVfov = mustEl<HTMLSpanElement>('val-vfov');
  const rngDollyZoom = mustEl<HTMLInputElement>('rng-dolly-zoom');
  const valDollyZoom = mustEl<HTMLSpanElement>('val-dolly-zoom');
  const btnDemoDollyZoom = mustEl<HTMLButtonElement>('btn-demo-dolly-zoom');
  const btnDemoParallax = mustEl<HTMLButtonElement>('btn-demo-parallax');
  const btnResetCamera = mustEl<HTMLButtonElement>('btn-reset-camera');

  const chkRelight = mustEl<HTMLInputElement>('chk-relight');
  const chkLamp = mustEl<HTMLInputElement>('chk-lamp');
  const chkFlashlight = mustEl<HTMLInputElement>('chk-flashlight');
  const selLampBase = mustEl<HTMLSelectElement>('sel-lamp-base');
  const selNormalSource = mustEl<HTMLSelectElement>('sel-normal-source');
  const rngAmbient = mustEl<HTMLInputElement>('rng-ambient');
  const valAmbient = mustEl<HTMLSpanElement>('val-ambient');
  const inpLampColor = mustEl<HTMLInputElement>('inp-lamp-color');
  const rngLampIntensity = mustEl<HTMLInputElement>('rng-lamp-intensity');
  const valLampIntensity = mustEl<HTMLSpanElement>('val-lamp-intensity');
  const rngLampX = mustEl<HTMLInputElement>('rng-lamp-x');
  const valLampX = mustEl<HTMLSpanElement>('val-lamp-x');
  const rngLampY = mustEl<HTMLInputElement>('rng-lamp-y');
  const valLampY = mustEl<HTMLSpanElement>('val-lamp-y');
  const rngLampZ = mustEl<HTMLInputElement>('rng-lamp-z');
  const valLampZ = mustEl<HTMLSpanElement>('val-lamp-z');
  const btnSnapLampProp = mustEl<HTMLButtonElement>('btn-snap-lamp-prop');

  const inpT17Query = mustEl<HTMLInputElement>('inp-t17-query');
  const btnT17Run = mustEl<HTMLButtonElement>('btn-t17-run');
  const btnT17Clear = mustEl<HTMLButtonElement>('btn-t17-clear');
  const t17PresetsWrap = mustEl<HTMLDivElement>('t17-presets');
  const t17ResultEl = mustEl<HTMLDivElement>('t17-result');

  const chkT06 = mustEl<HTMLInputElement>('chk-t06');
  const t06Readout = mustEl<HTMLDivElement>('t06-readout');
  const t06PointReticle = mustEl<HTMLDivElement>('t06-point-reticle');
  const t06BoxRect = mustEl<HTMLDivElement>('t06-box-rect');

  // Phase 4 DOM References
  const dissolveCurtain = mustEl<HTMLDivElement>('dissolve-curtain');
  const novelViewHud = mustEl<HTMLDivElement>('novel-view-hud');
  const novelViewTitle = mustEl<HTMLSpanElement>('novel-view-title');
  const novelViewMeta = mustEl<HTMLSpanElement>('novel-view-meta');
  const btnReturnOffice = mustEl<HTMLButtonElement>('btn-return-office');
  const btnNovelDepthToggle = mustEl<HTMLButtonElement>('btn-novel-depth-toggle');
  const underDeskKeyHotspot = mustEl<HTMLDivElement>('under-desk-key-hotspot');
  const btnTakeHiddenKey = mustEl<HTMLButtonElement>('btn-take-hidden-key');
  const keyAcquiredBadge = mustEl<HTMLDivElement>('key-acquired-badge');
  const btnInspectAcquiredKey = mustEl<HTMLButtonElement>('btn-inspect-acquired-key');

  const spriteModal = mustEl<HTMLDivElement>('sprite-modal');
  const spriteModalTitle = mustEl<HTMLHeadingElement>('sprite-modal-title');
  const spriteModalSubtitle = mustEl<HTMLParagraphElement>('sprite-modal-subtitle');
  const spriteStage = mustEl<HTMLDivElement>('sprite-stage');
  const spriteModalImg = mustEl<HTMLImageElement>('sprite-modal-img');
  const spriteModalMetrics = mustEl<HTMLDivElement>('sprite-modal-metrics');
  const btnSpriteClose = mustEl<HTMLButtonElement>('btn-sprite-close');
  const btnSpriteBgToggle = mustEl<HTMLButtonElement>('btn-sprite-bg-toggle');
  const btnSpriteCoatToggle = mustEl<HTMLButtonElement>('btn-sprite-coat-toggle');
  const btnSpriteCoatPockets = mustEl<HTMLButtonElement>('btn-sprite-coat-pockets');
  const btnSpriteFlip = mustEl<HTMLButtonElement>('btn-sprite-flip');

  const novelViewButtonsWrap = mustEl<HTMLDivElement>('novel-view-buttons');
  const chkNovelDepth = mustEl<HTMLInputElement>('chk-novel-depth');
  const roomBgButtonsWrap = mustEl<HTMLDivElement>('room-bg-buttons');
  const chkRawInpaint = mustEl<HTMLInputElement>('chk-raw-inpaint');
  const inpaintDriftReadout = mustEl<HTMLDivElement>('inpaint-drift-readout');
  const segDrawer = mustEl<HTMLDivElement>('seg-drawer');
  const btnPeekDrawer = mustEl<HTMLButtonElement>('btn-peek-drawer');
  const segDoor = mustEl<HTMLDivElement>('seg-door');
  const segPhoto = mustEl<HTMLDivElement>('seg-photo');
  const segKey = mustEl<HTMLDivElement>('seg-key');

  // Populate static telemetry & Scene Switcher from loaded scene.json
  const sidebarSubtitle = mustEl<HTMLParagraphElement>('sidebar-subtitle');
  sidebarSubtitle.textContent = `${loaded.scene.scene_id} • ${intr.depth_convention} • ${intr.vfov_deg.toFixed(1)}° vFOV`;

  const selActiveScene = mustEl<HTMLSelectElement>('sel-active-scene');
  if (!Array.from(selActiveScene.options).some((o) => o.value === sceneId)) {
    const customOpt = document.createElement('option');
    customOpt.value = sceneId;
    customOpt.textContent = `${sceneId} (Custom Scene)`;
    selActiveScene.appendChild(customOpt);
  }
  selActiveScene.value = sceneId;
  selActiveScene.addEventListener('change', () => {
    const next = selActiveScene.value;
    const url = new URL(window.location.href);
    if (next === 'detective_office') {
      url.searchParams.delete('scene');
    } else {
      url.searchParams.set('scene', next);
    }
    window.location.assign(url.toString());
  });

  // Dynamically populate NavMesh overlay option labels from navMesh.data.stats
  const navStats = navMesh.data.stats;
  const visArea = navStats.visible_only_navmesh_area_m2 ?? navStats.active_navmesh_area_m2;
  const infArea = navStats.inferred_occluded_area_m2 ?? 0;
  const navOptionLabels: Record<string, string> = {
    active: `Active + Inferred Corridor (${navStats.active_navmesh_area_m2.toFixed(2)} m²)`,
    inferred: `Visible (${visArea.toFixed(2)} m²) + Inferred (${infArea.toFixed(2)} m²)`,
    visible_only: `Visible Floor Only (${visArea.toFixed(2)} m²)`,
    raw: `Raw Walkable (${navStats.raw_walkable_area_m2.toFixed(2)} m²)`,
    semantic: `Semantic Floor (${navStats.semantic_floor_area_m2.toFixed(2)} m²)`,
  };
  for (const opt of Array.from(selNavOverlay.options)) {
    if (navOptionLabels[opt.value]) {
      opt.textContent = navOptionLabels[opt.value];
    }
  }

  // Handle Phase 4 Novel Views / Object States accordion cleanly on T18 scenes
  const hasPhase4Assets =
    isMainGameScene &&
    (loaded.scene.linked_views.length > 0 || Boolean(loaded.scene.room_states));
  const detailsPhase4 = mustEl<HTMLDetailsElement>('details-phase4');
  const phase4Note = mustEl<HTMLDivElement>('phase4-generalization-note');
  const phase4ControlsWrap = mustEl<HTMLDivElement>('phase4-controls-wrap');
  if (!hasPhase4Assets) {
    phase4Note.classList.remove('hidden');
    phase4ControlsWrap.classList.add('hidden');
    detailsPhase4.open = false;
  }
  if (!loaded.scene.room_states?.lamp_off) {
    const lampOffOpt = selLampBase.querySelector<HTMLOptionElement>('option[value="lamp_off"]');
    if (lampOffOpt) lampOffOpt.disabled = true;
  }

  // Ensure lamp position sliders span loaded light coordinates safely
  const expandRange = (input: HTMLInputElement, val: number, pad = 0.8): void => {
    if (val < parseFloat(input.min)) input.min = (val - pad).toFixed(2);
    if (val > parseFloat(input.max)) input.max = (val + pad).toFixed(2);
  };
  expandRange(rngLampX, relightState.lampPosition[0]);
  expandRange(rngLampY, relightState.lampPosition[1]);
  expandRange(rngLampZ, relightState.lampPosition[2]);

  telNavArea.textContent = `${navStats.active_navmesh_area_m2.toFixed(2)} m²`;
  const cal = loaded.scene.extraction_metadata?.calibration_summary;
  if (cal) {
    telPlaneRms.textContent = `${(cal.selected_plane_rms_m * 1000).toFixed(1)} mm`;
  }
  const manualCount = loaded.scene.objects.filter((o) => o.manually_corrected).length;
  const autoCount = loaded.scene.objects.length - manualCount;
  telManual.textContent = `${autoCount} Auto / ${manualCount} Edit`;

  // Populate individual 3D Object Submesh selector
  for (const obj of loaded.scene.objects) {
    const opt = document.createElement('option');
    opt.value = obj.object_id;
    opt.textContent = `${obj.object_id} — ${obj.display_name}`;
    selObjectMesh.appendChild(opt);
  }

  // Sync UI Helpers
  const syncLayerControls = (): void => {
    roomBackdrop.setViewLayer(viewLayer, layerOpacity, reasoningKey);
    layerButtonsWrap.querySelectorAll<HTMLButtonElement>('button[data-layer]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.layer === viewLayer);
    });
    selReasoning.value = reasoningKey;
    rngLayerOpacity.value = String(layerOpacity);
    valLayerOpacity.textContent = `${Math.round(layerOpacity * 100)}%`;
  };

  const syncRelightingControls = (): void => {
    roomBackdrop.setRelighting(relightState);
    detective.setRelighting(relightState);
    chkRelight.checked = relightState.enabled;
    chkLamp.checked = relightState.lampEnabled;
    chkFlashlight.checked = relightState.flashlightEnabled;
    selNormalSource.value = relightState.useDepthNormals ? 'depth' : 'ai';

    rngAmbient.value = String(relightState.ambient);
    valAmbient.textContent = relightState.ambient.toFixed(2);
    inpLampColor.value = relightState.lampColor;
    rngLampIntensity.value = String(relightState.lampIntensity);
    valLampIntensity.textContent = relightState.lampIntensity.toFixed(2);

    rngLampX.value = String(relightState.lampPosition[0]);
    valLampX.textContent = `${relightState.lampPosition[0].toFixed(2)} m`;
    rngLampY.value = String(relightState.lampPosition[1]);
    valLampY.textContent = `${relightState.lampPosition[1].toFixed(2)} m`;
    rngLampZ.value = String(relightState.lampPosition[2]);
    valLampZ.textContent = `${relightState.lampPosition[2].toFixed(2)} m`;

    // Sync character lighting to match T16 room relighting
    if (relightState.enabled) {
      charHemiLight.intensity = 0.28 + relightState.ambient * 1.1;
      charKeyLight.intensity = 0.15 + relightState.ambient * 0.4;
      charRimLight.intensity = 0.18;
      charLampLight.color.set(relightState.lampColor);
      charLampLight.position.set(...relightState.lampPosition);
      charLampLight.intensity = relightState.lampEnabled ? relightState.lampIntensity * 2.2 : 0;
      charFlashLight.position.set(...relightState.flashlightPosition);
      charFlashLight.intensity = relightState.flashlightEnabled ? relightState.flashlightIntensity * 2.0 : 0;
    } else {
      charHemiLight.intensity = 0.95;
      charKeyLight.intensity = 1.05;
      charRimLight.intensity = 0.45;
      charLampLight.intensity = 0;
      charFlashLight.intensity = 0;
    }

    debugOverlays.setLightGizmos(
      relightState.enabled && relightState.lampEnabled,
      relightState.lampPosition,
      relightState.lampColor,
      relightState.enabled && relightState.flashlightEnabled,
      relightState.flashlightPosition
    );
  };

  const syncCameraControls = (): void => {
    rngDolly.value = String(cameraRig.dollyZ);
    valDolly.textContent = `${cameraRig.dollyZ.toFixed(2)} m`;
    rngPan.value = String(cameraRig.panX);
    valPan.textContent = `${cameraRig.panX.toFixed(2)} m`;
    rngHeight.value = String(cameraRig.heightY);
    valHeight.textContent = `${cameraRig.heightY.toFixed(2)} m`;
    rngVfov.value = String(cameraRig.vfovDeg);
    valVfov.textContent = `${cameraRig.vfovDeg.toFixed(1)}°`;
    rngDollyZoom.value = String(cameraRig.dollyZoomDelta);
    valDollyZoom.textContent = `${cameraRig.dollyZoomDelta.toFixed(2)} m`;

    chkDigitalZoom.checked = cameraRig.digitalZoomEnabled;
    rngDigitalZoom.value = String(cameraRig.digitalZoom);
    valDigitalZoom.textContent = `${cameraRig.digitalZoom.toFixed(2)}×`;

    const scale = cameraRig.digitalZoomEnabled ? cameraRig.digitalZoom : 1.0;
    stageInnerEl.style.transform = scale > 1.001 ? `scale(${scale.toFixed(3)})` : 'none';

    btnDemoDollyZoom.classList.toggle('active-demo', cameraRig.demoMode === 'dolly_zoom');
    btnDemoDollyZoom.textContent = cameraRig.demoMode === 'dolly_zoom' ? '■ Stop Dolly Zoom' : '▶ Dolly Zoom Demo';
    btnDemoParallax.classList.toggle('active-demo', cameraRig.demoMode === 'parallax');
    btnDemoParallax.textContent = cameraRig.demoMode === 'parallax' ? '■ Stop Parallax' : '▶ Parallax Sweep';
  };

  const applyCameraRig = (): boolean => {
    // Compute effective FOV from manual slider OR Dolly Zoom desk-size-preserving formula
    let effectiveVfov = cameraRig.vfovDeg;
    if (Math.abs(cameraRig.dollyZoomDelta) > 1e-4) {
      const dist = Math.max(1.2, deskBaseDist - cameraRig.dollyZoomDelta);
      effectiveVfov = THREE.MathUtils.clamp(
        THREE.MathUtils.radToDeg(2.0 * Math.atan(baseTanHalfV * (deskBaseDist / dist))),
        22,
        92
      );
      cameraRig.vfovDeg = effectiveVfov;
      rngVfov.value = effectiveVfov.toFixed(1);
      valVfov.textContent = `${effectiveVfov.toFixed(1)}°`;
    }

    camera.position
      .copy(loaded.baseCamPos)
      .addScaledVector(dirToDesk, cameraRig.dollyZoomDelta)
      .addScaledVector(baseForward, cameraRig.dollyZ)
      .addScaledVector(baseRight, cameraRig.panX)
      .addScaledVector(worldUp, cameraRig.heightY);

    camera.quaternion.copy(loaded.baseCamQuat);
    if (Math.abs(camera.fov - effectiveVfov) > 1e-4) {
      camera.fov = effectiveVfov;
      camera.updateProjectionMatrix();
    }

    const isBasePose =
      Math.abs(cameraRig.dollyZ) < 1e-4 &&
      Math.abs(cameraRig.panX) < 1e-4 &&
      Math.abs(cameraRig.heightY) < 1e-4 &&
      Math.abs(cameraRig.dollyZoomDelta) < 1e-4 &&
      Math.abs(effectiveVfov - baseVfov) < 0.05;

    return isBasePose;
  };

  const resetCamera = (): void => {
    cameraRig.dollyZ = 0;
    cameraRig.panX = 0;
    cameraRig.heightY = 0;
    cameraRig.vfovDeg = baseVfov;
    cameraRig.dollyZoomDelta = 0;
    cameraRig.digitalZoom = 1.0;
    cameraRig.digitalZoomEnabled = false;
    cameraRig.demoMode = 'none';
    syncCameraControls();
  };

  const setGamePreview = (enabled: boolean): void => {
    gamePreview = enabled;
    document.body.classList.toggle('game-preview', enabled);
    btnGamePreview.textContent = enabled ? 'Show Debug UI [H]' : 'Hide Debug UI [H]';
    updateCanvasSize();
  };

  const applyT17Query = (queryText: string): T17QueryResult => {
    const res = runSemanticQuery(loaded, queryText);
    t17Result = res.query ? res : null;
    inpT17Query.value = res.query;
    roomBackdrop.setT17Highlight(t17Result);
    debugOverlays.setHighlightedObjects(t17Result ? t17Result.matchedObjects.map((o) => o.object_id) : []);

    if (!t17Result) {
      t17ResultEl.textContent = 'No semantic query active.';
      return res;
    }

    t17ResultEl.innerHTML = '';
    const header = document.createElement('div');
    header.textContent = res.summary;
    header.style.color = '#4ee69a';
    header.style.marginBottom = '4px';
    t17ResultEl.appendChild(header);

    if (res.matchedObjects.length === 0) {
      const empty = document.createElement('div');
      empty.textContent = res.reasoningKey
        ? 'Reasoning mask highlighted on viewport.'
        : 'No matching objects or affordances found.';
      t17ResultEl.appendChild(empty);
    } else {
      for (const obj of res.matchedObjects) {
        const chip = document.createElement('button');
        chip.className = 't17-obj-chip';
        chip.textContent = `${obj.object_id}: ${obj.display_name}`;
        chip.title = `Walk to ${obj.display_name}`;
        chip.addEventListener('click', () => {
          const [sx, , sz] = obj.interaction_anchors.stand_point;
          walkToWorld(sx, sz);
        });
        t17ResultEl.appendChild(chip);
      }
    }
    return res;
  };

  const renderT06Point = (sample: T06PointSample): void => {
    t06BoxRect.classList.add('hidden');
    t06PointReticle.classList.remove('hidden');
    t06PointReticle.style.left = `${(sample.u * 100).toFixed(2)}%`;
    t06PointReticle.style.top = `${(sample.v * 100).toFixed(2)}%`;

    const affList =
      sample.affordancesActive.length > 0
        ? sample.affordancesActive.map((k) => REASONING_LABELS[k]).join(', ')
        : 'None';

    t06Readout.textContent = [
      `POINT [y, x] (0..1000): [${sample.normY}, ${sample.normX}]`,
      `Pixel: (${sample.fullPxX}, ${sample.fullPxY}) full | (${sample.dataPxX}, ${sample.dataPxY}) data`,
      `Depth: ${sample.depthM.toFixed(3)} m`,
      `World XYZ: (${sample.worldPos[0].toFixed(2)}, ${sample.worldPos[1].toFixed(2)}, ${sample.worldPos[2].toFixed(2)}) m`,
      `AI Normal:    (${sample.normalAi.map((n) => n.toFixed(2)).join(', ')})`,
      `Depth Normal: (${sample.normalDepth.map((n) => n.toFixed(2)).join(', ')})  Δ=${sample.normalAngleDiffDeg.toFixed(1)}°`,
      `Semantic: ${sample.semantic ? `#${sample.semantic.id} ${sample.semantic.label}` : 'Background'}`,
      `Object:   ${sample.object ? `${sample.object.object_id} — ${sample.object.display_name}` : 'None'}`,
      `Affordances: ${affList}`,
    ].join('\n');
  };

  const renderT06Box = (box: T06BoxSample, u0: number, v0: number, u1: number, v1: number): void => {
    t06PointReticle.classList.add('hidden');
    t06BoxRect.classList.remove('hidden');
    const left = Math.min(u0, u1) * 100;
    const top = Math.min(v0, v1) * 100;
    const width = Math.abs(u1 - u0) * 100;
    const height = Math.abs(v1 - v0) * 100;
    t06BoxRect.style.left = `${left.toFixed(2)}%`;
    t06BoxRect.style.top = `${top.toFixed(2)}%`;
    t06BoxRect.style.width = `${width.toFixed(2)}%`;
    t06BoxRect.style.height = `${height.toFixed(2)}%`;

    const objLines =
      box.objects.length > 0
        ? box.objects
            .slice(0, 6)
            .map((o) => `  • ${o.object.object_id} ${o.object.display_name} (${(o.coverageFrac * 100).toFixed(0)}%)`)
            .join('\n')
        : '  (none)';

    const affLines =
      box.affordances.length > 0
        ? box.affordances.map((a) => `${a.key} ${(a.coverageFrac * 100).toFixed(0)}%`).join(', ')
        : 'None';

    t06Readout.textContent = [
      `BOX [ymin, xmin, ymax, xmax] (0..1000):`,
      `  [${box.ymin}, ${box.xmin}, ${box.ymax}, ${box.xmax}]`,
      `Depth: min ${box.minDepthM.toFixed(2)}m | mean ${box.meanDepthM.toFixed(2)}m | max ${box.maxDepthM.toFixed(2)}m`,
      `Objects in Box:\n${objLines}`,
      `Affordances: ${affLines}`,
    ].join('\n');
  };

  // =========================================================================
  // Phase 4: T13 Novel Views, T14 Layers/Inpainting, T15 States, T16 Lamp-OFF
  // =========================================================================
  const delayMs = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

  const syncPhase4Controls = (): void => {
    novelViewButtonsWrap.querySelectorAll<HTMLButtonElement>('button[data-view]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === activeNovelView);
    });
    chkNovelDepth.checked = novelViewShowDepth;
    btnNovelDepthToggle.textContent = novelViewShowDepth ? 'Depth Map: ON' : 'Depth Map: OFF';

    roomBgButtonsWrap.querySelectorAll<HTMLButtonElement>('button[data-bg]').forEach((btn) => {
      btn.classList.toggle('active', lampBaseMode === 'lamp_on' && btn.dataset.bg === roomBgState);
    });
    chkRawInpaint.checked = compareRawInpaint;
    selLampBase.value = lampBaseMode;

    segDrawer.querySelectorAll<HTMLButtonElement>('button[data-drawer]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.drawer === drawerState);
    });
    segDoor.querySelectorAll<HTMLButtonElement>('button[data-door]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.door === doorState);
    });
    segPhoto.querySelectorAll<HTMLButtonElement>('button[data-photo]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.photo === photoState);
    });
    segKey.querySelectorAll<HTMLButtonElement>('button[data-key]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.key === keyState);
    });

    // Under-desk hotspot state
    const inUnderDesk = activeNovelView === 'view_under_desk';
    underDeskKeyHotspot.classList.toggle('hidden', !inUnderDesk);
    btnTakeHiddenKey.classList.toggle('hidden', keyState === 'acquired');
    keyAcquiredBadge.classList.toggle('hidden', keyState !== 'acquired');
  };

  const applyRoomBaseRgb = async (): Promise<void> => {
    const token = ++rgbLoadToken;
    const states = loaded.scene.room_states;
    const layers = loaded.scene.decomposed_layers ?? [];

    // Raw AI Inpaint comparison mode (Sandbox A/B testing only)
    if (compareRawInpaint) {
      let rawPath: string | null = null;
      let statusText = 'Active BG: Master Original (0.00 MAE)';
      if (roomBgState === 'no_photo' || roomBgState === 'no_coat' || roomBgState === 'no_phone') {
        const layerId = roomBgState.replace('no_', '') as 'photo' | 'coat' | 'phone';
        const layer = layers.find((l) => l.layer_id === layerId);
        if (layer) {
          rawPath = layer.bg_removed_raw_web;
          const d = layer.raw_inpaint_drift;
          statusText = `${layer.title} Removed (RAW AI) • BG MAE ${d.bg_mae_255.toFixed(2)} | ${d.bg_psnr_db.toFixed(1)} dB`;
        }
      } else if (roomBgState === 'drawer_open' && states?.drawer_open) {
        rawPath = states.drawer_open.raw_web;
        const d = states.drawer_open.drift;
        statusText = `Drawer Open (RAW AI) • BG MAE ${d.bg_mae_255.toFixed(2)} | ${d.bg_psnr_db.toFixed(1)} dB`;
      } else if (roomBgState === 'door_open' && states?.door_open) {
        rawPath = states.door_open.raw_web;
        const d = states.door_open.drift;
        statusText = `Door Open (RAW AI) • BG MAE ${d.bg_mae_255.toFixed(2)} | ${d.bg_psnr_db.toFixed(1)} dB`;
      }
      inpaintDriftReadout.textContent = statusText;
      if (rawPath) {
        const tex = await loaded.loadWebTexture(rawPath, { nearest: false, srgb: true });
        if (token !== rgbLoadToken) return;
        roomBackdrop.setBaseRgbTexture(tex);
        return;
      }
    }

    // Multi-State Visual Compositor (Lamp-OFF + Photo + Coat + Phone + Drawer + Door coexist cleanly!)
    const flags = {
      lampOn: lampBaseMode === 'lamp_on',
      photoRemoved: photoState !== 'on_desk' || roomBgState === 'no_photo',
      coatRemoved: coatRemoved || roomBgState === 'no_coat',
      phoneRemoved: phoneRemoved || roomBgState === 'no_phone',
      drawerOpen: drawerState === 'open' || roomBgState === 'drawer_open',
      doorOpen: doorState === 'open' || roomBgState === 'door_open',
    };

    const activeNames: string[] = [];
    if (!flags.lampOn) activeNames.push('Lamp-OFF');
    if (flags.photoRemoved) activeNames.push('No Photo');
    if (flags.coatRemoved) activeNames.push('No Coat');
    if (flags.phoneRemoved) activeNames.push('No Phone');
    if (flags.drawerOpen) activeNames.push('Drawer Open');
    if (flags.doorOpen) activeNames.push('Door Open');

    inpaintDriftReadout.textContent =
      activeNames.length > 0
        ? `Composited: ${activeNames.join(' + ')} (ROI-Feathered)`
        : 'Active BG: Master Original (0.00 MAE)';

    const compTex = await roomComposite.compose(flags);
    if (token !== rgbLoadToken) return;
    roomBackdrop.setBaseRgbTexture(compTex);
  };

  const openSpriteModal = (spriteId: SpriteInspectId | null, photoBackside = false): void => {
    activeSpriteModal = spriteId;
    if (!spriteId) {
      spriteModal.classList.add('hidden');
      return;
    }

    spriteModalPhotoBack = spriteId === 'photo' ? photoBackside : false;
    const layers = loaded.scene.decomposed_layers ?? [];
    const states = loaded.scene.room_states;

    let imgRel = '';
    let title = '';
    let subtitle = '';
    let metricsText = '';

    btnSpriteCoatToggle.classList.add('hidden');
    btnSpriteCoatPockets.classList.add('hidden');

    if (spriteId === 'photo') {
      const layer = layers.find((l) => l.layer_id === 'photo');
      if (spriteModalPhotoBack && states?.photo_backside) {
        imgRel = states.photo_backside.web;
        title = 'Photograph';
        subtitle = 'states/state_photo_backside.png • True RGBA';
        const a = states.photo_backside.alpha;
        metricsText = `${a.size[0]}×${a.size[1]} RGBA • Opaque ${a.opaque_pct.toFixed(1)}% • Transp ${a.transparent_pct.toFixed(1)}%`;
      } else if (layer) {
        imgRel = layer.sprite_web;
        title = 'Photograph';
        subtitle = `${layer.sprite_web} • True RGBA`;
        const a = layer.alpha_metrics;
        metricsText = `${a.size[0]}×${a.size[1]} RGBA • Opaque ${a.opaque_pct.toFixed(1)}% • Transp ${a.transparent_pct.toFixed(1)}%`;
      }
      btnSpriteFlip.classList.remove('hidden');
      btnSpriteFlip.textContent = spriteModalPhotoBack ? '↻ Flip Front' : '↻ Flip Back';
    } else if (spriteId === 'coat' || spriteId === 'phone') {
      const layer = layers.find((l) => l.layer_id === spriteId);
      if (layer) {
        imgRel = layer.sprite_web;
        title = spriteId === 'coat' ? 'Trench Coat' : 'Rotary Telephone';
        subtitle = `${layer.sprite_web} • True RGBA`;
        const a = layer.alpha_metrics;
        metricsText = `${a.size[0]}×${a.size[1]} RGBA • Opaque ${a.opaque_pct.toFixed(1)}% • Transp ${a.transparent_pct.toFixed(1)}%`;
      }
      btnSpriteFlip.classList.add('hidden');
      if (spriteId === 'coat') {
        btnSpriteCoatToggle.classList.remove('hidden');
        btnSpriteCoatToggle.textContent = coatRemoved ? 'Hang Back' : 'Check Coat';
        btnSpriteCoatPockets.classList.remove('hidden');
      }
    } else if (spriteId === 'key' && states?.key) {
      imgRel = states.key.sprite_web;
      title = 'Brass Key';
      subtitle = `${states.key.sprite_web} • True RGBA`;
      const a = states.key.alpha;
      metricsText = `${a.size[0]}×${a.size[1]} RGBA • Opaque ${a.opaque_pct.toFixed(1)}% • Transp ${a.transparent_pct.toFixed(1)}%`;
      btnSpriteFlip.classList.add('hidden');
    } else if (spriteId === 'coat_tag') {
      imgRel = loaded.scene.clue_assets?.coat_tag?.web ?? 'clues/clue_coat_tag.png';
      title = 'Spare Coat · A. Vance';
      subtitle = `${imgRel} • True RGBA`;
      metricsText = '1152×864 RGBA • Business Card & Dry-Cleaning Tag';
      btnSpriteFlip.classList.add('hidden');
    }

    if (!imgRel) return;
    spriteModalTitle.textContent = title;
    spriteModalSubtitle.textContent = subtitle;
    spriteModalMetrics.textContent = metricsText;
    spriteModalImg.src = loaded.resolveAssetUrl(imgRel);
    spriteStage.classList.toggle('checker-bg', spriteModalChecker);
    spriteStage.classList.toggle('dark-bg', !spriteModalChecker);
    btnSpriteBgToggle.textContent = spriteModalChecker ? 'BG: Alpha Checker' : 'BG: Noir Dark';
    spriteModal.classList.remove('hidden');
  };

  const switchNovelView = async (viewId: NovelViewId, showDepth?: boolean): Promise<void> => {
    if (showDepth !== undefined) {
      novelViewShowDepth = showDepth;
      novelViewRenderer.setShowDepthVis(showDepth);
    }
    if (viewId === activeNovelView) {
      syncPhase4Controls();
      return;
    }

    const token = ++viewSwitchToken;
    dissolveCurtain.classList.add('active');

    await Promise.all([delayMs(160), novelViewRenderer.activateView(viewId, keyState, photoState !== 'on_desk')]);
    if (token !== viewSwitchToken) return;

    activeNovelView = viewId;
    const isNovel = viewId !== 'master';
    novelViewHud.classList.toggle('hidden', !isNovel);
    labelsLayer.style.visibility = isNovel ? 'hidden' : 'visible';
    if (isNovel) {
      t06PointReticle.classList.add('hidden');
      t06BoxRect.classList.add('hidden');
      const meta = novelViewRenderer.getLinkedViewMeta(viewId);
      if (meta) {
        novelViewTitle.textContent = meta.title;
        const inliers = meta.feature_alignment?.ransac_inliers ?? 0;
        const med = meta.depth_stats_m?.median ?? 0;
        novelViewMeta.textContent = `2.5D Depth Parallax • ${meta.transition_mode} • ${inliers} RANSAC inliers • med ${med.toFixed(2)}m`;
      }
    }

    syncPhase4Controls();
    gameMode.syncDiegeticUI();
    requestAnimationFrame(() => {
      if (token === viewSwitchToken) {
        dissolveCurtain.classList.remove('active');
      }
    });
  };

  const setRoomBgState = async (bg: RoomBgStateId, rawInpaint?: boolean): Promise<void> => {
    if (rawInpaint !== undefined) compareRawInpaint = rawInpaint;
    roomBgState = bg;
    if (bg === 'master') {
      lampBaseMode = 'lamp_on';
      coatRemoved = false;
      phoneRemoved = false;
      drawerState = 'closed';
      doorState = 'locked';
      photoState = 'on_desk';
    } else {
      if (bg === 'no_coat') coatRemoved = true;
      if (bg === 'no_phone') phoneRemoved = true;
      if (bg === 'drawer_open') drawerState = 'open';
      if (bg === 'door_open') doorState = 'open';
      if (bg === 'no_photo' && photoState === 'on_desk') photoState = 'in_hand_front';
    }
    syncPhase4Controls();
    await Promise.all([
      applyRoomBaseRgb(),
      novelViewRenderer.refreshDeskSeatedPhotoTexture(photoState !== 'on_desk'),
    ]);
  };

  const setLampBaseMode = async (mode: LampBaseMode): Promise<void> => {
    lampBaseMode = mode;
    syncPhase4Controls();
    await applyRoomBaseRgb();
  };

  const setDrawerState = async (state: DrawerState): Promise<void> => {
    drawerState = state;
    if (state === 'open') {
      roomBgState = 'drawer_open';
    } else if (roomBgState === 'drawer_open') {
      roomBgState = 'master';
    }
    syncPhase4Controls();
    await applyRoomBaseRgb();
  };

  const setDoorState = async (state: DoorState): Promise<void> => {
    doorState = state;
    if (state === 'open') {
      roomBgState = 'door_open';
    } else if (roomBgState === 'door_open') {
      roomBgState = 'master';
    }
    syncPhase4Controls();
    await applyRoomBaseRgb();
  };

  const setPhotoState = async (state: PhotoState): Promise<void> => {
    photoState = state;
    if (state === 'on_desk') {
      if (roomBgState === 'no_photo') roomBgState = 'master';
      if (activeSpriteModal === 'photo') openSpriteModal(null);
    } else {
      roomBgState = 'no_photo';
      openSpriteModal('photo', state === 'in_hand_back');
    }
    syncPhase4Controls();
    await Promise.all([
      applyRoomBaseRgb(),
      novelViewRenderer.refreshDeskSeatedPhotoTexture(state !== 'on_desk'),
    ]);
  };

  const setKeyState = async (state: KeyState): Promise<void> => {
    keyState = state;
    syncPhase4Controls();
    await novelViewRenderer.refreshUnderDeskKeyTexture(keyState);
  };

  // Phase 5: Initialize Environmental Storytelling Game Mode Controller
  const gameMode = new GameModeController(
    loaded,
    navMesh,
    detective,
    audioEngine,
    roomComposite,
    {
      getActiveView: () => activeNovelView,
      getNovelViewRgbImage: () => novelViewRenderer.getActiveRgbImage(),
      switchNovelView: (v) => switchNovelView(v),
      getRoomState: () => ({
        lampOn: lampBaseMode === 'lamp_on',
        photoTaken: photoState !== 'on_desk',
        coatTaken: coatRemoved,
        phoneTaken: phoneRemoved,
        drawerOpen: drawerState === 'open',
        doorOpen: doorState === 'open',
        keyAcquired: keyState === 'acquired',
      }),
      toggleLamp: async () => {
        const nextOn = lampBaseMode !== 'lamp_on';
        lampBaseMode = nextOn ? 'lamp_on' : 'lamp_off';
        // Pair with subtle T16 real-time relighting when lamp is switched off
        relightState.enabled = !nextOn;
        relightState.lampEnabled = false;
        relightState.ambient = 0.56;
        syncRelightingControls();
        syncPhase4Controls();
        await applyRoomBaseRgb();
      },
      takePhotoAndInspect: async (backside = false) => {
        await setPhotoState(backside ? 'in_hand_back' : 'in_hand_front');
        gameMode.syncDiegeticUI();
      },
      openDrawerAndPeek: async () => {
        await setDrawerState('open');
        await switchNovelView('view_open_drawer');
      },
      acquireKey: async () => {
        await setKeyState('acquired');
        gameMode.syncDiegeticUI();
      },
      toggleCoatTaken: async () => {
        coatRemoved = !coatRemoved;
        if (!coatRemoved && roomBgState === 'no_coat') roomBgState = 'master';
        syncPhase4Controls();
        await applyRoomBaseRgb();
      },
      openDoorVisual: async () => {
        await setDoorState('open');
      },
      openSpriteModal,
      resetAllRoomStates: async () => {
        compareRawInpaint = false;
        lampBaseMode = 'lamp_on';
        roomBgState = 'master';
        coatRemoved = false;
        phoneRemoved = false;
        drawerState = 'closed';
        doorState = 'locked';
        photoState = 'on_desk';
        keyState = 'hidden';
        relightState.enabled = false;
        relightState.lampEnabled = true;
        relightState.ambient = 0.24;
        syncRelightingControls();
        syncPhase4Controls();
        await applyRoomBaseRgb();
        await novelViewRenderer.refreshUnderDeskKeyTexture('hidden');
        await novelViewRenderer.refreshDeskSeatedPhotoTexture(false);
      },
      onModeChanged: (mode) => {
        if (mode === 'game') {
          // Ensure clean visual game state (RGB layer, no debug overlays, base camera)
          resetCamera();
          viewLayer = 'rgb';
          syncLayerControls();
          debugOverlays.setNavOverlayMode('off');
          debugOverlays.setCollisionVisible(false);
          debugOverlays.setSeatingVisible(false);
          debugOverlays.setLabelsVisible(false);
          debugOverlays.setHoverCursor(null);
          debugOverlays.setPath([]);
          t06Enabled = false;
          chkT06.checked = false;
          document.body.classList.remove('t06-active');
          t06PointReticle.classList.add('hidden');
          t06BoxRect.classList.add('hidden');
          applyT17Query('');
        } else {
          // Sync sandbox toggles when entering Technical Sandbox
          selNavOverlay.value = debugOverlays.getNavOverlayMode();
          chkCollision.checked = collisionVisible;
          chkSeating.checked = seatingVisible;
          chkLabels.checked = labelsVisible;
        }
        requestAnimationFrame(() => updateCanvasSize());
      },
    }
  );

  // For non-detective_office T18 scenes, land in clean full-viewport Game Preview (2.5D playable, debug UI hidden by default)
  if (!isMainGameScene) {
    gameMode.setAppMode('sandbox');
    detective.teleport(spawnSnap.x, spawnSnap.z, 0.22);
    const btnModeSwitch = document.getElementById('btn-mode-switch');
    if (btnModeSwitch) btnModeSwitch.classList.add('hidden');
  }

  // Wire Sidebar Event Listeners
  btnGamePreview.addEventListener('click', () => setGamePreview(!gamePreview));
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
      return;
    }
    if (e.key === 'Tab') {
      e.preventDefault();
      if (!isMainGameScene) {
        setGamePreview(!gamePreview);
      } else {
        gameMode.setAppMode(gameMode.getAppMode() === 'game' ? 'sandbox' : 'game');
      }
    } else if (e.key === 'h' || e.key === 'H') {
      if (gameMode.getAppMode() === 'game') {
        gameMode.setAppMode('sandbox');
      } else {
        setGamePreview(!gamePreview);
      }
    } else if (e.key === 'Escape') {
      if (gameMode.isCloseupOpen()) {
        gameMode.closeCloseup();
      } else if (activeSpriteModal) {
        openSpriteModal(null);
      } else if (activeNovelView !== 'master') {
        void switchNovelView('master');
      }
    }
  });

  // Phase 4 UI Event Listeners
  novelViewButtonsWrap.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-view]');
    if (!btn || !btn.dataset.view) return;
    void switchNovelView(btn.dataset.view as NovelViewId);
  });

  chkNovelDepth.addEventListener('change', () => {
    novelViewShowDepth = chkNovelDepth.checked;
    novelViewRenderer.setShowDepthVis(novelViewShowDepth);
    syncPhase4Controls();
  });

  btnNovelDepthToggle.addEventListener('click', () => {
    novelViewShowDepth = !novelViewShowDepth;
    novelViewRenderer.setShowDepthVis(novelViewShowDepth);
    syncPhase4Controls();
  });

  btnReturnOffice.addEventListener('click', () => {
    void switchNovelView('master');
  });

  btnTakeHiddenKey.addEventListener('click', () => {
    audioEngine.playKeyPickup();
    gameMode.onKeyAcquiredExternal();
    void setKeyState('acquired').then(() => {
      gameMode.syncDiegeticUI();
    });
    openSpriteModal('key');
  });

  btnInspectAcquiredKey.addEventListener('click', () => {
    openSpriteModal('key');
  });

  roomBgButtonsWrap.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-bg]');
    if (!btn || !btn.dataset.bg) return;
    void setRoomBgState(btn.dataset.bg as RoomBgStateId);
  });

  chkRawInpaint.addEventListener('change', () => {
    compareRawInpaint = chkRawInpaint.checked;
    syncPhase4Controls();
    void applyRoomBaseRgb();
  });

  document.querySelectorAll<HTMLButtonElement>('button[data-inspect-sprite]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.inspectSprite as SpriteInspectId;
      openSpriteModal(id, id === 'photo' && photoState === 'in_hand_back');
    });
  });

  btnSpriteClose.addEventListener('click', () => openSpriteModal(null));
  spriteModal.addEventListener('click', (e) => {
    if (e.target === spriteModal) openSpriteModal(null);
  });
  btnSpriteBgToggle.addEventListener('click', () => {
    spriteModalChecker = !spriteModalChecker;
    spriteStage.classList.toggle('checker-bg', spriteModalChecker);
    spriteStage.classList.toggle('dark-bg', !spriteModalChecker);
    btnSpriteBgToggle.textContent = spriteModalChecker ? 'BG: Alpha Checker' : 'BG: Noir Dark';
  });
  btnSpriteCoatToggle.addEventListener('click', () => {
    if (activeSpriteModal !== 'coat') return;
    audioEngine.playPaperFlip();
    coatRemoved = !coatRemoved;
    if (!coatRemoved && roomBgState === 'no_coat') roomBgState = 'master';
    btnSpriteCoatToggle.textContent = coatRemoved ? 'Hang Back' : 'Check Coat';
    syncPhase4Controls();
    void applyRoomBaseRgb();
  });
  btnSpriteCoatPockets.addEventListener('click', () => {
    if (activeSpriteModal !== 'coat') return;
    gameMode.searchCoatPockets();
  });
  btnSpriteFlip.addEventListener('click', () => {
    if (activeSpriteModal !== 'photo') return;
    audioEngine.playPaperFlip();
    const nextBack = !spriteModalPhotoBack;
    photoState = nextBack ? 'in_hand_back' : 'in_hand_front';
    if (nextBack) {
      gameMode.onPhotoFlippedToBack();
    }
    syncPhase4Controls();
    openSpriteModal('photo', nextBack);
  });

  segDrawer.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-drawer]');
    if (!btn || !btn.dataset.drawer) return;
    void setDrawerState(btn.dataset.drawer as DrawerState);
  });
  btnPeekDrawer.addEventListener('click', () => {
    void setDrawerState('open');
    void switchNovelView('view_open_drawer');
  });
  segDoor.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-door]');
    if (!btn || !btn.dataset.door) return;
    void setDoorState(btn.dataset.door as DoorState);
  });
  segPhoto.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-photo]');
    if (!btn || !btn.dataset.photo) return;
    void setPhotoState(btn.dataset.photo as PhotoState);
  });
  segKey.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-key]');
    if (!btn || !btn.dataset.key) return;
    void setKeyState(btn.dataset.key as KeyState);
  });

  selLampBase.addEventListener('change', () => {
    void setLampBaseMode(selLampBase.value as LampBaseMode);
  });

  // View Layers
  layerButtonsWrap.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('button[data-layer]');
    if (!btn || !btn.dataset.layer) return;
    viewLayer = btn.dataset.layer as ViewLayerMode;
    syncLayerControls();
  });

  selReasoning.addEventListener('change', () => {
    reasoningKey = selReasoning.value as ReasoningMaskKey;
    if (viewLayer !== 'reasoning') {
      viewLayer = 'reasoning';
    }
    syncLayerControls();
  });

  rngLayerOpacity.addEventListener('input', () => {
    layerOpacity = parseFloat(rngLayerOpacity.value);
    syncLayerControls();
  });

  // Navigation, Occlusion & Seating
  segCharStyle.querySelectorAll<HTMLButtonElement>('[data-char-style]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const style = btn.dataset.charStyle as CharacterRenderStyle | undefined;
      if (style) setCharacterStyle(style);
    });
  });

  selNavOverlay.addEventListener('change', () => {
    debugOverlays.setNavOverlayMode(selNavOverlay.value as NavOverlayMode);
  });
  chkCollision.addEventListener('change', () => {
    collisionVisible = chkCollision.checked;
    debugOverlays.setCollisionVisible(collisionVisible);
  });
  chkSeating.addEventListener('change', () => {
    seatingVisible = chkSeating.checked;
    debugOverlays.setSeatingVisible(seatingVisible);
  });
  chkLabels.addEventListener('change', () => {
    labelsVisible = chkLabels.checked;
    debugOverlays.setLabelsVisible(labelsVisible);
  });
  selOcclusion.addEventListener('change', () => {
    occlusionMode = selOcclusion.value as OcclusionMode;
    roomBackdrop.setOcclusionMode(occlusionMode);
  });

  const btnWalkFront = mustEl<HTMLButtonElement>('btn-walk-front');
  const btnWalkBehindDesk = mustEl<HTMLButtonElement>('btn-walk-behind-desk');
  const btnWalkBehindChair = mustEl<HTMLButtonElement>('btn-walk-behind-chair');
  const btnWalkDoor = mustEl<HTMLButtonElement>('btn-walk-door');
  const btnSitChair = mustEl<HTMLButtonElement>('btn-sit-chair');
  const btnSitSofa = mustEl<HTMLButtonElement>('btn-sit-sofa');

  if (isMainGameScene) {
    btnWalkFront.addEventListener('click', () => walkToWorld(-0.15, -2.70));
    btnWalkBehindDesk.addEventListener('click', () => walkToWorld(0.05, -5.50));
    btnWalkBehindChair.addEventListener('click', () => walkToWorld(1.10, -3.75));
    btnWalkDoor.addEventListener('click', () => walkToWorld(2.25, -3.95));
    btnSitChair.addEventListener('click', () => sitOnSeatById('seat_02'));
    btnSitSofa.addEventListener('click', () => sitOnSeatById('seat_01'));
  } else {
    // Zero-hardcode dynamic walk & seating test presets derived from navMesh + seating_anchors
    const ver0 = navMesh.data.astar_verification?.[0]?.path_xz ?? [];
    const ver1 = navMesh.data.astar_verification?.[1]?.path_xz ?? [];
    const inferredCenter = findGridCentroidXZ(navMesh.inferredOccluded);
    const frontPt: [number, number] = ver0[0] ?? [spawnSnap.x, spawnSnap.z];
    const behindTablePt: [number, number] = inferredCenter
      ? (() => {
          const snapped = navMesh.findNearestWalkable(inferredCenter[0], inferredCenter[1]);
          return snapped ? [snapped.x, snapped.z] : inferredCenter;
        })()
      : ver0[ver0.length - 1] ?? frontPt;
    const backFloorPt: [number, number] = ver0[ver0.length - 1] ?? behindTablePt;
    const farSidePt: [number, number] = ver1[ver1.length - 1] ?? frontPt;

    btnWalkFront.textContent = 'Front Floor';
    btnWalkBehindDesk.textContent = 'Behind Table (T10)';
    btnWalkBehindChair.textContent = 'Back Floor (T10)';
    btnWalkDoor.textContent = 'Far Side Floor';

    btnWalkFront.addEventListener('click', () => walkToWorld(frontPt[0], frontPt[1]));
    btnWalkBehindDesk.addEventListener('click', () => walkToWorld(behindTablePt[0], behindTablePt[1]));
    btnWalkBehindChair.addEventListener('click', () => walkToWorld(backFloorPt[0], backFloorPt[1]));
    btnWalkDoor.addEventListener('click', () => walkToWorld(farSidePt[0], farSidePt[1]));

    const seats = loaded.scene.navigation_mesh.seating_anchors;
    if (seats[0]) {
      const s0 = seats[0];
      btnSitSofa.textContent = `Sit: Seat 1 (${s0.parent_object_id})`;
      btnSitSofa.addEventListener('click', () => sitOnSeatById(s0.seat_id));
    } else {
      btnSitSofa.classList.add('hidden');
    }
    if (seats[1]) {
      const s1 = seats[1];
      btnSitChair.textContent = `Sit: Seat 2 (${s1.parent_object_id})`;
      btnSitChair.addEventListener('click', () => sitOnSeatById(s1.seat_id));
    } else {
      btnSitChair.classList.add('hidden');
    }
  }
  mustEl<HTMLButtonElement>('btn-stand-up').addEventListener('click', () => detective.standUp());

  // T12 Camera & 3D Mesh
  selBackdrop.addEventListener('change', () => {
    backdropMode = selBackdrop.value as BackdropMode;
    roomBackdrop.setBackdropMode(backdropMode);
  });
  chkDiscontinuity.addEventListener('change', () => {
    discontinuityCulling = chkDiscontinuity.checked;
    roomBackdrop.setDiscontinuityCulling(discontinuityCulling);
  });
  chkDigitalZoom.addEventListener('change', () => {
    cameraRig.digitalZoomEnabled = chkDigitalZoom.checked;
    if (cameraRig.digitalZoomEnabled && cameraRig.digitalZoom < 1.1) {
      cameraRig.digitalZoom = 1.45;
    }
    syncCameraControls();
  });
  rngDigitalZoom.addEventListener('input', () => {
    cameraRig.digitalZoom = parseFloat(rngDigitalZoom.value);
    if (cameraRig.digitalZoom > 1.01) {
      cameraRig.digitalZoomEnabled = true;
    }
    syncCameraControls();
  });

  const updateSelectedObjectMesh = (): void => {
    const id = selObjectMesh.value || null;
    debugOverlays.setSelectedObjectSubmesh(id, chkIsolateObject.checked);
    roomBackdrop.setBackdropDim(debugOverlays.isIsolatingObject() ? 0.16 : 1.0);
  };
  selObjectMesh.addEventListener('change', updateSelectedObjectMesh);
  chkIsolateObject.addEventListener('change', updateSelectedObjectMesh);

  rngDolly.addEventListener('input', () => {
    cameraRig.demoMode = 'none';
    cameraRig.dollyZ = parseFloat(rngDolly.value);
    syncCameraControls();
  });
  rngPan.addEventListener('input', () => {
    cameraRig.demoMode = 'none';
    cameraRig.panX = parseFloat(rngPan.value);
    syncCameraControls();
  });
  rngHeight.addEventListener('input', () => {
    cameraRig.demoMode = 'none';
    cameraRig.heightY = parseFloat(rngHeight.value);
    syncCameraControls();
  });
  rngVfov.addEventListener('input', () => {
    cameraRig.demoMode = 'none';
    cameraRig.dollyZoomDelta = 0;
    cameraRig.vfovDeg = parseFloat(rngVfov.value);
    syncCameraControls();
  });
  rngDollyZoom.addEventListener('input', () => {
    cameraRig.demoMode = 'none';
    cameraRig.dollyZoomDelta = parseFloat(rngDollyZoom.value);
    syncCameraControls();
  });

  btnDemoDollyZoom.addEventListener('click', () => {
    cameraRig.demoMode = cameraRig.demoMode === 'dolly_zoom' ? 'none' : 'dolly_zoom';
    demoClock = 0;
    if (cameraRig.demoMode === 'none') {
      cameraRig.dollyZoomDelta = 0;
      cameraRig.vfovDeg = baseVfov;
    }
    syncCameraControls();
  });
  btnDemoParallax.addEventListener('click', () => {
    cameraRig.demoMode = cameraRig.demoMode === 'parallax' ? 'none' : 'parallax';
    demoClock = 0;
    if (cameraRig.demoMode === 'none') {
      cameraRig.panX = 0;
      cameraRig.heightY = 0;
    }
    syncCameraControls();
  });
  btnResetCamera.addEventListener('click', resetCamera);

  // T16 Relighting
  chkRelight.addEventListener('change', () => {
    relightState.enabled = chkRelight.checked;
    syncRelightingControls();
  });
  chkLamp.addEventListener('change', () => {
    relightState.lampEnabled = chkLamp.checked;
    if (!relightState.enabled) relightState.enabled = true;
    syncRelightingControls();
  });
  chkFlashlight.addEventListener('change', () => {
    relightState.flashlightEnabled = chkFlashlight.checked;
    if (relightState.flashlightEnabled && !relightState.enabled) {
      relightState.enabled = true;
    }
    syncRelightingControls();
  });
  selNormalSource.addEventListener('change', () => {
    relightState.useDepthNormals = selNormalSource.value === 'depth';
    syncRelightingControls();
  });
  rngAmbient.addEventListener('input', () => {
    relightState.ambient = parseFloat(rngAmbient.value);
    syncRelightingControls();
  });
  inpLampColor.addEventListener('input', () => {
    relightState.lampColor = inpLampColor.value;
    syncRelightingControls();
  });
  rngLampIntensity.addEventListener('input', () => {
    relightState.lampIntensity = parseFloat(rngLampIntensity.value);
    syncRelightingControls();
  });
  rngLampX.addEventListener('input', () => {
    relightState.lampPosition[0] = parseFloat(rngLampX.value);
    syncRelightingControls();
  });
  rngLampY.addEventListener('input', () => {
    relightState.lampPosition[1] = parseFloat(rngLampY.value);
    syncRelightingControls();
  });
  rngLampZ.addEventListener('input', () => {
    relightState.lampPosition[2] = parseFloat(rngLampZ.value);
    syncRelightingControls();
  });
  const lampTargetObjId = isMainGameScene
    ? 'prop_04'
    : defaultLight?.object_id ?? loaded.scene.objects.find((o) => o.group === 'prop')?.object_id ?? null;
  const lampTargetObj = lampTargetObjId ? loaded.objectById.get(lampTargetObjId) ?? null : null;
  if (lampTargetObj) {
    btnSnapLampProp.textContent = `Snap Light to ${lampTargetObj.display_name} (${lampTargetObj.object_id})`;
  } else {
    btnSnapLampProp.textContent = 'Reset Light to Scene Default';
  }
  btnSnapLampProp.addEventListener('click', () => {
    if (lampTargetObj) {
      relightState.lampPosition = [lampTargetObj.position[0], lampTargetObj.position[1], lampTargetObj.position[2]];
    } else if (defaultLight) {
      relightState.lampPosition = [...defaultLight.position];
    }
    relightState.enabled = true;
    relightState.lampEnabled = true;
    syncRelightingControls();
  });

  // T17 Semantic Query & Presets
  for (const preset of T17_PRESETS) {
    const btn = document.createElement('button');
    btn.className = 'pill';
    btn.textContent = preset.label;
    btn.addEventListener('click', () => {
      applyT17Query(preset.query);
    });
    t17PresetsWrap.appendChild(btn);
  }
  btnT17Run.addEventListener('click', () => applyT17Query(inpT17Query.value));
  btnT17Clear.addEventListener('click', () => applyT17Query(''));
  inpT17Query.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') applyT17Query(inpT17Query.value);
  });

  // T06 Toggle
  chkT06.addEventListener('change', () => {
    t06Enabled = chkT06.checked;
    document.body.classList.toggle('t06-active', t06Enabled);
    if (!t06Enabled) {
      t06PointReticle.classList.add('hidden');
      t06BoxRect.classList.add('hidden');
    }
  });

  // Viewport Pointer Interaction (Click-to-Walk/Sit, Flashlight, T06 Point/Box)
  const raycaster = new THREE.Raycaster();
  const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const ndcVec = new THREE.Vector2();
  const floorHit = new THREE.Vector3();

  let t06Dragging = false;
  let t06StartUV: [number, number] = [0, 0];
  let t06StartClient: [number, number] = [0, 0];

  const getStageUV = (clientX: number, clientY: number): { u: number; v: number } => {
    const rect = stageInnerEl.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const v = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(1, rect.height)));
    return { u, v };
  };

  const raycastFloorFromUV = (u: number, v: number): THREE.Vector3 | null => {
    ndcVec.set(u * 2 - 1, -(v * 2 - 1));
    raycaster.setFromCamera(ndcVec, camera);
    const hit = raycaster.ray.intersectPlane(floorPlane, floorHit);
    if (hit && hit.z < -0.4 && hit.z > -9.0 && Math.abs(hit.x) < 6.5) {
      return hit.clone();
    }
    return null;
  };

  const findSeatNearClick = (u: number, v: number, floorPt: THREE.Vector3 | null): SeatingAnchor | null => {
    // 1. Direct instance mask click at base camera
    const clickedObj = loaded.sampleObjectAtUV(u, v);
    if (clickedObj && clickedObj.interaction_anchors.seat_anchors.length > 0) {
      return clickedObj.interaction_anchors.seat_anchors[0];
    }
    // 2. Proximity to seat center in 3D
    if (floorPt) {
      for (const seat of loaded.scene.navigation_mesh.seating_anchors) {
        const d = Math.hypot(floorPt.x - seat.seat_center[0], floorPt.z - seat.seat_center[2]);
        if (d < 0.42) return seat;
      }
    }
    return null;
  };

  canvas.addEventListener('pointerdown', (e) => {
    if (e.button !== 0) return;
    if (gameMode.getAppMode() === 'game') return;
    if (novelViewRenderer.isActive()) return;
    if (!t06Enabled) return;
    const { u, v } = getStageUV(e.clientX, e.clientY);
    t06Dragging = true;
    t06StartUV = [u, v];
    t06StartClient = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  });

  canvas.addEventListener('pointermove', (e) => {
    const { u, v } = getStageUV(e.clientX, e.clientY);
    const stageRect = stageEl.getBoundingClientRect();
    const stageX = e.clientX - stageRect.left;
    const stageY = e.clientY - stageRect.top;

    // T13 Novel View 2.5D depth parallax mouse drive
    if (novelViewRenderer.isActive()) {
      novelViewRenderer.setPointerNormalized(u * 2 - 1, -(v * 2 - 1));
      if (gameMode.getAppMode() === 'game') {
        gameMode.handlePointerMove(u, v, stageX, stageY);
      }
      return;
    }

    if (gameMode.getAppMode() === 'game') {
      debugOverlays.setHoverCursor(null);
      gameMode.handlePointerMove(u, v, stageX, stageY);
      return;
    }

    // Update T16 3D Flashlight target
    if (relightState.enabled && relightState.flashlightEnabled) {
      const surfacePt = loaded.unprojectUVToWorld(u, v);
      // Pull light 0.24m off the surface toward camera so grazing illumination looks realistic
      const toCam = new THREE.Vector3().subVectors(camera.position, surfacePt).normalize();
      surfacePt.addScaledVector(toCam, 0.24);
      relightState.flashlightPosition = [surfacePt.x, surfacePt.y, surfacePt.z];
      syncRelightingControls();
    }

    if (t06Enabled) {
      debugOverlays.setHoverCursor(null);
      if (t06Dragging) {
        const distPx = Math.hypot(e.clientX - t06StartClient[0], e.clientY - t06StartClient[1]);
        if (distPx > 6) {
          t06PointReticle.classList.add('hidden');
          t06BoxRect.classList.remove('hidden');
          const left = Math.min(t06StartUV[0], u) * 100;
          const top = Math.min(t06StartUV[1], v) * 100;
          t06BoxRect.style.left = `${left.toFixed(2)}%`;
          t06BoxRect.style.top = `${top.toFixed(2)}%`;
          t06BoxRect.style.width = `${(Math.abs(u - t06StartUV[0]) * 100).toFixed(2)}%`;
          t06BoxRect.style.height = `${(Math.abs(v - t06StartUV[1]) * 100).toFixed(2)}%`;
        }
      }
      return;
    }

    // Normal mode floor cursor preview
    const hit = raycastFloorFromUV(u, v);
    if (hit) {
      const snapped = navMesh.findNearestWalkable(hit.x, hit.z, 12);
      if (snapped && Math.hypot(snapped.x - hit.x, snapped.z - hit.z) < 0.55) {
        debugOverlays.setHoverCursor([snapped.x, snapped.z]);
        return;
      }
    }
    debugOverlays.setHoverCursor(null);
  });

  canvas.addEventListener('pointerup', (e) => {
    if (e.button !== 0) return;
    const { u, v } = getStageUV(e.clientX, e.clientY);

    if (gameMode.getAppMode() === 'game') {
      const floorPt = novelViewRenderer.isActive() ? null : raycastFloorFromUV(u, v);
      const fallbackXZ: [number, number] | null = floorPt
        ? [floorPt.x, floorPt.z]
        : novelViewRenderer.isActive()
          ? null
          : (() => {
              const unproj = loaded.unprojectUVToWorld(u, v);
              return [unproj.x, unproj.z];
            })();
      gameMode.handleCanvasClick(u, v, fallbackXZ);
      return;
    }

    if (novelViewRenderer.isActive()) return;

    if (t06Enabled && t06Dragging) {
      t06Dragging = false;
      const distPx = Math.hypot(e.clientX - t06StartClient[0], e.clientY - t06StartClient[1]);
      if (distPx > 6) {
        const box = loaded.inspectBox(t06StartUV[0], t06StartUV[1], u, v);
        renderT06Box(box, t06StartUV[0], t06StartUV[1], u, v);
      } else {
        const pt = loaded.inspectPoint(u, v);
        renderT06Point(pt);
      }
      return;
    }

    if (t06Enabled) return;

    // Normal Walk / Sit interaction
    const floorPt = raycastFloorFromUV(u, v);
    const seat = findSeatNearClick(u, v, floorPt);
    if (seat) {
      sitOnSeatById(seat.seat_id);
      return;
    }

    if (floorPt) {
      walkToWorld(floorPt.x, floorPt.z);
    } else {
      const unproj = loaded.unprojectUVToWorld(u, v);
      walkToWorld(unproj.x, unproj.z);
    }
  });

  canvas.addEventListener('pointerleave', () => {
    debugOverlays.setHoverCursor(null);
    novelViewRenderer.resetParallax();
    gameMode.hideCursorPill();
  });

  // Responsive 16:9 Stage Resizing
  let stageWidth = 1280;
  let stageHeight = 720;

  const updateCanvasSize = (): void => {
    const rect = stageEl.getBoundingClientRect();
    stageWidth = Math.max(320, Math.round(rect.width));
    stageHeight = Math.max(180, Math.round(rect.height));
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(stageWidth, stageHeight, false);
    camera.aspect = stageWidth / stageHeight;
    camera.updateProjectionMatrix();
  };

  const resizeObs = new ResizeObserver(updateCanvasSize);
  resizeObs.observe(stageEl);
  window.addEventListener('resize', updateCanvasSize);
  updateCanvasSize();

  // Initial sync
  syncLayerControls();
  syncRelightingControls();
  syncCameraControls();
  syncPhase4Controls();
  if (!isMainGameScene) {
    setGamePreview(true);
  }

  // Ensure 2.5D detective sprite atlas is ready before revealing the scene (eliminates 3D block flash on load)
  loadingText.textContent = 'Loading 2.5D detective sprite...';
  await spriteLoadPromise;

  // Hide loading overlay
  loadingOverlay.classList.add('done');
  setTimeout(() => loadingOverlay.remove(), 350);

  // Expose deterministic QA & debugging hook on window.__SANDBOX__
  window.__SANDBOX__ = {
    ready: true,
    getState: () => ({
      sceneId: loaded.scene.scene_id,
      fps: currentFps,
      rendererMode: roomBackdrop.getActiveRendererMode(),
      viewLayer,
      layerOpacity,
      reasoningKey,
      backdropMode,
      occlusionMode,
      discontinuityCulling,
      navOverlay: debugOverlays.getNavOverlayMode(),
      collisionVisible,
      seatingVisible,
      labelsVisible,
      selectedObjectMesh: debugOverlays.getSelectedObjectId(),
      characterState: detective.getState(),
      characterStyle: detective.getRenderStyle(),
      spriteReady: detective.isSpriteReady(),
      spriteTelemetry: detective.getSpriteTelemetry(),
      characterPosXZ: detective.getPositionXZ(),
      characterYaw: detective.getYaw(),
      activeSeatId: detective.getActiveSeat()?.seat_id ?? null,
      cameraPosition: [camera.position.x, camera.position.y, camera.position.z],
      cameraVfov: camera.fov,
      cameraRig: { ...cameraRig },
      relighting: { ...relightState },
      t17Summary: t17Result?.summary ?? null,
      t17MatchedIds: t17Result?.matchedObjects.map((o) => o.object_id) ?? [],
      gamePreview,
      activeNovelView,
      novelViewShowDepth,
      roomBgState,
      compareRawInpaint,
      lampBaseMode,
      drawerState,
      doorState,
      photoState,
      keyState,
      activeSpriteModal,
      spriteModalPhotoBack,
    }),
    walkTo: walkToWorld,
    sitOn: sitOnSeatById,
    standUp: () => detective.standUp(),
    setCharacterStyle,
    setLayer: (mode, opacity, rKey) => {
      viewLayer = mode;
      if (opacity !== undefined) layerOpacity = opacity;
      if (rKey !== undefined) reasoningKey = rKey;
      syncLayerControls();
    },
    setOcclusionMode: (mode) => {
      occlusionMode = mode;
      selOcclusion.value = mode;
      roomBackdrop.setOcclusionMode(mode);
    },
    setBackdropMode: (mode) => {
      backdropMode = mode;
      selBackdrop.value = mode;
      roomBackdrop.setBackdropMode(mode);
    },
    setDiscontinuityCulling: (enabled) => {
      discontinuityCulling = enabled;
      chkDiscontinuity.checked = enabled;
      roomBackdrop.setDiscontinuityCulling(enabled);
    },
    setNavOverlay: (mode) => {
      selNavOverlay.value = mode;
      debugOverlays.setNavOverlayMode(mode);
    },
    setCollisionVisible: (visible) => {
      collisionVisible = visible;
      chkCollision.checked = visible;
      debugOverlays.setCollisionVisible(visible);
    },
    setSeatingVisible: (visible) => {
      seatingVisible = visible;
      chkSeating.checked = visible;
      debugOverlays.setSeatingVisible(visible);
    },
    setLabelsVisible: (visible) => {
      labelsVisible = visible;
      chkLabels.checked = visible;
      debugOverlays.setLabelsVisible(visible);
    },
    setSelectedObjectMesh: (objectId, isolate = false) => {
      selObjectMesh.value = objectId ?? '';
      chkIsolateObject.checked = isolate;
      updateSelectedObjectMesh();
    },
    setRelighting: (partial) => {
      Object.assign(relightState, partial);
      syncRelightingControls();
    },
    setCamera: (partial) => {
      Object.assign(cameraRig, partial);
      syncCameraControls();
    },
    resetCamera,
    runT17Query: applyT17Query,
    inspectPointUV: (u, v) => {
      const sample = loaded.inspectPoint(u, v);
      renderT06Point(sample);
      return sample;
    },
    inspectBoxUV: (u0, v0, u1, v1) => {
      const box = loaded.inspectBox(u0, v0, u1, v1);
      renderT06Box(box, u0, v0, u1, v1);
      return box;
    },
    setGamePreview,
    setNovelView: switchNovelView,
    setRoomBgState,
    setLampBaseMode,
    setDrawerState,
    setDoorState,
    setPhotoState,
    setKeyState,
    inspectSprite: openSpriteModal,
    setAppMode: (mode) => gameMode.setAppMode(mode),
    wakeUp: () => gameMode.wakeUp(),
    getGameState: () => gameMode.getSnapshot(),
    triggerObjectAction: (action) => gameMode.triggerObjectAction(action),
  };

  // Main Animation Loop
  let lastTime = performance.now();
  let fpsAccumFrames = 0;
  let fpsAccumTime = 0;
  let currentFps = 60;

  const animate = (now: number): void => {
    requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - lastTime) * 0.001);
    lastTime = now;
    const elapsedSec = now * 0.001;

    gameMode.update(dt);

    if (novelViewRenderer.isActive()) {
      novelViewRenderer.update(dt);
      novelViewRenderer.render(renderer);
    } else {
      // Animated T12 Camera Demos
      if (cameraRig.demoMode === 'dolly_zoom') {
        demoClock += dt;
        // Smoothly oscillate Dolly Zoom from -0.55m to +1.05m while desk stays constant screen size!
        cameraRig.dollyZoomDelta = 0.25 + Math.sin(demoClock * 1.15 - Math.PI * 0.5) * 0.78;
        rngDollyZoom.value = cameraRig.dollyZoomDelta.toFixed(2);
        valDollyZoom.textContent = `${cameraRig.dollyZoomDelta.toFixed(2)} m`;
      } else if (cameraRig.demoMode === 'parallax') {
        demoClock += dt;
        cameraRig.panX = Math.sin(demoClock * 0.9) * 0.85;
        cameraRig.heightY = Math.sin(demoClock * 1.8) * 0.14;
        rngPan.value = cameraRig.panX.toFixed(2);
        valPan.textContent = `${cameraRig.panX.toFixed(2)} m`;
        rngHeight.value = cameraRig.heightY.toFixed(2);
        valHeight.textContent = `${cameraRig.heightY.toFixed(2)} m`;
      }

      const isBasePose = applyCameraRig();

      // Update Detective & Path visualization (hide debug path ribbon in Game Mode or clean Game Preview)
      detective.update(dt, camera);
      const showDebugPath = gameMode.getAppMode() === 'sandbox' && !gamePreview;
      debugOverlays.setPath(showDebugPath ? detective.getRemainingWaypoints() : []);

      // Update Room Backdrop uniforms & renderer selection
      roomBackdrop.update(camera, elapsedSec, isBasePose, detective.getWorldZ());

      // Multi-pass Render respecting T10 Occlusion Mode
      renderer.clear(true, true, true);
      renderer.render(roomScene, camera);

      if (occlusionMode !== 'depth_buffer') {
        renderer.clearDepth();
      }
      renderer.render(foregroundScene, camera);

      if (occlusionMode === 'cutout') {
        renderer.render(cutoutScene, camera);
      }

      // Update 2D projected Object ID labels
      debugOverlays.updateLabels(camera, stageWidth, stageHeight);
    }

    // FPS & Telemetry UI updates (~4x/sec)
    fpsAccumFrames++;
    fpsAccumTime += dt;
    if (fpsAccumTime >= 0.25) {
      currentFps = Math.round(fpsAccumFrames / fpsAccumTime);
      fpsAccumFrames = 0;
      fpsAccumTime = 0;

      const modeLabel = novelViewRenderer.isActive()
        ? `T13 Novel View (${novelViewShowDepth ? 'Depth' : '2.5D Parallax'})`
        : roomBackdrop.getActiveRendererMode() === 'pixel_depth'
          ? 'Pixel-Exact Depth'
          : '3D Displaced Mesh';
      const [cx, cz] = detective.getPositionXZ();
      const seat = detective.getActiveSeat();
      const stateLabel = seat ? `${detective.getState()} (${seat.seat_id})` : detective.getState();

      hudFps.textContent = `${currentFps} FPS`;
      sidebarFpsPill.textContent = `${currentFps} FPS`;
      hudRenderer.textContent = modeLabel;
      hudCharState.textContent = stateLabel;
      telRenderer.textContent = novelViewRenderer.isActive()
        ? 'Novel 2.5D'
        : roomBackdrop.getActiveRendererMode() === 'pixel_depth'
          ? 'Pixel-Exact'
          : '3D Mesh';
      telCharState.textContent = stateLabel;
      telCharPos.textContent = `${cx.toFixed(2)}, ${cz.toFixed(2)}`;
    }
  };

  requestAnimationFrame(animate);
}

bootstrap().catch((err) => {
  console.error('[THE WRONG MAN Sandbox] Fatal startup error:', err);
});
