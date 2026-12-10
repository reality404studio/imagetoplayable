import * as THREE from 'three';
import type {
  LoadedTextures,
  NavMeshData,
  ReasoningMaskKey,
  SceneData,
  SceneObject,
  SemanticClassInfo,
  T06BoxSample,
  T06PointSample,
  Vec3,
} from './types';

export const REASONING_KEYS: readonly ReasoningMaskKey[] = [
  'walkable_floor',
  'seatable_surfaces',
  'pickup_one_hand',
  'flat_placement',
  'hidden_key',
  'crawl_under',
  'owner_identity',
] as const;

export const REASONING_LABELS: Record<ReasoningMaskKey, string> = {
  walkable_floor: 'Walkable Floor',
  seatable_surfaces: 'Seatable Surfaces',
  pickup_one_hand: 'Pickup (One Hand)',
  flat_placement: 'Flat Placement',
  hidden_key: 'Hidden Key / Evidence',
  crawl_under: 'Crawl Under',
  owner_identity: 'Owner Identity',
};

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(new Error(`Failed to load image: ${url} (${String(err)})`));
    img.src = url;
  });
}

function extractImagePixels(img: HTMLImageElement): ImageData {
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) {
    throw new Error('Could not create 2D canvas context for pixel extraction');
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0);
  return ctx.getImageData(0, 0, canvas.width, canvas.height);
}

function makeDataTextureFromImage(
  img: HTMLImageElement,
  options: {
    nearest?: boolean;
    srgb?: boolean;
  }
): THREE.Texture {
  const tex = new THREE.Texture(img);
  tex.flipY = true;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.premultiplyAlpha = false;
  tex.minFilter = options.nearest ? THREE.NearestFilter : THREE.LinearFilter;
  tex.magFilter = options.nearest ? THREE.NearestFilter : THREE.LinearFilter;
  tex.colorSpace = options.srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export class LoadedScene {
  readonly basePath: string;
  readonly scene: SceneData;
  readonly navmeshData: NavMeshData;
  readonly textures: LoadedTextures;

  readonly dataWidth: number;
  readonly dataHeight: number;
  readonly depthMeters: Float32Array;
  readonly furnMask: Uint8Array;
  readonly propsMask: Uint8Array;
  readonly semanticMask: Uint8Array;
  readonly normalAiBytes: Uint8ClampedArray;
  readonly normalDepthBytes: Uint8ClampedArray;
  readonly reasoningMasks: Record<ReasoningMaskKey, Uint8Array>;

  readonly baseCamPos: THREE.Vector3;
  readonly baseCamQuat: THREE.Quaternion;
  readonly RCamToWorld: THREE.Matrix3;
  readonly tanHalfV: number;
  readonly tanHalfH: number;

  readonly objectById = new Map<string, SceneObject>();
  readonly furnByRawId = new Map<number, SceneObject>();
  readonly propByRawId = new Map<number, SceneObject>();
  readonly semanticById = new Map<number, SemanticClassInfo>();
  private readonly lazyTextureCache = new Map<string, Promise<THREE.Texture>>();

  constructor(params: {
    basePath: string;
    scene: SceneData;
    navmeshData: NavMeshData;
    textures: LoadedTextures;
    dataWidth: number;
    dataHeight: number;
    depthMeters: Float32Array;
    furnMask: Uint8Array;
    propsMask: Uint8Array;
    semanticMask: Uint8Array;
    normalAiBytes: Uint8ClampedArray;
    normalDepthBytes: Uint8ClampedArray;
    reasoningMasks: Record<ReasoningMaskKey, Uint8Array>;
  }) {
    this.basePath = params.basePath;
    this.scene = params.scene;
    this.navmeshData = params.navmeshData;
    this.textures = params.textures;
    this.dataWidth = params.dataWidth;
    this.dataHeight = params.dataHeight;
    this.depthMeters = params.depthMeters;
    this.furnMask = params.furnMask;
    this.propsMask = params.propsMask;
    this.semanticMask = params.semanticMask;
    this.normalAiBytes = params.normalAiBytes;
    this.normalDepthBytes = params.normalDepthBytes;
    this.reasoningMasks = params.reasoningMasks;

    const pose = params.scene.camera_pose;
    const intr = params.scene.camera_intrinsics;

    this.baseCamPos = new THREE.Vector3(...pose.position);
    this.baseCamQuat = new THREE.Quaternion(...pose.quaternion_xyzw);
    const R = pose.R_cam_to_world;
    this.RCamToWorld = new THREE.Matrix3().set(
      R[0][0], R[0][1], R[0][2],
      R[1][0], R[1][1], R[1][2],
      R[2][0], R[2][1], R[2][2]
    );

    const vfovRad = THREE.MathUtils.degToRad(intr.vfov_deg);
    this.tanHalfV = Math.tan(vfovRad * 0.5);
    this.tanHalfH = this.tanHalfV * intr.aspect;

    for (const obj of params.scene.objects) {
      this.objectById.set(obj.object_id, obj);
      if (obj.group === 'furniture') {
        this.furnByRawId.set(obj.raw_instance_id, obj);
      } else {
        this.propByRawId.set(obj.raw_instance_id, obj);
      }
    }
    for (const cls of params.scene.semantic_masks.classes) {
      this.semanticById.set(cls.id, cls);
    }
  }

  private uvToDataIndex(u: number, vTopDown: number): { px: number; py: number; idx: number } {
    const cu = Math.max(0, Math.min(1, u));
    const cv = Math.max(0, Math.min(1, vTopDown));
    const px = Math.min(this.dataWidth - 1, Math.max(0, Math.round(cu * (this.dataWidth - 1))));
    const py = Math.min(this.dataHeight - 1, Math.max(0, Math.round(cv * (this.dataHeight - 1))));
    return { px, py, idx: py * this.dataWidth + px };
  }

  /**
   * Sample metric depth (meters) at normalized image UV where u in [0,1] L->R, vTopDown in [0,1] top->bottom.
   */
  sampleDepthAtUV(u: number, vTopDown: number): number {
    const { idx } = this.uvToDataIndex(u, vTopDown);
    return this.depthMeters[idx];
  }

  /**
   * Unproject image UV (u L->R, vTopDown top->bottom) into world space using optical_axis_z convention.
   */
  unprojectUVToWorld(u: number, vTopDown: number, depthOverride?: number): THREE.Vector3 {
    const d = depthOverride ?? this.sampleDepthAtUV(u, vTopDown);
    const xn = (u * 2.0 - 1.0) * this.tanHalfH;
    const yn = (1.0 - vTopDown * 2.0) * this.tanHalfV;
    const R = this.scene.camera_pose.R_cam_to_world;
    const cx = xn * d;
    const cy = yn * d;
    const cz = -d;
    const pos = this.scene.camera_pose.position;
    return new THREE.Vector3(
      R[0][0] * cx + R[0][1] * cy + R[0][2] * cz + pos[0],
      R[1][0] * cx + R[1][1] * cy + R[1][2] * cz + pos[1],
      R[2][0] * cx + R[2][1] * cy + R[2][2] * cz + pos[2]
    );
  }

  sampleNormalWorldAtUV(u: number, vTopDown: number, useDepthDerived = false): THREE.Vector3 {
    const { idx } = this.uvToDataIndex(u, vTopDown);
    const bytes = useDepthDerived ? this.normalDepthBytes : this.normalAiBytes;
    const o = idx * 4;
    const nx = (bytes[o] / 255.0) * 2.0 - 1.0;
    const ny = (bytes[o + 1] / 255.0) * 2.0 - 1.0;
    const nz = (bytes[o + 2] / 255.0) * 2.0 - 1.0;
    const R = this.scene.camera_pose.R_cam_to_world;
    const wx = R[0][0] * nx + R[0][1] * ny + R[0][2] * nz;
    const wy = R[1][0] * nx + R[1][1] * ny + R[1][2] * nz;
    const wz = R[2][0] * nx + R[2][1] * ny + R[2][2] * nz;
    return new THREE.Vector3(wx, wy, wz).normalize();
  }

  sampleObjectAtUV(u: number, vTopDown: number): SceneObject | null {
    const { idx } = this.uvToDataIndex(u, vTopDown);
    const propId = this.propsMask[idx];
    if (propId > 0) {
      const prop = this.propByRawId.get(propId);
      if (prop) return prop;
    }
    const furnId = this.furnMask[idx];
    if (furnId > 0) {
      const furn = this.furnByRawId.get(furnId);
      if (furn) return furn;
    }
    return null;
  }

  sampleSemanticAtUV(u: number, vTopDown: number): SemanticClassInfo | null {
    const { idx } = this.uvToDataIndex(u, vTopDown);
    const sid = this.semanticMask[idx];
    return this.semanticById.get(sid) ?? null;
  }

  inspectPoint(u: number, vTopDown: number): T06PointSample {
    const { px, py, idx } = this.uvToDataIndex(u, vTopDown);
    const depthM = this.depthMeters[idx];
    const worldVec = this.unprojectUVToWorld(u, vTopDown, depthM);
    const nAi = this.sampleNormalWorldAtUV(u, vTopDown, false);
    const nDepth = this.sampleNormalWorldAtUV(u, vTopDown, true);
    const dot = Math.max(-1, Math.min(1, nAi.dot(nDepth)));
    const angleDiffDeg = THREE.MathUtils.radToDeg(Math.acos(dot));

    const affordancesActive: ReasoningMaskKey[] = [];
    for (const key of REASONING_KEYS) {
      if (this.reasoningMasks[key][idx] > 127) {
        affordancesActive.push(key);
      }
    }

    return {
      u,
      v: vTopDown,
      normY: Math.round(vTopDown * 1000),
      normX: Math.round(u * 1000),
      fullPxX: Math.round(u * this.scene.image_size[0]),
      fullPxY: Math.round(vTopDown * this.scene.image_size[1]),
      dataPxX: px,
      dataPxY: py,
      depthM,
      worldPos: [worldVec.x, worldVec.y, worldVec.z],
      normalAi: [nAi.x, nAi.y, nAi.z],
      normalDepth: [nDepth.x, nDepth.y, nDepth.z],
      normalAngleDiffDeg: angleDiffDeg,
      semantic: this.sampleSemanticAtUV(u, vTopDown),
      object: this.sampleObjectAtUV(u, vTopDown),
      affordancesActive,
    };
  }

  inspectBox(u0: number, v0: number, u1: number, v1: number): T06BoxSample {
    const minU = Math.max(0, Math.min(u0, u1));
    const maxU = Math.min(1, Math.max(u0, u1));
    const minV = Math.max(0, Math.min(v0, v1));
    const maxV = Math.min(1, Math.max(v0, v1));

    const x0 = Math.floor(minU * (this.dataWidth - 1));
    const x1 = Math.ceil(maxU * (this.dataWidth - 1));
    const y0 = Math.floor(minV * (this.dataHeight - 1));
    const y1 = Math.ceil(maxV * (this.dataHeight - 1));

    const stepX = Math.max(1, Math.floor((x1 - x0) / 120));
    const stepY = Math.max(1, Math.floor((y1 - y0) / 80));

    let samples = 0;
    let sumDepth = 0;
    let minDepth = Infinity;
    let maxDepth = -Infinity;

    const objCounts = new Map<string, number>();
    const affCounts = new Map<ReasoningMaskKey, number>();

    for (let y = y0; y <= y1; y += stepY) {
      const rowOff = y * this.dataWidth;
      for (let x = x0; x <= x1; x += stepX) {
        const idx = rowOff + x;
        samples++;
        const d = this.depthMeters[idx];
        sumDepth += d;
        if (d < minDepth) minDepth = d;
        if (d > maxDepth) maxDepth = d;

        const pid = this.propsMask[idx];
        if (pid > 0) {
          const obj = this.propByRawId.get(pid);
          if (obj) objCounts.set(obj.object_id, (objCounts.get(obj.object_id) ?? 0) + 1);
        } else {
          const fid = this.furnMask[idx];
          if (fid > 0) {
            const obj = this.furnByRawId.get(fid);
            if (obj) objCounts.set(obj.object_id, (objCounts.get(obj.object_id) ?? 0) + 1);
          }
        }

        for (const key of REASONING_KEYS) {
          if (this.reasoningMasks[key][idx] > 127) {
            affCounts.set(key, (affCounts.get(key) ?? 0) + 1);
          }
        }
      }
    }

    const denom = Math.max(1, samples);
    const objects = Array.from(objCounts.entries())
      .map(([id, cnt]) => ({
        object: this.objectById.get(id)!,
        coverageFrac: cnt / denom,
      }))
      .filter((entry) => entry.coverageFrac >= 0.01)
      .sort((a, b) => b.coverageFrac - a.coverageFrac);

    const affordances = Array.from(affCounts.entries())
      .map(([key, cnt]) => ({ key, coverageFrac: cnt / denom }))
      .filter((entry) => entry.coverageFrac >= 0.02)
      .sort((a, b) => b.coverageFrac - a.coverageFrac);

    return {
      ymin: Math.round(minV * 1000),
      xmin: Math.round(minU * 1000),
      ymax: Math.round(maxV * 1000),
      xmax: Math.round(maxU * 1000),
      meanDepthM: sumDepth / denom,
      minDepthM: Number.isFinite(minDepth) ? minDepth : 0,
      maxDepthM: Number.isFinite(maxDepth) ? maxDepth : 0,
      objects,
      affordances,
    };
  }

  getDeskCenter(): Vec3 {
    if (this.scene.scene_id === 'detective_office') {
      const desk = this.objectById.get('furn_02');
      if (desk) return [...desk.position];
    }
    // Generalize Dolly Zoom anchor: pick furniture object closest to image center (0.5, 0.55)
    const [w, h] = this.scene.image_size;
    let best: SceneObject | null = null;
    let bestDist = Infinity;
    for (const obj of this.scene.objects) {
      if (obj.group !== 'furniture') continue;
      const u = obj.mask.interior_xy[0] / Math.max(1, w);
      const v = obj.mask.interior_xy[1] / Math.max(1, h);
      const d = Math.hypot(u - 0.5, v - 0.55);
      if (d < bestDist) {
        bestDist = d;
        best = obj;
      }
    }
    if (best) return [...best.position];
    const mid = this.unprojectUVToWorld(0.5, 0.55);
    return [mid.x, mid.y, mid.z];
  }

  resolveAssetUrl(relPath: string): string {
    return `${this.basePath}/${relPath}`;
  }

  /**
   * Lazily loads and caches WebP/PNG textures under the scene directory so state/view switches
   * are instantaneous after first load and never leak duplicate GPU textures.
   */
  loadWebTexture(
    relPath: string,
    options: { nearest?: boolean; srgb?: boolean } = { nearest: false, srgb: true }
  ): Promise<THREE.Texture> {
    const cacheKey = `${relPath}|n=${options.nearest ? 1 : 0}|s=${options.srgb ? 1 : 0}`;
    const existing = this.lazyTextureCache.get(cacheKey);
    if (existing) return existing;

    const url = this.resolveAssetUrl(relPath);
    const promise = loadImage(url)
      .then((img) => makeDataTextureFromImage(img, options))
      .catch((err) => {
        this.lazyTextureCache.delete(cacheKey);
        throw err;
      });

    this.lazyTextureCache.set(cacheKey, promise);
    return promise;
  }
}

export async function loadSceneBundle(sceneId = 'detective_office'): Promise<LoadedScene> {
  const basePath = `./scenes/${sceneId}`;

  const [sceneRes, navRes] = await Promise.all([
    fetch(`${basePath}/scene.json`),
    fetch(`${basePath}/navmesh.json`),
  ]);
  if (!sceneRes.ok) throw new Error(`Failed to fetch scene.json (${sceneRes.status})`);
  if (!navRes.ok) throw new Error(`Failed to fetch navmesh.json (${navRes.status})`);

  const scene: SceneData = await sceneRes.json();
  const navmeshData: NavMeshData = await navRes.json();

  const [
    sourceImg,
    depthRg8Img,
    depthVisImg,
    normalsAiImg,
    normalsDepthImg,
    furnImg,
    propsImg,
    semanticImg,
    ...reasoningImgs
  ] = await Promise.all([
    loadImage(`${basePath}/${scene.source_image}`),
    loadImage(`${basePath}/${scene.depth_map.file}`),
    loadImage(`${basePath}/${scene.depth_map.vis_file}`),
    loadImage(`${basePath}/${scene.normal_map.file}`),
    loadImage(`${basePath}/${scene.normal_map.depth_derived_file}`),
    loadImage(`${basePath}/${scene.instance_map.furniture_file}`),
    loadImage(`${basePath}/${scene.instance_map.props_file}`),
    loadImage(`${basePath}/${scene.semantic_masks.file}`),
    ...REASONING_KEYS.map((k) => loadImage(`${basePath}/${scene.affordance_masks[k]}`)),
  ]);

  const depthPixels = extractImagePixels(depthRg8Img);
  const dataWidth = depthPixels.width;
  const dataHeight = depthPixels.height;
  const count = dataWidth * dataHeight;
  const maxDepth = scene.depth_map.max_depth_m;

  const depthMeters = new Float32Array(count);
  const dd = depthPixels.data;
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    const raw16 = dd[o] * 256 + dd[o + 1];
    depthMeters[i] = (raw16 / 65535.0) * maxDepth;
  }

  const extractSingleChannel = (img: HTMLImageElement): Uint8Array => {
    const px = extractImagePixels(img);
    const arr = new Uint8Array(px.width * px.height);
    const d = px.data;
    for (let i = 0; i < arr.length; i++) {
      arr[i] = d[i * 4];
    }
    return arr;
  };

  const furnMask = extractSingleChannel(furnImg);
  const propsMask = extractSingleChannel(propsImg);
  const semanticMask = extractSingleChannel(semanticImg);
  const normalAiBytes = extractImagePixels(normalsAiImg).data;
  const normalDepthBytes = extractImagePixels(normalsDepthImg).data;

  const reasoningMasks = {} as Record<ReasoningMaskKey, Uint8Array>;
  const reasoningTextures = {} as Record<ReasoningMaskKey, THREE.Texture>;

  REASONING_KEYS.forEach((key, idx) => {
    const img = reasoningImgs[idx];
    reasoningMasks[key] = extractSingleChannel(img);
    reasoningTextures[key] = makeDataTextureFromImage(img, { nearest: true, srgb: false });
  });

  const textures: LoadedTextures = {
    sourceRgb: makeDataTextureFromImage(sourceImg, { nearest: false, srgb: true }),
    depthRg8: makeDataTextureFromImage(depthRg8Img, { nearest: true, srgb: false }),
    depthVis: makeDataTextureFromImage(depthVisImg, { nearest: false, srgb: true }),
    normalsAi: makeDataTextureFromImage(normalsAiImg, { nearest: false, srgb: false }),
    normalsDepth: makeDataTextureFromImage(normalsDepthImg, { nearest: false, srgb: false }),
    maskInstanceFurn: makeDataTextureFromImage(furnImg, { nearest: true, srgb: false }),
    maskInstanceProps: makeDataTextureFromImage(propsImg, { nearest: true, srgb: false }),
    maskSemantic: makeDataTextureFromImage(semanticImg, { nearest: true, srgb: false }),
    reasoning: reasoningTextures,
  };

  return new LoadedScene({
    basePath,
    scene,
    navmeshData,
    textures,
    dataWidth,
    dataHeight,
    depthMeters,
    furnMask,
    propsMask,
    semanticMask,
    normalAiBytes,
    normalDepthBytes,
    reasoningMasks,
  });
}
