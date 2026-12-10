import * as THREE from 'three';
import type { LoadedScene } from './sceneLoader';
import type {
  BackdropMode,
  OcclusionMode,
  ReasoningMaskKey,
  RelightingState,
  T17QueryResult,
  ViewLayerMode,
} from './types';

const LAYER_MODE_INDEX: Record<ViewLayerMode, number> = {
  rgb: 0,
  depth: 1,
  normals_ai: 2,
  normals_depth: 3,
  instance_furn: 4,
  instance_props: 5,
  semantic: 6,
  reasoning: 7,
};

function hexToVec3Linear(hex: string): THREE.Vector3 {
  const c = new THREE.Color(hex);
  return new THREE.Vector3(c.r, c.g, c.b);
}

const SHARED_FRAGMENT_UNIFORMS_AND_HELPERS = /* glsl */ `
precision highp float;

uniform sampler2D uSourceTex;
uniform sampler2D uDepthTex;
uniform sampler2D uDepthVisTex;
uniform sampler2D uNormalAiTex;
uniform sampler2D uNormalDepthTex;
uniform sampler2D uMaskFurnTex;
uniform sampler2D uMaskPropsTex;
uniform sampler2D uMaskSemanticTex;
uniform sampler2D uReasoningTex;
uniform sampler2D uT17ReasoningTex;

uniform float uMaxDepth;
uniform float uTanHalfH;
uniform float uTanHalfV;
uniform mat3 uRcamToWorld;
uniform vec3 uBaseCamPos;
uniform vec3 uActiveCamPos;

uniform int uLayerMode;
uniform float uLayerOpacity;
uniform float uBackdropDim;
uniform float uTime;

uniform vec3 uFurnPalette[12];
uniform vec3 uPropPalette[16];
uniform vec3 uSemanticPalette[12];

// T16 Relighting
uniform float uRelightEnabled;
uniform float uUseDepthNormals;
uniform float uAmbient;
uniform float uLampEnabled;
uniform vec3 uLampPos;
uniform vec3 uLampColor;
uniform float uLampIntensity;
uniform float uLampRange;
uniform float uFlashlightEnabled;
uniform vec3 uFlashlightPos;
uniform vec3 uFlashlightColor;
uniform float uFlashlightIntensity;

// T17 Semantic Highlight
uniform float uT17Active;
uniform float uT17HasReasoning;
uniform int uT17FurnMask;
uniform int uT17PropMask;

vec3 srgbToLinear(vec3 c) {
  vec3 low = c / 12.92;
  vec3 high = pow((c + 0.055) / 1.055, vec3(2.4));
  return mix(low, high, step(vec3(0.04045), c));
}

vec3 linearToSrgb(vec3 c) {
  vec3 clamped = max(c, vec3(0.0));
  vec3 low = clamped * 12.92;
  vec3 high = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
  return mix(low, high, step(vec3(0.0031308), clamped));
}

float decodeDepthMeters(vec2 uv) {
  vec4 rg = texture(uDepthTex, uv);
  float raw16 = floor(rg.r * 255.0 + 0.5) * 256.0 + floor(rg.g * 255.0 + 0.5);
  return clamp((raw16 / 65535.0) * uMaxDepth, 0.15, uMaxDepth);
}

vec3 unprojectWorld(vec2 uv, float d) {
  // uv.x: 0 left -> 1 right; uv.y: 0 bottom -> 1 top (WebGL texture space)
  float xn = (uv.x * 2.0 - 1.0) * uTanHalfH;
  float yn = (uv.y * 2.0 - 1.0) * uTanHalfV;
  vec3 pCam = vec3(xn * d, yn * d, -d);
  return uRcamToWorld * pCam + uBaseCamPos;
}

vec3 decodeWorldNormal(vec2 uv) {
  vec3 raw = uUseDepthNormals > 0.5
    ? texture(uNormalDepthTex, uv).rgb
    : texture(uNormalAiTex, uv).rgb;
  vec3 nCam = normalize(raw * 2.0 - 1.0 + vec3(1e-5));
  return normalize(uRcamToWorld * nCam);
}

vec3 computeRoomColorLinear(vec2 uv, float depthM, vec3 worldPos) {
  // Base RGB (already linear because uSourceTex uses SRGBColorSpace)
  vec3 baseRgb = texture(uSourceTex, uv).rgb;

  // T16 Normal-Based Real-Time Relighting
  vec3 litRgb = baseRgb;
  if (uRelightEnabled > 0.5) {
    vec3 N = decodeWorldNormal(uv);
    vec3 V = normalize(uActiveCamPos - worldPos);
    vec3 totalLight = vec3(uAmbient);

    if (uLampEnabled > 0.5) {
      vec3 toLamp = uLampPos - worldPos;
      float dist = length(toLamp);
      vec3 L = toLamp / max(dist, 0.001);
      float atten = pow(clamp(1.0 - dist / max(uLampRange, 0.5), 0.0, 1.0), 1.85);
      float ndotl = max(dot(N, L), 0.0);
      vec3 H = normalize(L + V);
      float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.22;
      totalLight += uLampColor * uLampIntensity * atten * (ndotl + spec);
    }

    if (uFlashlightEnabled > 0.5) {
      vec3 toFlash = uFlashlightPos - worldPos;
      float distF = length(toFlash);
      vec3 Lf = toFlash / max(distF, 0.001);
      float attenF = pow(clamp(1.0 - distF / 3.8, 0.0, 1.0), 1.65);
      float ndotlF = max(dot(N, Lf), 0.0);
      vec3 Hf = normalize(Lf + V);
      float specF = pow(max(dot(N, Hf), 0.0), 36.0) * 0.30;
      totalLight += uFlashlightColor * uFlashlightIntensity * attenF * (ndotlF + specF);
    }

    // Tone-softened multiplication to avoid harsh clipping on pre-lit painting pixels
    litRgb = baseRgb * totalLight;
    litRgb = litRgb / (vec3(1.0) + litRgb * 0.16);
  }

  vec3 col = litRgb;

  // View Layer Overlays
  if (uLayerMode == 1) {
    vec3 depthCol = texture(uDepthVisTex, uv).rgb;
    col = mix(litRgb, depthCol, uLayerOpacity);
  } else if (uLayerMode == 2) {
    vec3 nCol = srgbToLinear(texture(uNormalAiTex, uv).rgb);
    col = mix(litRgb, nCol, uLayerOpacity);
  } else if (uLayerMode == 3) {
    vec3 nCol = srgbToLinear(texture(uNormalDepthTex, uv).rgb);
    col = mix(litRgb, nCol, uLayerOpacity);
  } else if (uLayerMode == 4) {
    int fid = int(floor(texture(uMaskFurnTex, uv).r * 255.0 + 0.5));
    if (fid > 0 && fid < 12) {
      col = mix(litRgb, uFurnPalette[fid], uLayerOpacity * 0.72);
    } else {
      col = mix(litRgb, litRgb * 0.28, uLayerOpacity * 0.75);
    }
  } else if (uLayerMode == 5) {
    int pid = int(floor(texture(uMaskPropsTex, uv).r * 255.0 + 0.5));
    if (pid > 0 && pid < 16) {
      col = mix(litRgb, uPropPalette[pid], uLayerOpacity * 0.80);
    } else {
      col = mix(litRgb, litRgb * 0.30, uLayerOpacity * 0.75);
    }
  } else if (uLayerMode == 6) {
    int sid = int(floor(texture(uMaskSemanticTex, uv).r * 255.0 + 0.5));
    if (sid > 0 && sid < 12) {
      col = mix(litRgb, uSemanticPalette[sid], uLayerOpacity * 0.68);
    }
  } else if (uLayerMode == 7) {
    float maskVal = texture(uReasoningTex, uv).r;
    if (maskVal > 0.45) {
      vec3 glow = vec3(0.08, 0.85, 0.52);
      col = mix(litRgb, glow, uLayerOpacity * 0.65);
    } else {
      col = mix(litRgb, litRgb * 0.32, uLayerOpacity * 0.65);
    }
  }

  // T17 Semantic Query Highlight
  if (uT17Active > 0.5) {
    float rHit = uT17HasReasoning > 0.5 ? step(0.45, texture(uT17ReasoningTex, uv).r) : 0.0;
    int fid = int(floor(texture(uMaskFurnTex, uv).r * 255.0 + 0.5));
    int pid = int(floor(texture(uMaskPropsTex, uv).r * 255.0 + 0.5));
    bool fHit = (fid > 0 && fid < 24 && ((uT17FurnMask >> fid) & 1) == 1);
    bool pHit = (pid > 0 && pid < 24 && ((uT17PropMask >> pid) & 1) == 1);
    float hit = max(rHit, (fHit || pHit) ? 1.0 : 0.0);

    float pulse = 0.5 + 0.5 * sin(uTime * 4.0);
    if (hit > 0.5) {
      vec3 highlightTint = (fHit || pHit)
        ? vec3(0.95, 0.65, 0.12) // warm noir gold on matched instance IDs
        : vec3(0.10, 0.90, 0.58); // emerald on reasoning surface
      col = mix(col, highlightTint, 0.36 + 0.16 * pulse) + highlightTint * (0.14 * pulse);
    } else {
      col *= 0.32;
    }
  }

  return col * uBackdropDim;
}
`;

const PIXEL_QUAD_VERTEX = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.999, 1.0);
}
`;

const PIXEL_QUAD_FRAGMENT = /* glsl */ `
${SHARED_FRAGMENT_UNIFORMS_AND_HELPERS}

uniform mat4 uViewMat;
uniform mat4 uProjMat;
uniform float uWriteDepth;

in vec2 vUv;
out vec4 fragColor;

void main() {
  float d = decodeDepthMeters(vUv);
  vec3 worldPos = unprojectWorld(vUv, d);

  if (uWriteDepth > 0.5) {
    vec4 clip = uProjMat * uViewMat * vec4(worldPos, 1.0);
    float ndcZ = clip.z / max(clip.w, 1e-5);
    gl_FragDepth = clamp(ndcZ * 0.5 + 0.5, 0.0, 1.0);
  } else {
    gl_FragDepth = 0.99999;
  }

  vec3 colLin = computeRoomColorLinear(vUv, d, worldPos);
  fragColor = vec4(linearToSrgb(colLin), 1.0);
}
`;

const CUTOUT_QUAD_FRAGMENT = /* glsl */ `
${SHARED_FRAGMENT_UNIFORMS_AND_HELPERS}

uniform int uCutoutFurnMask;

in vec2 vUv;
out vec4 fragColor;

void main() {
  int fid = int(floor(texture(uMaskFurnTex, vUv).r * 255.0 + 0.5));
  if (fid <= 0 || fid >= 24 || (((uCutoutFurnMask >> fid) & 1) == 0)) {
    discard;
  }
  float d = decodeDepthMeters(vUv);
  vec3 worldPos = unprojectWorld(vUv, d);
  vec3 colLin = computeRoomColorLinear(vUv, d, worldPos);
  fragColor = vec4(linearToSrgb(colLin), 1.0);
}
`;

const MESH_3D_VERTEX = /* glsl */ `
out vec2 vUv;
out vec3 vWorldPos;
out float vDepthM;

in float aDepthM;

void main() {
  vUv = uv;
  vDepthM = aDepthM;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const MESH_3D_FRAGMENT = /* glsl */ `
${SHARED_FRAGMENT_UNIFORMS_AND_HELPERS}

in vec2 vUv;
in vec3 vWorldPos;
in float vDepthM;
out vec4 fragColor;

void main() {
  vec3 colLin = computeRoomColorLinear(vUv, vDepthM, vWorldPos);
  fragColor = vec4(linearToSrgb(colLin), 1.0);
}
`;

const CUTOUT_3D_FRAGMENT = /* glsl */ `
${SHARED_FRAGMENT_UNIFORMS_AND_HELPERS}

uniform int uCutoutFurnMask;

in vec2 vUv;
in vec3 vWorldPos;
in float vDepthM;
out vec4 fragColor;

void main() {
  int fid = int(floor(texture(uMaskFurnTex, vUv).r * 255.0 + 0.5));
  if (fid <= 0 || fid >= 24 || (((uCutoutFurnMask >> fid) & 1) == 0)) {
    discard;
  }
  vec3 colLin = computeRoomColorLinear(vUv, vDepthM, vWorldPos);
  fragColor = vec4(linearToSrgb(colLin), 1.0);
}
`;

export class RoomBackdrop {
  readonly group = new THREE.Group();
  readonly cutoutGroup = new THREE.Group();
  private readonly loaded: LoadedScene;

  private readonly pixelQuad: THREE.Mesh;
  private readonly pixelQuadMat: THREE.ShaderMaterial;

  private readonly cutoutQuad: THREE.Mesh;
  private readonly cutoutQuadMat: THREE.ShaderMaterial;

  private readonly mesh3D: THREE.Mesh;
  private readonly mesh3DMat: THREE.ShaderMaterial;
  private readonly cutout3DMesh: THREE.Mesh;
  private readonly cutout3DMat: THREE.ShaderMaterial;
  private readonly wireframeMesh: THREE.Mesh;

  private readonly meshGeo: THREE.BufferGeometry;
  private readonly continuousIndex: THREE.Uint32BufferAttribute;
  private readonly culledIndex: THREE.Uint32BufferAttribute;

  private readonly sharedUniforms: Record<string, THREE.IUniform>;

  private backdropMode: BackdropMode = 'auto';
  private occlusionMode: OcclusionMode = 'depth_buffer';
  private discontinuityCulling = true;
  private activeRendererMode: 'pixel_depth' | 'mesh_3d' = 'pixel_depth';

  constructor(loaded: LoadedScene) {
    this.loaded = loaded;
    this.group.name = 'RoomBackdrop';

    // Build palettes from scene.json
    const furnPalette: THREE.Vector3[] = Array.from({ length: 12 }, () => new THREE.Vector3(0.5, 0.5, 0.5));
    const propPalette: THREE.Vector3[] = Array.from({ length: 16 }, () => new THREE.Vector3(0.5, 0.5, 0.5));
    const semanticPalette: THREE.Vector3[] = Array.from({ length: 12 }, () => new THREE.Vector3(0.5, 0.5, 0.5));

    for (const obj of loaded.scene.objects) {
      const col = hexToVec3Linear(obj.mask.color_hex);
      if (obj.group === 'furniture' && obj.raw_instance_id < 12) {
        furnPalette[obj.raw_instance_id] = col;
      } else if (obj.group === 'prop' && obj.raw_instance_id < 16) {
        propPalette[obj.raw_instance_id] = col;
      }
    }
    for (const cls of loaded.scene.semantic_masks.classes) {
      if (cls.id < 12) {
        semanticPalette[cls.id] = hexToVec3Linear(cls.color_hex);
      }
    }

    const defaultLight = loaded.scene.light_sources[0];
    const lampPos = defaultLight ? new THREE.Vector3(...defaultLight.position) : new THREE.Vector3(-0.13, 0.83, -3.71);
    const lampCol = defaultLight ? hexToVec3Linear(defaultLight.color_hex) : hexToVec3Linear('#8cffb8');

    this.sharedUniforms = {
      uSourceTex: { value: loaded.textures.sourceRgb },
      uDepthTex: { value: loaded.textures.depthRg8 },
      uDepthVisTex: { value: loaded.textures.depthVis },
      uNormalAiTex: { value: loaded.textures.normalsAi },
      uNormalDepthTex: { value: loaded.textures.normalsDepth },
      uMaskFurnTex: { value: loaded.textures.maskInstanceFurn },
      uMaskPropsTex: { value: loaded.textures.maskInstanceProps },
      uMaskSemanticTex: { value: loaded.textures.maskSemantic },
      uReasoningTex: { value: loaded.textures.reasoning.walkable_floor },
      uT17ReasoningTex: { value: loaded.textures.reasoning.owner_identity },

      uMaxDepth: { value: loaded.scene.depth_map.max_depth_m },
      uTanHalfH: { value: loaded.tanHalfH },
      uTanHalfV: { value: loaded.tanHalfV },
      uRcamToWorld: { value: loaded.RCamToWorld.clone() },
      uBaseCamPos: { value: loaded.baseCamPos.clone() },
      uActiveCamPos: { value: loaded.baseCamPos.clone() },

      uLayerMode: { value: 0 },
      uLayerOpacity: { value: 0.82 },
      uBackdropDim: { value: 1.0 },
      uTime: { value: 0 },

      uFurnPalette: { value: furnPalette },
      uPropPalette: { value: propPalette },
      uSemanticPalette: { value: semanticPalette },

      uRelightEnabled: { value: 0 },
      uUseDepthNormals: { value: 0 },
      uAmbient: { value: 0.24 },
      uLampEnabled: { value: 1 },
      uLampPos: { value: lampPos },
      uLampColor: { value: lampCol },
      uLampIntensity: { value: defaultLight ? defaultLight.intensity : 2.4 },
      uLampRange: { value: defaultLight ? defaultLight.range_m : 4.5 },
      uFlashlightEnabled: { value: 0 },
      uFlashlightPos: { value: new THREE.Vector3(0, 1.0, -3.0) },
      uFlashlightColor: { value: hexToVec3Linear('#ffe9c4') },
      uFlashlightIntensity: { value: 2.8 },

      uT17Active: { value: 0 },
      uT17HasReasoning: { value: 0 },
      uT17FurnMask: { value: 0 },
      uT17PropMask: { value: 0 },

      uCutoutFurnMask: { value: 0 },
    };

    // 1. Pixel-Exact Depth-Buffer Fullscreen Quad
    const quadGeo = new THREE.PlaneGeometry(2, 2);
    this.pixelQuadMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: PIXEL_QUAD_VERTEX,
      fragmentShader: PIXEL_QUAD_FRAGMENT,
      uniforms: {
        ...this.sharedUniforms,
        uViewMat: { value: new THREE.Matrix4() },
        uProjMat: { value: new THREE.Matrix4() },
        uWriteDepth: { value: 1.0 },
      },
      depthTest: true,
      depthWrite: true,
    });
    this.pixelQuad = new THREE.Mesh(quadGeo, this.pixelQuadMat);
    this.pixelQuad.frustumCulled = false;
    this.pixelQuad.renderOrder = 0;
    this.group.add(this.pixelQuad);

    // 2. T10 Foreground Mask Cutout Fullscreen Quad (drawn AFTER character)
    this.cutoutQuadMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: PIXEL_QUAD_VERTEX,
      fragmentShader: CUTOUT_QUAD_FRAGMENT,
      uniforms: { ...this.sharedUniforms },
      depthTest: false,
      depthWrite: false,
      transparent: false,
    });
    this.cutoutQuad = new THREE.Mesh(quadGeo, this.cutoutQuadMat);
    this.cutoutQuad.frustumCulled = false;
    this.cutoutQuad.renderOrder = 25;
    this.cutoutQuad.visible = false;
    this.cutoutGroup.name = 'T10CutoutGroup';
    this.cutoutGroup.add(this.cutoutQuad);

    // 3. 360x202 3D Depth-Displaced Mesh
    const built = this.buildDepthMeshGeometry(360, 202, 0.35);
    this.meshGeo = built.geometry;
    this.continuousIndex = built.continuousIndex;
    this.culledIndex = built.culledIndex;
    this.meshGeo.setIndex(this.culledIndex);

    this.mesh3DMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: MESH_3D_VERTEX,
      fragmentShader: MESH_3D_FRAGMENT,
      uniforms: { ...this.sharedUniforms },
      side: THREE.DoubleSide,
      depthTest: true,
      depthWrite: true,
    });
    this.mesh3D = new THREE.Mesh(this.meshGeo, this.mesh3DMat);
    this.mesh3D.frustumCulled = false;
    this.mesh3D.renderOrder = 0;
    this.mesh3D.visible = false;
    this.group.add(this.mesh3D);

    // Cutout pass for 3D Mesh mode
    this.cutout3DMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: MESH_3D_VERTEX,
      fragmentShader: CUTOUT_3D_FRAGMENT,
      uniforms: { ...this.sharedUniforms },
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
    });
    this.cutout3DMesh = new THREE.Mesh(this.meshGeo, this.cutout3DMat);
    this.cutout3DMesh.frustumCulled = false;
    this.cutout3DMesh.renderOrder = 25;
    this.cutout3DMesh.visible = false;
    this.cutoutGroup.add(this.cutout3DMesh);

    // Wireframe overlay for T12 mesh inspection
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x3ee6a8,
      wireframe: true,
      transparent: true,
      opacity: 0.35,
      depthTest: true,
      depthWrite: false,
    });
    this.wireframeMesh = new THREE.Mesh(this.meshGeo, wireMat);
    this.wireframeMesh.frustumCulled = false;
    this.wireframeMesh.renderOrder = 5;
    this.wireframeMesh.visible = false;
    this.group.add(this.wireframeMesh);
  }

  private buildDepthMeshGeometry(
    cols: number,
    rows: number,
    maxJumpM: number
  ): {
    geometry: THREE.BufferGeometry;
    continuousIndex: THREE.Uint32BufferAttribute;
    culledIndex: THREE.Uint32BufferAttribute;
  } {
    const vertCount = cols * rows;
    const positions = new Float32Array(vertCount * 3);
    const uvs = new Float32Array(vertCount * 2);
    const depths = new Float32Array(vertCount);

    for (let gy = 0; gy < rows; gy++) {
      const vImg = gy / (rows - 1);
      const vTex = 1.0 - vImg;
      for (let gx = 0; gx < cols; gx++) {
        const u = gx / (cols - 1);
        const vi = gy * cols + gx;
        const d = Math.max(0.25, Math.min(this.loaded.scene.depth_map.max_depth_m - 0.05, this.loaded.sampleDepthAtUV(u, vImg)));
        const p = this.loaded.unprojectUVToWorld(u, vImg, d);
        positions[vi * 3] = p.x;
        positions[vi * 3 + 1] = p.y;
        positions[vi * 3 + 2] = p.z;
        uvs[vi * 2] = u;
        uvs[vi * 2 + 1] = vTex;
        depths[vi] = d;
      }
    }

    const cont: number[] = [];
    const culled: number[] = [];

    for (let gy = 0; gy < rows - 1; gy++) {
      for (let gx = 0; gx < cols - 1; gx++) {
        const a = gy * cols + gx;
        const b = a + 1;
        const c = a + cols;
        const d = c + 1;

        cont.push(a, c, b, b, c, d);

        const da = depths[a];
        const db = depths[b];
        const dc = depths[c];
        const dd = depths[d];

        const jump1 = Math.max(Math.abs(da - dc), Math.abs(dc - db), Math.abs(db - da));
        const min1 = Math.min(da, db, dc);
        if (jump1 <= Math.max(maxJumpM, min1 * 0.085)) {
          culled.push(a, c, b);
        }

        const jump2 = Math.max(Math.abs(db - dc), Math.abs(dc - dd), Math.abs(dd - db));
        const min2 = Math.min(db, dc, dd);
        if (jump2 <= Math.max(maxJumpM, min2 * 0.085)) {
          culled.push(b, c, d);
        }
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    geometry.setAttribute('aDepthM', new THREE.BufferAttribute(depths, 1));
    geometry.computeBoundingSphere();

    return {
      geometry,
      continuousIndex: new THREE.Uint32BufferAttribute(cont, 1),
      culledIndex: new THREE.Uint32BufferAttribute(culled, 1),
    };
  }

  setViewLayer(mode: ViewLayerMode, opacity: number, reasoningKey: ReasoningMaskKey): void {
    this.sharedUniforms.uLayerMode.value = LAYER_MODE_INDEX[mode];
    this.sharedUniforms.uLayerOpacity.value = opacity;
    this.sharedUniforms.uReasoningTex.value = this.loaded.textures.reasoning[reasoningKey];
  }

  setBaseRgbTexture(texture: THREE.Texture): void {
    this.sharedUniforms.uSourceTex.value = texture;
  }

  setBackdropMode(mode: BackdropMode): void {
    this.backdropMode = mode;
  }

  setOcclusionMode(mode: OcclusionMode): void {
    this.occlusionMode = mode;
  }

  setDiscontinuityCulling(enabled: boolean): void {
    this.discontinuityCulling = enabled;
    this.meshGeo.setIndex(enabled ? this.culledIndex : this.continuousIndex);
  }

  setBackdropDim(dimFactor: number): void {
    this.sharedUniforms.uBackdropDim.value = dimFactor;
  }

  setRelighting(state: RelightingState): void {
    this.sharedUniforms.uRelightEnabled.value = state.enabled ? 1.0 : 0.0;
    this.sharedUniforms.uUseDepthNormals.value = state.useDepthNormals ? 1.0 : 0.0;
    this.sharedUniforms.uAmbient.value = state.ambient;
    this.sharedUniforms.uLampEnabled.value = state.lampEnabled ? 1.0 : 0.0;
    (this.sharedUniforms.uLampPos.value as THREE.Vector3).set(...state.lampPosition);
    (this.sharedUniforms.uLampColor.value as THREE.Vector3).copy(hexToVec3Linear(state.lampColor));
    this.sharedUniforms.uLampIntensity.value = state.lampIntensity;
    this.sharedUniforms.uLampRange.value = state.lampRange;

    this.sharedUniforms.uFlashlightEnabled.value = state.flashlightEnabled ? 1.0 : 0.0;
    (this.sharedUniforms.uFlashlightPos.value as THREE.Vector3).set(...state.flashlightPosition);
    (this.sharedUniforms.uFlashlightColor.value as THREE.Vector3).copy(hexToVec3Linear(state.flashlightColor));
    this.sharedUniforms.uFlashlightIntensity.value = state.flashlightIntensity;
  }

  setT17Highlight(result: T17QueryResult | null): void {
    if (!result || (result.matchedObjects.length === 0 && !result.reasoningKey)) {
      this.sharedUniforms.uT17Active.value = 0.0;
      this.sharedUniforms.uT17HasReasoning.value = 0.0;
      this.sharedUniforms.uT17FurnMask.value = 0;
      this.sharedUniforms.uT17PropMask.value = 0;
      return;
    }
    this.sharedUniforms.uT17Active.value = 1.0;
    this.sharedUniforms.uT17HasReasoning.value = result.reasoningKey ? 1.0 : 0.0;
    if (result.reasoningKey) {
      this.sharedUniforms.uT17ReasoningTex.value = this.loaded.textures.reasoning[result.reasoningKey];
    }
    this.sharedUniforms.uT17FurnMask.value = result.furnBitmask;
    this.sharedUniforms.uT17PropMask.value = result.propBitmask;
  }

  getActiveRendererMode(): 'pixel_depth' | 'mesh_3d' {
    return this.activeRendererMode;
  }

  getDiscontinuityCulling(): boolean {
    return this.discontinuityCulling;
  }

  update(camera: THREE.PerspectiveCamera, elapsedSec: number, isBaseCameraPose: boolean, characterZ: number): void {
    this.sharedUniforms.uTime.value = elapsedSec;
    (this.sharedUniforms.uActiveCamPos.value as THREE.Vector3).copy(camera.position);

    camera.updateMatrixWorld();
    (this.pixelQuadMat.uniforms.uViewMat.value as THREE.Matrix4).copy(camera.matrixWorldInverse);
    (this.pixelQuadMat.uniforms.uProjMat.value as THREE.Matrix4).copy(camera.projectionMatrix);

    // Determine whether to render pixel-exact quad or 3D displaced mesh
    let useMesh3D = false;
    if (this.backdropMode === 'mesh_3d' || this.backdropMode === 'wireframe') {
      useMesh3D = true;
    } else if (this.backdropMode === 'pixel_depth') {
      useMesh3D = false;
    } else {
      // 'auto': Pixel-exact quad at base pose, 3D displaced mesh whenever camera moves
      useMesh3D = !isBaseCameraPose;
    }

    this.activeRendererMode = useMesh3D ? 'mesh_3d' : 'pixel_depth';

    // Update T10 cutout furniture bitmask (furniture whose median Z is closer to camera than characterZ)
    let cutoutMask = 0;
    if (this.occlusionMode === 'cutout') {
      for (const obj of this.loaded.scene.objects) {
        if (obj.group !== 'furniture') continue;
        // Camera is at Z=0 looking toward -Z; larger (less negative) Z is closer to camera
        if (obj.position[2] > characterZ + 0.04) {
          cutoutMask |= 1 << obj.raw_instance_id;
        }
      }
    }
    this.sharedUniforms.uCutoutFurnMask.value = cutoutMask;

    this.pixelQuadMat.uniforms.uWriteDepth.value = 1.0;
    this.pixelQuadMat.depthWrite = true;
    this.pixelQuadMat.depthTest = true;

    this.mesh3DMat.depthWrite = true;
    this.mesh3DMat.depthTest = true;

    this.pixelQuad.visible = !useMesh3D;
    this.mesh3D.visible = useMesh3D;
    this.wireframeMesh.visible = this.backdropMode === 'wireframe';

    this.cutoutQuad.visible = !useMesh3D && this.occlusionMode === 'cutout';
    this.cutout3DMesh.visible = useMesh3D && this.occlusionMode === 'cutout';
  }

  getOcclusionMode(): OcclusionMode {
    return this.occlusionMode;
  }
}
