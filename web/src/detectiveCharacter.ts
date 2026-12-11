import * as THREE from 'three';
import type {
  CharacterRenderStyle,
  CharacterState,
  RelightingState,
  SceneObject,
  SeatingAnchor,
  SpriteAtlasManifest,
  SpriteDirection5,
  Vec2,
} from './types';

function makeSolidDataTexture(r: number, g: number, b: number, a = 255): THREE.DataTexture {
  const data = new Uint8Array([r, g, b, a]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

const CAST_SHADOW_VERTEX = /* glsl */ `
uniform vec2 uShadowDirLocal;
uniform float uFlipX;
uniform vec4 uUvRect;

out vec2 vUv;
out float vHeightM;

void main() {
  vUv = uv * uUvRect.zw + uUvRect.xy;
  float h = max(0.0, position.y);
  vHeightM = h;
  // Anchor boots (y = 0) at exact character feet; stretch upper silhouette along floor light vector
  vec3 floorLocal = vec3(
    position.x * uFlipX + uShadowDirLocal.x * h,
    0.010,
    uShadowDirLocal.y * h
  );
  gl_Position = projectionMatrix * modelViewMatrix * vec4(floorLocal, 1.0);
}
`;

const CAST_SHADOW_FRAGMENT = /* glsl */ `
precision highp float;

uniform sampler2D uMap;
uniform float uShadowOpacity;
uniform float uCharHeightM;
uniform vec4 uUvRect;

in vec2 vUv;
in float vHeightM;

out vec4 fragColor;

float sampleAlphaClamped(vec2 off) {
  vec2 lo = uUvRect.xy + vec2(0.001);
  vec2 hi = uUvRect.xy + uUvRect.zw - vec2(0.001);
  return texture(uMap, clamp(vUv + off, lo, hi)).a;
}

void main() {
  float hNorm = clamp(vHeightM / max(uCharHeightM, 0.5), 0.0, 1.0);
  // Real area-light penumbra: crisp at boots, progressively softer toward head (scaled to active UV cell!)
  vec2 r = mix(0.004, 0.028, hNorm) * uUvRect.zw;

  float a = sampleAlphaClamped(vec2(0.0)) * 0.24;
  a += sampleAlphaClamped(vec2( r.x,  0.0)) * 0.11;
  a += sampleAlphaClamped(vec2(-r.x,  0.0)) * 0.11;
  a += sampleAlphaClamped(vec2( 0.0,  r.y)) * 0.11;
  a += sampleAlphaClamped(vec2( 0.0, -r.y)) * 0.11;
  a += sampleAlphaClamped(vec2( r.x * 0.72,  r.y * 0.72)) * 0.08;
  a += sampleAlphaClamped(vec2(-r.x * 0.72,  r.y * 0.72)) * 0.08;
  a += sampleAlphaClamped(vec2( r.x * 0.72, -r.y * 0.72)) * 0.08;
  a += sampleAlphaClamped(vec2(-r.x * 0.72, -r.y * 0.72)) * 0.08;

  if (a < 0.02) discard;

  // Darker near feet, softly dissipating along floor like swivel chair's painted shadow
  float falloff = mix(1.0, 0.34, pow(hNorm, 0.85));
  float alpha = clamp(a * uShadowOpacity * falloff, 0.0, 0.78);
  // Warm dark walnut-noir floor shadow tint matching detective_office hardwood shadows
  fragColor = vec4(0.032, 0.022, 0.016, alpha);
}
`;

const VOLUMETRIC_SPRITE_VERTEX = /* glsl */ `
uniform vec4 uUvRect;

out vec2 vUv;
out vec2 vCellUv;
out vec3 vWorldPos;
out vec3 vSpriteRightWorld;
out vec3 vSpriteUpWorld;
out vec3 vSpriteFwdWorld;

void main() {
  vCellUv = uv;
  vUv = uv * uUvRect.zw + uUvRect.xy;
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  vSpriteRightWorld = normalize((modelMatrix * vec4(1.0, 0.0, 0.0, 0.0)).xyz);
  vSpriteUpWorld = normalize((modelMatrix * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  vSpriteFwdWorld = normalize((modelMatrix * vec4(0.0, 0.0, 1.0, 0.0)).xyz);
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const VOLUMETRIC_SPRITE_FRAGMENT = /* glsl */ `
precision highp float;

uniform sampler2D uMap;
uniform sampler2D uDepthMap;
uniform sampler2D uNormalMap;
uniform vec4 uUvRect;

uniform mat4 uViewMat;
uniform mat4 uProjMat;
uniform vec3 uActiveCamPos;
uniform float uDepthMaxHalfM;
uniform float uVolumeDepthEnabled;
uniform float uFadeOpacity;

// T16 Real-Time Normal Relighting (matched with roomBackdrop.ts)
uniform float uRelightEnabled;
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

in vec2 vUv;
in vec2 vCellUv;
in vec3 vWorldPos;
in vec3 vSpriteRightWorld;
in vec3 vSpriteUpWorld;
in vec3 vSpriteFwdWorld;

out vec4 fragColor;

vec3 linearToSrgb(vec3 c) {
  vec3 clamped = max(c, vec3(0.0));
  vec3 low = clamped * 12.92;
  vec3 high = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
  return mix(low, high, step(vec3(0.0031308), clamped));
}

void main() {
  vec4 texel = texture(uMap, vUv);
  if (texel.a < 0.14) {
    discard;
  }

  // 1. Edge-Safe Per-Pixel 2.5D Volumetric Depth Offset (NB3 PVP Depth -> hardware gl_FragDepth)
  // Prevent background depth=0 from bleeding into anti-aliased silhouette edges via LinearFilter,
  // which previously caused jagged -0.35m Z-cutting along seated butt/chair/prop contact seams!
  float dEnc = texture(uDepthMap, vUv).r;
  if (texel.a < 0.96 || dEnc < 0.08) {
    vec2 stepUv = vec2(0.0055, 0.0042) * uUvRect.zw;
    vec2 uvLo = uUvRect.xy + vec2(0.0005);
    vec2 uvHi = uUvRect.xy + uUvRect.zw - vec2(0.0005);
    float dSafe = (texel.a > 0.85 && dEnc >= 0.08) ? dEnc : 0.0;
    vec2 offs[8];
    offs[0] = vec2( stepUv.x,  0.0);
    offs[1] = vec2(-stepUv.x,  0.0);
    offs[2] = vec2( 0.0,  stepUv.y);
    offs[3] = vec2( 0.0, -stepUv.y);
    offs[4] = vec2( stepUv.x * 1.8,  stepUv.y * 1.8);
    offs[5] = vec2(-stepUv.x * 1.8,  stepUv.y * 1.8);
    offs[6] = vec2( stepUv.x * 1.8, -stepUv.y * 1.8);
    offs[7] = vec2(-stepUv.x * 1.8, -stepUv.y * 1.8);
    for (int i = 0; i < 8; i++) {
      vec2 suv = clamp(vUv + offs[i], uvLo, uvHi);
      if (texture(uMap, suv).a > 0.82) {
        float dn = texture(uDepthMap, suv).r;
        if (dn >= 0.08) {
          dSafe = max(dSafe, dn);
        }
      }
    }
    dEnc = (dSafe >= 0.08) ? dSafe : 0.5;
  }

  float relFwdM = (dEnc - 0.5) * 2.0 * uDepthMaxHalfM * uVolumeDepthEnabled;

  // Foot-zone floor clamp: prevent the far/back shoe from recessing up to -20cm below the floor plane
  // and getting clipped with black holes by the floorboard depth buffer!
  float footZone = 1.0 - smoothstep(0.07, 0.22, vCellUv.y);
  float minRelFwd = mix(-uDepthMaxHalfM, -0.025, footZone);
  relFwdM = max(relFwdM, minRelFwd);

  vec3 surfWorldPos = vWorldPos + vSpriteFwdWorld * relFwdM;

  vec4 clip = uProjMat * uViewMat * vec4(surfWorldPos, 1.0);
  float ndcZ = clip.z / max(clip.w, 1e-5);
  gl_FragDepth = clamp(ndcZ * 0.5 + 0.5, 0.0, 1.0);

  // 2. Color & T16 Normal-Based Real-Time Relighting
  vec3 baseLin = texel.rgb;
  vec3 outLin = baseLin;

  if (uRelightEnabled > 0.5) {
    vec3 nLocal = normalize(texture(uNormalMap, vUv).rgb * 2.0 - 1.0 + vec3(1e-5));
    // When sprite is mirrored (scale.x = -1), vSpriteRightWorld is already negated by modelMatrix,
    // so horizontal normal lighting mirrors cleanly into world space automatically.
    vec3 N = normalize(
      vSpriteRightWorld * nLocal.x +
      vSpriteUpWorld * nLocal.y +
      vSpriteFwdWorld * abs(nLocal.z)
    );
    vec3 V = normalize(uActiveCamPos - surfWorldPos);
    vec3 totalLight = vec3(uAmbient * 1.15);

    if (uLampEnabled > 0.5) {
      vec3 toLamp = uLampPos - surfWorldPos;
      float dist = length(toLamp);
      vec3 L = toLamp / max(dist, 0.001);
      float atten = pow(clamp(1.0 - dist / max(uLampRange, 0.5), 0.0, 1.0), 1.85);
      float ndotl = max(dot(N, L), 0.0);
      vec3 H = normalize(L + V);
      float spec = pow(max(dot(N, H), 0.0), 28.0) * 0.22;
      totalLight += uLampColor * uLampIntensity * atten * (ndotl + spec);
    }

    if (uFlashlightEnabled > 0.5) {
      vec3 toFlash = uFlashlightPos - surfWorldPos;
      float distF = length(toFlash);
      vec3 Lf = toFlash / max(distF, 0.001);
      float attenF = pow(clamp(1.0 - distF / 3.8, 0.0, 1.0), 1.65);
      float ndotlF = max(dot(N, Lf), 0.0);
      vec3 Hf = normalize(Lf + V);
      float specF = pow(max(dot(N, Hf), 0.0), 36.0) * 0.30;
      totalLight += uFlashlightColor * uFlashlightIntensity * attenF * (ndotlF + specF);
    }

    outLin = baseLin * totalLight;
    outLin = outLin / (vec3(1.0) + outLin * 0.16);
  }

  // Smooth anti-aliased silhouette alpha (eliminates harsh opaque cutout halos along edges!)
  float smoothAlpha = smoothstep(0.14, 0.90, texel.a) * uFadeOpacity;
  fragColor = vec4(linearToSrgb(outLin), smoothAlpha);
}
`;

function makeContactShadowTexture(): THREE.CanvasTexture {
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, size * 0.06, size / 2, size / 2, size * 0.48);
  grad.addColorStop(0.0, 'rgba(6, 7, 10, 0.62)');
  grad.addColorStop(0.45, 'rgba(6, 7, 10, 0.34)');
  grad.addColorStop(0.8, 'rgba(6, 7, 10, 0.08)');
  grad.addColorStop(1.0, 'rgba(6, 7, 10, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function normalizeAngle(a: number): number {
  let out = a;
  while (out > Math.PI) out -= Math.PI * 2;
  while (out < -Math.PI) out += Math.PI * 2;
  return out;
}

function lerpAngle(a: number, b: number, t: number): number {
  const diff = normalizeAngle(b - a);
  return a + diff * t;
}

function smoothstep(t: number): number {
  const c = Math.max(0, Math.min(1, t));
  return c * c * (3 - 2 * c);
}

interface PendingCommand {
  type: 'walk' | 'seat';
  path: Vec2[];
  seat?: SeatingAnchor;
}

export class DetectiveCharacter {
  readonly group = new THREE.Group();

  private readonly blockRig = new THREE.Group();
  private readonly spriteRoot = new THREE.Group();
  private readonly spriteMesh: THREE.Mesh;
  private readonly spriteMat: THREE.ShaderMaterial;
  private readonly castShadowMesh: THREE.Mesh;
  private readonly castShadowMat: THREE.ShaderMaterial;
  private readonly neutralDepthTex: THREE.DataTexture;
  private readonly neutralNormalTex: THREE.DataTexture;
  private relightCache: RelightingState | null = null;

  private renderStyle: CharacterRenderStyle = '25d_sprite';
  private spriteAtlas: SpriteAtlasManifest | null = null;
  private sceneProps: SceneObject[] = [];
  private spriteTextures = new Map<string, THREE.Texture>();
  private spriteDepthTextures = new Map<string, THREE.Texture>();
  private spriteNormalTextures = new Map<string, THREE.Texture>();
  private spriteReady = false;
  private walkDistanceM = 0;
  private currentSectorIdx = 0;
  private currentSpriteDir: SpriteDirection5 = 'S';
  private currentSpriteFlipped = false;
  private currentSpriteFrameKey = '';

  private readonly pelvis = new THREE.Group();
  private readonly torso = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly coatSkirtLeft = new THREE.Group();
  private readonly coatSkirtRight = new THREE.Group();

  private readonly leftHip = new THREE.Group();
  private readonly rightHip = new THREE.Group();
  private readonly leftKnee = new THREE.Group();
  private readonly rightKnee = new THREE.Group();

  private readonly leftShoulder = new THREE.Group();
  private readonly rightShoulder = new THREE.Group();
  private readonly leftElbow = new THREE.Group();
  private readonly rightElbow = new THREE.Group();

  private readonly shadowMesh: THREE.Mesh;
  private readonly shadowMat: THREE.MeshBasicMaterial;

  private readonly standingPelvisY = 0.89;
  private readonly walkSpeed = 1.48; // m/s

  private state: CharacterState = 'idle';
  private waypoints: Vec2[] = [];
  private waypointIdx = 0;
  private walkPhase = 0;
  private idleTime = 0;

  private targetSeat: SeatingAnchor | null = null;
  private transitionProgress = 0;
  private readonly sitDuration = 0.65;
  private readonly standDuration = 0.50;

  private transStartPos = new THREE.Vector3();
  private transEndPos = new THREE.Vector3();
  private transStartYaw = 0;
  private transEndYaw = 0;
  private seatTargetHipX = -1.48;
  private seatTargetPelvisY = 0.52;

  private pendingCommand: PendingCommand | null = null;
  private onFootstepCb: (() => void) | null = null;
  private onArrivalCb: (() => void) | null = null;
  private fadeOpacity = 1.0;

  constructor(initialX = -0.15, initialZ = -2.65, initialYaw = 0.25) {
    this.group.name = 'DetectiveCharacter';
    this.group.position.set(initialX, 0, initialZ);
    this.group.rotation.y = initialYaw;

    // Painterly Noir Materials
    const coatMat = new THREE.MeshStandardMaterial({
      color: 0x8a755d,
      roughness: 0.86,
      metalness: 0.04,
    });
    const coatDarkMat = new THREE.MeshStandardMaterial({
      color: 0x5c4d3d,
      roughness: 0.88,
      metalness: 0.05,
    });
    const trouserMat = new THREE.MeshStandardMaterial({
      color: 0x262930,
      roughness: 0.90,
      metalness: 0.04,
    });
    const shoeMat = new THREE.MeshStandardMaterial({
      color: 0x181513,
      roughness: 0.45,
      metalness: 0.12,
    });
    const skinMat = new THREE.MeshStandardMaterial({
      color: 0xc99f82,
      roughness: 0.72,
      metalness: 0.02,
    });
    const shirtMat = new THREE.MeshStandardMaterial({
      color: 0xd9d2c5,
      roughness: 0.82,
    });
    const tieMat = new THREE.MeshStandardMaterial({
      color: 0x6f2523,
      roughness: 0.7,
    });
    const fedoraMat = new THREE.MeshStandardMaterial({
      color: 0x3a3028,
      roughness: 0.84,
      metalness: 0.05,
    });
    const bandMat = new THREE.MeshStandardMaterial({
      color: 0x9b743c,
      roughness: 0.62,
      metalness: 0.15,
    });
    const beltMat = new THREE.MeshStandardMaterial({
      color: 0x2f251d,
      roughness: 0.65,
    });
    const buckleMat = new THREE.MeshStandardMaterial({
      color: 0xc49c4b,
      roughness: 0.35,
      metalness: 0.75,
    });

    // Grounded soft contact shadow
    this.shadowMat = new THREE.MeshBasicMaterial({
      map: makeContactShadowTexture(),
      transparent: true,
      opacity: 0.85,
      depthWrite: false,
      depthTest: true,
    });
    const shadowGeo = new THREE.PlaneGeometry(0.68, 0.68);
    this.shadowMesh = new THREE.Mesh(shadowGeo, this.shadowMat);
    this.shadowMesh.rotation.x = -Math.PI / 2;
    this.shadowMesh.position.y = 0.012;
    this.shadowMesh.renderOrder = 8;
    this.group.add(this.shadowMesh);

    // 3D Procedural Block rig container (toggled against 2.5D NB3 sprite)
    this.blockRig.name = 'DetectiveBlockRig';
    this.group.add(this.blockRig);

    // 2.5D NB3 Volumetric Sprite container (Y-axis billboarded, per-pixel PVP gl_FragDepth + T16 normals)
    this.spriteRoot.name = 'DetectiveSprite25D';
    this.spriteRoot.visible = false;
    this.group.add(this.spriteRoot);

    this.neutralDepthTex = makeSolidDataTexture(128, 128, 128, 255);
    this.neutralNormalTex = makeSolidDataTexture(128, 128, 255, 255);

    this.spriteMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VOLUMETRIC_SPRITE_VERTEX,
      fragmentShader: VOLUMETRIC_SPRITE_FRAGMENT,
      uniforms: {
        uMap: { value: makeSolidDataTexture(255, 255, 255, 0) },
        uDepthMap: { value: this.neutralDepthTex },
        uNormalMap: { value: this.neutralNormalTex },
        uUvRect: { value: new THREE.Vector4(0, 0, 1, 1) },
        uViewMat: { value: new THREE.Matrix4() },
        uProjMat: { value: new THREE.Matrix4() },
        uActiveCamPos: { value: new THREE.Vector3(0, 1.4, 0) },
        uDepthMaxHalfM: { value: 0.35 },
        uVolumeDepthEnabled: { value: 1.0 },
        uFadeOpacity: { value: 1.0 },
        uRelightEnabled: { value: 0.0 },
        uAmbient: { value: 0.24 },
        uLampEnabled: { value: 1.0 },
        uLampPos: { value: new THREE.Vector3(-0.13, 0.83, -3.71) },
        uLampColor: { value: new THREE.Color('#8cffb8') },
        uLampIntensity: { value: 2.4 },
        uLampRange: { value: 4.5 },
        uFlashlightEnabled: { value: 0.0 },
        uFlashlightPos: { value: new THREE.Vector3(0, 1.2, -2.5) },
        uFlashlightColor: { value: new THREE.Color('#ffe9c4') },
        uFlashlightIntensity: { value: 2.0 },
      },
      transparent: true,
      depthWrite: true,
      depthTest: true,
      side: THREE.DoubleSide,
    });
    const defaultSpriteGeo = new THREE.PlaneGeometry(1.38, 1.84);
    defaultSpriteGeo.translate(0, 1.84 * (0.96875 - 0.5), 0);
    this.spriteMesh = new THREE.Mesh(defaultSpriteGeo, this.spriteMat);
    this.spriteMesh.renderOrder = 10;
    this.spriteRoot.add(this.spriteMesh);

    // Real-time 2.5D Silhouette Floor Cast Shadow (projects live sprite frame onto floor y=0.01m)
    this.castShadowMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: CAST_SHADOW_VERTEX,
      fragmentShader: CAST_SHADOW_FRAGMENT,
      uniforms: {
        uMap: { value: this.spriteMat.uniforms.uMap.value },
        uUvRect: { value: new THREE.Vector4(0, 0, 1, 1) },
        uShadowDirLocal: { value: new THREE.Vector2(0.86, 0.34) },
        uFlipX: { value: 1.0 },
        uShadowOpacity: { value: 0.62 },
        uCharHeightM: { value: 1.63 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      side: THREE.DoubleSide,
    });
    this.castShadowMesh = new THREE.Mesh(defaultSpriteGeo.clone(), this.castShadowMat);
    this.castShadowMesh.renderOrder = 8;
    this.castShadowMesh.frustumCulled = false;
    this.spriteRoot.add(this.castShadowMesh);
    this.blockRig.visible = false;

    // Pelvis root (local +Z is forward, +Y is up)
    this.pelvis.position.set(0, this.standingPelvisY, 0);
    this.blockRig.add(this.pelvis);

    const pelvisMesh = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.13, 0.21), trouserMat);
    pelvisMesh.position.y = -0.02;
    this.pelvis.add(pelvisMesh);

    // Legs (Upper leg 0.41m, Lower leg 0.41m, Shoe height 0.07m -> total 0.89m)
    const buildLeg = (hipGroup: THREE.Group, kneeGroup: THREE.Group, xOffset: number): void => {
      hipGroup.position.set(xOffset, -0.04, 0);
      this.pelvis.add(hipGroup);

      const thigh = new THREE.Mesh(new THREE.CylinderGeometry(0.076, 0.062, 0.41, 10), trouserMat);
      thigh.position.y = -0.205;
      hipGroup.add(thigh);

      kneeGroup.position.set(0, -0.41, 0);
      hipGroup.add(kneeGroup);

      const shin = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.048, 0.39, 10), trouserMat);
      shin.position.y = -0.195;
      kneeGroup.add(shin);

      // Noir Oxford Shoe (sole at local y = -0.44 => world y = 0.0 when standing)
      const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.092, 0.068, 0.22), shoeMat);
      shoe.position.set(0, -0.406, 0.045);
      kneeGroup.add(shoe);
    };

    buildLeg(this.leftHip, this.leftKnee, 0.095);
    buildLeg(this.rightHip, this.rightKnee, -0.095);

    // Torso (Trench Coat Upper Body)
    this.torso.position.set(0, 0.04, 0);
    this.pelvis.add(this.torso);

    const chest = new THREE.Mesh(new THREE.CylinderGeometry(0.195, 0.165, 0.49, 12), coatMat);
    chest.scale.set(1.06, 1.0, 0.72);
    chest.position.y = 0.245;
    this.torso.add(chest);

    // Shoulder pads for classic noir silhouette
    const shouldersBar = new THREE.Mesh(new THREE.BoxGeometry(0.44, 0.09, 0.22), coatMat);
    shouldersBar.position.set(0, 0.455, 0);
    this.torso.add(shouldersBar);

    // Shirt & Tie V-Opening on +Z chest
    const shirtV = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.18, 0.03), shirtMat);
    shirtV.position.set(0, 0.39, 0.125);
    this.torso.add(shirtV);

    const tie = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.17, 0.036), tieMat);
    tie.position.set(0, 0.37, 0.132);
    this.torso.add(tie);

    // Trench Coat Lapels & Upturned Collar
    const leftLapel = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.22, 0.04), coatDarkMat);
    leftLapel.position.set(0.065, 0.37, 0.128);
    leftLapel.rotation.z = -0.18;
    this.torso.add(leftLapel);

    const rightLapel = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.22, 0.04), coatDarkMat);
    rightLapel.position.set(-0.065, 0.37, 0.128);
    rightLapel.rotation.z = 0.18;
    this.torso.add(rightLapel);

    const collar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.115, 0.125, 0.09, 12, 1, true, Math.PI * 0.2, Math.PI * 1.6),
      coatDarkMat
    );
    collar.position.set(0, 0.51, -0.01);
    collar.rotation.y = Math.PI;
    this.torso.add(collar);

    // Waist Belt & Brass Buckle
    const belt = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.055, 0.255), beltMat);
    belt.position.set(0, 0.07, 0);
    this.torso.add(belt);

    const buckle = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.062, 0.025), buckleMat);
    buckle.position.set(0, 0.07, 0.132);
    this.torso.add(buckle);

    // Trench Coat Skirt Panels (hinged at waist so they drape cleanly when walking or sitting!)
    const buildCoatSkirt = (skirtGroup: THREE.Group, xSide: number): void => {
      skirtGroup.position.set(xSide * 0.09, 0.04, -0.01);
      this.torso.add(skirtGroup);
      const flap = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.38, 0.23), coatMat);
      flap.position.set(0, -0.19, 0);
      skirtGroup.add(flap);
    };
    buildCoatSkirt(this.coatSkirtLeft, 1);
    buildCoatSkirt(this.coatSkirtRight, -1);

    // Arms
    const buildArm = (shoulder: THREE.Group, elbow: THREE.Group, xOffset: number): void => {
      shoulder.position.set(xOffset, 0.455, 0);
      this.torso.add(shoulder);

      const upperArm = new THREE.Mesh(new THREE.CylinderGeometry(0.058, 0.048, 0.30, 10), coatMat);
      upperArm.position.y = -0.15;
      shoulder.add(upperArm);

      elbow.position.set(0, -0.30, 0);
      shoulder.add(elbow);

      const forearm = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.039, 0.27, 10), coatMat);
      forearm.position.y = -0.135;
      elbow.add(forearm);

      const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.044, 0.035, 10), coatDarkMat);
      cuff.position.y = -0.25;
      elbow.add(cuff);

      const hand = new THREE.Mesh(new THREE.SphereGeometry(0.042, 8, 8), skinMat);
      hand.scale.set(0.85, 1.15, 0.72);
      hand.position.y = -0.30;
      elbow.add(hand);
    };

    buildArm(this.leftShoulder, this.leftElbow, 0.235);
    buildArm(this.rightShoulder, this.rightElbow, -0.235);

    // Head & Noir Fedora (total character top = 0.89 + 0.04 + 0.51 + 0.28 = 1.72m)
    this.headGroup.position.set(0, 0.51, 0.01);
    this.torso.add(this.headGroup);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.052, 0.058, 0.07, 10), skinMat);
    neck.position.y = 0.03;
    this.headGroup.add(neck);

    const head = new THREE.Mesh(new THREE.SphereGeometry(0.105, 14, 12), skinMat);
    head.scale.set(0.88, 1.08, 0.96);
    head.position.set(0, 0.135, 0.01);
    this.headGroup.add(head);

    // Subtle nose bridge to make facing direction unmistakable
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.018, 0.045, 6), skinMat);
    nose.rotation.x = Math.PI / 2;
    nose.position.set(0, 0.13, 0.105);
    this.headGroup.add(nose);

    // Noir Fedora Hat (tilted forward slightly over brow)
    const fedora = new THREE.Group();
    fedora.position.set(0, 0.205, 0.005);
    fedora.rotation.x = 0.10;
    fedora.rotation.z = -0.05;
    this.headGroup.add(fedora);

    const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.195, 0.205, 0.014, 20), fedoraMat);
    brim.scale.set(0.95, 1.0, 1.12);
    fedora.add(brim);

    const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.095, 0.115, 0.105, 16), fedoraMat);
    crown.position.y = 0.052;
    crown.scale.set(0.92, 1.0, 1.08);
    fedora.add(crown);

    const hatBand = new THREE.Mesh(new THREE.CylinderGeometry(0.113, 0.116, 0.025, 16), bandMat);
    hatBand.position.y = 0.018;
    hatBand.scale.set(0.93, 1.0, 1.09);
    fedora.add(hatBand);

    // Ensure character draws cleanly after backdrop with hardware depth test
    this.group.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj !== this.shadowMesh) {
        obj.renderOrder = 10;
      }
    });
  }

  getState(): CharacterState {
    return this.state;
  }

  getRenderStyle(): CharacterRenderStyle {
    return this.renderStyle;
  }

  isSpriteReady(): boolean {
    return this.spriteReady;
  }

  getSpriteTelemetry(): { dir: SpriteDirection5; flipped: boolean; frame: string } {
    return {
      dir: this.currentSpriteDir,
      flipped: this.currentSpriteFlipped,
      frame: this.currentSpriteFrameKey,
    };
  }

  setRenderStyle(style: CharacterRenderStyle): void {
    this.renderStyle = style;
    const useSprite = style === '25d_sprite' && this.spriteReady;
    this.blockRig.visible = !useSprite;
    this.spriteRoot.visible = useSprite;
  }

  setRelighting(state: RelightingState): void {
    this.relightCache = { ...state };
    const u = this.spriteMat.uniforms;
    u.uRelightEnabled.value = state.enabled ? 1.0 : 0.0;
    u.uAmbient.value = state.ambient;
    u.uLampEnabled.value = state.lampEnabled ? 1.0 : 0.0;
    (u.uLampPos.value as THREE.Vector3).set(...state.lampPosition);
    (u.uLampColor.value as THREE.Color).set(state.lampColor);
    u.uLampIntensity.value = state.lampIntensity;
    u.uLampRange.value = state.lampRange;
    u.uFlashlightEnabled.value = state.flashlightEnabled ? 1.0 : 0.0;
    (u.uFlashlightPos.value as THREE.Vector3).set(...state.flashlightPosition);
    (u.uFlashlightColor.value as THREE.Color).set(state.flashlightColor);
    u.uFlashlightIntensity.value = state.flashlightIntensity;
  }

  setVolumeDepthEnabled(enabled: boolean): void {
    this.spriteMat.uniforms.uVolumeDepthEnabled.value = enabled ? 1.0 : 0.0;
  }

  setSceneObjects(objects: SceneObject[]): void {
    this.sceneProps = objects.filter((o) => o.group === 'prop');
  }

  /**
   * Detect whether any non-flat 3D prop (e.g. open briefcase, telephone, typewriter, lamp)
   * occupies the forward hand-reach zone directly in front of a compact chair so the sitter
   * automatically switches from arms-extended desk reach to a clean hands-on-lap pose.
   */
  private hasFrontPropObstruction(seat: SeatingAnchor): boolean {
    if (this.sceneProps.length === 0) return false;
    const fx = Math.sin(seat.facing_yaw_rad);
    const fz = Math.cos(seat.facing_yaw_rad);
    const rx = fz;
    const rz = -fx;
    const [sx, sy, sz] = seat.seat_center;
    const seatY = seat.seat_height_m ?? sy;

    for (const prop of this.sceneProps) {
      const [px, py, pz] = prop.position;
      const [dw, dh, dd] = prop.dimensions;
      // Ignore flat papers/folders lying flush on the table (< 10cm tall)
      if (dh < 0.10) continue;
      const propTop = py + dh * 0.5;
      const propBot = py - dh * 0.5;
      // Must overlap seated hand-reach elevation band above the seat pan
      if (propTop < seatY + 0.28 || propBot > seatY + 0.65) continue;

      const dx = px - sx;
      const dz = pz - sz;
      const fwd = dx * fx + dz * fz;
      const lat = Math.abs(dx * rx + dz * rz);
      const halfRad = 0.5 * Math.hypot(dw, dd);

      if (fwd > 0.14 && fwd - halfRad < 0.58 && lat < 0.28 + halfRad * 0.6) {
        return true;
      }
    }
    return false;
  }

  async loadSpriteAtlas(baseUrl = '/characters/detective_25d'): Promise<boolean> {
    try {
      const resp = await fetch(`${baseUrl}/atlas.json`, { cache: 'no-cache' });
      if (!resp.ok) {
        console.warn(`[DetectiveCharacter] Sprite atlas not found (${resp.status}) at ${baseUrl}/atlas.json`);
        return false;
      }
      const manifest = (await resp.json()) as SpriteAtlasManifest;
      const albedoFiles = new Set<string>();
      const walkSheets = manifest.animations.walk?.sheets;
      const collect = (frames?: Record<string, string[]>, skipDirs?: Record<string, unknown>) => {
        if (!frames) return;
        for (const [dirKey, list] of Object.entries(frames)) {
          if (skipDirs && dirKey in skipDirs) continue;
          for (const fname of list) albedoFiles.add(fname);
        }
      };
      collect(manifest.animations.idle?.frames);
      // Skip legacy individual walk frames when packed 20-frame Omni sheets exist for that direction (3.5x faster load!)
      collect(manifest.animations.walk?.frames, walkSheets);
      collect(manifest.animations.sit_sofa?.frames);
      collect(manifest.animations.sit_chair?.frames);

      const loader = new THREE.TextureLoader();
      const loadTex = (url: string, isSRGB: boolean): Promise<THREE.Texture> =>
        new Promise((resolve, reject) => {
          loader.load(
            url,
            (tex) => {
              tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
              tex.generateMipmaps = false;
              tex.minFilter = THREE.LinearFilter;
              tex.magFilter = THREE.LinearFilter;
              tex.wrapS = THREE.ClampToEdgeWrapping;
              tex.wrapT = THREE.ClampToEdgeWrapping;
              tex.needsUpdate = true;
              resolve(tex);
            },
            undefined,
            (err) => reject(err)
          );
        });

      const tasks: Promise<void>[] = [];
      for (const fname of albedoFiles) {
        tasks.push(
          loadTex(`${baseUrl}/${fname}`, true).then((tex) => {
            this.spriteTextures.set(fname, tex);
          })
        );
        const aux = manifest.frame_maps?.[fname];
        if (aux?.depth) {
          tasks.push(
            loadTex(`${baseUrl}/${aux.depth}`, false).then((tex) => {
              this.spriteDepthTextures.set(fname, tex);
            })
          );
        }
        if (aux?.normal) {
          tasks.push(
            loadTex(`${baseUrl}/${aux.normal}`, false).then((tex) => {
              this.spriteNormalTextures.set(fname, tex);
            })
          );
        }
      }
      // Also preload any packed 20-frame Omni sprite sheets (`animations.walk.sheets`)
      if (walkSheets) {
        for (const spec of Object.values(walkSheets)) {
          tasks.push(
            loadTex(`${baseUrl}/${spec.file}`, true).then((tex) => {
              this.spriteTextures.set(spec.file, tex);
            })
          );
          if (spec.depth) {
            tasks.push(
              loadTex(`${baseUrl}/${spec.depth}`, false).then((tex) => {
                this.spriteDepthTextures.set(spec.file, tex);
              })
            );
          }
          if (spec.normal) {
            tasks.push(
              loadTex(`${baseUrl}/${spec.normal}`, false).then((tex) => {
                this.spriteNormalTextures.set(spec.file, tex);
              })
            );
          }
        }
      }
      await Promise.all(tasks);

      this.spriteAtlas = manifest;
      this.spriteMat.uniforms.uDepthMaxHalfM.value = manifest.depth_max_half_thickness_m ?? 0.35;

      const [fw, fh] = manifest.frame_size;
      const pivotV = manifest.pivot_uv[1] ?? 0.96875;
      const planeH =
        manifest.plane_height_m ??
        manifest.world_height_m * (fh / (manifest.stand_height_px ?? 460));
      const planeW = planeH * (fw / fh);

      const newGeo = new THREE.PlaneGeometry(planeW, planeH);
      newGeo.translate(0, planeH * (pivotV - 0.5), 0);
      this.spriteMesh.geometry.dispose();
      this.spriteMesh.geometry = newGeo;
      this.castShadowMesh.geometry.dispose();
      this.castShadowMesh.geometry = newGeo.clone();
      this.castShadowMat.uniforms.uCharHeightM.value = manifest.world_height_m ?? 1.63;

      this.spriteReady = true;
      this.applySpriteFrame('idle_S.png', false, 0, 1);
      this.setRenderStyle(this.renderStyle);
      return true;
    } catch (err) {
      console.warn('[DetectiveCharacter] Failed to load 2.5D sprite atlas:', err);
      return false;
    }
  }

  private applySpriteFrame(
    frameName: string,
    flipX: boolean,
    offsetY: number,
    breatheScaleY: number,
    offsetX = 0,
    offsetZ = 0,
    uvOffX = 0,
    uvOffY = 0,
    uvScaleX = 1,
    uvScaleY = 1
  ): void {
    const u = this.spriteMat.uniforms;
    const tex = this.spriteTextures.get(frameName);
    if (tex && u.uMap.value !== tex) {
      u.uMap.value = tex;
      this.castShadowMat.uniforms.uMap.value = tex;
    }
    const dTex = this.spriteDepthTextures.get(frameName) ?? this.neutralDepthTex;
    if (u.uDepthMap.value !== dTex) {
      u.uDepthMap.value = dTex;
    }
    const nTex = this.spriteNormalTextures.get(frameName) ?? this.neutralNormalTex;
    if (u.uNormalMap.value !== nTex) {
      u.uNormalMap.value = nTex;
    }
    (u.uUvRect.value as THREE.Vector4).set(uvOffX, uvOffY, uvScaleX, uvScaleY);
    (this.castShadowMat.uniforms.uUvRect.value as THREE.Vector4).set(uvOffX, uvOffY, uvScaleX, uvScaleY);

    this.currentSpriteFrameKey = frameName;
    this.currentSpriteFlipped = flipX;
    this.spriteMesh.scale.set(flipX ? -1 : 1, breatheScaleY, 1);
    this.spriteMesh.position.set(offsetX, offsetY, offsetZ);
    this.castShadowMat.uniforms.uFlipX.value = flipX ? -1.0 : 1.0;
    this.castShadowMesh.position.set(offsetX, 0, offsetZ);
  }

  private updateSpriteVisuals(camera?: THREE.Camera): void {
    if (!this.spriteReady || !this.spriteAtlas) return;

    // 1. Y-axis billboarding & camera matrix sync for volumetric gl_FragDepth + floor cast shadow
    let vx = 0;
    let vz = 1;
    let camYaw = 0;
    if (camera) {
      const dxCam = camera.position.x - this.group.position.x;
      const dzCam = camera.position.z - this.group.position.z;
      camYaw = Math.atan2(dxCam, dzCam);
      this.spriteRoot.rotation.y = camYaw - this.group.rotation.y;
      const len = Math.hypot(dxCam, dzCam);
      if (len > 1e-4) {
        vx = dxCam / len;
        vz = dzCam / len;
      }
      (this.spriteMat.uniforms.uViewMat.value as THREE.Matrix4).copy(camera.matrixWorldInverse);
      (this.spriteMat.uniforms.uProjMat.value as THREE.Matrix4).copy(camera.projectionMatrix);
      (this.spriteMat.uniforms.uActiveCamPos.value as THREE.Vector3).copy(camera.position);
    } else {
      this.spriteRoot.rotation.y = -this.group.rotation.y;
    }

    // Update dynamic cast floor shadow direction (matches swivel chair shadow from window/lamp; tracks T16 light!)
    // Default room light comes from rainy windows (-X, -Z) -> casts soft shadow toward (+0.85, +0.38) in world XZ
    let shWorldX = 0.85;
    let shWorldZ = 0.38;
    let shOpacity = 0.62;
    if (this.relightCache?.enabled) {
      const useFlash = this.relightCache.flashlightEnabled;
      const useLamp = this.relightCache.lampEnabled;
      if (useFlash || useLamp) {
        const lp = useFlash ? this.relightCache.flashlightPosition : this.relightCache.lampPosition;
        const dxL = this.group.position.x - lp[0];
        const dzL = this.group.position.z - lp[2];
        const dHoriz = Math.hypot(dxL, dzL);
        if (dHoriz > 0.08) {
          const stretch = THREE.MathUtils.clamp(dHoriz / Math.max(0.55, lp[1] + 0.45), 0.55, 1.35);
          shWorldX = (dxL / dHoriz) * stretch;
          shWorldZ = (dzL / dHoriz) * stretch;
        }
        shOpacity = 0.72;
      } else {
        shOpacity = 0.36;
      }
    }
    // Transform world XZ shadow vector into spriteRoot's local XZ (rotated by camYaw around Y)
    const cosY = Math.cos(camYaw);
    const sinY = Math.sin(camYaw);
    const shLocalX = shWorldX * cosY - shWorldZ * sinY;
    const shLocalZ = shWorldX * sinY + shWorldZ * cosY;
    (this.castShadowMat.uniforms.uShadowDirLocal.value as THREE.Vector2).set(shLocalX, shLocalZ);

    const isSeatedNow =
      this.state === 'seated' ||
      (this.state === 'sitting_down' && this.transitionProgress >= 0.48) ||
      (this.state === 'standing_up' && this.transitionProgress <= 0.48);
    // Hide long torso cast shadow while seated (contact shadow under boots stays crisp)
    this.castShadowMesh.visible = !isSeatedNow;
    this.castShadowMat.uniforms.uShadowOpacity.value = shOpacity * this.fadeOpacity;

    // 2. 8-direction sector selection WITH +-8 deg hysteresis to prevent A* diagonal flicker
    const fx = Math.sin(this.group.rotation.y);
    const fz = Math.cos(this.group.rotation.y);
    const dotFront = fx * vx + fz * vz;
    const dotRight = fx * vz - fz * vx;
    const relDeg = THREE.MathUtils.radToDeg(Math.atan2(dotRight, dotFront));

    const sectorCenters = [0, 45, 90, 135, 180, -135, -90, -45];
    const sectorDirs: SpriteDirection5[] = ['S', 'SE', 'E', 'NE', 'N', 'NE', 'E', 'SE'];
    const sectorFlips = [false, false, false, false, false, true, true, true];

    const angleDiffDeg = (a: number, b: number): number => {
      const d = ((a - b + 540) % 360) - 180;
      return Math.abs(d);
    };

    const hysteresisDeg = 8.0;
    if (angleDiffDeg(relDeg, sectorCenters[this.currentSectorIdx]) > 22.5 + hysteresisDeg) {
      let bestIdx = 0;
      let bestDist = 999;
      for (let i = 0; i < 8; i++) {
        const d = angleDiffDeg(relDeg, sectorCenters[i]);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
      this.currentSectorIdx = bestIdx;
    }

    const dir = sectorDirs[this.currentSectorIdx];
    const flip = sectorFlips[this.currentSectorIdx];
    this.currentSpriteDir = dir;

    const anims = this.spriteAtlas.animations;
    const isSeatedPose =
      this.state === 'seated' ||
      (this.state === 'sitting_down' && this.transitionProgress >= 0.48) ||
      (this.state === 'standing_up' && this.transitionProgress <= 0.48);

    if (isSeatedPose) {
      const seat = this.targetSeat;
      const seatSpan = seat?.seat_span_xz_m ?? 0.7;
      const isCompactChair = seatSpan <= 1.05;
      // Automatically switch from forward desk-reach arms (`sit_chair`) to clean hands-on-lap (`sit_sofa`)
      // whenever a bulky 3D prop (briefcase, telephone, etc.) occupies the tabletop right in front of the chair!
      const useDeskReachPose = isCompactChair && !(seat ? this.hasFrontPropObstruction(seat) : false);
      const sitAnim = useDeskReachPose
        ? (anims.sit_chair ?? anims.sit_sofa)
        : (anims.sit_sofa ?? anims.sit_chair);
      const sitFrames = sitAnim?.frames.default ?? [];
      if (sitFrames.length > 0) {
        const breathe = 1 + Math.sin(this.idleTime * 1.6) * 0.004;

        // Project seat's 3D facing vector onto camera-right (vz, -vx) so seated sprite
        // ALWAYS mirrors to match the physical orientation of ANY chair/sofa/bed in ANY room!
        const seatFx = seat ? Math.sin(seat.facing_yaw_rad) : 1;
        const seatFz = seat ? Math.cos(seat.facing_yaw_rad) : 0;
        const screenDotRight = seatFx * vz - seatFz * vx;
        const desiredDir = screenDotRight >= 0 ? 1 : -1; // +1 = screen-right, -1 = screen-left
        // Base native facing direction on the ACTUAL sprite chosen (sit_chair_sw faces left -1, sit_sofa_se faces right +1)
        const nativeDir = useDeskReachPose ? -1 : 1;
        const sitFlipX = desiredDir !== nativeDir;

        // Height-adaptive vertical alignment from actual compiled seat_height_m (sprite hip sits at ~0.445m;
        // supports low chairs ~0.42m up through tall motel beds ~0.65-0.70m without sinking into the mattress!)
        const seatH = seat?.seat_height_m ?? 0.45;
        const offsetY = THREE.MathUtils.clamp(seatH - 0.445, -0.03, 0.28);
        // Facing-signed horizontal alignment so pelvis rests squarely over seat_center (never offset backwards)
        const forwardAlignX = isCompactChair ? 0.055 : 0.09;
        const offsetX = desiredDir * forwardAlignX;
        // Subtle camera-ray clearance keeps hips cleanly on top of cushion/blanket folds without floating off
        const offsetZ = isCompactChair ? 0.075 : 0.09;

        this.applySpriteFrame(sitFrames[0], sitFlipX, offsetY, breathe, offsetX, offsetZ);
        return;
      }
    }

    if (this.state === 'walking' || this.state === 'approaching_seat') {
      const strideM = this.spriteAtlas.stride_cycle_m ?? 1.32;
      const phase = ((this.walkDistanceM / strideM) % 1 + 1) % 1;

      // Prefer 20-frame packed Omni video-to-sprite sheet if available for this direction!
      const packed = anims.walk?.sheets?.[dir];
      if (packed && this.spriteTextures.has(packed.file)) {
        const idx = Math.floor(phase * packed.count) % packed.count;
        const col = idx % packed.cols;
        const row = Math.floor(idx / packed.cols);
        const uScale = 1 / packed.cols;
        const vScale = 1 / packed.rows;
        const uOff = col * uScale;
        const vOff = (packed.rows - 1 - row) * vScale;
        this.applySpriteFrame(packed.file, flip, 0, 1.0, 0, 0, uOff, vOff, uScale, vScale);
        return;
      }

      const walkFrames = anims.walk?.frames[dir] ?? anims.walk?.frames.SE ?? anims.idle.frames[dir];
      if (walkFrames && walkFrames.length > 0) {
        const idx = Math.floor(phase * walkFrames.length) % walkFrames.length;
        this.applySpriteFrame(walkFrames[idx], flip, 0, 1.0);
        return;
      }
    }

    // Standing / Idle
    const idleFrames = anims.idle?.frames[dir] ?? anims.idle?.frames.S;
    if (idleFrames && idleFrames.length > 0) {
      const breathe = 1 + Math.sin(this.idleTime * 1.9) * 0.004;
      this.applySpriteFrame(idleFrames[0], flip, 0, breathe);
    }
  }

  getPositionXZ(): Vec2 {
    return [this.group.position.x, this.group.position.z];
  }

  getWorldZ(): number {
    return this.group.position.z;
  }

  getYaw(): number {
    return this.group.rotation.y;
  }

  getActiveSeat(): SeatingAnchor | null {
    return this.state === 'seated' || this.state === 'sitting_down' ? this.targetSeat : null;
  }

  getRemainingWaypoints(): Vec2[] {
    if (this.state !== 'walking' && this.state !== 'approaching_seat') return [];
    const pts: Vec2[] = [[this.group.position.x, this.group.position.z]];
    for (let i = this.waypointIdx; i < this.waypoints.length; i++) {
      pts.push(this.waypoints[i]);
    }
    return pts;
  }

  teleport(x: number, z: number, yaw?: number): void {
    this.state = 'idle';
    this.targetSeat = null;
    this.pendingCommand = null;
    this.waypoints = [];
    this.group.position.set(x, 0, z);
    if (yaw !== undefined) this.group.rotation.y = yaw;
    this.pelvis.position.set(0, this.standingPelvisY, 0);
    this.applyStandingPose(0);
  }

  setOnFootstep(cb: (() => void) | null): void {
    this.onFootstepCb = cb;
  }

  setFadeOpacity(alpha: number): void {
    this.fadeOpacity = Math.max(0, Math.min(1, alpha));
    this.group.visible = this.fadeOpacity > 0.01;
    this.spriteMat.uniforms.uFadeOpacity.value = this.fadeOpacity;
    this.spriteMat.transparent = true;
    this.shadowMat.opacity = 0.85 * this.fadeOpacity;
    this.blockRig.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.material instanceof THREE.MeshStandardMaterial) {
        obj.material.transparent = this.fadeOpacity < 0.99;
        obj.material.opacity = this.fadeOpacity;
      }
    });
  }

  sitImmediate(seat: SeatingAnchor): void {
    this.pendingCommand = null;
    this.onArrivalCb = null;
    this.waypoints = [];
    this.targetSeat = seat;

    const fx = Math.sin(seat.facing_yaw_rad);
    const fz = Math.cos(seat.facing_yaw_rad);
    const backOffset = 0.05;
    this.group.position.set(
      seat.seat_center[0] - fx * backOffset,
      0,
      seat.seat_center[2] - fz * backOffset
    );
    this.group.rotation.y = seat.facing_yaw_rad;

    const seatH = Math.max(0.32, Math.min(0.62, seat.seat_height_m));
    this.seatTargetPelvisY = seatH + 0.068;
    const thighLen = 0.41;
    const shinAndShoe = 0.47;
    const cosThigh = Math.max(-0.04, Math.min(0.45, (this.seatTargetPelvisY - shinAndShoe) / thighLen));
    this.seatTargetHipX = -Math.acos(cosThigh);

    this.state = 'seated';
    this.applySeatedBlend(1, this.idleTime);
    this.setFadeOpacity(1);
  }

  walkAlongPath(path: Vec2[], onArrival?: () => void): void {
    if (path.length === 0) {
      onArrival?.();
      return;
    }
    this.onArrivalCb = onArrival ?? null;
    if (this.state === 'seated' || this.state === 'sitting_down') {
      this.pendingCommand = { type: 'walk', path };
      this.beginStandingUp();
      return;
    }
    this.pendingCommand = null;
    this.targetSeat = null;
    this.waypoints = path;
    this.waypointIdx = 0;
    this.state = 'walking';
  }

  sitOnSeat(seat: SeatingAnchor, approachPath: Vec2[]): void {
    this.onArrivalCb = null;
    if (this.state === 'seated' && this.targetSeat?.seat_id === seat.seat_id) {
      return;
    }
    if (this.state === 'seated' || this.state === 'sitting_down') {
      this.pendingCommand = { type: 'seat', path: approachPath, seat };
      this.beginStandingUp();
      return;
    }
    this.pendingCommand = null;
    this.targetSeat = seat;
    if (approachPath.length > 0) {
      this.waypoints = approachPath;
      this.waypointIdx = 0;
      this.state = 'approaching_seat';
    } else {
      this.beginSittingDown(seat);
    }
  }

  standUp(): void {
    if (this.state === 'seated' || this.state === 'sitting_down') {
      this.pendingCommand = null;
      this.beginStandingUp();
    }
  }

  private beginSittingDown(seat: SeatingAnchor): void {
    this.state = 'sitting_down';
    this.transitionProgress = 0;
    this.transStartPos.copy(this.group.position);

    // Seat pelvis slightly back along seat's backward vector so thighs rest squarely over cushion
    const fx = Math.sin(seat.facing_yaw_rad);
    const fz = Math.cos(seat.facing_yaw_rad);
    const backOffset = 0.05;
    this.transEndPos.set(
      seat.seat_center[0] - fx * backOffset,
      0,
      seat.seat_center[2] - fz * backOffset
    );
    this.transStartYaw = this.group.rotation.y;
    this.transEndYaw = seat.facing_yaw_rad;

    // Exact geometric seating height & thigh angle so feet meet floor without sinking or floating
    const seatH = Math.max(0.32, Math.min(0.62, seat.seat_height_m));
    this.seatTargetPelvisY = seatH + 0.068;
    const thighLen = 0.41;
    const shinAndShoe = 0.47;
    const cosThigh = Math.max(-0.04, Math.min(0.45, (this.seatTargetPelvisY - shinAndShoe) / thighLen));
    this.seatTargetHipX = -Math.acos(cosThigh);
  }

  private beginStandingUp(): void {
    if (!this.targetSeat) {
      this.state = 'idle';
      return;
    }
    this.state = 'standing_up';
    this.transitionProgress = 0;
    this.transStartPos.copy(this.group.position);
    this.transEndPos.set(this.targetSeat.approach_point[0], 0, this.targetSeat.approach_point[2]);
    this.transStartYaw = this.group.rotation.y;
    this.transEndYaw = this.targetSeat.facing_yaw_rad;
  }

  private applyStandingPose(t: number): void {
    const breath = Math.sin(t * 1.9);
    this.pelvis.position.y = this.standingPelvisY + breath * 0.004;
    this.pelvis.rotation.set(0, 0, 0);
    this.torso.rotation.set(0.02 + breath * 0.01, 0, 0);
    this.headGroup.rotation.set(0.03, Math.sin(t * 0.55) * 0.14, 0);

    this.leftHip.rotation.set(0, 0, 0.02);
    this.rightHip.rotation.set(0, 0, -0.02);
    this.leftKnee.rotation.set(0.04, 0, 0);
    this.rightKnee.rotation.set(0.04, 0, 0);

    this.leftShoulder.rotation.set(0.06, 0, 0.09);
    this.rightShoulder.rotation.set(0.06, 0, -0.09);
    this.leftElbow.rotation.set(-0.22, 0, 0);
    this.rightElbow.rotation.set(-0.22, 0, 0);

    this.coatSkirtLeft.rotation.set(0, 0, 0.03);
    this.coatSkirtRight.rotation.set(0, 0, -0.03);
    this.shadowMat.opacity = 0.85 * this.fadeOpacity;
  }

  private applyWalkingPose(phase: number): void {
    const s = Math.sin(phase);
    const c = Math.cos(phase);

    this.pelvis.position.y = this.standingPelvisY + Math.abs(c) * 0.028 - 0.014;
    this.pelvis.rotation.set(0.03, s * 0.07, -s * 0.025);
    this.torso.rotation.set(0.06, -s * 0.09, 0);
    this.headGroup.rotation.set(-0.02, s * 0.04, 0);

    // Legs alternate
    this.leftHip.rotation.set(s * 0.52, 0, 0.02);
    this.rightHip.rotation.set(-s * 0.52, 0, -0.02);
    this.leftKnee.rotation.set(Math.max(0.05, -c * 0.55 + 0.15), 0, 0);
    this.rightKnee.rotation.set(Math.max(0.05, c * 0.55 + 0.15), 0, 0);

    // Opposite arms swing naturally
    this.leftShoulder.rotation.set(-s * 0.42, 0, 0.10);
    this.rightShoulder.rotation.set(s * 0.42, 0, -0.10);
    this.leftElbow.rotation.set(-0.28 - Math.max(0, s) * 0.25, 0, 0);
    this.rightElbow.rotation.set(-0.28 - Math.max(0, -s) * 0.25, 0, 0);

    // Coat flaps trail leg swing
    this.coatSkirtLeft.rotation.set(Math.min(0.18, s * 0.22), 0, 0.06);
    this.coatSkirtRight.rotation.set(Math.min(0.18, -s * 0.22), 0, -0.06);
    this.shadowMat.opacity = 0.80 * this.fadeOpacity;
  }

  private applySeatedBlend(blend: number, t: number): void {
    const b = smoothstep(blend);
    const breath = Math.sin(t * 1.6);

    this.pelvis.position.y = THREE.MathUtils.lerp(this.standingPelvisY, this.seatTargetPelvisY, b);
    this.pelvis.rotation.set(0, 0, 0);
    this.torso.rotation.set(THREE.MathUtils.lerp(0.02, -0.06 + breath * 0.012, b), 0, 0);
    this.headGroup.rotation.set(
      THREE.MathUtils.lerp(0.03, 0.06, b),
      Math.sin(t * 0.45) * 0.18 * b,
      0
    );

    const hipX = THREE.MathUtils.lerp(0, this.seatTargetHipX, b);
    const kneeX = THREE.MathUtils.lerp(0.04, -this.seatTargetHipX + 0.04, b);
    this.leftHip.rotation.set(hipX, 0.08 * b, 0.05 * b);
    this.rightHip.rotation.set(hipX, -0.08 * b, -0.05 * b);
    this.leftKnee.rotation.set(kneeX, 0, 0);
    this.rightKnee.rotation.set(kneeX, 0, 0);

    // Rest hands naturally forward on lap/armrests
    this.leftShoulder.rotation.set(THREE.MathUtils.lerp(0.06, -0.45, b), 0, THREE.MathUtils.lerp(0.09, 0.16, b));
    this.rightShoulder.rotation.set(THREE.MathUtils.lerp(0.06, -0.45, b), 0, THREE.MathUtils.lerp(-0.09, -0.16, b));
    this.leftElbow.rotation.set(THREE.MathUtils.lerp(-0.22, -0.82, b), 0, -0.18 * b);
    this.rightElbow.rotation.set(THREE.MathUtils.lerp(-0.22, -0.82, b), 0, 0.18 * b);

    // Coat flaps drape forward along thighs when seated
    this.coatSkirtLeft.rotation.set(hipX * 0.62, 0, 0.12 * b);
    this.coatSkirtRight.rotation.set(hipX * 0.62, 0, -0.12 * b);

    this.shadowMat.opacity = THREE.MathUtils.lerp(0.85, 0.35, b) * this.fadeOpacity;
  }

  update(dt: number, camera?: THREE.Camera): void {
    const safeDt = Math.min(dt, 0.05);
    this.idleTime += safeDt;

    if (this.state === 'idle') {
      this.applyStandingPose(this.idleTime);
      this.updateSpriteVisuals(camera);
      return;
    }

    if (this.state === 'walking' || this.state === 'approaching_seat') {
      if (this.waypointIdx >= this.waypoints.length) {
        if (this.state === 'approaching_seat' && this.targetSeat) {
          this.beginSittingDown(this.targetSeat);
        } else {
          this.state = 'idle';
          const cb = this.onArrivalCb;
          this.onArrivalCb = null;
          cb?.();
        }
        this.updateSpriteVisuals(camera);
        return;
      }

      const [tx, tz] = this.waypoints[this.waypointIdx];
      const dx = tx - this.group.position.x;
      const dz = tz - this.group.position.z;
      const dist = Math.hypot(dx, dz);

      if (dist < 0.04) {
        this.group.position.x = tx;
        this.group.position.z = tz;
        this.waypointIdx++;
        if (this.waypointIdx >= this.waypoints.length) {
          if (this.state === 'approaching_seat' && this.targetSeat) {
            this.beginSittingDown(this.targetSeat);
          } else {
            this.state = 'idle';
            const cb = this.onArrivalCb;
            this.onArrivalCb = null;
            cb?.();
          }
          this.updateSpriteVisuals(camera);
          return;
        }
      } else {
        const step = Math.min(dist, this.walkSpeed * safeDt);
        this.group.position.x += (dx / dist) * step;
        this.group.position.z += (dz / dist) * step;

        const targetYaw = Math.atan2(dx, dz);
        this.group.rotation.y = lerpAngle(this.group.rotation.y, targetYaw, Math.min(1, safeDt * 11));
        const prevStepIdx = Math.floor(this.walkPhase / Math.PI);
        this.walkPhase += safeDt * 7.6;
        const nextStepIdx = Math.floor(this.walkPhase / Math.PI);
        if (nextStepIdx > prevStepIdx && this.fadeOpacity > 0.1) {
          this.onFootstepCb?.();
        }
        this.walkDistanceM += step;
        this.applyWalkingPose(this.walkPhase);
      }
      this.updateSpriteVisuals(camera);
      return;
    }

    if (this.state === 'sitting_down') {
      this.transitionProgress = Math.min(1, this.transitionProgress + safeDt / this.sitDuration);
      const s = smoothstep(this.transitionProgress);
      this.group.position.lerpVectors(this.transStartPos, this.transEndPos, s);
      this.group.rotation.y = lerpAngle(this.transStartYaw, this.transEndYaw, s);
      this.applySeatedBlend(this.transitionProgress, this.idleTime);
      if (this.transitionProgress >= 1) {
        this.state = 'seated';
      }
      this.updateSpriteVisuals(camera);
      return;
    }

    if (this.state === 'seated') {
      this.applySeatedBlend(1, this.idleTime);
      this.updateSpriteVisuals(camera);
      return;
    }

    if (this.state === 'standing_up') {
      this.transitionProgress = Math.min(1, this.transitionProgress + safeDt / this.standDuration);
      const s = smoothstep(this.transitionProgress);
      this.group.position.lerpVectors(this.transStartPos, this.transEndPos, s);
      this.group.rotation.y = lerpAngle(this.transStartYaw, this.transEndYaw, s);
      this.applySeatedBlend(1 - this.transitionProgress, this.idleTime);

      if (this.transitionProgress >= 1) {
        const cmd = this.pendingCommand;
        const arrival = this.onArrivalCb;
        this.pendingCommand = null;
        this.targetSeat = null;
        if (cmd) {
          if (cmd.type === 'walk') {
            this.walkAlongPath(cmd.path, arrival ?? undefined);
          } else if (cmd.type === 'seat' && cmd.seat) {
            this.sitOnSeat(cmd.seat, cmd.path);
          }
        } else {
          this.state = 'idle';
        }
      }
      this.updateSpriteVisuals(camera);
    }
  }
}
