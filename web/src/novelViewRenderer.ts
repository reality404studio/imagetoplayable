import * as THREE from 'three';
import type { LoadedScene } from './sceneLoader';
import type { KeyState, LinkedView, NovelViewId } from './types';

const NOVEL_VERTEX = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const NOVEL_FRAGMENT = /* glsl */ `
precision highp float;

uniform sampler2D uRgbTex;
uniform sampler2D uDepthTex;
uniform sampler2D uDepthVisTex;
uniform float uShowDepthVis;
uniform float uMaxDepth;
uniform float uRefInvDepth;
uniform vec2 uParallax;
uniform float uParallaxStrength;

in vec2 vUv;
out vec4 fragColor;

vec3 linearToSrgb(vec3 c) {
  vec3 clamped = max(c, vec3(0.0));
  vec3 low = clamped * 12.92;
  vec3 high = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
  return mix(low, high, step(vec3(0.0031308), clamped));
}

float decodeDepth(vec2 uv) {
  vec4 rg = texture(uDepthTex, clamp(uv, 0.001, 0.999));
  float raw16 = floor(rg.r * 255.0 + 0.5) * 256.0 + floor(rg.g * 255.0 + 0.5);
  return clamp((raw16 / 65535.0) * uMaxDepth, 0.35, uMaxDepth);
}

void main() {
  // Slight 4.5% safe crop so depth-parallax shift never stretches image borders
  vec2 baseUv = (vUv - 0.5) * 0.955 + 0.5;

  // 3-step iterative relief parallax using inverse depth centered on scene median depth
  vec2 uv = baseUv;
  vec2 shift = vec2(0.0);
  for (int i = 0; i < 3; i++) {
    float d = decodeDepth(uv);
    float invD = clamp(1.0 / max(d, 0.40), 0.05, 1.85);
    float disp = clamp(invD - uRefInvDepth, -0.75, 0.85);
    vec2 nextShift = uParallax * uParallaxStrength * disp;
    shift = mix(shift, nextShift, 0.65);
    uv = clamp(baseUv - shift, 0.001, 0.999);
  }

  vec3 colLin = uShowDepthVis > 0.5
    ? texture(uDepthVisTex, uv).rgb
    : texture(uRgbTex, uv).rgb;

  // Subtle noir vignette framing for novel inspection views
  vec2 vig = vUv * 2.0 - 1.0;
  float vigFactor = 1.0 - dot(vig, vig) * 0.06;
  fragColor = vec4(linearToSrgb(colLin * vigFactor), 1.0);
}
`;

export class NovelViewRenderer {
  readonly scene = new THREE.Scene();
  private readonly loaded: LoadedScene;
  private readonly uniforms: Record<string, THREE.IUniform>;
  private readonly dummyCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  private activeViewId: NovelViewId = 'master';
  private showDepthVis = false;
  private loadToken = 0;

  private readonly targetParallax = new THREE.Vector2(0, 0);
  private readonly currentParallax = new THREE.Vector2(0, 0);

  constructor(loaded: LoadedScene) {
    this.loaded = loaded;

    this.uniforms = {
      uRgbTex: { value: loaded.textures.sourceRgb },
      uDepthTex: { value: loaded.textures.depthRg8 },
      uDepthVisTex: { value: loaded.textures.depthVis },
      uShowDepthVis: { value: 0.0 },
      uMaxDepth: { value: loaded.scene.depth_map.max_depth_m },
      uRefInvDepth: { value: 0.5 },
      uParallax: { value: new THREE.Vector2(0, 0) },
      uParallaxStrength: { value: 0.028 },
    };

    const mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: NOVEL_VERTEX,
      fragmentShader: NOVEL_FRAGMENT,
      uniforms: this.uniforms,
      depthTest: false,
      depthWrite: false,
    });

    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
    quad.frustumCulled = false;
    this.scene.add(quad);
  }

  getActiveViewId(): NovelViewId {
    return this.activeViewId;
  }

  isActive(): boolean {
    return this.activeViewId !== 'master';
  }

  getLinkedViewMeta(viewId: NovelViewId): LinkedView | null {
    if (viewId === 'master') return null;
    return this.loaded.scene.linked_views.find((v) => v.view_id === viewId) ?? null;
  }

  setShowDepthVis(show: boolean): void {
    this.showDepthVis = show;
    this.uniforms.uShowDepthVis.value = show ? 1.0 : 0.0;
  }

  getShowDepthVis(): boolean {
    return this.showDepthVis;
  }

  /**
   * Sets normalized pointer target for 2.5D depth parallax (nx, ny in [-1, +1]).
   */
  setPointerNormalized(nx: number, ny: number): void {
    this.targetParallax.set(
      THREE.MathUtils.clamp(nx, -1, 1),
      THREE.MathUtils.clamp(ny, -1, 1)
    );
  }

  resetParallax(): void {
    this.targetParallax.set(0, 0);
  }

  async activateView(viewId: NovelViewId, keyState: KeyState, photoTaken = false): Promise<void> {
    this.activeViewId = viewId;
    this.targetParallax.set(0, 0);
    this.currentParallax.set(0, 0);
    (this.uniforms.uParallax.value as THREE.Vector2).set(0, 0);

    if (viewId === 'master') return;

    const meta = this.getLinkedViewMeta(viewId);
    if (!meta) return;

    const token = ++this.loadToken;
    let rgbPath = meta.rgb_web;
    if (
      viewId === 'view_under_desk' &&
      keyState === 'acquired' &&
      this.loaded.scene.room_states?.key.under_desk_taken_web
    ) {
      rgbPath = this.loaded.scene.room_states.key.under_desk_taken_web;
    } else if (
      viewId === 'view_desk_seated' &&
      photoTaken &&
      this.loaded.scene.room_states?.desk_seated_no_photo?.web
    ) {
      rgbPath = this.loaded.scene.room_states.desk_seated_no_photo.web;
    }

    const [rgbTex, depthTex, depthVisTex] = await Promise.all([
      this.loaded.loadWebTexture(rgbPath, { nearest: false, srgb: true }),
      this.loaded.loadWebTexture(meta.depth_rg8_web, { nearest: true, srgb: false }),
      this.loaded.loadWebTexture(meta.depth_vis_web, { nearest: false, srgb: true }),
    ]);

    if (token !== this.loadToken || this.activeViewId !== viewId) return;

    const medianDepth = meta.depth_stats_m?.median ?? 2.0;
    this.uniforms.uRgbTex.value = rgbTex;
    this.uniforms.uDepthTex.value = depthTex;
    this.uniforms.uDepthVisTex.value = depthVisTex;
    this.uniforms.uRefInvDepth.value = THREE.MathUtils.clamp(1.0 / Math.max(medianDepth, 0.6), 0.15, 1.1);
  }

  async refreshUnderDeskKeyTexture(keyState: KeyState): Promise<void> {
    if (this.activeViewId !== 'view_under_desk') return;
    const meta = this.getLinkedViewMeta('view_under_desk');
    if (!meta) return;

    const token = ++this.loadToken;
    const rgbPath =
      keyState === 'acquired' && this.loaded.scene.room_states?.key.under_desk_taken_web
        ? this.loaded.scene.room_states.key.under_desk_taken_web
        : meta.rgb_web;

    const rgbTex = await this.loaded.loadWebTexture(rgbPath, { nearest: false, srgb: true });
    if (token !== this.loadToken || this.activeViewId !== 'view_under_desk') return;
    this.uniforms.uRgbTex.value = rgbTex;
  }

  async refreshDeskSeatedPhotoTexture(photoTaken: boolean): Promise<void> {
    if (this.activeViewId !== 'view_desk_seated') return;
    const meta = this.getLinkedViewMeta('view_desk_seated');
    if (!meta) return;

    const token = ++this.loadToken;
    const rgbPath =
      photoTaken && this.loaded.scene.room_states?.desk_seated_no_photo?.web
        ? this.loaded.scene.room_states.desk_seated_no_photo.web
        : meta.rgb_web;

    const rgbTex = await this.loaded.loadWebTexture(rgbPath, { nearest: false, srgb: true });
    if (token !== this.loadToken || this.activeViewId !== 'view_desk_seated') return;
    this.uniforms.uRgbTex.value = rgbTex;
  }

  getActiveRgbImage(): HTMLImageElement | HTMLCanvasElement | null {
    const tex = this.uniforms.uRgbTex.value as THREE.Texture | null;
    if (!tex || !tex.image) return null;
    return tex.image as HTMLImageElement | HTMLCanvasElement;
  }

  update(dt: number): void {
    const blend = 1 - Math.exp(-Math.min(dt, 0.05) * 8.5);
    this.currentParallax.lerp(this.targetParallax, blend);
    (this.uniforms.uParallax.value as THREE.Vector2).copy(this.currentParallax);
  }

  render(renderer: THREE.WebGLRenderer): void {
    renderer.clear(true, true, true);
    renderer.render(this.scene, this.dummyCamera);
  }
}
