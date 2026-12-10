import * as THREE from 'three';
import type { LoadedScene } from './sceneLoader';

export interface RoomCompositeFlags {
  lampOn: boolean;
  photoRemoved: boolean;
  coatRemoved: boolean;
  phoneRemoved: boolean;
  drawerOpen: boolean;
  doorOpen: boolean;
}

interface RoiRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

// ROI bounds in master 2720x1530 coordinate space
const ROI_DRAWER_OPEN: RoiRect = { x0: 920, y0: 560, x1: 1690, y1: 1180 };
const ROI_PHOTO: RoiRect = { x0: 990, y0: 680, x1: 1420, y1: 870 };
const ROI_PHONE: RoiRect = { x0: 1100, y0: 650, x1: 1280, y1: 790 };
const ROI_COAT: RoiRect = { x0: 2420, y0: 440, x1: 2710, y1: 1040 };
const ROI_DOOR_OPEN: RoiRect = { x0: 2010, y0: 180, x1: 2510, y1: 1200 };

function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = (err) => reject(new Error(`Failed to load composite image ${url}: ${String(err)}`));
    img.src = url;
  });
}

/**
 * Multi-state 1920x1080 visual room compositor so Lamp-OFF, Photo-removed,
 * Coat-removed, Phone-removed, Drawer-open, and Door-open coexist cleanly.
 */
export class RoomComposite {
  readonly width = 1920;
  readonly height = 1080;
  readonly canvas: HTMLCanvasElement;
  readonly texture: THREE.CanvasTexture;

  private readonly ctx: CanvasRenderingContext2D;
  private readonly patchCanvas: HTMLCanvasElement;
  private readonly patchCtx: CanvasRenderingContext2D;
  private readonly loaded: LoadedScene;
  private readonly imageCache = new Map<string, Promise<HTMLImageElement>>();

  private composeToken = 0;

  constructor(loaded: LoadedScene) {
    this.loaded = loaded;

    this.canvas = document.createElement('canvas');
    this.canvas.width = this.width;
    this.canvas.height = this.height;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) throw new Error('Could not create 2D context for RoomComposite');
    this.ctx = ctx;

    this.patchCanvas = document.createElement('canvas');
    this.patchCanvas.width = this.width;
    this.patchCanvas.height = this.height;
    const patchCtx = this.patchCanvas.getContext('2d');
    if (!patchCtx) throw new Error('Could not create 2D patch context for RoomComposite');
    this.patchCtx = patchCtx;

    // Seed immediately from already-loaded sourceRgb image
    const baseImg = loaded.textures.sourceRgb.image as HTMLImageElement | undefined;
    if (baseImg) {
      this.ctx.drawImage(baseImg, 0, 0, this.width, this.height);
      this.imageCache.set(loaded.scene.source_image, Promise.resolve(baseImg));
    }

    this.texture = new THREE.CanvasTexture(this.canvas);
    this.texture.flipY = true;
    this.texture.wrapS = THREE.ClampToEdgeWrapping;
    this.texture.wrapT = THREE.ClampToEdgeWrapping;
    this.texture.generateMipmaps = false;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.magFilter = THREE.LinearFilter;
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.needsUpdate = true;
  }

  private getImage(relPath: string): Promise<HTMLImageElement> {
    const existing = this.imageCache.get(relPath);
    if (existing) return existing;
    const url = this.loaded.resolveAssetUrl(relPath);
    const promise = loadHtmlImage(url).catch((err) => {
      this.imageCache.delete(relPath);
      throw err;
    });
    this.imageCache.set(relPath, promise);
    return promise;
  }

  private drawFeatheredPatch(
    patchImg: HTMLImageElement,
    roiFull: RoiRect,
    featherPx = 14,
    darkenForLampOff = false
  ): void {
    const [fullW, fullH] = this.loaded.scene.image_size;
    const sx = this.width / fullW;
    const sy = this.height / fullH;

    const x0 = Math.max(0, Math.floor(roiFull.x0 * sx));
    const y0 = Math.max(0, Math.floor(roiFull.y0 * sy));
    const x1 = Math.min(this.width, Math.ceil(roiFull.x1 * sx));
    const y1 = Math.min(this.height, Math.ceil(roiFull.y1 * sy));
    const w = Math.max(4, x1 - x0);
    const h = Math.max(4, y1 - y0);

    const pCtx = this.patchCtx;
    pCtx.save();
    pCtx.clearRect(x0 - 4, y0 - 4, w + 8, h + 8);

    // 1. Draw the patch image slice into the scratch canvas
    pCtx.globalCompositeOperation = 'source-over';
    pCtx.filter = darkenForLampOff ? 'brightness(0.84) saturate(0.92)' : 'none';
    pCtx.drawImage(patchImg, 0, 0, this.width, this.height);
    pCtx.filter = 'none';

    // 2. Apply soft feathered alpha mask strictly inside the ROI
    pCtx.globalCompositeOperation = 'destination-in';
    const inset = Math.min(featherPx, Math.floor(Math.min(w, h) * 0.25));
    pCtx.fillStyle = '#ffffff';
    pCtx.filter = `blur(${Math.max(4, Math.round(inset * 0.85))}px)`;
    pCtx.fillRect(x0 + inset, y0 + inset, Math.max(2, w - inset * 2), Math.max(2, h - inset * 2));
    pCtx.filter = 'none';
    pCtx.restore();

    // 3. Blit only the feathered ROI onto main canvas
    this.ctx.drawImage(this.patchCanvas, x0, y0, w, h, x0, y0, w, h);
  }

  /**
   * Re-composites all active room states onto the 1920x1080 texture and marks GPU upload.
   */
  async compose(flags: RoomCompositeFlags): Promise<THREE.CanvasTexture> {
    const token = ++this.composeToken;
    const states = this.loaded.scene.room_states;
    const layers = this.loaded.scene.decomposed_layers ?? [];

    const basePath =
      !flags.lampOn && states?.lamp_off?.web
        ? states.lamp_off.web
        : this.loaded.scene.source_image;

    const patchJobs: Array<{ path: string; roi: RoiRect; feather: number; deskPatch: boolean }> = [];

    if (flags.drawerOpen && states?.drawer_open?.web) {
      patchJobs.push({ path: states.drawer_open.web, roi: ROI_DRAWER_OPEN, feather: 14, deskPatch: true });
    }
    if (flags.photoRemoved) {
      const layer = layers.find((l) => l.layer_id === 'photo');
      if (layer) {
        patchJobs.push({ path: layer.bg_removed_composited_web, roi: ROI_PHOTO, feather: 12, deskPatch: true });
      }
    }
    if (flags.phoneRemoved) {
      const layer = layers.find((l) => l.layer_id === 'phone');
      if (layer) {
        patchJobs.push({ path: layer.bg_removed_composited_web, roi: ROI_PHONE, feather: 10, deskPatch: true });
      }
    }
    if (flags.coatRemoved) {
      const layer = layers.find((l) => l.layer_id === 'coat');
      if (layer) {
        patchJobs.push({ path: layer.bg_removed_composited_web, roi: ROI_COAT, feather: 14, deskPatch: false });
      }
    }
    if (flags.doorOpen && states?.door_open?.web) {
      patchJobs.push({ path: states.door_open.web, roi: ROI_DOOR_OPEN, feather: 16, deskPatch: false });
    }

    const [baseImg, ...patchImgs] = await Promise.all([
      this.getImage(basePath),
      ...patchJobs.map((j) => this.getImage(j.path)),
    ]);

    if (token !== this.composeToken) return this.texture;

    this.ctx.clearRect(0, 0, this.width, this.height);
    this.ctx.drawImage(baseImg, 0, 0, this.width, this.height);

    for (let i = 0; i < patchJobs.length; i++) {
      const job = patchJobs[i];
      this.drawFeatheredPatch(patchImgs[i], job.roi, job.feather, !flags.lampOn && job.deskPatch);
    }

    this.texture.needsUpdate = true;
    return this.texture;
  }
}
