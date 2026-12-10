import type { SpriteInspectId } from './types';

export type ClueCategory = 'escape' | 'situation';
export type HeldItemId = 'photo' | 'key' | 'coat_tag';

export interface CropRectUV {
  u0: number;
  v0: number;
  u1: number;
  v1: number;
}

export type ClueViewerSpec =
  | { type: 'image'; relPath: string }
  | { type: 'sprite'; spriteId: SpriteInspectId; backside?: boolean }
  | { type: 'master_crop'; crop: CropRectUV }
  | { type: 'novel_crop'; viewRelPath: string; crop: CropRectUV };

export interface ClueDefinition {
  id: string;
  title: string;
  category: ClueCategory;
  viewer: ClueViewerSpec;
}

export interface CollectedClue {
  id: string;
  title: string;
  category: ClueCategory;
  thumbUrl: string;
  viewer: ClueViewerSpec;
}

export const HELD_ITEM_META: Record<HeldItemId, { label: string; relPath: string; spriteId: SpriteInspectId }> = {
  photo: {
    label: 'Photograph',
    relPath: 'layers/sprite_photo.png',
    spriteId: 'photo',
  },
  key: {
    label: 'Brass Key',
    relPath: 'states/sprite_key.png',
    spriteId: 'key',
  },
  coat_tag: {
    label: 'Coat Tag',
    relPath: 'clues/clue_coat_tag.png',
    spriteId: 'coat_tag',
  },
};

export const MASTER_CROPS = {
  coat_rack: { u0: 0.88, v0: 0.19, u1: 0.998, v1: 0.78 },
  wall_clock: { u0: 0.59, v0: 0.14, u1: 0.69, v1: 0.27 },
  bandage_medicine: { u0: 0.175, v0: 0.80, u1: 0.275, v1: 0.96 },
  teacups: { u0: 0.24, v0: 0.80, u1: 0.34, v1: 0.94 },
  side_table: { u0: 0.145, v0: 0.775, u1: 0.365, v1: 0.998 },
  sofa: { u0: 0.005, v0: 0.54, u1: 0.295, v1: 0.98 },
  chair: { u0: 0.54, v0: 0.45, u1: 0.695, v1: 0.81 },
  mirror: { u0: 0.665, v0: 0.18, u1: 0.795, v1: 0.555 },
  bookshelf: { u0: 0.46, v0: 0.205, u1: 0.615, v1: 0.485 },
  lamp: { u0: 0.355, v0: 0.36, u1: 0.445, v1: 0.525 },
  desk_notes: { u0: 0.385, v0: 0.46, u1: 0.60, v1: 0.56 },
  door: { u0: 0.74, v0: 0.14, u1: 0.89, v1: 0.72 },
} as const satisfies Record<string, CropRectUV>;

export const DRAWER_CROPS: Record<'folder' | 'matchbook' | 'torn_photo', CropRectUV> = {
  folder: { u0: 0.28, v0: 0.31, u1: 0.58, v1: 0.73 },
  matchbook: { u0: 0.47, v0: 0.24, u1: 0.66, v1: 0.53 },
  torn_photo: { u0: 0.58, v0: 0.25, u1: 0.79, v1: 0.57 },
};

export const DESK_VIEW_CROPS: Record<'report', CropRectUV> = {
  report: { u0: 0.44, v0: 0.61, u1: 0.64, v1: 0.83 },
};

export const CLUE_CATALOG: Record<string, ClueDefinition> = {
  coat_tag: {
    id: 'coat_tag',
    title: 'Spare Coat · A. Vance',
    category: 'situation',
    viewer: { type: 'sprite', spriteId: 'coat_tag' },
  },
  coat_rack: {
    id: 'coat_rack',
    title: 'Empty Second Hook',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.coat_rack },
  },
  wall_clock: {
    id: 'wall_clock',
    title: 'Clock 11:45 · Tape Mark',
    category: 'escape',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.wall_clock },
  },
  typewriter: {
    id: 'typewriter',
    title: 'Case #78-11 · Unfinished Note',
    category: 'situation',
    viewer: { type: 'image', relPath: 'clues/clue_typewriter_page.webp' },
  },
  certificate: {
    id: 'certificate',
    title: 'PI License · Rm 408',
    category: 'situation',
    viewer: { type: 'image', relPath: 'clues/clue_license_closeup.webp' },
  },
  bandage_medicine: {
    id: 'bandage_medicine',
    title: 'Bandage & Medicine',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.bandage_medicine },
  },
  teacups: {
    id: 'teacups',
    title: 'Two Used Teacups',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.teacups },
  },
  side_table: {
    id: 'side_table',
    title: 'Side Table · First Aid',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.side_table },
  },
  sofa: {
    id: 'sofa',
    title: 'Leather Sofa · Injured Rest',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.sofa },
  },
  chair: {
    id: 'chair',
    title: 'Swivel Chair · Left in Haste',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.chair },
  },
  mirror: {
    id: 'mirror',
    title: 'Mirror · Bandaged Reflection',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.mirror },
  },
  bookshelf: {
    id: 'bookshelf',
    title: 'Bookshelf · Missing File',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.bookshelf },
  },
  lamp: {
    id: 'lamp',
    title: 'Desk Lamp · Left On',
    category: 'situation',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.lamp },
  },
  desk_notes: {
    id: 'desk_notes',
    title: 'Desk Notes · Case #78-11',
    category: 'situation',
    viewer: { type: 'novel_crop', viewRelPath: 'views/view_desk_seated.webp', crop: DESK_VIEW_CROPS.report },
  },
  phone: {
    id: 'phone',
    title: 'Telephone · Dead Line',
    category: 'situation',
    viewer: { type: 'sprite', spriteId: 'phone' },
  },
  photo_front: {
    id: 'photo_front',
    title: 'Rainy Street Photo',
    category: 'situation',
    viewer: { type: 'sprite', spriteId: 'photo', backside: false },
  },
  photo_back: {
    id: 'photo_back',
    title: 'Photo Back · Under Desk',
    category: 'escape',
    viewer: { type: 'sprite', spriteId: 'photo', backside: true },
  },
  drawer_folder: {
    id: 'drawer_folder',
    title: 'Drawer · Case File',
    category: 'situation',
    viewer: { type: 'novel_crop', viewRelPath: 'views/view_open_drawer.webp', crop: DRAWER_CROPS.folder },
  },
  drawer_matchbook: {
    id: 'drawer_matchbook',
    title: 'Drawer · Motel Receipt',
    category: 'situation',
    viewer: { type: 'novel_crop', viewRelPath: 'views/view_open_drawer.webp', crop: DRAWER_CROPS.matchbook },
  },
  drawer_torn_photo: {
    id: 'drawer_torn_photo',
    title: 'Drawer · Torn Coat Photo',
    category: 'situation',
    viewer: { type: 'novel_crop', viewRelPath: 'views/view_open_drawer.webp', crop: DRAWER_CROPS.torn_photo },
  },
  window: {
    id: 'window',
    title: 'Window · Sedan & Watcher',
    category: 'situation',
    viewer: { type: 'image', relPath: 'views/view_window_exterior.webp' },
  },
  door_locked: {
    id: 'door_locked',
    title: 'Locked Door · Key Needed',
    category: 'escape',
    viewer: { type: 'master_crop', crop: MASTER_CROPS.door },
  },
  key: {
    id: 'key',
    title: 'Brass Key · Under Desk',
    category: 'escape',
    viewer: { type: 'sprite', spriteId: 'key' },
  },
};

export function createCropThumbnailDataUrl(
  src: HTMLCanvasElement | HTMLImageElement,
  crop: CropRectUV,
  thumbW = 160,
  thumbH = 72
): string {
  const srcW = src instanceof HTMLImageElement ? src.naturalWidth : src.width;
  const srcH = src instanceof HTMLImageElement ? src.naturalHeight : src.height;
  if (srcW < 8 || srcH < 8) return '';

  const sx = Math.floor(crop.u0 * srcW);
  const sy = Math.floor(crop.v0 * srcH);
  const sw = Math.max(8, Math.floor((crop.u1 - crop.u0) * srcW));
  const sh = Math.max(8, Math.floor((crop.v1 - crop.v0) * srcH));

  // Center-crop to match thumb aspect ratio cleanly
  const targetAspect = thumbW / thumbH;
  const srcAspect = sw / sh;
  let csx = sx;
  let csy = sy;
  let csw = sw;
  let csh = sh;
  if (srcAspect > targetAspect) {
    csw = sh * targetAspect;
    csx = sx + (sw - csw) * 0.5;
  } else {
    csh = sw / targetAspect;
    csy = sy + (sh - csh) * 0.5;
  }

  const canvas = document.createElement('canvas');
  canvas.width = thumbW;
  canvas.height = thumbH;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(src, csx, csy, csw, csh, 0, 0, thumbW, thumbH);
  return canvas.toDataURL('image/webp', 0.82);
}
