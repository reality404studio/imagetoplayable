import type { AudioEngine } from './audioEngine';
import {
  CLUE_CATALOG,
  createCropThumbnailDataUrl,
  DESK_VIEW_CROPS,
  DRAWER_CROPS,
  HELD_ITEM_META,
  MASTER_CROPS,
  type ClueCategory,
  type CollectedClue,
  type CropRectUV,
  type HeldItemId,
} from './clueRegistry';
import type { DetectiveCharacter } from './detectiveCharacter';
import type { NavMesh } from './navMesh';
import type { RoomComposite } from './roomComposite';
import type { LoadedScene } from './sceneLoader';
import type { NovelViewId, SpriteInspectId } from './types';

export type AppMode = 'game' | 'sandbox';
export type GamePhase = 'intro' | 'waking' | 'playing' | 'exiting' | 'ending';

export type GameActionId =
  | 'walk'
  | 'sit_sofa'
  | 'sit_chair'
  | 'inspect_desk'
  | 'under_desk'
  | 'open_drawer'
  | 'window'
  | 'door'
  | 'lamp'
  | 'photograph'
  | 'typewriter'
  | 'desk_notes'
  | 'coat'
  | 'coat_rack'
  | 'wall_clock'
  | 'mirror'
  | 'certificate'
  | 'bookshelf'
  | 'bandage_medicine'
  | 'teacups'
  | 'side_table'
  | 'telephone';

export interface GameHitResult {
  action: GameActionId;
  label: string;
}

export interface GameModeCallbacks {
  getActiveView: () => NovelViewId;
  getNovelViewRgbImage: () => HTMLImageElement | HTMLCanvasElement | null;
  switchNovelView: (viewId: NovelViewId) => Promise<void>;
  getRoomState: () => {
    lampOn: boolean;
    photoTaken: boolean;
    coatTaken: boolean;
    phoneTaken: boolean;
    drawerOpen: boolean;
    doorOpen: boolean;
    keyAcquired: boolean;
  };
  toggleLamp: () => Promise<void>;
  takePhotoAndInspect: (backside?: boolean) => Promise<void>;
  openDrawerAndPeek: () => Promise<void>;
  acquireKey: () => Promise<void>;
  toggleCoatTaken: () => Promise<void>;
  openDoorVisual: () => Promise<void>;
  openSpriteModal: (spriteId: SpriteInspectId | null, photoBackside?: boolean) => void;
  resetAllRoomStates: () => Promise<void>;
  onModeChanged: (mode: AppMode) => void;
}

function el<T extends HTMLElement>(id: string): T {
  const found = document.getElementById(id);
  if (!found) throw new Error(`Missing GameMode element #${id}`);
  return found as T;
}

export class GameModeController {
  private readonly loaded: LoadedScene;
  private readonly navMesh: NavMesh;
  private readonly detective: DetectiveCharacter;
  private readonly audio: AudioEngine;
  private readonly roomComposite: RoomComposite;
  private readonly cb: GameModeCallbacks;

  private appMode: AppMode = 'game';
  private phase: GamePhase = 'intro';
  private hallwayEventTriggered = false;
  private readonly inspectedClues = new Set<string>();
  private endingTimers: number[] = [];

  // Option 2 Two-Tab Evidence Tray State (ITEMS | CLUES)
  private readonly heldItemsOrder: HeldItemId[] = [];
  private readonly collectedCluesMap = new Map<string, CollectedClue>();
  private activeEvidenceTab: 'items' | 'clues' = 'items';
  private unreadItemsDot = false;
  private unreadCluesDot = false;
  private toastTimer: number | null = null;

  // Ending exit fade animation state
  private exitAnimActive = false;
  private exitAnimElapsed = 0;
  private readonly exitAnimDuration = 1.35;
  private exitStartXZ: [number, number] = [2.15, -4.15];
  private readonly exitEndXZ: [number, number] = [2.36, -4.55];

  // DOM Elements
  private readonly introOverlay = el<HTMLDivElement>('game-intro');
  private readonly btnIntroWake = el<HTMLButtonElement>('btn-intro-wake');
  private readonly btnIntroSandbox = el<HTMLButtonElement>('btn-intro-sandbox');
  private readonly wakeCurtain = el<HTMLDivElement>('game-wake-curtain');
  private readonly cursorPill = el<HTMLDivElement>('game-cursor-pill');

  // Evidence Tray DOM
  private readonly evidenceTray = el<HTMLDivElement>('evidence-tray');
  private readonly tabItemsBtn = el<HTMLButtonElement>('evidence-tab-items');
  private readonly tabCluesBtn = el<HTMLButtonElement>('evidence-tab-clues');
  private readonly itemsPanel = el<HTMLDivElement>('evidence-items-panel');
  private readonly cluesPanel = el<HTMLDivElement>('evidence-clues-panel');
  private readonly clueToast = el<HTMLDivElement>('clue-toast');
  private readonly clueToastDot = el<HTMLSpanElement>('clue-toast-dot');
  private readonly clueToastLabel = el<HTMLSpanElement>('clue-toast-label');

  private readonly chairDeskPill = el<HTMLButtonElement>('btn-chair-examine-desk');
  private readonly deskViewBar = el<HTMLDivElement>('desk-view-hotspots');
  private readonly btnDeskPhoto = el<HTMLButtonElement>('btn-desk-photo');
  private readonly btnDeskDrawer = el<HTMLButtonElement>('btn-desk-drawer');
  private readonly btnDeskUnder = el<HTMLButtonElement>('btn-desk-under');
  private readonly drawerViewBar = el<HTMLDivElement>('drawer-view-hotspots');
  private readonly btnDrawerFolder = el<HTMLButtonElement>('btn-drawer-folder');
  private readonly btnDrawerMatchbook = el<HTMLButtonElement>('btn-drawer-matchbook');
  private readonly btnDrawerPhoto = el<HTMLButtonElement>('btn-drawer-photo');
  private lastSeatedInChair = false;

  private readonly doorLockFx = el<HTMLDivElement>('door-lock-fx');
  private readonly doorShadowFx = el<HTMLDivElement>('door-shadow-fx');
  private readonly phoneRingFx = el<HTMLDivElement>('phone-ring-fx');
  private readonly closeupModal = el<HTMLDivElement>('closeup-modal');
  private readonly closeupTitle = el<HTMLDivElement>('closeup-title');
  private readonly closeupCanvas = el<HTMLCanvasElement>('closeup-canvas');
  private readonly closeupImg = el<HTMLImageElement>('closeup-img');
  private readonly btnCloseupClose = el<HTMLButtonElement>('btn-closeup-close');
  private readonly endingOverlay = el<HTMLDivElement>('game-ending');
  private readonly endingTitle = el<HTMLDivElement>('ending-title');
  private readonly endingActions = el<HTMLDivElement>('ending-actions');
  private readonly btnPlayAgain = el<HTMLButtonElement>('btn-play-again');
  private readonly btnEndingSandbox = el<HTMLButtonElement>('btn-ending-sandbox');
  private readonly btnModeSwitch = el<HTMLButtonElement>('btn-mode-switch');
  private readonly btnAudioMute = el<HTMLButtonElement>('btn-audio-mute');

  private closeupOpen = false;

  constructor(
    loaded: LoadedScene,
    navMesh: NavMesh,
    detective: DetectiveCharacter,
    audio: AudioEngine,
    roomComposite: RoomComposite,
    cb: GameModeCallbacks
  ) {
    this.loaded = loaded;
    this.navMesh = navMesh;
    this.detective = detective;
    this.audio = audio;
    this.roomComposite = roomComposite;
    this.cb = cb;

    // Position the phone ring acoustic ripple accurately over prop_06 (Rotary Telephone)
    const phone = loaded.objectById.get('prop_06');
    if (phone) {
      const [w, h] = loaded.scene.image_size;
      const u = (phone.mask.interior_xy[0] / w) * 100;
      const v = (phone.mask.interior_xy[1] / h) * 100;
      this.phoneRingFx.style.left = `${u.toFixed(2)}%`;
      this.phoneRingFx.style.top = `${v.toFixed(2)}%`;
    }

    // Wire footsteps directly to detective walk stride
    this.detective.setOnFootstep(() => {
      if (this.appMode === 'game' || !this.audio.isMuted()) {
        this.audio.playFootstep();
      }
    });

    this.bindEvents();
    this.setAppMode('game');
  }

  private bindEvents(): void {
    this.btnIntroWake.addEventListener('click', (e) => {
      e.stopPropagation();
      this.wakeUp();
    });
    this.introOverlay.addEventListener('click', (e) => {
      if ((e.target as HTMLElement).closest('#btn-intro-sandbox')) return;
      this.wakeUp();
    });
    this.btnIntroSandbox.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setAppMode('sandbox');
    });

    this.btnModeSwitch.addEventListener('click', () => {
      this.setAppMode(this.appMode === 'game' ? 'sandbox' : 'game');
    });

    this.btnAudioMute.addEventListener('click', () => {
      const nextMuted = !this.audio.isMuted();
      this.audio.setMuted(nextMuted);
      this.syncMuteButton();
    });

    // Evidence Tray Tabs
    this.tabItemsBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setEvidenceTab('items');
    });
    this.tabCluesBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      this.setEvidenceTab('clues');
    });

    this.chairDeskPill.addEventListener('click', (e) => {
      e.stopPropagation();
      this.recordClue('chair');
      void this.cb.switchNovelView('view_desk_seated');
    });

    this.btnDeskPhoto.addEventListener('click', (e) => {
      e.stopPropagation();
      this.addHeldItem('photo');
      this.collectClue('photo_front');
      this.audio.playPaperFlip();
      void this.cb.takePhotoAndInspect(false);
    });
    this.btnDeskDrawer.addEventListener('click', (e) => {
      e.stopPropagation();
      this.recordClue('drawer');
      this.audio.playDrawerSlide();
      void this.cb.openDrawerAndPeek();
    });
    this.btnDeskUnder.addEventListener('click', (e) => {
      e.stopPropagation();
      this.recordClue('under_desk');
      void this.cb.switchNovelView('view_under_desk');
    });

    this.btnDrawerFolder.addEventListener('click', (e) => {
      e.stopPropagation();
      this.audio.playPaperFlip();
      const img = this.cb.getNovelViewRgbImage();
      this.collectClue('drawer_folder', img ?? undefined);
      this.openNovelCloseup(DRAWER_CROPS.folder, CLUE_CATALOG.drawer_folder.title);
    });
    this.btnDrawerMatchbook.addEventListener('click', (e) => {
      e.stopPropagation();
      this.audio.playPaperFlip();
      const img = this.cb.getNovelViewRgbImage();
      this.collectClue('drawer_matchbook', img ?? undefined);
      this.openNovelCloseup(DRAWER_CROPS.matchbook, CLUE_CATALOG.drawer_matchbook.title);
    });
    this.btnDrawerPhoto.addEventListener('click', (e) => {
      e.stopPropagation();
      this.audio.playPaperFlip();
      const img = this.cb.getNovelViewRgbImage();
      this.collectClue('drawer_torn_photo', img ?? undefined);
      this.openNovelCloseup(DRAWER_CROPS.torn_photo, CLUE_CATALOG.drawer_torn_photo.title);
    });

    this.btnCloseupClose.addEventListener('click', () => this.closeCloseup());
    this.closeupModal.addEventListener('click', (e) => {
      if (e.target === this.closeupModal) this.closeCloseup();
    });

    this.btnPlayAgain.addEventListener('click', () => {
      void this.playAgain();
    });
    this.btnEndingSandbox.addEventListener('click', () => {
      this.cancelEnding();
      this.setAppMode('sandbox');
    });
  }

  getAppMode(): AppMode {
    return this.appMode;
  }

  getPhase(): GamePhase {
    return this.phase;
  }

  isCloseupOpen(): boolean {
    return this.closeupOpen;
  }

  closeCloseup(): void {
    this.closeupOpen = false;
    this.closeupModal.classList.add('hidden');
  }

  setAppMode(mode: AppMode): void {
    this.appMode = mode;
    document.body.classList.toggle('mode-game', mode === 'game');
    document.body.classList.toggle('mode-sandbox', mode === 'sandbox');
    this.btnModeSwitch.textContent = mode === 'game' ? 'Technical Sandbox [Tab]' : 'Game Mode [Tab]';
    this.syncMuteButton();

    if (mode === 'sandbox') {
      this.cancelEnding();
      this.introOverlay.classList.add('hidden');
      this.wakeCurtain.classList.add('hidden');
      this.cursorPill.classList.add('hidden');
      this.evidenceTray.classList.add('hidden');
      this.clueToast.classList.add('hidden');
      this.deskViewBar.classList.add('hidden');
      this.drawerViewBar.classList.add('hidden');
      this.chairDeskPill.classList.add('hidden');
      this.closeCloseup();
      this.detective.setFadeOpacity(1);
      if (this.phase === 'intro' || this.phase === 'waking' || this.phase === 'exiting' || this.phase === 'ending') {
        this.phase = 'playing';
      }
    } else {
      if (this.phase === 'intro') {
        this.prepareIntroSofaSeat();
        this.introOverlay.classList.remove('hidden');
      }
      this.syncDiegeticUI();
    }

    this.cb.onModeChanged(mode);
  }

  private prepareIntroSofaSeat(): void {
    const sofaSeat = this.loaded.scene.navigation_mesh.seating_anchors.find((s) => s.seat_id === 'seat_01');
    if (sofaSeat) {
      this.detective.sitImmediate(sofaSeat);
    }
  }

  wakeUp(): void {
    if (this.phase !== 'intro') return;
    this.phase = 'waking';
    this.audio.startAmbient();
    this.syncMuteButton();
    this.prepareIntroSofaSeat();

    this.wakeCurtain.classList.remove('hidden', 'fade-out');
    this.introOverlay.classList.add('hidden');

    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        this.wakeCurtain.classList.add('fade-out');
      });
    });

    const t = window.setTimeout(() => {
      this.wakeCurtain.classList.add('hidden');
      this.wakeCurtain.classList.remove('fade-out');
      if (this.phase === 'waking') {
        this.phase = 'playing';
      }
      this.syncDiegeticUI();
    }, 2050);
    this.endingTimers.push(t);
  }

  async playAgain(): Promise<void> {
    this.cancelEnding();
    this.hallwayEventTriggered = false;
    this.inspectedClues.clear();
    this.heldItemsOrder.length = 0;
    this.collectedCluesMap.clear();
    this.activeEvidenceTab = 'items';
    this.unreadItemsDot = false;
    this.unreadCluesDot = false;
    this.renderEvidenceTrayContents();
    this.closeCloseup();
    this.cb.openSpriteModal(null);
    await this.cb.switchNovelView('master');
    await this.cb.resetAllRoomStates();
    this.detective.setFadeOpacity(1);
    this.phase = 'intro';
    this.setAppMode('game');
    this.wakeUp();
  }

  private cancelEnding(): void {
    for (const id of this.endingTimers) window.clearTimeout(id);
    this.endingTimers = [];
    this.exitAnimActive = false;
    this.audio.stopPhoneRing();
    this.phoneRingFx.classList.add('hidden');
    this.endingOverlay.classList.add('hidden');
    this.endingOverlay.classList.remove('visible');
    this.endingTitle.classList.remove('visible');
    this.endingActions.classList.remove('visible');
    this.wakeCurtain.classList.add('hidden');
    this.wakeCurtain.classList.remove('fade-out');
  }

  private syncMuteButton(): void {
    const muted = this.audio.isMuted();
    this.btnAudioMute.textContent = muted ? '🔇' : '🔊';
    this.btnAudioMute.title = muted ? 'Unmute Noir Audio' : 'Mute Noir Audio';
  }

  // =========================================================================
  // Option 2 Evidence Tray: ITEMS | CLUES (Zero Counters / Zero Narration)
  // =========================================================================

  private setEvidenceTab(tab: 'items' | 'clues'): void {
    this.activeEvidenceTab = tab;
    if (tab === 'items') this.unreadItemsDot = false;
    if (tab === 'clues') this.unreadCluesDot = false;
    this.syncEvidenceTabUI();
  }

  private syncEvidenceTabUI(): void {
    const isItems = this.activeEvidenceTab === 'items';
    this.tabItemsBtn.classList.toggle('active', isItems);
    this.tabCluesBtn.classList.toggle('active', !isItems);
    this.tabItemsBtn.setAttribute('aria-selected', String(isItems));
    this.tabCluesBtn.setAttribute('aria-selected', String(!isItems));

    const itemDot = this.tabItemsBtn.querySelector('.tab-dot');
    const clueDot = this.tabCluesBtn.querySelector('.tab-dot');
    itemDot?.classList.toggle('hidden', !this.unreadItemsDot || isItems);
    clueDot?.classList.toggle('hidden', !this.unreadCluesDot || !isItems);

    this.itemsPanel.classList.toggle('hidden', !isItems);
    this.cluesPanel.classList.toggle('hidden', isItems);
  }

  private showToast(label: string, category: ClueCategory): void {
    if (this.appMode !== 'game') return;
    if (this.toastTimer !== null) {
      window.clearTimeout(this.toastTimer);
      this.toastTimer = null;
    }
    this.clueToastDot.className = `clue-cat-dot ${category}`;
    this.clueToastLabel.textContent = label;
    this.clueToast.classList.remove('hidden', 'visible');
    void this.clueToast.offsetWidth;
    this.clueToast.classList.add('visible');

    this.toastTimer = window.setTimeout(() => {
      this.clueToast.classList.remove('visible');
      this.toastTimer = window.setTimeout(() => {
        this.clueToast.classList.add('hidden');
        this.toastTimer = null;
      }, 280);
    }, 2000);
  }

  addHeldItem(itemId: HeldItemId): void {
    if (!this.heldItemsOrder.includes(itemId)) {
      this.heldItemsOrder.push(itemId);
      if (this.activeEvidenceTab !== 'items') {
        this.unreadItemsDot = true;
      }
      this.renderEvidenceTrayContents();
    }
    this.syncDiegeticUI();
  }

  collectClue(clueId: string, novelImgOverride?: HTMLImageElement | HTMLCanvasElement): void {
    this.recordClue(clueId);
    const def = CLUE_CATALOG[clueId];
    if (!def) return;

    if (this.collectedCluesMap.has(clueId)) {
      return;
    }

    let thumbUrl = '';
    if (def.viewer.type === 'image') {
      thumbUrl = this.loaded.resolveAssetUrl(def.viewer.relPath);
    } else if (def.viewer.type === 'sprite') {
      thumbUrl = this.resolveSpriteThumbUrl(def.viewer.spriteId, Boolean(def.viewer.backside));
    } else if (def.viewer.type === 'master_crop') {
      thumbUrl = createCropThumbnailDataUrl(this.roomComposite.canvas, def.viewer.crop);
    } else if (def.viewer.type === 'novel_crop') {
      if (novelImgOverride) {
        thumbUrl = createCropThumbnailDataUrl(novelImgOverride, def.viewer.crop);
      } else {
        thumbUrl = this.loaded.resolveAssetUrl(def.viewer.viewRelPath);
      }
    }

    const entry: CollectedClue = {
      id: def.id,
      title: def.title,
      category: def.category,
      thumbUrl,
      viewer: def.viewer,
    };
    this.collectedCluesMap.set(clueId, entry);

    // If no held items yet, gently auto-select CLUES tab so first clue is immediately visible
    if (this.heldItemsOrder.length === 0 && this.collectedCluesMap.size === 1) {
      this.activeEvidenceTab = 'clues';
    } else if (this.activeEvidenceTab !== 'clues') {
      this.unreadCluesDot = true;
    }

    this.renderEvidenceTrayContents();
    this.syncDiegeticUI();
    this.showToast(def.title, def.category);
  }

  private resolveSpriteThumbUrl(spriteId: SpriteInspectId, backside: boolean): string {
    if (spriteId === 'photo') {
      if (backside && this.loaded.scene.room_states?.photo_backside?.web) {
        return this.loaded.resolveAssetUrl(this.loaded.scene.room_states.photo_backside.web);
      }
      return this.loaded.resolveAssetUrl('layers/sprite_photo.png');
    }
    if (spriteId === 'key') return this.loaded.resolveAssetUrl('states/sprite_key.png');
    if (spriteId === 'coat_tag') {
      return this.loaded.resolveAssetUrl(this.loaded.scene.clue_assets?.coat_tag?.web ?? 'clues/clue_coat_tag.png');
    }
    if (spriteId === 'phone') return this.loaded.resolveAssetUrl('layers/sprite_phone.png');
    return this.loaded.resolveAssetUrl('layers/sprite_coat.png');
  }

  private renderEvidenceTrayContents(): void {
    // Render ITEMS tab
    this.itemsPanel.innerHTML = '';
    if (this.heldItemsOrder.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'evidence-empty';
      empty.textContent = '—';
      this.itemsPanel.appendChild(empty);
    } else {
      for (const itemId of this.heldItemsOrder) {
        const meta = HELD_ITEM_META[itemId];
        const btn = document.createElement('button');
        btn.className = 'evidence-item-btn';
        btn.title = meta.label;
        btn.dataset.heldItem = itemId;
        const img = document.createElement('img');
        img.src = this.loaded.resolveAssetUrl(meta.relPath);
        img.alt = meta.label;
        btn.appendChild(img);
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          if (itemId === 'photo' || itemId === 'coat_tag') {
            this.audio.playPaperFlip();
          }
          this.cb.openSpriteModal(meta.spriteId, false);
        });
        this.itemsPanel.appendChild(btn);
      }
    }

    // Render CLUES tab (most recent on right, horizontally scrollable)
    this.cluesPanel.innerHTML = '';
    if (this.collectedCluesMap.size === 0) {
      const empty = document.createElement('div');
      empty.className = 'evidence-empty';
      empty.textContent = '—';
      this.cluesPanel.appendChild(empty);
    } else {
      for (const clue of this.collectedCluesMap.values()) {
        const btn = document.createElement('button');
        btn.className = 'clue-card-btn';
        btn.title = clue.title;
        btn.dataset.clueId = clue.id;

        const thumbWrap = document.createElement('div');
        thumbWrap.className = `clue-card-thumb${clue.viewer.type === 'sprite' ? ' sprite-thumb' : ''}`;
        if (clue.thumbUrl) {
          const img = document.createElement('img');
          img.src = clue.thumbUrl;
          img.alt = clue.title;
          thumbWrap.appendChild(img);
        }

        const meta = document.createElement('div');
        meta.className = 'clue-card-meta';
        const dot = document.createElement('span');
        dot.className = `clue-cat-dot ${clue.category}`;
        const label = document.createElement('span');
        label.className = 'clue-card-title';
        label.textContent = clue.title;
        meta.append(dot, label);

        btn.append(thumbWrap, meta);
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          this.openCollectedClue(clue);
        });
        this.cluesPanel.appendChild(btn);
      }
    }

    this.syncEvidenceTabUI();
  }

  private openCollectedClue(clue: CollectedClue): void {
    const v = clue.viewer;
    if (v.type === 'sprite') {
      if (v.spriteId === 'photo' || v.spriteId === 'coat_tag') this.audio.playPaperFlip();
      this.cb.openSpriteModal(v.spriteId, Boolean(v.backside));
      return;
    }
    if (v.type === 'image') {
      this.openCloseupImage(v.relPath, clue.title);
      return;
    }
    if (v.type === 'master_crop') {
      this.openCloseupFromSource(this.roomComposite.canvas, v.crop, clue.title);
      return;
    }
    if (v.type === 'novel_crop') {
      void this.loaded.loadWebTexture(v.viewRelPath, { nearest: false, srgb: true }).then((tex) => {
        const img = tex.image as HTMLImageElement | undefined;
        if (img) {
          this.openCloseupFromSource(img, v.crop, clue.title);
        }
      });
    }
  }

  /**
   * Called from main.ts when player clicks Search Pockets inside the Coat RGBA modal.
   */
  searchCoatPockets(): void {
    this.audio.playPaperFlip();
    this.addHeldItem('coat_tag');
    this.collectClue('coat_tag');
    this.cb.openSpriteModal('coat_tag', false);
  }

  /**
   * Called from main.ts when player flips the Photograph to its backside.
   */
  onPhotoFlippedToBack(): void {
    this.addHeldItem('photo');
    this.collectClue('photo_back');
  }

  /**
   * Called from main.ts when player clicks the Take Key button inside view_under_desk.
   */
  onKeyAcquiredExternal(): void {
    this.addHeldItem('key');
    this.collectClue('key');
  }

  syncDiegeticUI(): void {
    const rs = this.cb.getRoomState();
    const view = this.cb.getActiveView();
    const inGamePlaying = this.appMode === 'game' && (this.phase === 'playing' || this.phase === 'waking');

    // Sync held items if acquired externally (e.g., via Sandbox or direct shortcut)
    if (rs.photoTaken && !this.heldItemsOrder.includes('photo')) {
      this.heldItemsOrder.push('photo');
      this.renderEvidenceTrayContents();
    }
    if (rs.keyAcquired && !this.heldItemsOrder.includes('key')) {
      this.heldItemsOrder.push('key');
      this.renderEvidenceTrayContents();
    }

    const hasAnyEvidence = this.heldItemsOrder.length > 0 || this.collectedCluesMap.size > 0;
    this.evidenceTray.classList.toggle('hidden', !inGamePlaying || view !== 'master' || !hasAnyEvidence);
    this.syncEvidenceTabUI();

    // Seated-at-desk quick physical actions inside view_desk_seated
    this.deskViewBar.classList.toggle('hidden', !inGamePlaying || view !== 'view_desk_seated');
    const nextPhotoLabel = rs.photoTaken ? 'Held Photo' : 'Take Photograph';
    if (this.btnDeskPhoto.textContent !== nextPhotoLabel) {
      this.btnDeskPhoto.textContent = nextPhotoLabel;
    }

    // Open-drawer clue inspection pills inside view_open_drawer
    this.drawerViewBar.classList.toggle('hidden', !inGamePlaying || view !== 'view_open_drawer');

    // Seated-in-chair quick button on master office view
    const seatedInChair =
      inGamePlaying &&
      view === 'master' &&
      this.detective.getState() === 'seated' &&
      this.detective.getActiveSeat()?.seat_id === 'seat_02';
    this.lastSeatedInChair = seatedInChair;
    this.chairDeskPill.classList.toggle('hidden', !seatedInChair);
  }

  /**
   * Pixel-accurate hit testing in Game Mode covering ALL 20 extracted objects + Window + Door.
   */
  hitTest(u: number, v: number): GameHitResult {
    const rs = this.cb.getRoomState();
    const dw = this.loaded.dataWidth;
    const dh = this.loaded.dataHeight;
    const px = Math.min(dw - 1, Math.max(0, Math.round(u * (dw - 1))));
    const py = Math.min(dh - 1, Math.max(0, Math.round(v * (dh - 1))));
    const idx = py * dw + px;

    // 1. Check props first (11 props: prop_01..11)
    const propId = this.loaded.propsMask[idx];
    if (propId > 0) {
      const prop = this.loaded.propByRawId.get(propId);
      if (prop) {
        switch (prop.object_id) {
          case 'prop_01':
            return { action: 'typewriter', label: 'Typewriter' };
          case 'prop_02':
            return { action: 'bandage_medicine', label: 'Bandage' };
          case 'prop_03':
            return { action: 'certificate', label: 'Certificate' };
          case 'prop_04':
            return { action: 'lamp', label: 'Lamp' };
          case 'prop_05':
            return { action: 'desk_notes', label: 'Case Folder' };
          case 'prop_06':
            return { action: 'telephone', label: 'Telephone' };
          case 'prop_07':
          case 'prop_08':
            return { action: 'teacups', label: 'Teacups' };
          case 'prop_09':
            return { action: 'bandage_medicine', label: 'Medicine Bottle' };
          case 'prop_10':
            return rs.photoTaken
              ? { action: 'inspect_desk', label: 'Inspect Desk' }
              : { action: 'photograph', label: 'Photograph' };
          case 'prop_11':
            return { action: 'desk_notes', label: 'Desk Papers' };
        }
      }
    }

    // 2. Check furniture masks (9 furniture instances: furn_01..09)
    const furnId = this.loaded.furnMask[idx];
    if (furnId > 0) {
      const furn = this.loaded.furnByRawId.get(furnId);
      if (furn) {
        switch (furn.object_id) {
          case 'furn_01':
            return { action: 'sit_sofa', label: 'Sit' };
          case 'furn_02': {
            // Lower-left drawer panel
            if (u >= 0.385 && u <= 0.495 && v >= 0.56 && v <= 0.72) {
              return { action: 'open_drawer', label: 'Open Drawer' };
            }
            // Kneehole / crawl-under zone
            const isCrawl = this.loaded.reasoningMasks.crawl_under[idx] > 127;
            if (isCrawl && ((v >= 0.55 && u > 0.495) || v > 0.69)) {
              return { action: 'under_desk', label: 'Look Under Desk' };
            }
            return { action: 'inspect_desk', label: 'Inspect Desk' };
          }
          case 'furn_03':
            return { action: 'side_table', label: 'Side Table' };
          case 'furn_04':
            return { action: 'mirror', label: 'Mirror' };
          case 'furn_05':
            return { action: 'sit_chair', label: 'Sit' };
          case 'furn_06':
            return { action: 'bookshelf', label: 'Bookshelf' };
          case 'furn_07':
            return { action: 'coat', label: 'Trench Coat' };
          case 'furn_08':
            return { action: 'coat_rack', label: 'Coat Rack' };
          case 'furn_09':
            return { action: 'wall_clock', label: 'Wall Clock' };
        }
      }
    }

    // 3. Direct crawl_under kneehole shadow gap even if outside furn_02 mask
    if (this.loaded.reasoningMasks.crawl_under[idx] > 127 && v >= 0.56) {
      return { action: 'under_desk', label: 'Look Under Desk' };
    }

    // 4. Right-wall Office Door rect
    if (u >= 0.74 && u <= 0.89 && v >= 0.14 && v <= 0.72) {
      return { action: 'door', label: 'Door' };
    }

    // 5. Left-wall Window rect
    if (u >= 0.05 && u <= 0.43 && v >= 0.09 && v <= 0.50) {
      return { action: 'window', label: 'Window' };
    }

    return { action: 'walk', label: 'Walk' };
  }

  handlePointerMove(u: number, v: number, stageX: number, stageY: number): void {
    if (this.appMode !== 'game' || this.phase !== 'playing' || this.closeupOpen) {
      this.cursorPill.classList.add('hidden');
      return;
    }

    const view = this.cb.getActiveView();
    if (view === 'view_under_desk') {
      const rs = this.cb.getRoomState();
      if (!rs.keyAcquired && u >= 0.35 && u <= 0.65 && v >= 0.15 && v <= 0.55) {
        this.showCursorPill('Take Key', stageX, stageY, true);
      } else {
        this.cursorPill.classList.add('hidden');
      }
      return;
    }

    if (view === 'view_desk_seated') {
      const rs = this.cb.getRoomState();
      const deskHit = this.hitTestDeskSeated(u, v, rs.photoTaken);
      if (deskHit) {
        this.showCursorPill(deskHit.label, stageX, stageY, true);
      } else {
        this.cursorPill.classList.add('hidden');
      }
      return;
    }

    if (view === 'view_open_drawer') {
      const drawerHit = this.hitTestOpenDrawer(u, v);
      if (drawerHit) {
        this.showCursorPill(drawerHit.label, stageX, stageY, true);
      } else {
        this.cursorPill.classList.add('hidden');
      }
      return;
    }

    if (view !== 'master') {
      this.cursorPill.classList.add('hidden');
      return;
    }

    const hit = this.hitTest(u, v);
    this.showCursorPill(hit.label, stageX, stageY, hit.action !== 'walk');
  }

  hideCursorPill(): void {
    this.cursorPill.classList.add('hidden');
  }

  private showCursorPill(label: string, stageX: number, stageY: number, isInteractable: boolean): void {
    this.cursorPill.textContent = label;
    this.cursorPill.classList.toggle('interactive', isInteractable);
    this.cursorPill.classList.remove('hidden');
    const stageW = this.cursorPill.parentElement?.clientWidth ?? 1280;
    const pillW = this.cursorPill.offsetWidth || 96;
    const left = stageX + 14 + pillW > stageW - 8 ? Math.max(8, stageX - pillW - 12) : stageX + 14;
    const top = Math.max(12, stageY - 12);
    this.cursorPill.style.left = `${left.toFixed(1)}px`;
    this.cursorPill.style.top = `${top.toFixed(1)}px`;
  }

  handleCanvasClick(u: number, v: number, floorWorldXZ: [number, number] | null): boolean {
    if (this.appMode !== 'game' || this.phase !== 'playing' || this.closeupOpen) {
      return true;
    }
    this.audio.startAmbient();

    const view = this.cb.getActiveView();
    if (view === 'view_under_desk') {
      const rs = this.cb.getRoomState();
      if (!rs.keyAcquired && u >= 0.35 && u <= 0.65 && v >= 0.15 && v <= 0.55) {
        this.audio.playKeyPickup();
        this.addHeldItem('key');
        this.collectClue('key');
        void this.cb.acquireKey().then(() => {
          this.cb.openSpriteModal('key', false);
          this.syncDiegeticUI();
        });
      }
      return true;
    }

    if (view === 'view_desk_seated') {
      const rs = this.cb.getRoomState();
      const deskHit = this.hitTestDeskSeated(u, v, rs.photoTaken);
      if (deskHit) {
        switch (deskHit.id) {
          case 'photo':
            this.addHeldItem('photo');
            this.collectClue('photo_front');
            this.audio.playPaperFlip();
            void this.cb.takePhotoAndInspect(false);
            break;
          case 'phone':
            this.audio.playPhoneDeadTone();
            this.collectClue('phone');
            this.cb.openSpriteModal('phone', false);
            break;
          case 'typewriter':
            this.audio.playPaperFlip();
            this.collectClue('typewriter');
            this.openCloseupImage(
              this.loaded.scene.clue_assets?.typewriter_page?.web ?? 'clues/clue_typewriter_page.webp',
              CLUE_CATALOG.typewriter.title
            );
            break;
          case 'report': {
            this.audio.playPaperFlip();
            const img = this.cb.getNovelViewRgbImage();
            this.collectClue('desk_notes', img ?? undefined);
            this.openNovelCloseup(DESK_VIEW_CROPS.report, CLUE_CATALOG.desk_notes.title);
            break;
          }
          case 'drawer':
            this.recordClue('drawer');
            this.audio.playDrawerSlide();
            void this.cb.openDrawerAndPeek();
            break;
        }
      }
      return true;
    }

    if (view === 'view_open_drawer') {
      const drawerHit = this.hitTestOpenDrawer(u, v);
      if (drawerHit) {
        const clueId = `drawer_${drawerHit.id}`;
        const img = this.cb.getNovelViewRgbImage();
        this.audio.playPaperFlip();
        this.collectClue(clueId, img ?? undefined);
        this.openNovelCloseup(DRAWER_CROPS[drawerHit.id], CLUE_CATALOG[clueId]?.title ?? drawerHit.label);
      }
      return true;
    }

    if (view !== 'master') {
      return true;
    }

    const hit = this.hitTest(u, v);
    if (hit.action === 'walk') {
      if (floorWorldXZ) {
        const [cx, cz] = this.detective.getPositionXZ();
        const path = this.navMesh.findPath(cx, cz, floorWorldXZ[0], floorWorldXZ[1]);
        if (path.length > 0) this.detective.walkAlongPath(path);
      }
      return true;
    }

    this.triggerObjectAction(hit.action);
    return true;
  }

  private walkThen(targetX: number, targetZ: number, onArrive: () => void): void {
    const [cx, cz] = this.detective.getPositionXZ();
    const dist = Math.hypot(cx - targetX, cz - targetZ);
    if (dist < 0.28 && this.detective.getState() === 'idle') {
      onArrive();
      return;
    }
    const path = this.navMesh.findPath(cx, cz, targetX, targetZ);
    if (path.length === 0) {
      onArrive();
      return;
    }
    this.detective.walkAlongPath(path, onArrive);
  }

  triggerObjectAction(action: GameActionId): void {
    if (this.phase === 'exiting' || this.phase === 'ending') return;
    this.audio.startAmbient();

    const objStand = (objectId: string, fallback: [number, number]): [number, number] => {
      const o = this.loaded.objectById.get(objectId);
      if (o) return [o.interaction_anchors.stand_point[0], o.interaction_anchors.stand_point[2]];
      return fallback;
    };

    switch (action) {
      case 'sit_sofa': {
        const seat = this.loaded.scene.navigation_mesh.seating_anchors.find((s) => s.seat_id === 'seat_01');
        if (seat) {
          const [cx, cz] = this.detective.getPositionXZ();
          const path = this.navMesh.findPath(cx, cz, seat.approach_point[0], seat.approach_point[2]);
          this.detective.sitOnSeat(seat, path);
          this.collectClue('sofa');
        }
        break;
      }
      case 'sit_chair': {
        const seat = this.loaded.scene.navigation_mesh.seating_anchors.find((s) => s.seat_id === 'seat_02');
        if (seat) {
          const [cx, cz] = this.detective.getPositionXZ();
          const path = this.navMesh.findPath(cx, cz, seat.approach_point[0], seat.approach_point[2]);
          this.detective.sitOnSeat(seat, path);
          this.collectClue('chair');
        }
        break;
      }
      case 'inspect_desk': {
        const [sx, sz] = objStand('furn_02', [0.08, -3.28]);
        this.walkThen(sx, sz, () => {
          this.recordClue('desk');
          void this.cb.switchNovelView('view_desk_seated');
        });
        break;
      }
      case 'under_desk': {
        const [sx, sz] = objStand('furn_02', [0.08, -3.28]);
        this.walkThen(sx, sz, () => {
          this.recordClue('under_desk');
          void this.cb.switchNovelView('view_under_desk');
        });
        break;
      }
      case 'open_drawer': {
        const [sx, sz] = objStand('furn_02', [0.08, -3.28]);
        this.walkThen(sx, sz, () => {
          this.recordClue('drawer');
          this.audio.playDrawerSlide();
          void this.cb.openDrawerAndPeek();
        });
        break;
      }
      case 'photograph': {
        const [sx, sz] = objStand('prop_10', [0.17, -3.38]);
        this.walkThen(sx, sz, () => {
          this.addHeldItem('photo');
          this.collectClue('photo_front');
          this.audio.playPaperFlip();
          void this.cb.takePhotoAndInspect(false);
        });
        break;
      }
      case 'typewriter': {
        const [sx, sz] = objStand('prop_01', [0.97, -4.12]);
        this.walkThen(sx, sz, () => {
          this.audio.playPaperFlip();
          this.collectClue('typewriter');
          this.openCloseupImage(
            this.loaded.scene.clue_assets?.typewriter_page?.web ?? 'clues/clue_typewriter_page.webp',
            CLUE_CATALOG.typewriter.title
          );
        });
        break;
      }
      case 'desk_notes': {
        const [sx, sz] = objStand('prop_05', [-0.77, -3.18]);
        this.walkThen(sx, sz, () => {
          this.audio.playPaperFlip();
          this.collectClue('desk_notes');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.desk_notes, CLUE_CATALOG.desk_notes.title);
        });
        break;
      }
      case 'lamp': {
        const [sx, sz] = objStand('prop_04', [-1.02, -3.53]);
        this.walkThen(sx, sz, () => {
          this.audio.playLampClick();
          this.collectClue('lamp');
          void this.cb.toggleLamp();
        });
        break;
      }
      case 'window': {
        this.walkThen(-1.52, -4.75, () => {
          this.collectClue('window');
          void this.cb.switchNovelView('view_window_exterior');
          this.maybeTriggerHallwayFootsteps(true);
        });
        break;
      }
      case 'bandage_medicine': {
        const [sx, sz] = objStand('prop_02', [-0.62, -2.03]);
        this.walkThen(sx, sz, () => {
          this.collectClue('bandage_medicine');
          this.openCloseupFromSource(
            this.roomComposite.canvas,
            MASTER_CROPS.bandage_medicine,
            CLUE_CATALOG.bandage_medicine.title
          );
        });
        break;
      }
      case 'teacups': {
        const [sx, sz] = objStand('prop_07', [-0.62, -2.03]);
        this.walkThen(sx, sz, () => {
          this.collectClue('teacups');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.teacups, CLUE_CATALOG.teacups.title);
        });
        break;
      }
      case 'side_table': {
        const [sx, sz] = objStand('furn_03', [-0.62, -2.03]);
        this.walkThen(sx, sz, () => {
          this.collectClue('side_table');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.side_table, CLUE_CATALOG.side_table.title);
        });
        break;
      }
      case 'certificate': {
        const [sx, sz] = objStand('prop_03', [1.78, -5.33]);
        this.walkThen(sx, sz, () => {
          this.collectClue('certificate');
          this.openCloseupImage(
            this.loaded.scene.clue_assets?.license_closeup?.web ?? 'clues/clue_license_closeup.webp',
            CLUE_CATALOG.certificate.title
          );
        });
        break;
      }
      case 'bookshelf': {
        const [sx, sz] = objStand('furn_06', [1.78, -5.33]);
        this.walkThen(sx, sz, () => {
          this.collectClue('bookshelf');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.bookshelf, CLUE_CATALOG.bookshelf.title);
        });
        break;
      }
      case 'mirror': {
        const [sx, sz] = objStand('furn_04', [1.98, -5.12]);
        this.walkThen(sx, sz, () => {
          this.collectClue('mirror');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.mirror, CLUE_CATALOG.mirror.title);
        });
        break;
      }
      case 'coat': {
        const [sx, sz] = objStand('furn_07', [2.48, -3.38]);
        this.walkThen(sx, sz, () => {
          this.recordClue('coat');
          this.audio.playPaperFlip();
          this.cb.openSpriteModal('coat', false);
        });
        break;
      }
      case 'coat_rack': {
        const [sx, sz] = objStand('furn_08', [2.62, -3.73]);
        this.walkThen(sx, sz, () => {
          this.collectClue('coat_rack');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.coat_rack, CLUE_CATALOG.coat_rack.title);
        });
        break;
      }
      case 'wall_clock': {
        const [sx, sz] = objStand('furn_09', [1.78, -5.33]);
        this.walkThen(sx, sz, () => {
          this.collectClue('wall_clock');
          this.openCloseupFromSource(this.roomComposite.canvas, MASTER_CROPS.wall_clock, CLUE_CATALOG.wall_clock.title);
        });
        break;
      }
      case 'telephone': {
        const [sx, sz] = objStand('prop_06', [-1.08, -4.08]);
        this.walkThen(sx, sz, () => {
          this.audio.playPhoneDeadTone();
          this.collectClue('phone');
          this.cb.openSpriteModal('phone', false);
        });
        break;
      }
      case 'door': {
        this.walkThen(2.15, -4.15, () => {
          const rs = this.cb.getRoomState();
          if (!rs.keyAcquired) {
            this.audio.playDoorLocked();
            this.pulseDoorLock();
            this.collectClue('door_locked');
            this.maybeTriggerHallwayFootsteps(true);
          } else {
            this.beginEndingSequence();
          }
        });
        break;
      }
      default:
        break;
    }
  }

  private hitTestDeskSeated(
    u: number,
    v: number,
    photoTaken: boolean
  ): { id: 'photo' | 'phone' | 'typewriter' | 'report' | 'drawer'; label: string } | null {
    if (
      !photoTaken &&
      ((u >= 0.32 && u <= 0.47 && v >= 0.66 && v <= 0.83) ||
        (u >= 0.66 && u <= 0.78 && v >= 0.65 && v <= 0.76))
    ) {
      return { id: 'photo', label: 'Take Photograph' };
    }
    if (u >= 0.31 && u <= 0.44 && v >= 0.50 && v <= 0.67) {
      return { id: 'phone', label: 'Telephone' };
    }
    if (u >= 0.56 && u <= 0.74 && v >= 0.43 && v <= 0.65) {
      return { id: 'typewriter', label: 'Typewriter' };
    }
    if (u >= 0.46 && u <= 0.61 && v >= 0.63 && v <= 0.80) {
      return { id: 'report', label: 'Case Report' };
    }
    if (u >= 0.39 && u <= 0.73 && v >= 0.82 && v <= 0.94) {
      return { id: 'drawer', label: 'Open Drawer' };
    }
    return null;
  }

  private hitTestOpenDrawer(
    u: number,
    v: number
  ): { id: 'folder' | 'matchbook' | 'torn_photo'; label: string } | null {
    if (u >= 0.50 && u <= 0.62 && v >= 0.27 && v <= 0.50) {
      return { id: 'matchbook', label: 'Matchbook & Receipt' };
    }
    if (u >= 0.61 && u <= 0.77 && v >= 0.28 && v <= 0.54) {
      return { id: 'torn_photo', label: 'Torn Photo' };
    }
    if (u >= 0.30 && u <= 0.56 && v >= 0.34 && v <= 0.71) {
      return { id: 'folder', label: 'Case File' };
    }
    return null;
  }

  private openCloseupImage(relPath: string, title?: string): void {
    this.closeupCanvas.classList.add('hidden');
    this.closeupImg.classList.remove('hidden');
    this.closeupImg.src = this.loaded.resolveAssetUrl(relPath);
    if (title) {
      this.closeupTitle.textContent = title;
      this.closeupTitle.classList.remove('hidden');
    } else {
      this.closeupTitle.classList.add('hidden');
    }
    this.closeupOpen = true;
    this.closeupModal.classList.remove('hidden');
    this.cursorPill.classList.add('hidden');
  }

  private openCloseupFromSource(
    src: HTMLCanvasElement | HTMLImageElement,
    crop: CropRectUV,
    title?: string
  ): void {
    const srcW = src instanceof HTMLImageElement ? src.naturalWidth : src.width;
    const srcH = src instanceof HTMLImageElement ? src.naturalHeight : src.height;
    if (srcW < 16 || srcH < 16) return;

    const sx = Math.floor(crop.u0 * srcW);
    const sy = Math.floor(crop.v0 * srcH);
    const sw = Math.max(16, Math.floor((crop.u1 - crop.u0) * srcW));
    const sh = Math.max(16, Math.floor((crop.v1 - crop.v0) * srcH));

    const aspect = sw / sh;
    const maxW = 680;
    const maxH = 440;
    let cw = maxW;
    let ch = Math.round(maxW / aspect);
    if (ch > maxH) {
      ch = maxH;
      cw = Math.round(maxH * aspect);
    }

    this.closeupImg.classList.add('hidden');
    this.closeupCanvas.classList.remove('hidden');
    this.closeupCanvas.width = cw;
    this.closeupCanvas.height = ch;
    const ctx = this.closeupCanvas.getContext('2d');
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(src, sx, sy, sw, sh, 0, 0, cw, ch);
    }

    if (title) {
      this.closeupTitle.textContent = title;
      this.closeupTitle.classList.remove('hidden');
    } else {
      this.closeupTitle.classList.add('hidden');
    }

    this.closeupOpen = true;
    this.closeupModal.classList.remove('hidden');
    this.cursorPill.classList.add('hidden');
  }

  private openNovelCloseup(crop: CropRectUV, title?: string): void {
    const img = this.cb.getNovelViewRgbImage();
    if (!img) return;
    this.openCloseupFromSource(img, crop, title);
  }

  private pulseDoorLock(): void {
    this.doorLockFx.classList.remove('hidden', 'shake');
    void this.doorLockFx.offsetWidth;
    this.doorLockFx.classList.add('shake');
    const t = window.setTimeout(() => {
      this.doorLockFx.classList.add('hidden');
      this.doorLockFx.classList.remove('shake');
    }, 1250);
    this.endingTimers.push(t);
  }

  private recordClue(id: string): void {
    this.inspectedClues.add(id);
    if (this.inspectedClues.size >= 2) {
      this.maybeTriggerHallwayFootsteps(false);
    }
  }

  private maybeTriggerHallwayFootsteps(forceNow: boolean): void {
    if (this.hallwayEventTriggered || this.appMode !== 'game') return;
    if (!forceNow && this.inspectedClues.size < 2) return;
    this.hallwayEventTriggered = true;

    const delay = forceNow ? 1800 : 1200;
    const t1 = window.setTimeout(() => {
      if (this.appMode !== 'game' || this.phase !== 'playing') return;
      this.audio.playHallwayFootsteps();
      const tShadow = window.setTimeout(() => {
        if (this.cb.getActiveView() !== 'master') return;
        this.doorShadowFx.classList.remove('hidden');
        this.doorShadowFx.classList.add('passing');
        const tEnd = window.setTimeout(() => {
          this.doorShadowFx.classList.add('hidden');
          this.doorShadowFx.classList.remove('passing');
        }, 3200);
        this.endingTimers.push(tEnd);
      }, 950);
      this.endingTimers.push(tShadow);
    }, delay);
    this.endingTimers.push(t1);
  }

  private beginEndingSequence(): void {
    this.phase = 'exiting';
    this.cursorPill.classList.add('hidden');
    this.evidenceTray.classList.add('hidden');
    this.clueToast.classList.add('hidden');
    this.chairDeskPill.classList.add('hidden');
    this.closeCloseup();
    this.cb.openSpriteModal(null);

    this.audio.playDoorUnlockOpen();
    void this.cb.openDoorVisual();

    this.exitStartXZ = this.detective.getPositionXZ();
    this.exitAnimElapsed = 0;
    this.exitAnimActive = true;

    const tRing = window.setTimeout(() => {
      if (this.appMode !== 'game') return;
      this.phase = 'ending';
      this.audio.playPhoneRing(false);
      this.phoneRingFx.classList.remove('hidden');
    }, 2950);
    this.endingTimers.push(tRing);

    const tFadeBlack = window.setTimeout(() => {
      if (this.appMode !== 'game') return;
      this.audio.fadePhoneRing(2.0);
      this.endingOverlay.classList.remove('hidden');
      requestAnimationFrame(() => {
        this.endingOverlay.classList.add('visible');
      });
    }, 2950 + 5200);
    this.endingTimers.push(tFadeBlack);

    const tTitle = window.setTimeout(() => {
      if (this.appMode !== 'game') return;
      this.phoneRingFx.classList.add('hidden');
      this.endingTitle.classList.add('visible');
    }, 2950 + 5200 + 1850);
    this.endingTimers.push(tTitle);

    const tButtons = window.setTimeout(() => {
      if (this.appMode !== 'game') return;
      this.endingActions.classList.add('visible');
    }, 2950 + 5200 + 1850 + 1500);
    this.endingTimers.push(tButtons);
  }

  update(dt: number): void {
    if (this.exitAnimActive) {
      this.exitAnimElapsed += dt;
      const t = Math.min(1, this.exitAnimElapsed / this.exitAnimDuration);
      const ease = t * t * (3 - 2 * t);
      const x = this.exitStartXZ[0] + (this.exitEndXZ[0] - this.exitStartXZ[0]) * ease;
      const z = this.exitStartXZ[1] + (this.exitEndXZ[1] - this.exitStartXZ[1]) * ease;
      this.detective.group.position.set(x, 0, z);
      this.detective.group.rotation.y = Math.atan2(
        this.exitEndXZ[0] - this.exitStartXZ[0],
        this.exitEndXZ[1] - this.exitStartXZ[1]
      );
      this.detective.setFadeOpacity(1 - ease);
      if (t >= 1) {
        this.exitAnimActive = false;
      }
    }

    if (this.appMode === 'game' && this.phase === 'playing') {
      const seatedNow =
        this.cb.getActiveView() === 'master' &&
        this.detective.getState() === 'seated' &&
        this.detective.getActiveSeat()?.seat_id === 'seat_02';
      if (seatedNow !== this.lastSeatedInChair) {
        this.syncDiegeticUI();
      }
    }
  }

  getSnapshot(): Record<string, unknown> {
    const rs = this.cb.getRoomState();
    return {
      mode: this.appMode,
      phase: this.phase,
      activeView: this.cb.getActiveView(),
      keyAcquired: rs.keyAcquired,
      photoTaken: rs.photoTaken,
      coatTaken: rs.coatTaken,
      drawerOpen: rs.drawerOpen,
      doorOpen: rs.doorOpen,
      lampOn: rs.lampOn,
      hallwayEventTriggered: this.hallwayEventTriggered,
      closeupOpen: this.closeupOpen,
      muted: this.audio.isMuted(),
      heldItems: [...this.heldItemsOrder],
      collectedClues: Array.from(this.collectedCluesMap.values()).map((c) => ({
        id: c.id,
        category: c.category,
      })),
    };
  }
}
