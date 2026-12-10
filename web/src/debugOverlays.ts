import * as THREE from 'three';
import type { NavMesh } from './navMesh';
import type { LoadedScene } from './sceneLoader';
import type { NavOverlayMode, SceneObject, Vec2 } from './types';

export class DebugOverlays {
  readonly group = new THREE.Group();

  private readonly loaded: LoadedScene;
  private readonly navMesh: NavMesh;
  private readonly labelsLayer: HTMLElement;

  // NavMesh meshes
  private readonly navGroup = new THREE.Group();
  private readonly navActiveMesh: THREE.Mesh;
  private readonly navVisibleOnlyMesh: THREE.Mesh;
  private readonly navInferredMesh: THREE.Mesh;
  private readonly navRawMesh: THREE.Mesh;
  private readonly navSemanticMesh: THREE.Mesh;
  private readonly navErodedDiffMesh: THREE.Mesh;
  private navMode: NavOverlayMode = 'off';

  // Collision boxes + obstacle cells
  private readonly collisionGroup = new THREE.Group();

  // Seating anchors
  private readonly seatingGroup = new THREE.Group();

  // Path & hover cursor
  private readonly pathLine: THREE.Line;
  private readonly pathGoalRing: THREE.Mesh;
  private readonly hoverCursor: THREE.Mesh;

  // Light gizmos
  private readonly lampGizmo: THREE.Mesh;
  private readonly flashGizmo: THREE.Mesh;

  // Individual 3D Object depth-submesh viewer
  private readonly objectSubmeshGroup = new THREE.Group();
  private selectedObjectId: string | null = null;
  private isolateSelectedObject = false;

  // 2D HTML Object ID labels
  private labelsVisible = false;
  private labelElements = new Map<string, HTMLDivElement>();
  private highlightedObjectIds = new Set<string>();
  private onLabelClick?: (obj: SceneObject) => void;

  private readonly tmpVec = new THREE.Vector3();

  constructor(
    loaded: LoadedScene,
    navMesh: NavMesh,
    labelsLayer: HTMLElement,
    onLabelClick?: (obj: SceneObject) => void
  ) {
    this.loaded = loaded;
    this.navMesh = navMesh;
    this.labelsLayer = labelsLayer;
    this.onLabelClick = onLabelClick;
    this.group.name = 'DebugOverlays';

    // 1. Build NavMesh grid overlays
    this.navActiveMesh = this.buildGridMesh(navMesh.active, 0x22e58b, 0.34, 0.015);
    this.navVisibleOnlyMesh = this.buildGridMesh(navMesh.visibleOnly, 0x22e58b, 0.34, 0.015);
    this.navInferredMesh = this.buildGridMesh(navMesh.inferredOccluded, 0x22d3ee, 0.44, 0.016);
    this.navRawMesh = this.buildGridMesh(navMesh.raw, 0x38bdf8, 0.30, 0.014);
    this.navSemanticMesh = this.buildGridMesh(navMesh.semanticFloor, 0xf59e0b, 0.28, 0.013);

    // Eroded difference grid: raw walkable minus active navmesh (obstacle inflation margin)
    const diffGrid = new Uint8Array(navMesh.width * navMesh.height);
    for (let i = 0; i < diffGrid.length; i++) {
      diffGrid[i] = navMesh.raw[i] === 1 && navMesh.active[i] === 0 ? 1 : 0;
    }
    this.navErodedDiffMesh = this.buildGridMesh(diffGrid, 0xf97316, 0.38, 0.0145);

    this.navGroup.add(
      this.navActiveMesh,
      this.navVisibleOnlyMesh,
      this.navInferredMesh,
      this.navRawMesh,
      this.navSemanticMesh,
      this.navErodedDiffMesh
    );
    this.group.add(this.navGroup);
    this.setNavOverlayMode('off');

    // 2. Collision boxes & obstacle floor cells
    const obstacleFloorMesh = this.buildGridMesh(navMesh.obstacle, 0xf43f5e, 0.22, 0.011);
    this.collisionGroup.add(obstacleFloorMesh);

    const boxEdgeMat = new THREE.LineBasicMaterial({
      color: 0xfb7185,
      transparent: true,
      opacity: 0.9,
    });
    const boxFillMat = new THREE.MeshBasicMaterial({
      color: 0xf43f5e,
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

    for (const box of loaded.scene.collision_geometry.boxes) {
      const sx = Math.max(0.02, box.bbox_max[0] - box.bbox_min[0]);
      const sy = Math.max(0.02, box.bbox_max[1] - box.bbox_min[1]);
      const sz = Math.max(0.02, box.bbox_max[2] - box.bbox_min[2]);
      const cx = (box.bbox_min[0] + box.bbox_max[0]) * 0.5;
      const cy = (box.bbox_min[1] + box.bbox_max[1]) * 0.5;
      const cz = (box.bbox_min[2] + box.bbox_max[2]) * 0.5;

      const boxGeo = new THREE.BoxGeometry(sx, sy, sz);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeo), boxEdgeMat);
      edges.position.set(cx, cy, cz);
      edges.renderOrder = 15;
      this.collisionGroup.add(edges);

      const fill = new THREE.Mesh(boxGeo, boxFillMat);
      fill.position.set(cx, cy, cz);
      fill.renderOrder = 14;
      this.collisionGroup.add(fill);
    }
    this.collisionGroup.visible = false;
    this.group.add(this.collisionGroup);

    // 3. T11 Seating Anchors
    this.buildSeatingAnchors();
    this.seatingGroup.visible = false;
    this.group.add(this.seatingGroup);

    // 4. A* Path line + target marker
    const pathGeo = new THREE.BufferGeometry();
    const pathMat = new THREE.LineBasicMaterial({
      color: 0xfbbf24,
      transparent: true,
      opacity: 0.95,
      depthTest: true,
    });
    this.pathLine = new THREE.Line(pathGeo, pathMat);
    this.pathLine.renderOrder = 18;
    this.pathLine.visible = false;
    this.group.add(this.pathLine);

    const ringGeo = new THREE.RingGeometry(0.11, 0.16, 28);
    ringGeo.rotateX(-Math.PI / 2);
    this.pathGoalRing = new THREE.Mesh(
      ringGeo,
      new THREE.MeshBasicMaterial({
        color: 0xfbbf24,
        transparent: true,
        opacity: 0.85,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    this.pathGoalRing.renderOrder = 18;
    this.pathGoalRing.visible = false;
    this.group.add(this.pathGoalRing);

    const cursorGeo = new THREE.RingGeometry(0.08, 0.115, 24);
    cursorGeo.rotateX(-Math.PI / 2);
    this.hoverCursor = new THREE.Mesh(
      cursorGeo,
      new THREE.MeshBasicMaterial({
        color: 0x4ee69a,
        transparent: true,
        opacity: 0.55,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    this.hoverCursor.renderOrder = 16;
    this.hoverCursor.visible = false;
    this.group.add(this.hoverCursor);

    // 5. Light gizmos for T16
    this.lampGizmo = new THREE.Mesh(
      new THREE.SphereGeometry(0.055, 14, 12),
      new THREE.MeshBasicMaterial({ color: 0x8cffb8, transparent: true, opacity: 0.85 })
    );
    this.lampGizmo.renderOrder = 22;
    this.lampGizmo.visible = false;
    this.group.add(this.lampGizmo);

    this.flashGizmo = new THREE.Mesh(
      new THREE.SphereGeometry(0.045, 12, 10),
      new THREE.MeshBasicMaterial({ color: 0xffe4a8, transparent: true, opacity: 0.8 })
    );
    this.flashGizmo.renderOrder = 22;
    this.flashGizmo.visible = false;
    this.group.add(this.flashGizmo);

    // 6. Individual 3D Object depth-submesh group
    this.group.add(this.objectSubmeshGroup);

    // 7. Create HTML 2D Object ID labels
    this.initObjectLabels();
  }

  private buildGridMesh(grid: Uint8Array, colorHex: number, opacity: number, yHeight: number): THREE.Mesh {
    const cs = this.navMesh.cellSize;
    const half = cs * 0.48;
    const positions: number[] = [];

    for (let r = 0; r < this.navMesh.height; r++) {
      const rowOff = r * this.navMesh.width;
      const cz = this.navMesh.zMin + (r + 0.5) * cs;
      for (let c = 0; c < this.navMesh.width; c++) {
        if (grid[rowOff + c] !== 1) continue;
        const cx = this.navMesh.xMin + (c + 0.5) * cs;

        const x0 = cx - half;
        const x1 = cx + half;
        const z0 = cz - half;
        const z1 = cz + half;

        positions.push(
          x0, yHeight, z0,
          x0, yHeight, z1,
          x1, yHeight, z0,
          x1, yHeight, z0,
          x0, yHeight, z1,
          x1, yHeight, z1
        );
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    const mat = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.renderOrder = 12;
    return mesh;
  }

  private buildSeatingAnchors(): void {
    const sphereGeo = new THREE.SphereGeometry(0.075, 16, 14);
    const ringGeo = new THREE.RingGeometry(0.14, 0.20, 28);
    ringGeo.rotateX(-Math.PI / 2);

    for (const seat of this.loaded.scene.navigation_mesh.seating_anchors) {
      const center = new THREE.Vector3(...seat.seat_center);
      const approach = new THREE.Vector3(seat.approach_point[0], 0.025, seat.approach_point[2]);

      const sphere = new THREE.Mesh(
        sphereGeo,
        new THREE.MeshBasicMaterial({ color: 0xf59e0b })
      );
      sphere.position.copy(center);
      sphere.renderOrder = 20;
      this.seatingGroup.add(sphere);

      // Facing direction arrow (emerald-gold)
      const facingDir = new THREE.Vector3(...seat.facing_direction).normalize();
      const facingArrow = new THREE.ArrowHelper(facingDir, center, 0.58, 0x34d399, 0.14, 0.09);
      facingArrow.renderOrder = 20;
      this.seatingGroup.add(facingArrow);

      // Surface normal arrow (violet)
      const normalDir = new THREE.Vector3(...seat.surface_normal).normalize();
      const normalArrow = new THREE.ArrowHelper(normalDir, center, 0.36, 0xa78bfa, 0.09, 0.06);
      normalArrow.renderOrder = 20;
      this.seatingGroup.add(normalArrow);

      // Approach marker ring on floor
      const approachRing = new THREE.Mesh(
        ringGeo,
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          side: THREE.DoubleSide,
          transparent: true,
          opacity: 0.9,
          depthWrite: false,
        })
      );
      approachRing.position.copy(approach);
      approachRing.renderOrder = 19;
      this.seatingGroup.add(approachRing);

      // Connector line from approach to seat center
      const lineGeo = new THREE.BufferGeometry().setFromPoints([approach, center]);
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.75 })
      );
      line.renderOrder = 19;
      this.seatingGroup.add(line);
    }
  }

  private initObjectLabels(): void {
    this.labelsLayer.innerHTML = '';
    this.labelElements.clear();

    for (const obj of this.loaded.scene.objects) {
      const el = document.createElement('div');
      el.className = 'obj-label';
      el.dataset.objectId = obj.object_id;
      el.innerHTML = `<span class="obj-dot" style="background:${obj.mask.color_hex}"></span><span class="obj-id">${obj.object_id}</span><span class="obj-name">${obj.display_name}</span>`;
      el.addEventListener('click', (e) => {
        e.stopPropagation();
        this.onLabelClick?.(obj);
      });
      this.labelsLayer.appendChild(el);
      this.labelElements.set(obj.object_id, el);
    }
    this.labelsLayer.style.display = 'none';
  }

  setNavOverlayMode(mode: NavOverlayMode): void {
    this.navMode = mode;
    this.navActiveMesh.visible = mode === 'active' || mode === 'diff';
    this.navVisibleOnlyMesh.visible = mode === 'visible_only' || mode === 'inferred';
    this.navInferredMesh.visible = mode === 'inferred';
    this.navRawMesh.visible = mode === 'raw';
    this.navSemanticMesh.visible = mode === 'semantic';
    this.navErodedDiffMesh.visible = mode === 'diff';
  }

  getNavOverlayMode(): NavOverlayMode {
    return this.navMode;
  }

  setCollisionVisible(visible: boolean): void {
    this.collisionGroup.visible = visible;
  }

  setSeatingVisible(visible: boolean): void {
    this.seatingGroup.visible = visible;
  }

  setLabelsVisible(visible: boolean): void {
    this.labelsVisible = visible;
    this.labelsLayer.style.display = visible ? 'block' : 'none';
  }

  setHighlightedObjects(objectIds: string[]): void {
    this.highlightedObjectIds = new Set(objectIds);
    for (const [id, el] of this.labelElements) {
      el.classList.toggle('highlighted', this.highlightedObjectIds.has(id));
    }
    if (!this.labelsVisible && this.highlightedObjectIds.size === 0) {
      this.labelsLayer.style.display = 'none';
    }
  }

  setPath(waypoints: Vec2[]): void {
    if (waypoints.length < 2) {
      this.pathLine.visible = false;
      this.pathGoalRing.visible = false;
      return;
    }
    const pts = waypoints.map(([x, z]) => new THREE.Vector3(x, 0.032, z));
    this.pathLine.geometry.dispose();
    this.pathLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
    this.pathLine.visible = true;

    const last = waypoints[waypoints.length - 1];
    this.pathGoalRing.position.set(last[0], 0.028, last[1]);
    this.pathGoalRing.visible = true;
  }

  setHoverCursor(worldXZ: Vec2 | null): void {
    if (!worldXZ) {
      this.hoverCursor.visible = false;
      return;
    }
    this.hoverCursor.position.set(worldXZ[0], 0.022, worldXZ[1]);
    this.hoverCursor.visible = true;
  }

  setLightGizmos(
    lampVisible: boolean,
    lampPos: [number, number, number],
    lampHex: string,
    flashVisible: boolean,
    flashPos: [number, number, number]
  ): void {
    this.lampGizmo.visible = lampVisible;
    this.lampGizmo.position.set(...lampPos);
    (this.lampGizmo.material as THREE.MeshBasicMaterial).color.set(lampHex);

    this.flashGizmo.visible = flashVisible;
    this.flashGizmo.position.set(...flashPos);
  }

  /**
   * Builds and displays a 3D depth-displaced submesh for a single object ID (Section 7: Individual 3D Mesh Viewer).
   */
  setSelectedObjectSubmesh(objectId: string | null, isolate: boolean): void {
    this.selectedObjectId = objectId;
    this.isolateSelectedObject = isolate;

    // Dispose old submesh children
    while (this.objectSubmeshGroup.children.length > 0) {
      const child = this.objectSubmeshGroup.children.pop()!;
      if (child instanceof THREE.Mesh || child instanceof THREE.LineSegments) {
        child.geometry.dispose();
        if (Array.isArray(child.material)) {
          child.material.forEach((m) => m.dispose());
        } else {
          child.material.dispose();
        }
      }
    }

    if (!objectId) return;
    const obj = this.loaded.objectById.get(objectId);
    if (!obj) return;

    const fullW = this.loaded.scene.image_size[0];
    const fullH = this.loaded.scene.image_size[1];
    const dw = this.loaded.dataWidth;
    const dh = this.loaded.dataHeight;
    const [bx0, by0, bx1, by1] = obj.mask.bbox_xyxy;

    const dx0 = Math.max(0, Math.floor((bx0 / fullW) * dw) - 2);
    const dy0 = Math.max(0, Math.floor((by0 / fullH) * dh) - 2);
    const dx1 = Math.min(dw - 1, Math.ceil((bx1 / fullW) * dw) + 2);
    const dy1 = Math.min(dh - 1, Math.ceil((by1 / fullH) * dh) + 2);

    const spanW = Math.max(2, dx1 - dx0);
    const spanH = Math.max(2, dy1 - dy0);
    const stride = Math.max(1, Math.floor(Math.max(spanW, spanH) / 140));

    const cols = Math.floor(spanW / stride) + 1;
    const rows = Math.floor(spanH / stride) + 1;
    const maskArr = obj.group === 'furniture' ? this.loaded.furnMask : this.loaded.propsMask;
    const targetId = obj.raw_instance_id;

    const positions = new Float32Array(cols * rows * 3);
    const uvs = new Float32Array(cols * rows * 2);
    const valid = new Uint8Array(cols * rows);
    const depths = new Float32Array(cols * rows);

    for (let r = 0; r < rows; r++) {
      const py = Math.min(dh - 1, dy0 + r * stride);
      const vImg = py / (dh - 1);
      const vTex = 1.0 - vImg;
      for (let c = 0; c < cols; c++) {
        const px = Math.min(dw - 1, dx0 + c * stride);
        const u = px / (dw - 1);
        const vi = r * cols + c;
        const idx = py * dw + px;
        const d = this.loaded.depthMeters[idx];
        const wp = this.loaded.unprojectUVToWorld(u, vImg, d);

        positions[vi * 3] = wp.x;
        positions[vi * 3 + 1] = wp.y;
        positions[vi * 3 + 2] = wp.z;
        uvs[vi * 2] = u;
        uvs[vi * 2 + 1] = vTex;
        depths[vi] = d;
        valid[vi] = maskArr[idx] === targetId ? 1 : 0;
      }
    }

    const indices: number[] = [];
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = a + 1;
        const cc = a + cols;
        const d = cc + 1;

        if (valid[a] && valid[cc] && valid[b]) {
          const jump = Math.max(Math.abs(depths[a] - depths[cc]), Math.abs(depths[cc] - depths[b]), Math.abs(depths[b] - depths[a]));
          if (jump < 0.35) indices.push(a, cc, b);
        }
        if (valid[b] && valid[cc] && valid[d]) {
          const jump = Math.max(Math.abs(depths[b] - depths[cc]), Math.abs(depths[cc] - depths[d]), Math.abs(depths[d] - depths[b]));
          if (jump < 0.35) indices.push(b, cc, d);
        }
      }
    }

    if (indices.length > 0) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
      geo.setIndex(indices);

      const mesh = new THREE.Mesh(
        geo,
        new THREE.MeshBasicMaterial({
          map: this.loaded.textures.sourceRgb,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: -2,
          polygonOffsetUnits: -2,
        })
      );
      mesh.renderOrder = 21;
      this.objectSubmeshGroup.add(mesh);

      const wire = new THREE.Mesh(
        geo.clone(),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          wireframe: true,
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
        })
      );
      wire.renderOrder = 22;
      this.objectSubmeshGroup.add(wire);
    }

    // Add 3D bounding box frame around selected object
    const bMin = obj.mesh.bbox_min;
    const bMax = obj.mesh.bbox_max;
    const sx = Math.max(0.03, bMax[0] - bMin[0]);
    const sy = Math.max(0.03, bMax[1] - bMin[1]);
    const sz = Math.max(0.03, bMax[2] - bMin[2]);
    const boxGeo = new THREE.BoxGeometry(sx, sy, sz);
    const frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(boxGeo),
      new THREE.LineBasicMaterial({ color: 0xfbbf24 })
    );
    boxGeo.dispose();
    frame.position.set(
      (bMin[0] + bMax[0]) * 0.5,
      (bMin[1] + bMax[1]) * 0.5,
      (bMin[2] + bMax[2]) * 0.5
    );
    frame.renderOrder = 23;
    this.objectSubmeshGroup.add(frame);
  }

  getSelectedObjectId(): string | null {
    return this.selectedObjectId;
  }

  isIsolatingObject(): boolean {
    return Boolean(this.selectedObjectId && this.isolateSelectedObject);
  }

  updateLabels(camera: THREE.PerspectiveCamera, stageWidth: number, stageHeight: number): void {
    if (!this.labelsVisible && this.highlightedObjectIds.size === 0) {
      this.labelsLayer.style.display = 'none';
      return;
    }

    const showOnlyHighlighted = !this.labelsVisible && this.highlightedObjectIds.size > 0;
    this.labelsLayer.style.display = 'block';

    for (const obj of this.loaded.scene.objects) {
      const el = this.labelElements.get(obj.object_id);
      if (!el) continue;

      if (showOnlyHighlighted && !this.highlightedObjectIds.has(obj.object_id)) {
        el.style.display = 'none';
        continue;
      }

      this.tmpVec.set(obj.position[0], obj.position[1], obj.position[2]);
      this.tmpVec.project(camera);

      if (this.tmpVec.z > 1.0 || this.tmpVec.z < -1.0) {
        el.style.display = 'none';
        continue;
      }

      const rawX = (this.tmpVec.x * 0.5 + 0.5) * stageWidth;
      const rawY = (-this.tmpVec.y * 0.5 + 0.5) * stageHeight;

      if (rawX < -40 || rawX > stageWidth + 40 || rawY < -30 || rawY > stageHeight + 30) {
        el.style.display = 'none';
        continue;
      }

      el.style.display = 'inline-flex';
      const halfW = Math.max(48, el.offsetWidth * 0.5);
      const x = Math.min(Math.max(rawX, halfW + 8), stageWidth - halfW - 8);
      const y = Math.min(Math.max(rawY, 16), stageHeight - 16);
      el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) translate(-50%, -50%)`;
    }
  }
}
