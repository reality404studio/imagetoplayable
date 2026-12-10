import type { NavMeshData, Vec2 } from './types';

export interface GridCell {
  col: number;
  row: number;
}

export class NavMesh {
  readonly data: NavMeshData;
  readonly width: number;
  readonly height: number;
  readonly cellSize: number;
  readonly xMin: number;
  readonly zMin: number;

  readonly active: Uint8Array;
  readonly visibleOnly: Uint8Array;
  readonly inferredOccluded: Uint8Array;
  readonly raw: Uint8Array;
  readonly semanticFloor: Uint8Array;
  readonly obstacle: Uint8Array;

  constructor(data: NavMeshData) {
    this.data = data;
    this.width = data.width;
    this.height = data.height;
    this.cellSize = data.cell_size_m;
    this.xMin = data.x_min;
    this.zMin = data.z_min;

    this.active = NavMesh.parseGrid(data.grid_nav_active, this.width, this.height);
    this.visibleOnly = data.grid_nav_visible_only
      ? NavMesh.parseGrid(data.grid_nav_visible_only, this.width, this.height)
      : this.active;
    this.inferredOccluded = data.grid_inferred_occluded
      ? NavMesh.parseGrid(data.grid_inferred_occluded, this.width, this.height)
      : new Uint8Array(this.width * this.height);
    this.raw = NavMesh.parseGrid(data.grid_walk_raw, this.width, this.height);
    this.semanticFloor = NavMesh.parseGrid(data.grid_semantic_floor, this.width, this.height);
    this.obstacle = NavMesh.parseGrid(data.grid_obstacle, this.width, this.height);
  }

  private static parseGrid(rows: string[], width: number, height: number): Uint8Array {
    const out = new Uint8Array(width * height);
    for (let r = 0; r < height; r++) {
      const rowStr = rows[r];
      if (!rowStr) continue;
      const offset = r * width;
      const len = Math.min(width, rowStr.length);
      for (let c = 0; c < len; c++) {
        out[offset + c] = rowStr.charCodeAt(c) === 49 ? 1 : 0; // '1'
      }
    }
    return out;
  }

  inBounds(col: number, row: number): boolean {
    return col >= 0 && col < this.width && row >= 0 && row < this.height;
  }

  isWalkable(col: number, row: number): boolean {
    if (!this.inBounds(col, row)) return false;
    return this.active[row * this.width + col] === 1;
  }

  worldToGrid(x: number, z: number): GridCell {
    return {
      col: Math.floor((x - this.xMin) / this.cellSize),
      row: Math.floor((z - this.zMin) / this.cellSize),
    };
  }

  gridToWorld(col: number, row: number): Vec2 {
    return [
      this.xMin + (col + 0.5) * this.cellSize,
      this.zMin + (row + 0.5) * this.cellSize,
    ];
  }

  findNearestWalkable(x: number, z: number, maxRadiusCells = 48): { x: number; z: number; col: number; row: number } | null {
    const base = this.worldToGrid(x, z);
    if (this.isWalkable(base.col, base.row)) {
      const [wx, wz] = this.gridToWorld(base.col, base.row);
      return { x: wx, z: wz, col: base.col, row: base.row };
    }

    let bestCol = -1;
    let bestRow = -1;
    let bestDistSq = Infinity;

    for (let radius = 1; radius <= maxRadiusCells; radius++) {
      let foundInRing = false;
      const rMin = Math.max(0, base.row - radius);
      const rMax = Math.min(this.height - 1, base.row + radius);
      const cMin = Math.max(0, base.col - radius);
      const cMax = Math.min(this.width - 1, base.col + radius);

      for (let r = rMin; r <= rMax; r++) {
        for (let c = cMin; c <= cMax; c++) {
          // Only inspect perimeter of the expanding square ring
          if (r !== base.row - radius && r !== base.row + radius && c !== base.col - radius && c !== base.col + radius) {
            continue;
          }
          if (!this.isWalkable(c, r)) continue;
          const [wx, wz] = this.gridToWorld(c, r);
          const dx = wx - x;
          const dz = wz - z;
          const d2 = dx * dx + dz * dz;
          if (d2 < bestDistSq) {
            bestDistSq = d2;
            bestCol = c;
            bestRow = r;
            foundInRing = true;
          }
        }
      }
      if (foundInRing) {
        // Check one extra ring in case a diagonal cell in the next ring is Euclidean-closer
        if (radius + 1 <= maxRadiusCells) {
          const nextR = radius + 1;
          for (let r = Math.max(0, base.row - nextR); r <= Math.min(this.height - 1, base.row + nextR); r++) {
            for (let c = Math.max(0, base.col - nextR); c <= Math.min(this.width - 1, base.col + nextR); c++) {
              if (!this.isWalkable(c, r)) continue;
              const [wx, wz] = this.gridToWorld(c, r);
              const d2 = (wx - x) * (wx - x) + (wz - z) * (wz - z);
              if (d2 < bestDistSq) {
                bestDistSq = d2;
                bestCol = c;
                bestRow = r;
              }
            }
          }
        }
        break;
      }
    }

    if (bestCol < 0) return null;
    const [wx, wz] = this.gridToWorld(bestCol, bestRow);
    return { x: wx, z: wz, col: bestCol, row: bestRow };
  }

  /**
   * 8-connected A* pathfinding with corner-cutting prevention + string-pull smoothing.
   */
  findPath(startX: number, startZ: number, goalX: number, goalZ: number): Vec2[] {
    const startSnap = this.findNearestWalkable(startX, startZ);
    const goalSnap = this.findNearestWalkable(goalX, goalZ);
    if (!startSnap || !goalSnap) return [];

    const total = this.width * this.height;
    const startIdx = startSnap.row * this.width + startSnap.col;
    const goalIdx = goalSnap.row * this.width + goalSnap.col;

    if (startIdx === goalIdx) {
      return [[goalSnap.x, goalSnap.z]];
    }

    const gScore = new Float32Array(total);
    gScore.fill(Infinity);
    const cameFrom = new Int32Array(total);
    cameFrom.fill(-1);
    const closed = new Uint8Array(total);

    // Binary min-heap storing [nodeIdx, fScore] in parallel arrays
    const heapIdx: number[] = [];
    const heapF: number[] = [];

    const pushHeap = (idx: number, f: number): void => {
      let i = heapIdx.length;
      heapIdx.push(idx);
      heapF.push(f);
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heapF[p] <= heapF[i]) break;
        const ti = heapIdx[p];
        const tf = heapF[p];
        heapIdx[p] = heapIdx[i];
        heapF[p] = heapF[i];
        heapIdx[i] = ti;
        heapF[i] = tf;
        i = p;
      }
    };

    const popHeap = (): number => {
      const top = heapIdx[0];
      const lastIdx = heapIdx.pop()!;
      const lastF = heapF.pop()!;
      if (heapIdx.length > 0) {
        heapIdx[0] = lastIdx;
        heapF[0] = lastF;
        let i = 0;
        const n = heapIdx.length;
        while (true) {
          const l = (i << 1) + 1;
          const r = l + 1;
          let smallest = i;
          if (l < n && heapF[l] < heapF[smallest]) smallest = l;
          if (r < n && heapF[r] < heapF[smallest]) smallest = r;
          if (smallest === i) break;
          const ti = heapIdx[i];
          const tf = heapF[i];
          heapIdx[i] = heapIdx[smallest];
          heapF[i] = heapF[smallest];
          heapIdx[smallest] = ti;
          heapF[smallest] = tf;
          i = smallest;
        }
      }
      return top;
    };

    const heuristic = (col: number, row: number): number => {
      const dx = Math.abs(col - goalSnap.col);
      const dz = Math.abs(row - goalSnap.row);
      const dMin = dx < dz ? dx : dz;
      const dMax = dx > dz ? dx : dz;
      return dMax + (Math.SQRT2 - 1) * dMin;
    };

    gScore[startIdx] = 0;
    pushHeap(startIdx, heuristic(startSnap.col, startSnap.row));

    const dirs: ReadonlyArray<[number, number, number]> = [
      [1, 0, 1],
      [-1, 0, 1],
      [0, 1, 1],
      [0, -1, 1],
      [1, 1, Math.SQRT2],
      [1, -1, Math.SQRT2],
      [-1, 1, Math.SQRT2],
      [-1, -1, Math.SQRT2],
    ];

    let reached = false;
    while (heapIdx.length > 0) {
      const current = popHeap();
      if (closed[current]) continue;
      if (current === goalIdx) {
        reached = true;
        break;
      }
      closed[current] = 1;

      const cRow = Math.floor(current / this.width);
      const cCol = current - cRow * this.width;
      const curG = gScore[current];

      for (let k = 0; k < dirs.length; k++) {
        const [dc, dr, cost] = dirs[k];
        const nc = cCol + dc;
        const nr = cRow + dr;
        if (!this.isWalkable(nc, nr)) continue;

        // Prevent corner cutting on diagonal moves
        if (dc !== 0 && dr !== 0) {
          if (!this.isWalkable(cCol + dc, cRow) || !this.isWalkable(cCol, cRow + dr)) {
            continue;
          }
        }

        const nIdx = nr * this.width + nc;
        if (closed[nIdx]) continue;
        const tentativeG = curG + cost;
        if (tentativeG < gScore[nIdx]) {
          cameFrom[nIdx] = current;
          gScore[nIdx] = tentativeG;
          pushHeap(nIdx, tentativeG + heuristic(nc, nr));
        }
      }
    }

    if (!reached) return [];

    // Reconstruct grid path
    const rawCells: GridCell[] = [];
    let cur = goalIdx;
    while (cur !== -1) {
      const r = Math.floor(cur / this.width);
      const c = cur - r * this.width;
      rawCells.push({ col: c, row: r });
      if (cur === startIdx) break;
      cur = cameFrom[cur];
    }
    rawCells.reverse();

    // String-pull line-of-sight smoothing
    const smoothed = this.smoothPath(rawCells);
    return smoothed.map((cell) => this.gridToWorld(cell.col, cell.row));
  }

  private hasLineOfSight(a: GridCell, b: GridCell): boolean {
    const dc = b.col - a.col;
    const dr = b.row - a.row;
    const steps = Math.max(Math.abs(dc), Math.abs(dr)) * 2;
    if (steps === 0) return true;

    for (let i = 1; i < steps; i++) {
      const t = i / steps;
      const fx = a.col + 0.5 + dc * t;
      const fz = a.row + 0.5 + dr * t;
      const c = Math.floor(fx);
      const r = Math.floor(fz);
      if (!this.isWalkable(c, r)) return false;

      // Also guard slight lateral margin to avoid grazing obstacle corners
      const c2 = Math.floor(fx + 0.15);
      const c3 = Math.floor(fx - 0.15);
      const r2 = Math.floor(fz + 0.15);
      const r3 = Math.floor(fz - 0.15);
      if (!this.isWalkable(c2, r) || !this.isWalkable(c3, r) || !this.isWalkable(c, r2) || !this.isWalkable(c, r3)) {
        return false;
      }
    }
    return true;
  }

  private smoothPath(cells: GridCell[]): GridCell[] {
    if (cells.length <= 2) return cells;
    const result: GridCell[] = [cells[0]];
    let anchorIdx = 0;

    while (anchorIdx < cells.length - 1) {
      let farthest = anchorIdx + 1;
      for (let test = cells.length - 1; test > anchorIdx + 1; test--) {
        if (this.hasLineOfSight(cells[anchorIdx], cells[test])) {
          farthest = test;
          break;
        }
      }
      result.push(cells[farthest]);
      anchorIdx = farthest;
    }
    return result;
  }
}
