// Nonogram solver: line propagation (DP intersection) + placement probing
// (try every placement of the most constrained line, intersect the
// survivors) + MRV backtracking on the probed placements. Written from
// first principles. Deterministic: no clock, no randomness; search is cut
// off only by fixed work/node budgets (counted line solves and search
// calls), never by time, so two runs write identical bytes.
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

const BUDGET = Symbol('budget');

let work = 0; // line solves performed for the current puzzle
let nodes = 0; // search calls entered for the current puzzle
let workBudget = 0;
let nodeBudget = 0;

// Scratch buffers, grown on demand. Single-threaded and never re-entered,
// so reuse across calls is safe.
let scrA = new Uint8Array(0);
let scrB = new Uint8Array(0);
let scrC = new Float64Array(0);
let scrEp = new Int32Array(0);
let scrLine = new Int8Array(0);
let scrForced = new Int8Array(0);
let scrDR = new Uint8Array(0);
let scrDC = new Uint8Array(0);
let scrDiff = new Int32Array(0);

function ensure(n: number, k: number): void {
  const need = (k + 1) * (n + 1);
  if (scrA.length < need) {
    scrA = new Uint8Array(need);
    scrB = new Uint8Array(need);
    scrC = new Float64Array(need);
  }
  if (scrEp.length < n + 1) scrEp = new Int32Array(n + 1);
  if (scrDiff.length < n + 1) scrDiff = new Int32Array(n + 1);
  if (scrLine.length < n) {
    scrLine = new Int8Array(n);
    scrForced = new Int8Array(n);
  }
}

function parsePuzzle(text: string): { w: number; h: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { w, h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// Solve one line: cells[p] in {0 unknown, 1 empty, 2 filled}.
// forced[p] = 0 (not forced) / 1 / 2. Returns false when no placement fits.
function lineSolve(clue: number[], line: Int8Array, n: number, forced: Int8Array): boolean {
  const k = clue.length;
  const W = n + 1;
  ensure(n, k);
  const A = scrA;
  const B = scrB;
  const ep = scrEp;
  ep[0] = 0;
  for (let j = 0; j < n; j++) ep[j + 1] = ep[j] + (line[j] === EMPTY ? 1 : 0);

  A[0] = 1;
  for (let j = 1; j <= n; j++) A[j] = line[j - 1] !== FILLED && A[j - 1] ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const r = clue[i - 1];
    const base = i * W;
    const prev = (i - 1) * W;
    for (let j = 0; j <= n; j++) {
      let v = 0;
      if (j > 0 && line[j - 1] !== FILLED && A[base + j - 1]) v = 1;
      if (j >= r && ep[j] - ep[j - r] === 0) {
        const s = j - r;
        if (s === 0) {
          if (A[prev]) v = 1;
        } else if (line[s - 1] !== FILLED && A[prev + s - 1]) v = 1;
      }
      A[base + j] = v;
    }
  }
  if (!A[k * W + n]) return false;

  B[k * W + n] = 1;
  for (let j = n - 1; j >= 0; j--) B[k * W + j] = line[j] !== FILLED && B[k * W + j + 1] ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const r = clue[i];
    const base = i * W;
    const next = (i + 1) * W;
    for (let j = n; j >= 0; j--) {
      let v = 0;
      if (j < n && line[j] !== FILLED && B[base + j + 1]) v = 1;
      if (j + r <= n && ep[j + r] - ep[j] === 0) {
        const e = j + r;
        if (e === n) {
          if (B[next + n]) v = 1;
        } else if (line[e] !== FILLED && B[next + e + 1]) v = 1;
      }
      B[base + j] = v;
    }
  }

  // A cell can be filled iff some run has a feasible start covering it.
  // Mark feasible starts per run into a difference array (O(k*n) total).
  const diff = scrDiff;
  for (let j = 0; j <= n; j++) diff[j] = 0;
  for (let i = 0; i < k; i++) {
    const r = clue[i];
    const iW = i * W;
    const nW = (i + 1) * W;
    for (let s = 0; s + r <= n; s++) {
      if (ep[s + r] - ep[s] !== 0) continue;
      const beforeOk = s === 0 ? i === 0 : line[s - 1] !== FILLED && A[iW + s - 1];
      if (!beforeOk) continue;
      const e = s + r;
      const afterOk = e === n ? i + 1 === k : line[e] !== FILLED && B[nW + e + 1];
      if (!afterOk) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p];
    const canFill = line[p] !== EMPTY && acc > 0;
    let canEmpty = false;
    if (line[p] !== FILLED) {
      for (let i = 0; i <= k; i++) {
        if (A[i * W + p] && B[i * W + p + 1]) { canEmpty = true; break; }
      }
    }
    forced[p] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : UNKNOWN;
  }
  return true;
}

// Count placements of a line, capped at cap+1.
function countPlacements(clue: number[], line: Int8Array, n: number, cap: number): number {
  const k = clue.length;
  const W = n + 1;
  ensure(n, k);
  const C = scrC;
  const ep = scrEp;
  ep[0] = 0;
  for (let j = 0; j < n; j++) ep[j + 1] = ep[j] + (line[j] === EMPTY ? 1 : 0);
  C[0] = 1;
  for (let j = 1; j <= n; j++) C[j] = line[j - 1] !== FILLED ? C[j - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const r = clue[i - 1];
    const base = i * W;
    const prev = (i - 1) * W;
    for (let j = 0; j <= n; j++) {
      let v = 0;
      if (j > 0 && line[j - 1] !== FILLED) v += C[base + j - 1];
      if (j >= r && ep[j] - ep[j - r] === 0) {
        const s = j - r;
        if (s === 0) v += C[prev];
        else if (line[s - 1] !== FILLED) v += C[prev + s - 1];
      }
      C[base + j] = v > cap ? cap + 1 : v;
    }
  }
  return C[k * W + n];
}

// Enumerate all placements (arrays of run starts) consistent with known cells.
function enumPlacements(clue: number[], line: Int8Array, n: number, cap: number): number[][] {
  const k = clue.length;
  const out: number[][] = [];
  const starts = new Array<number>(k);
  const suf = new Array<number>(k + 1).fill(0);
  for (let i = k - 1; i >= 0; i--) suf[i] = suf[i + 1] + clue[i] + (i + 1 < k ? 1 : 0);
  const rec = (i: number, pos: number): void => {
    if (out.length >= cap) return;
    if (i === k) {
      for (let p = pos; p < n; p++) if (line[p] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const r = clue[i];
    const maxStart = n - suf[i];
    for (let s = pos; s <= maxStart; s++) {
      let ok = true;
      for (let p = pos; p < s; p++) {
        if (line[p] === FILLED) { ok = false; break; }
      }
      if (!ok) break;
      for (let p = s; p < s + r; p++) {
        if (line[p] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      if (s + r < n && line[s + r] === FILLED) continue;
      starts[i] = s;
      rec(i + 1, s + r + 1);
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// Propagate to a fixpoint. dirtyR/dirtyC: null = all lines dirty,
// undefined = no lines dirty (grid already at a fixpoint), array = those.
// touchedR/touchedC, when given, are set to 1 for every line that gains a
// known cell during this call. Returns 0 solved, 1 stuck, 2 contradiction.
function propagate(
  grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][],
  dirtyR: Uint8Array | null | undefined, dirtyC: Uint8Array | null | undefined,
  touchedR?: Uint8Array, touchedC?: Uint8Array,
): number {
  if (scrDR.length < h) scrDR = new Uint8Array(h);
  if (scrDC.length < w) scrDC = new Uint8Array(w);
  const dR = scrDR;
  const dC = scrDC;
  for (let y = 0; y < h; y++) dR[y] = dirtyR === null ? 1 : dirtyR === undefined ? 0 : dirtyR[y];
  for (let x = 0; x < w; x++) dC[x] = dirtyC === null ? 1 : dirtyC === undefined ? 0 : dirtyC[x];
  ensure(Math.max(w, h), 0);
  const lineBuf = scrLine;
  const forced = scrForced;
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < h; y++) {
      if (!dR[y]) continue;
      dR[y] = 0;
      let unk = 0;
      for (let x = 0; x < w; x++) { lineBuf[x] = grid[y * w + x]; if (lineBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > workBudget) throw BUDGET;
      if (!lineSolve(rows[y], lineBuf, w, forced)) return 2;
      for (let x = 0; x < w; x++) {
        if (forced[x] && grid[y * w + x] === UNKNOWN) {
          grid[y * w + x] = forced[x];
          if (touchedR) touchedR[y] = 1;
          if (touchedC) touchedC[x] = 1;
          dC[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      if (!dC[x]) continue;
      dC[x] = 0;
      let unk = 0;
      for (let y = 0; y < h; y++) { lineBuf[y] = grid[y * w + x]; if (lineBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > workBudget) throw BUDGET;
      if (!lineSolve(cols[x], lineBuf, h, forced)) return 2;
      for (let y = 0; y < h; y++) {
        if (forced[y] && grid[y * w + x] === UNKNOWN) {
          grid[y * w + x] = forced[y];
          if (touchedR) touchedR[y] = 1;
          if (touchedC) touchedC[x] = 1;
          dR[y] = 1;
          changed = true;
        }
      }
    }
  }
  for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) return 1;
  return 0;
}

// Apply one placement to a line; returns the changed cell positions.
function applyPlacement(
  grid: Int8Array, w: number, isRow: boolean, idx: number,
  clue: number[], starts: number[], len: number, changed: Int32Array,
): number {
  let n = 0;
  const set = (p: number, v: number): void => {
    const i = isRow ? idx * w + p : p * w + idx;
    if (grid[i] === UNKNOWN) { grid[i] = v; changed[n++] = p; }
  };
  for (let p = 0; p < len; p++) set(p, EMPTY);
  for (let i = 0; i < clue.length; i++) {
    for (let p = starts[i]; p < starts[i] + clue[i]; p++) {
      const j = isRow ? idx * w + p : p * w + idx;
      if (grid[j] === UNKNOWN) { grid[j] = FILLED; changed[n++] = p; }
      else grid[j] = FILLED;
    }
  }
  return n;
}

// Pick the unknown cell of a line whose placements split most evenly
// between filled and empty (most informative binary branch). Returns the
// cell and the fraction of (enumerated, capped) placements filling it.
function cellSplit(clue: number[], line: Int8Array, n: number): { cell: number; frac: number } {
  const placements = enumPlacements(clue, line, n, 512);
  const filledCount = new Float64Array(n);
  for (const starts of placements) {
    for (let i = 0; i < clue.length; i++) {
      for (let p = starts[i]; p < starts[i] + clue[i]; p++) filledCount[p]++;
    }
  }
  let bestCell = -1;
  let bestScore = Infinity;
  let bestFrac = 0.5;
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNKNOWN) continue;
    const frac = placements.length === 0 ? 0.5 : filledCount[p] / placements.length;
    const score = Math.abs(frac - 0.5);
    if (score < bestScore) { bestScore = score; bestCell = p; bestFrac = frac; }
  }
  if (bestCell === -1) {
    for (let p = 0; p < n; p++) {
      if (line[p] === UNKNOWN) { bestCell = p; break; }
    }
  }
  return { cell: bestCell, frac: bestFrac };
}

// Fully probe: repeat passes over the unknown cells of lines that changed
// since the last pass; a cell whose value contradicts in a trial copy is
// fixed to the other value. Returns 0 solved, 1 stuck, 2 contradiction.
// A cell only needs re-probing when its row or column gained a known cell,
// so passes after the first only touch changed lines.
function probeFixpoint(
  grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][],
  dR: Uint8Array | null | undefined, dC: Uint8Array | null | undefined,
): number {
  const dirtyR = new Uint8Array(h);
  const dirtyC = new Uint8Array(w);
  const touchedR = new Uint8Array(h);
  const touchedC = new Uint8Array(w);
  for (let y = 0; y < h; y++) dirtyR[y] = dR === null ? 1 : dR === undefined ? 0 : dR[y];
  for (let x = 0; x < w; x++) dirtyC[x] = dC === null ? 1 : dC === undefined ? 0 : dC[x];
  for (;;) {
    let anyCand = false;
    const cand: number[] = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (grid[y * w + x] === UNKNOWN && (dirtyR[y] || dirtyC[x])) {
          cand.push(y * w + x);
          anyCand = true;
        }
      }
    }
    if (!anyCand) {
      for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) return 1;
      return 0;
    }
    dirtyR.fill(0);
    dirtyC.fill(0);
    let fixed = 0;
    for (const ci of cand) {
      if (grid[ci] !== UNKNOWN) continue;
      const y = Math.floor(ci / w);
      const x = ci % w;
      const g2 = grid.slice();
      g2[ci] = FILLED;
      const pR = new Uint8Array(h);
      const pC = new Uint8Array(w);
      pC[x] = 1;
      pR[y] = 1;
      if (propagate(g2, w, h, rows, cols, pR, pC) === 2) {
        grid[ci] = EMPTY;
        dirtyR[y] = 1;
        dirtyC[x] = 1;
        fixed++;
        continue;
      }
      const g3 = grid.slice();
      g3[ci] = EMPTY;
      const qR = new Uint8Array(h);
      const qC = new Uint8Array(w);
      qC[x] = 1;
      qR[y] = 1;
      if (propagate(g3, w, h, rows, cols, qR, qC) === 2) {
        grid[ci] = FILLED;
        dirtyR[y] = 1;
        dirtyC[x] = 1;
        fixed++;
      }
    }
    if (fixed === 0) {
      for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) return 1;
      return 0;
    }
    touchedR.fill(0);
    touchedC.fill(0);
    const st = propagate(grid, w, h, rows, cols, dirtyR, dirtyC, touchedR, touchedC);
    if (st === 2) return 2;
    if (st === 0) return 0;
    dirtyR.set(touchedR);
    dirtyC.set(touchedC);
  }
}

function search(
  grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][],
  dR: Uint8Array | null | undefined, dC: Uint8Array | null | undefined,
): boolean {
  if (++nodes > nodeBudget) throw BUDGET;
  let lineBuf = scrLine;
  const changed = new Int32Array(Math.max(w, h));
  const tR = new Uint8Array(h);
  const tC = new Uint8Array(w);
  const inR = dR;
  const inC = dC;
  const st = propagate(grid, w, h, rows, cols, dR, dC, tR, tC);
  lineBuf = scrLine;
  if (st === 2) return false;
  if (st === 0) return true;

  // Fully probe from the lines that changed since the last probe fixpoint
  // on this lineage (all lines on the root call): repeated probing
  // cascades where line solving stalls.
  let pR: Uint8Array | null | undefined;
  let pC: Uint8Array | null | undefined;
  if (inR === null || inR === undefined) {
    pR = inR === null ? null : undefined;
    pC = inC === null ? null : undefined;
  } else {
    pR = new Uint8Array(h);
    pC = new Uint8Array(w);
    for (let y = 0; y < h; y++) pR[y] = tR[y] || inR[y] ? 1 : 0;
    for (let x = 0; x < w; x++) pC[x] = tC[x] || inC[x] ? 1 : 0;
  }
  const pst = probeFixpoint(grid, w, h, rows, cols, pR, pC);
  if (pst === 2) return false;
  if (pst === 0) return true;
  lineBuf = scrLine;

  // Most constrained line with unknowns (fewest placements, MRV).
  ensure(Math.max(w, h), 0);
  let bestIsRow = true;
  let bestIdx = -1;
  let bestCount = Infinity;
  let bestUnk = Infinity;
  for (let y = 0; y < h; y++) {
    let unk = 0;
    for (let x = 0; x < w; x++) { lineBuf[x] = grid[y * w + x]; if (lineBuf[x] === UNKNOWN) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(rows[y], lineBuf, w, 200);
    if (c < bestCount || (c === bestCount && unk < bestUnk)) {
      bestCount = c; bestUnk = unk; bestIsRow = true; bestIdx = y;
    }
  }
  for (let x = 0; x < w; x++) {
    let unk = 0;
    for (let y = 0; y < h; y++) { lineBuf[y] = grid[y * w + x]; if (lineBuf[y] === UNKNOWN) unk++; }
    if (unk === 0) continue;
    const c = countPlacements(cols[x], lineBuf, h, 200);
    if (c < bestCount || (c === bestCount && unk < bestUnk)) {
      bestCount = c; bestUnk = unk; bestIsRow = false; bestIdx = x;
    }
  }

  const len = bestIsRow ? w : h;
  const clue = bestIsRow ? rows[bestIdx] : cols[bestIdx];
  for (let p = 0; p < len; p++) lineBuf[p] = bestIsRow ? grid[bestIdx * w + p] : grid[p * w + bestIdx];

  if (bestCount <= 8) {
    // Placement probing: propagate every placement, intersect survivors.
    const placements = enumPlacements(clue, lineBuf, len, 65);
    const survivors: { g: Int8Array; sR: Uint8Array; sC: Uint8Array }[] = [];
    for (const starts of placements) {
      const g2 = grid.slice();
      const nc = applyPlacement(g2, w, bestIsRow, bestIdx, clue, starts, len, changed);
      const bR = new Uint8Array(h);
      const bC = new Uint8Array(w);
      for (let i = 0; i < nc; i++) {
        if (bestIsRow) bC[changed[i]] = 1; else bR[changed[i]] = 1;
      }
      if (bestIsRow) bR[bestIdx] = 1; else bC[bestIdx] = 1;
      const sR = new Uint8Array(h);
      const sC = new Uint8Array(w);
      const s2 = propagate(g2, w, h, rows, cols, bR, bC, sR, sC);
      if (s2 === 2) continue;
      if (s2 === 0) { grid.set(g2); return true; }
      for (let y = 0; y < h; y++) sR[y] = sR[y] || bR[y] ? 1 : 0;
      for (let x = 0; x < w; x++) sC[x] = sC[x] || bC[x] ? 1 : 0;
      survivors.push({ g: g2, sR, sC });
    }
    if (survivors.length === 0) return false;
    if (survivors.length === 1) {
      grid.set(survivors[0].g);
      return search(grid, w, h, rows, cols, survivors[0].sR, survivors[0].sC);
    }
    // Intersect: cells equal across all survivors are forced. Apply them
    // to the parent and to every survivor, then branch at once.
    const fR = new Uint8Array(h);
    const fC = new Uint8Array(w);
    const forcedIdx: number[] = [];
    let forcedAny = false;
    const base = survivors[0].g;
    for (let i = 0; i < w * h; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = base[i];
      let same = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s].g[i] !== v) { same = false; break; }
      }
      if (same) {
        grid[i] = v;
        forcedIdx.push(i);
        fR[Math.floor(i / w)] = 1;
        fC[i % w] = 1;
        forcedAny = true;
      }
    }
    for (const sv of survivors) {
      for (const i of forcedIdx) sv.g[i] = grid[i];
      if (forcedAny) {
        for (let y = 0; y < h; y++) sv.sR[y] = sv.sR[y] || fR[y] ? 1 : 0;
        for (let x = 0; x < w; x++) sv.sC[x] = sv.sC[x] || fC[x] ? 1 : 0;
      }
    }
    // Branch on the probed placements (grids already propagated).
    for (const sv of survivors) {
      if (search(sv.g, w, h, rows, cols, sv.sR, sv.sC)) {
        grid.set(sv.g);
        return true;
      }
    }
    return false;
  }

  // Binary branch on the most evenly split unknown cell of the line:
  // each side prunes about half the line's placements, unlike trying
  // placements one by one when there are hundreds of them.
  const split = cellSplit(clue, lineBuf, len);
  const cell = split.cell;
  const ci = bestIsRow ? bestIdx * w + cell : cell * w + bestIdx;
  const order = split.frac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g2 = grid.slice();
    g2[ci] = v;
    const bR = new Uint8Array(h);
    const bC = new Uint8Array(w);
    if (bestIsRow) bC[cell] = 1; else bR[cell] = 1;
    const sR = new Uint8Array(h);
    const sC = new Uint8Array(w);
    const s2 = propagate(g2, w, h, rows, cols, bR, bC, sR, sC);
    if (s2 === 2) continue;
    if (s2 === 0) { grid.set(g2); return true; }
    for (let y = 0; y < h; y++) sR[y] = sR[y] || bR[y] ? 1 : 0;
    for (let x = 0; x < w; x++) sC[x] = sC[x] || bC[x] ? 1 : 0;
    if (search(g2, w, h, rows, cols, sR, sC)) {
      grid.set(g2);
      return true;
    }
  }
  return false;
}


const TOTAL_WORK_BUDGET = 1200000; // max line solves across the whole set

// Per-puzzle work allowance by size: the 40-50 tier is where probing
// cascades and puzzles actually get solved, so it gets a large allowance;
// the 60-70 tier stalls in probing (a few dozen cells, then nothing), so
// it gets only enough for a genuine probing attempt. Small puzzles solve
// in a few hundred line solves either way.
function puzzleAllowance(cells: number): number {
  if (cells <= 900) return 50000;
  if (cells <= 2600) return 600000;
  return 60000;
}

function solvePuzzle(p: { w: number; h: number; rows: number[][]; cols: number[][] }): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(p.w * p.h);
  // `work` is a global cumulative counter (never reset): the budgets below
  // cap both one puzzle and the whole set in work units, never in wall
  // time, so two runs behave identically.
  nodes = 0;
  if (work >= TOTAL_WORK_BUDGET) return { grid, solved: false };
  workBudget = Math.min(work + puzzleAllowance(p.w * p.h), TOTAL_WORK_BUDGET);
  nodeBudget = 100000;
  try {
    const ok = search(grid, p.w, p.h, p.rows, p.cols, null, null);
    return { grid, solved: ok };
  } catch (e) {
    if (e === BUDGET) return { grid, solved: false };
    throw e;
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const puzzles: { id: string; w: number; h: number; rows: number[][]; cols: number[][] }[] = [];
  for (const id of ids) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, ...p });
  }
  // Smallest first: cheap wins banked before the big searches.
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h || (a.id < b.id ? -1 : 1));
  const solved = new Map<string, Int8Array>();
  for (const p of puzzles) {
    const { grid } = solvePuzzle(p);
    solved.set(p.id, grid);
  }
  for (const p of puzzles) {
    const grid = solved.get(p.id)!;
    const out: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let row = '';
      for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    const dir = join(O, p.id);
    mkdirSync(dir, { recursive: true });
    chmodSync(dir, 0o755);
    writeFileSync(join(dir, 'solution.txt'), out.join('\n') + '\n');
  }
}

export function setBudgets(wb: number, nb: number): void {
  workBudget = wb;
  nodeBudget = nb;
}

export { parsePuzzle, lineSolve, countPlacements, enumPlacements, propagate, search, solvePuzzle };

if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) main();
