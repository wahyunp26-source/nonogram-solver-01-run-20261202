// Nonogram solver, written from scratch for make.fun nonogram-solver-01-run-20261202.
// Pure Node stdlib, no network, no clock, fully deterministic: every search limit is a
// deterministic work counter (line-solve calls), never wall time, so two runs write
// identical bytes.
//
// Method:
//  - Exact line solving by forward/backward DP over block placements (O(n*k) a line):
//    for every cell we decide whether some consistent placement fills it and whether
//    some consistent placement leaves it empty; cells forced one way in all placements
//    are fixed. This is the exact line solve (same result as enumerating placements).
//    The DP has two forward states: a clean cut (previous cell empty) and a block
//    ending exactly at the cut (next cell must be the separator). Block placeability
//    is O(1) via prefix sums over the line's known cells.
//  - Propagation to a fixed point over a queue of dirty rows/columns; the search only
//    ever re-solves lines whose cells actually changed (incremental propagation), and
//    all scratch buffers are reused (no allocation in the hot loop).
//  - Depth-first search on single cells: branch on the unknown cell of the most
//    constrained line whose placement fraction is closest to a half, trying the
//    majority value first. Placement fractions come from a capped counting DP.
//  - Full probing at the root (lookahead-1 over every unknown cell): each cell is
//    tried filled and empty; a contradiction adopts the surviving trial's whole
//    grid, and cells both trials agree on are fixed (consensus). Narrow probing
//    (most constrained line only) runs at shallow DFS nodes.
//  - A per-puzzle work budget (counted in line solves) bounds the search; if it is
//    ever exhausted the puzzle is still answered with a validly formatted grid
//    (unknown cells written as '.'), so no instance is ever left unanswered.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget: counted in line-solve calls. Calibrated on the practice set (see
// BUILDER-NOTES.md): the whole set costs far less than this, so the budget is only a
// safety net that keeps the 60 s wall budget safe on a slower grader machine.
const WORK_PER_PUZZLE = 100000; // total work budget per puzzle (probeFull + DFS)
const DFS_WORK_BUDGET = 30000; // DFS alone may spend at most this much work
const COUNT_CAP = 1000000; // placement counts are capped here (only used for ordering)
const PROBE_DEPTH = 4; // narrow probing at DFS nodes up to this depth
const PROBE_ROUNDS = 8; // narrow-probe rounds per node (each round fixes at most one cell)
const FULL_PROBE_PASSES = 12; // full-probe passes at the root (each pass scans all unknown cells)
const FULL_PROBE_TRIAL_CAP = 20000; // full-probe trials cap per puzzle (bounds wall time)

let work = 0; // global deterministic work counter for the current puzzle
let dfsWorkLimit = Infinity; // work ceiling once the DFS phase starts

// ---------------------------------------------------------------------------
// Line solving (scratch buffers are reused across calls: no allocation here)
// ---------------------------------------------------------------------------

// solveLine(cells, clue, S) -> Int8Array of forced values (S.out), or null.
// S holds scratch arrays sized for the longest line / most blocks.
function solveLine(cells, clue, S) {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  const fwd0 = S.fwd0;
  const fwd1 = S.fwd1;
  const bwd = S.bwd;
  const diff = S.diff;
  const out = S.out;
  const prefE = S.prefE;
  fwd0.fill(0, 0, (n + 1) * W);
  fwd1.fill(0, 0, (n + 1) * W);
  bwd.fill(0, 0, (n + 1) * W);
  diff.fill(0, 0, n + 1);
  prefE[0] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
  // blockOk(s, len): no EMPTY cell in [s, s+len).
  const blockOk = (s, len) => prefE[s + len] - prefE[s] === 0;
  fwd0[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * W;
    for (let j = 0; j <= k; j++) {
      if (fwd0[base + j]) {
        if (i < n && cells[i] !== FILLED) fwd0[base + W + j] = 1;
        if (j < k) {
          const len = clue[j];
          if (i + len <= n && blockOk(i, len)) fwd1[(i + len) * W + j + 1] = 1;
        }
      }
      if (fwd1[base + j] && i < n && cells[i] !== FILLED) fwd0[base + W + j] = 1;
    }
  }
  if (!fwd0[n * W + k] && !fwd1[n * W + k]) return null;

  bwd[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    const base = i * W;
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let v = 0;
      if (i < n && cells[i] !== FILLED && bwd[base + W + j]) v = 1;
      if (!v && j < k) {
        const len = clue[j];
        if (i + len <= n && blockOk(i, len) && (i + len === n ? j + 1 === k : cells[i + len] !== FILLED && bwd[(i + len + 1) * W + j + 1])) v = 1;
      }
      bwd[base + j] = v;
    }
  }

  // Possibly filled: a valid block start s for some block j covers the cell.
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!fwd0[s * W + j] || !blockOk(s, len)) continue;
      if (s + len === n ? j + 1 === k : cells[s + len] !== FILLED && bwd[(s + len + 1) * W + j + 1]) {
        diff[s] += 1;
        diff[s + len] -= 1;
      }
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const mayFill = run > 0;
    let mayEmpty = false;
    if (cells[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if ((fwd0[p * W + j] || fwd1[p * W + j]) && bwd[(p + 1) * W + j]) { mayEmpty = true; break; }
      }
    }
    if (mayFill && !mayEmpty) out[p] = FILLED;
    else if (!mayFill && mayEmpty) out[p] = EMPTY;
    else out[p] = UNKNOWN;
  }
  return out;
}

// Count consistent placements of a line, capped at cap+1 (cap reached => "many").
function countPlacements(cells, clue, cap, S) {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  const cnt = S.cnt;
  const prefE = S.prefE;
  cnt.fill(0, 0, (n + 2) * W);
  prefE[0] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
  cnt[0] = 1;
  for (let i = 0; i <= n + 1; i++) {
    const base = i * W;
    for (let j = 0; j <= k; j++) {
      const c = cnt[base + j];
      if (!c) continue;
      if (i < n + 1 && (i === n || cells[i] !== FILLED)) {
        const idx = base + W + j;
        const nv = cnt[idx] + c;
        cnt[idx] = nv > cap + 1 ? cap + 1 : nv;
      }
      if (j < k) {
        const len = clue[j];
        if (i + len <= n && prefE[i + len] - prefE[i] === 0 && (i + len === n || cells[i + len] !== FILLED)) {
          const idx = (i + len + 1) * W + j + 1;
          const nv = cnt[idx] + c;
          cnt[idx] = nv > cap + 1 ? cap + 1 : nv;
        }
      }
    }
  }
  return cnt[(n + 1) * W + k];
}

// For one line, the fraction of consistent placements that fill each cell
// (S.frac, length n), from capped forward/backward counting DPs. Returns the
// total placement count (capped), or 0 when the line is contradictory.
function lineFractions(cells, clue, S) {
  const n = cells.length;
  const k = clue.length;
  const W = k + 1;
  const F0 = S.F0;
  const F1 = S.F1;
  const B = S.B;
  const frac = S.frac;
  const prefE = S.prefE;
  F0.fill(0, 0, (n + 1) * W);
  F1.fill(0, 0, (n + 1) * W);
  B.fill(0, 0, (n + 1) * W);
  prefE[0] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
  const blockOk = (s, len) => prefE[s + len] - prefE[s] === 0;
  const cap = COUNT_CAP;
  F0[0] = 1;
  for (let i = 0; i <= n; i++) {
    const base = i * W;
    for (let j = 0; j <= k; j++) {
      const a = F0[base + j];
      if (a) {
        if (i < n && cells[i] !== FILLED) {
          const idx = base + W + j;
          const nv = F0[idx] + a;
          F0[idx] = nv > cap ? cap : nv;
        }
        if (j < k) {
          const len = clue[j];
          if (i + len <= n && blockOk(i, len)) {
            const idx = (i + len) * W + j + 1;
            const nv = F1[idx] + a;
            F1[idx] = nv > cap ? cap : nv;
          }
        }
      }
      const b = F1[base + j];
      if (b && i < n && cells[i] !== FILLED) {
        const idx = base + W + j;
        const nv = F0[idx] + b;
        F0[idx] = nv > cap ? cap : nv;
      }
    }
  }
  const total = F0[n * W + k] + F1[n * W + k];
  if (total === 0) return 0;
  B[n * W + k] = 1;
  for (let i = n; i >= 0; i--) {
    const base = i * W;
    for (let j = k; j >= 0; j--) {
      if (i === n && j === k) continue;
      let v = 0;
      if (i < n && cells[i] !== FILLED) v += B[base + W + j];
      if (j < k) {
        const len = clue[j];
        if (i + len <= n && blockOk(i, len)) {
          if (i + len === n) { if (j + 1 === k) v += 1; }
          else if (cells[i + len] !== FILLED) v += B[(i + len + 1) * W + j + 1];
        }
      }
      B[base + j] = v > cap ? cap : v;
    }
  }
  for (let p = 0; p < n; p++) {
    let fill = 0;
    let empty = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = p - len + 1; s <= p; s++) {
        if (s < 0 || s + len > n) continue;
        const f = F0[s * W + j];
        if (!f || !blockOk(s, len)) continue;
        let rest = 0;
        if (s + len === n) { if (j + 1 === k) rest = 1; }
        else if (cells[s + len] !== FILLED) rest = B[(s + len + 1) * W + j + 1];
        if (rest) {
          const add = f * rest;
          fill += add > cap ? cap : add;
          if (fill > cap) fill = cap;
        }
      }
    }
    for (let j = 0; j <= k; j++) {
      const f = F0[p * W + j] + F1[p * W + j];
      if (f) {
        const add = f * B[(p + 1) * W + j];
        empty += add > cap ? cap : add;
        if (empty > cap) empty = cap;
      }
    }
    frac[p] = fill + empty === 0 ? 0.5 : fill / (fill + empty);
  }
  return total;
}

// ---------------------------------------------------------------------------
// Whole-grid solver
// ---------------------------------------------------------------------------

function makeSolver(width, height, rowClues, colClues) {
  const W = width;
  const H = height;
  const maxN = Math.max(W, H);
  const maxK = Math.max(
    ...rowClues.map((c) => c.length),
    ...colClues.map((c) => c.length),
  );
  const SW = maxK + 1;
  // Scratch buffers for the line DPs, sized for the longest line / most blocks.
  const S = {
    fwd0: new Uint8Array((maxN + 1) * SW),
    fwd1: new Uint8Array((maxN + 1) * SW),
    bwd: new Uint8Array((maxN + 1) * SW),
    diff: new Int32Array(maxN + 1),
    out: new Int8Array(maxN),
    cnt: new Float64Array((maxN + 2) * SW),
    F0: new Float64Array((maxN + 1) * SW),
    F1: new Float64Array((maxN + 1) * SW),
    B: new Float64Array((maxN + 1) * SW),
    frac: new Float64Array(maxN),
    prefE: new Int32Array(maxN + 1),
  };
  const rowCells = new Int8Array(W);
  const colCells = new Int8Array(H);
  const ALL_ROWS = Array.from({ length: H }, (_, i) => i);
  const ALL_COLS = Array.from({ length: W }, (_, i) => i);
  // Reused propagation queue (propagate is never re-entered).
  const qR = [];
  const qC = [];
  const inQR = new Uint8Array(H);
  const inQC = new Uint8Array(W);

  // Propagate to a fixed point from the given dirty lines. `grid` is mutated in
  // place. Returns true, false (contradiction) or 'budget'.
  function propagate(grid, dirtyRows, dirtyCols) {
    qR.length = 0;
    qC.length = 0;
    // Flags must be cleared every call: an earlier call may have returned early
    // (contradiction/budget) with lines still flagged, and stale flags would make
    // this call skip lines that need solving (incomplete propagation).
    inQR.fill(0);
    inQC.fill(0);
    for (const r of dirtyRows) if (!inQR[r]) { inQR[r] = 1; qR.push(r); }
    for (const c of dirtyCols) if (!inQC[c]) { inQC[c] = 1; qC.push(c); }
    let headR = 0;
    let headC = 0;
    while (headR < qR.length || headC < qC.length) {
      while (headR < qR.length) {
        const y = qR[headR++];
        inQR[y] = 0;
        for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x];
        work++;
        if (work > WORK_PER_PUZZLE || work > dfsWorkLimit) return 'budget';
        const solved = solveLine(rowCells, rowClues[y], S);
        if (solved === null) return false;
        for (let x = 0; x < W; x++) {
          if (solved[x] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = solved[x];
            if (!inQC[x]) { inQC[x] = 1; qC.push(x); }
          }
        }
      }
      while (headC < qC.length) {
        const x = qC[headC++];
        inQC[x] = 0;
        for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x];
        work++;
        if (work > WORK_PER_PUZZLE || work > dfsWorkLimit) return 'budget';
        const solved = solveLine(colCells, colClues[x], S);
        if (solved === null) return false;
        for (let y = 0; y < H; y++) {
          if (solved[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = solved[y];
            if (!inQR[y]) { inQR[y] = 1; qR.push(y); }
          }
        }
      }
    }
    return true;
  }

  function isSolved(grid) {
    for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // The most constrained line (fewest placements > 1) that still has unknowns.
  // To keep this cheap it first scans for the lines with the fewest unknown cells
  // and only counts placements for those candidates.
  // Returns {isRow, idx, count, cells} or null when no line has unknowns.
  function mostConstrained(grid) {
    let bestUnk = Infinity;
    const cands = [];
    const consider = (isRow, idx, unk, cells) => {
      if (unk === 0) return;
      if (unk < bestUnk) { bestUnk = unk; cands.length = 0; cands.push({ isRow, idx, cells: Int8Array.from(cells) }); }
      else if (unk === bestUnk && cands.length < 8) cands.push({ isRow, idx, cells: Int8Array.from(cells) });
    };
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowCells[x] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unk++;
      }
      consider(true, y, unk, rowCells);
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colCells[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unk++;
      }
      consider(false, x, unk, colCells);
    }
    let best = null;
    for (const c of cands) {
      const clue = c.isRow ? rowClues[c.idx] : colClues[c.idx];
      const n = countPlacements(c.cells, clue, 96, S);
      if (n <= 1) continue; // propagation would have decided it
      if (!best || n < best.count) best = { isRow: c.isRow, idx: c.idx, count: n, cells: c.cells };
      if (n === 2) break;
    }
    return best;
  }

  // Depth-first search with an EXPLICIT stack (never recursion: with weak
  // propagation the search can run thousands of decisions deep, past the call
  // stack). `dirtyRows`/`dirtyCols` are the lines whose cells changed since the
  // grid was last at a fixed point, so propagation stays incremental.
  // Returns 'solved', 'budget' or false.
  function dfs(rootGrid) {
    // A frame: the grid at that node, the lines to propagate on entry, the
    // branch cell + value order, and which value to try next.
    const stack = [{
      grid: rootGrid, dirtyRows: [], dirtyCols: [], depth: 0,
      stage: 0, mc: null, cell: -1, order: null, next: 0,
    }];
    while (stack.length > 0) {
      const f = stack[stack.length - 1];
      if (f.stage === 0) {
        // Enter the node: propagate, probe shallow nodes, then set up the branch.
        const r = propagate(f.grid, f.dirtyRows, f.dirtyCols);
        if (r === 'budget') return 'budget';
        if (r === false) { stack.pop(); continue; }
        if (isSolved(f.grid)) { rootGrid.set(f.grid); return 'solved'; }
        if (f.depth <= PROBE_DEPTH) {
          const pr = probe(f.grid);
          if (pr === 'budget') return 'budget';
          if (pr === false) { stack.pop(); continue; }
          if (pr === 'solved') { rootGrid.set(f.grid); return 'solved'; }
          if (isSolved(f.grid)) { rootGrid.set(f.grid); return 'solved'; }
        }
        const mc = mostConstrained(f.grid);
        if (!mc) { rootGrid.set(f.grid); return 'solved'; } // no unknowns anywhere
        const clue = mc.isRow ? rowClues[mc.idx] : colClues[mc.idx];
        lineFractions(mc.cells, clue, S);
        // Branch on the unknown cell whose fill fraction is closest to a half
        // (the least decided cell), trying the majority value first.
        let cell = -1;
        let bestGap = Infinity;
        let bestFrac = 0.5;
        for (let i = 0; i < mc.cells.length; i++) {
          if (mc.cells[i] !== UNKNOWN) continue;
          const gap = Math.abs(S.frac[i] - 0.5);
          if (gap < bestGap) { bestGap = gap; cell = i; bestFrac = S.frac[i]; }
        }
        f.mc = mc;
        f.cell = cell;
        f.order = bestFrac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
        f.next = 0;
        f.stage = 1;
      } else {
        // Try the next branch value, or backtrack when both failed.
        if (f.next >= f.order.length) { stack.pop(); continue; }
        const val = f.order[f.next++];
        const g2 = Int8Array.from(f.grid);
        if (f.mc.isRow) g2[f.mc.idx * W + f.cell] = val;
        else g2[f.cell * W + f.mc.idx] = val;
        // One changed cell dirties only its own row and column.
        stack.push({
          grid: g2,
          dirtyRows: f.mc.isRow ? [f.mc.idx] : [f.cell],
          dirtyCols: f.mc.isRow ? [f.cell] : [f.mc.idx],
          depth: f.depth + 1, stage: 0, mc: null, cell: -1, order: null, next: 0,
        });
      }
    }
    return false;
  }

  // Full probing (lookahead-1 over every unknown cell): for each unknown cell,
  // try it filled and empty on copies, propagating each trial to a fixed point.
  // If one trial contradicts, the other trial's whole grid is adopted (every
  // consequence of the surviving value holds). If both survive, the cells both
  // trials agree on are fixed (consensus). Passes repeat until nothing moves.
  // Assumes the grid is already at a fixed point on entry. Returns 'solved',
  // 'budget', false (contradiction) or 'continue'.
  function probeFull(grid) {
    let trials = 0;
    for (let pass = 0; pass < FULL_PROBE_PASSES; pass++) {
      let moved = false;
      for (let cell = 0; cell < W * H; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (++trials > FULL_PROBE_TRIAL_CAP) return 'budget';
        const y = (cell / W) | 0;
        const x = cell % W;
        const gA = Int8Array.from(grid);
        gA[cell] = FILLED;
        const rA = propagate(gA, [y], [x]);
        if (rA === 'budget') return 'budget';
        if (rA === true && isSolved(gA)) { grid.set(gA); return 'solved'; }
        if (++trials > FULL_PROBE_TRIAL_CAP) return 'budget';
        const gB = Int8Array.from(grid);
        gB[cell] = EMPTY;
        const rB = propagate(gB, [y], [x]);
        if (rB === 'budget') return 'budget';
        if (rB === true && isSolved(gB)) { grid.set(gB); return 'solved'; }
        if (rA === false && rB === false) return false;
        if (rA === false) { grid.set(gB); moved = true; continue; }
        if (rB === false) { grid.set(gA); moved = true; continue; }
        // Both trials survive: fix the cells they agree on.
        const dR = [];
        const dC = [];
        const seenR = new Uint8Array(H);
        const seenC = new Uint8Array(W);
        let changed = false;
        for (let i = 0; i < W * H; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i];
            changed = true;
            const yy = (i / W) | 0;
            const xx = i % W;
            if (!seenR[yy]) { seenR[yy] = 1; dR.push(yy); }
            if (!seenC[xx]) { seenC[xx] = 1; dC.push(xx); }
          }
        }
        if (changed) {
          moved = true;
          const r = propagate(grid, dR, dC);
          if (r !== true) return r;
          if (isSolved(grid)) return 'solved';
        }
        if (work > WORK_PER_PUZZLE) return 'budget';
      }
      if (!moved) break;
    }
    return 'continue';
  }

  // Probing (lookahead-1): for the most constrained line, try each unknown cell
  // both ways; a contradiction fixes the cell the other way. Assumes the grid is
  // already at a fixed point on entry. Returns 'solved', 'budget', false
  // (contradiction) or 'continue' (nothing more could be fixed here).
  function probe(grid) {
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      if (isSolved(grid)) return 'solved';
      const mc = mostConstrained(grid);
      if (!mc) return 'solved';
      let fixedRow = -1;
      let fixedCol = -1;
      let fixedVal = -1;
      for (let i = 0; i < mc.cells.length; i++) {
        if (mc.cells[i] !== UNKNOWN) continue;
        let contradiction = null;
        for (const val of [FILLED, EMPTY]) {
          const g2 = Int8Array.from(grid);
          if (mc.isRow) g2[mc.idx * W + i] = val;
          else g2[i * W + mc.idx] = val;
          const res = propagate(g2, mc.isRow ? [mc.idx] : [i], mc.isRow ? [i] : [mc.idx]);
          if (res === 'budget') return 'budget';
          if (res === false) { contradiction = val; break; }
          if (work > WORK_PER_PUZZLE) return 'budget';
        }
        if (contradiction !== null) {
          fixedVal = contradiction === FILLED ? EMPTY : FILLED;
          if (mc.isRow) { fixedRow = mc.idx; fixedCol = i; }
          else { fixedRow = i; fixedCol = mc.idx; }
          break; // re-propagate and re-pick the most constrained line
        }
      }
      if (fixedRow < 0) return 'continue';
      grid[fixedRow * W + fixedCol] = fixedVal;
      const r = propagate(grid, [fixedRow], [fixedCol]);
      if (r !== true) return r;
      if (isSolved(grid)) return 'solved';
    }
    return 'continue';
  }

  function solve() {
    work = 0;
    dfsWorkLimit = Infinity;
    const g = new Int8Array(W * H);
    const r = propagate(g, ALL_ROWS, ALL_COLS);
    if (r !== true) return { grid: g, status: r, work };
    if (isSolved(g)) return { grid: g, status: 'solved', work };
    const pf = probeFull(g);
    if (pf !== 'continue') return { grid: g, status: pf, work };
    if (isSolved(g)) return { grid: g, status: 'solved', work };
    dfsWorkLimit = work + DFS_WORK_BUDGET;
    const res = dfs(g);
    return { grid: g, status: res === 'solved' ? 'solved' : res, work };
  }

  return { solve };
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { solve } = makeSolver(puzzle.width, puzzle.height, puzzle.rows, puzzle.cols);
  const { grid } = solve();
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
}
