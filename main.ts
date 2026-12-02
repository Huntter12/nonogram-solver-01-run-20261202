// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (own implementation, written from first principles; the kit's
// baseline was studied as a reference for the line-solving idea only):
//   1. Exact line solving by forward/backward DP over block placements,
//      propagated rows <-> columns to a fixed point.
//   2. Belief propagation (loopy BP) over the row/column clue factors:
//      each line factor sends cavity-corrected marginals computed by a
//      linear-domain forward-backward DP; messages are damped. BP is
//      deterministic (fixed sweep counts, no clock, no randomness).
//   3. Decimation: cells whose BP belief is beyond 0.999 / below 0.001 are
//      fixed in confidence order; each batch is verified by a limited probe
//      (sound: a probe contradiction proves the batch wrong). On
//      contradiction the batch is halved (most confident half kept) until
//      consistent; a single contradicting cell is flipped (forced).
//   4. Probing: every unknown cell tried both ways with propagation;
//      a value that contradicts is ruled out, agreed cells are fixed.
//   5. Depth-first search over the remaining core, branching on the most
//      constrained line's most extreme-belief cell, likely value first.
//   6. All search is budgeted by WORK COUNTERS (line solves + BP line
//      evaluations), never by the wall clock, so two runs are byte-identical.
//      On budget exhaustion the best partial grid is written in valid format.
//
// Runtime: Node 22, built-ins only. Reads $MAKEFUN_INPUT_DIR (default
// /input) <id>/puzzle.txt, writes $MAKEFUN_OUTPUT_DIR (default /output)
// <id>/solution.txt ('#' filled, '.' empty, one line per row).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function makeScratch(maxL, maxK) {
  return {
    maxL, maxK,
    fw: new Float64Array((maxK + 1) * (maxL + 1)),
    bw: new Float64Array((maxK + 1) * (maxL + 2)),
    fwdB: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwdB: new Uint8Array((maxK + 1) * (maxL + 2)),
    nE: new Int32Array(maxL + 1),
    nF: new Int32Array(maxL + 1),
    canE: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    w0: new Float64Array(maxL),
    w1: new Float64Array(maxL),
    preW1: new Float64Array(maxL + 1),
    blk0: new Int32Array(maxL + 1),
    Wj: new Float64Array(maxK * (maxL + 1)),
    Sj: new Float64Array(maxK * (maxL + 2)),
    rowBuf: new Int8Array(maxL),
    rowOut: new Int8Array(maxL),
    colBuf: new Int8Array(maxL),
    colOut: new Int8Array(maxL),
    q: new Float64Array(maxL),
    known: new Int8Array(maxL),
    p1: new Float64Array(maxL),
  };
}

// ---------- exact line solving ----------
// cells: Int8Array length L (0 unknown, 1 filled, 2 empty); clue: block lengths.
// Writes forced values into out; returns false on contradiction.
function solveLine(cells, clue, out, sc) {
  const L = cells.length;
  const k = clue.length;
  const { fwdB: fwd, bwdB: bwd, nE, nF, canE, fillMark } = sc;
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));
  nE[0] = 0;
  nF[0] = 0;
  for (let i = 0; i < L; i++) {
    nE[i + 1] = nE[i] + (cells[i] === EMPTY ? 1 : 0);
    nF[i + 1] = nF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noE = (a, b) => nE[b] - nE[a] === 0;
  const noF = (a, b) => nF[b] - nF[a] === 0;
  const W1 = L + 1;
  const at = (j, i) => j * W1 + i;
  for (let i = 0; i <= L; i++) fwd[at(0, i)] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = (fwd[at(j, i - 1)] === 1 && cells[i - 1] !== FILLED) ? 1 : 0;
      const s = i - len;
      if (!ok && s >= 0 && noE(s, i)) {
        if (j === 1) ok = fwd[at(0, s)] === 1 ? 1 : 0;
        else ok = (s >= 1 && cells[s - 1] !== FILLED && fwd[at(j - 1, s - 1)] === 1) ? 1 : 0;
      }
      fwd[at(j, i)] = ok;
    }
  }
  if (fwd[at(k, L)] !== 1) return false;
  const W2 = L + 2;
  const bt = (j, i) => j * W2 + i;
  for (let i = 0; i <= L; i++) bwd[bt(k, i)] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = (cells[i] !== FILLED && bwd[bt(j, i + 1)] === 1) ? 1 : 0;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) ok = bwd[bt(k, e)] === 1 ? 1 : 0;
        else ok = (e < L && cells[e] !== FILLED && bwd[bt(j + 1, e + 1)] === 1) ? 1 : 0;
      }
      bwd[bt(j, i)] = ok;
    }
  }
  for (let c = 0; c < L; c++) canE[c] = 0;
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[at(j, c)] === 1 && bwd[bt(j, c + 1)] === 1) { canE[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[at(0, s)] === 1;
      else left = s >= 1 && cells[s - 1] !== FILLED && fwd[at(j, s - 1)] === 1;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[bt(k, e)] === 1;
      else right = e < L && cells[e] !== FILLED && bwd[bt(j + 1, e + 1)] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (cells[c] !== UNKNOWN) { out[c] = cells[c]; continue; }
    const f = run > 0;
    const e = canE[c] === 1;
    if (!f && !e) return false;
    out[c] = (f && e) ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Propagate to a fixed point. Returns {status, work}; budget caps line solves.
function propagate(p, grid, sc, budget, dirtyR, dirtyC) {
  const { W, H, rows, cols } = p;
  const rowDirty = dirtyR || new Uint8Array(H).fill(1);
  const colDirty = dirtyC || new Uint8Array(W).fill(1);
  const { rowBuf, rowOut, colBuf, colOut } = sc;
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf.subarray(0, W), rows[y], rowOut.subarray(0, W), sc)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf.subarray(0, H), cols[x], colOut.subarray(0, H), sc)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function verify(p, grid) {
  const { W, H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lc = (cells) => {
    const o = [];
    let r = 0;
    for (const c of cells) { if (c === FILLED) r++; else if (r > 0) { o.push(r); r = 0; } }
    if (r > 0) o.push(r);
    return o;
  };
  for (let y = 0; y < H; y++) if (!same(lc(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lc(col), cols[x])) return false;
  }
  return true;
}

// ---------- belief propagation (linear domain) ----------
// p1[i] = P(cell i = 1 | clue, incoming q). known: 0/1/2. Returns false if inconsistent.
function lineMarginalsLin(clue, q, known, L, out, sc) {
  const k = clue.length;
  if (k === 0) { for (let i = 0; i < L; i++) out[i] = 0; return true; }
  const { fw, bw, w0, w1, preW1, blk0, Wj, Sj } = sc;
  fw.fill(0, 0, (k + 1) * (L + 1));
  bw.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i < L; i++) {
    if (known[i] === 1) { w1[i] = 1; w0[i] = 0; }
    else if (known[i] === 2) { w1[i] = 0; w0[i] = 1; }
    else { const qc = q[i] < 0.001 ? 0.001 : q[i] > 0.999 ? 0.999 : q[i]; w1[i] = qc; w0[i] = 1 - qc; }
  }
  preW1[0] = 1;
  blk0[0] = 0;
  for (let i = 0; i < L; i++) {
    blk0[i + 1] = blk0[i] + (w1[i] === 0 ? 1 : 0);
    preW1[i + 1] = w1[i] === 0 ? 1 : preW1[i] * w1[i];
  }
  const blockW = (s, e) => (blk0[e] - blk0[s] > 0 ? 0 : preW1[e] / preW1[s]);
  const W1 = L + 1;
  const at = (j, i) => j * W1 + i;
  fw[at(0, 0)] = 1;
  for (let i = 1; i <= L; i++) fw[at(0, i)] = fw[at(0, i - 1)] * w0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = fw[at(j, i - 1)] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        let prev = 0;
        if (j === 1) prev = s === 0 ? 1 : fw[at(0, s - 1)] * w0[s - 1];
        else if (s >= 1) prev = fw[at(j - 1, s - 1)] * w0[s - 1];
        if (prev !== 0) v += prev * blockW(s, i);
      }
      fw[at(j, i)] = v;
    }
  }
  const Z = fw[at(k, L)];
  if (!(Z > 0)) return false;
  const W2 = L + 2;
  const bt = (j, i) => j * W2 + i;
  bw[bt(k, L)] = 1;
  for (let i = L - 1; i >= 0; i--) bw[bt(k, i)] = bw[bt(k, i + 1)] * w0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = bw[bt(j, i + 1)] * w0[i];
      const e = i + len;
      if (e <= L) {
        let nxt = 0;
        if (j === k - 1) nxt = e === L ? 1 : bw[bt(k, e + 1)] * w0[e];
        else if (e < L) nxt = bw[bt(j + 1, e + 1)] * w0[e];
        if (nxt !== 0) v += nxt * blockW(i, e);
      }
      bw[bt(j, i)] = v;
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      let left = 0;
      if (j === 0) left = s === 0 ? 1 : fw[at(0, s - 1)] * w0[s - 1];
      else if (s >= 1) left = fw[at(j, s - 1)] * w0[s - 1];
      let right = 0;
      const e = s + len;
      if (j === k - 1) right = e === L ? 1 : bw[bt(k, e + 1)] * w0[e];
      else if (e < L) right = bw[bt(j + 1, e + 1)] * w0[e];
      Wj[j * W1 + s] = left * blockW(s, e) * right;
    }
    Sj[j * (L + 2) + 0] = 0;
    for (let s = 0; s <= L; s++) {
      Sj[j * (L + 2) + s + 1] = Sj[j * (L + 2) + s] + (s + clue[j] <= L ? Wj[j * W1 + s] : 0);
    }
  }
  for (let i = 0; i < L; i++) {
    let acc = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const lo = i - len + 1 < 0 ? 0 : i - len + 1;
      acc += Sj[j * (L + 2) + i + 1] - Sj[j * (L + 2) + lo];
    }
    out[i] = acc / Z;
  }
  return true;
}

// BP sweeps over all rows then columns, with cavity correction and damping.
// counter (optional) accumulates work (one unit per line marginal evaluation).
function bpSweeps(p, grid, msgR, msgC, sc, sweeps, tol, counter) {
  const { W, H, rows, cols } = p;
  const { q, known, p1 } = sc;
  for (let s = 0; s < sweeps; s++) {
    let maxCh = 0;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) { q[x] = msgC[y * W + x]; known[x] = grid[y * W + x]; if (!known[x]) unk++; }
      if (!unk) continue;
      if (counter) counter.work++;
      if (!lineMarginalsLin(rows[y], q, known, W, p1, sc)) continue;
      for (let x = 0; x < W; x++) {
        if (known[x]) continue;
        const pr = p1[x] < 0.0001 ? 0.0001 : p1[x] > 0.9999 ? 0.9999 : p1[x];
        const qc = q[x] < 0.0001 ? 0.0001 : q[x] > 0.9999 ? 0.9999 : q[x];
        const lo = Math.log(pr / (1 - pr)) - Math.log(qc / (1 - qc));
        const msg = 1 / (1 + Math.exp(-lo));
        const nv = 0.5 * msgR[y * W + x] + 0.5 * (msg < 0.001 ? 0.001 : msg > 0.999 ? 0.999 : msg);
        const d = Math.abs(nv - msgR[y * W + x]);
        if (d > maxCh) maxCh = d;
        msgR[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) { q[y] = msgR[y * W + x]; known[y] = grid[y * W + x]; if (!known[y]) unk++; }
      if (!unk) continue;
      if (counter) counter.work++;
      if (!lineMarginalsLin(cols[x], q, known, H, p1, sc)) continue;
      for (let y = 0; y < H; y++) {
        if (known[y]) continue;
        const pr = p1[y] < 0.0001 ? 0.0001 : p1[y] > 0.9999 ? 0.9999 : p1[y];
        const qc = q[y] < 0.0001 ? 0.0001 : q[y] > 0.9999 ? 0.9999 : q[y];
        const lo = Math.log(pr / (1 - pr)) - Math.log(qc / (1 - qc));
        const msg = 1 / (1 + Math.exp(-lo));
        const nv = 0.5 * msgC[y * W + x] + 0.5 * (msg < 0.001 ? 0.001 : msg > 0.999 ? 0.999 : msg);
        const d = Math.abs(nv - msgC[y * W + x]);
        if (d > maxCh) maxCh = d;
        msgC[y * W + x] = nv;
      }
    }
    if (maxCh < tol) break;
  }
}

function beliefs(p, grid, msgR, msgC, out) {
  const n = grid.length;
  for (let i = 0; i < n; i++) {
    if (grid[i] === FILLED) { out[i] = 1; continue; }
    if (grid[i] === EMPTY) { out[i] = 0; continue; }
    const a = msgR[i];
    const b = msgC[i];
    out[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return out;
}

// ---------- probing ----------
// Tries unknown cells both ways with propagation; fixes forced values in place.
// order (optional): cell indices to try, in preference order. cellLimit caps trials/pass.
// Returns 'solved' | 'stuck' | 'contradiction'.
function probe(p, grid, sc, budget, state, cellLimit, order) {
  const { W, H } = p;
  let r = propagate(p, grid, sc, budget - state.work);
  state.work += r.work;
  if (r.status !== 'stuck') return r.status;
  for (let pass = 0; pass < 4; pass++) {
    let moved = false;
    let tried = 0;
    const total = order ? order.length : grid.length;
    for (let oi = 0; oi < total; oi++) {
      const cell = order ? order[oi] : oi;
      if (grid[cell] !== UNKNOWN) continue;
      if (cellLimit && tried >= cellLimit) break;
      tried++;
      const y = (cell / W) | 0;
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const drA = new Uint8Array(H);
      drA[y] = 1;
      const dcA = new Uint8Array(W);
      dcA[x] = 1;
      const rA = propagate(p, gA, sc, budget - state.work, drA, dcA);
      state.work += rA.work;
      if (rA.status === 'solved') { grid.set(gA); return 'solved'; }
      if (state.work > budget) return 'stuck';
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const drB = new Uint8Array(H);
      drB[y] = 1;
      const dcB = new Uint8Array(W);
      dcB[x] = 1;
      const rB = propagate(p, gB, sc, budget - state.work, drB, dcB);
      state.work += rB.work;
      if (rB.status === 'solved') { grid.set(gB); return 'solved'; }
      if (state.work > budget) return 'stuck';
      if (rA.status === 'contradiction' && rB.status === 'contradiction') return 'contradiction';
      if (rA.status === 'contradiction') { grid.set(gB); moved = true; }
      else if (rB.status === 'contradiction') { grid.set(gA); moved = true; }
      else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) { grid[i] = gA[i]; changed = true; }
        }
        if (changed) {
          const rr = propagate(p, grid, sc, budget - state.work);
          state.work += rr.work;
          if (rr.status !== 'stuck') return rr.status;
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  return 'stuck';
}

// ---------- DFS over the remaining core ----------
// Propagate-only nodes, branching on the most constrained line's most
// extreme-belief cell, likely value first. state: {work, nodes}.
function dfs(p, grid, belief, sc, budget, state, maxDepth) {
  const { W, H } = p;
  state.nodes++;
  const r = propagate(p, grid, sc, budget - state.work);
  state.work += r.work;
  if (state.work > budget) return null;
  if (r.status === 'solved') return grid;
  if (r.status === 'contradiction') return null;
  if (maxDepth <= 0) return null;
  let bestCell = -1;
  let bestScore = -1;
  let bestCount = Infinity;
  const consider = (cell) => {
    const s = Math.abs((belief ? belief[cell] : 0.5) - 0.5);
    if (s > bestScore) { bestScore = s; bestCell = cell; }
  };
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestScore = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) consider(y * W + x);
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      bestScore = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) consider(y * W + x);
    }
  }
  if (bestCell < 0) return null;
  const b = belief ? belief[bestCell] : 0.5;
  const order = b >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[bestCell] = v;
    const sol = dfs(p, g, belief, sc, budget, state, maxDepth - 1);
    if (sol) return sol;
    if (state.work > budget) return null;
  }
  return null;
}

// ---------- robust recursive solver ----------
// state: {work, nodes, budget, bel}. limit: work cap for this puzzle.
// Returns a solved grid or null. Deterministic.
function solveNode(p, grid, msgR, msgC, sc, state, limit, depth) {
  const { W, H } = p;
  const n = W * H;
  const bel = state.bel;
  let r = propagate(p, grid, sc, limit - state.work);
  state.work += r.work;
  if (r.status === 'solved') return grid;
  if (r.status === 'contradiction') return null;
  if (state.work > limit) return null;
  if (depth > 60) return null;
  // Fail-fast probe on the grid itself (most-confident cells first): a grid
  // that already contradicts (inherited wrong fix) dies here, not in a subtree.
  {
    const ord = [];
    for (let i = 0; i < n; i++) if (grid[i] === UNKNOWN) ord.push(i);
    ord.sort((a, b) => Math.abs(bel[b] - 0.5) - Math.abs(bel[a] - 0.5));
    const pr0 = probe(p, grid, sc, Math.min(limit, state.work + 3000), state, 100, ord);
    if (pr0 === 'solved') return grid;
    if (pr0 === 'contradiction') return null;
    if (state.work > limit) return null;
  }
  // BP -> beliefs.
  bpSweeps(p, grid, msgR, msgC, sc, depth === 0 ? 120 : 20, 1e-4, state);
  beliefs(p, grid, msgR, msgC, bel);
  const conf = [];
  for (let i = 0; i < n; i++) {
    if (grid[i]) continue;
    const b = bel[i];
    if (b > 0.999 || b < 0.001) conf.push(i);
  }
  conf.sort((a, b) => Math.abs(bel[b] - 0.5) - Math.abs(bel[a] - 0.5));
  if (conf.length > 0) {
    let batch = conf.slice(0, 4096); // most confident first
    while (true) {
      const child = grid.slice();
      for (const i of batch) child[i] = bel[i] > 0.5 ? FILLED : EMPTY;
      const pr = probe(p, child, sc, Math.min(limit, state.work + 5000), state, 150);
      if (pr === 'solved') return child;
      if (pr !== 'contradiction') {
        const childLimit = Math.min(limit, state.work + 200000);
        const sol = solveNode(p, child, msgR, msgC, sc, state, childLimit, depth + 1);
        if (sol) return sol;
        if (state.work > limit) return null;
        break; // recursion failed: fall through to fallback branching
      }
      // Contradiction: the batch holds a wrong fix. Halve it (keep the
      // most confident half); wrong fixes concentrate near the threshold.
      if (batch.length <= 1) {
        // A single cell contradicts: its believed value is impossible,
        // so the opposite is forced.
        const cell = batch[0];
        const g2 = grid.slice();
        g2[cell] = bel[cell] > 0.5 ? EMPTY : FILLED;
        const sol = solveNode(p, g2, msgR, msgC, sc, state, limit, depth + 1);
        if (sol) return sol;
        if (state.work > limit) return null;
        break;
      }
      batch = batch.slice(0, Math.ceil(batch.length / 2));
      if (state.work > limit) return null;
    }
    // Fallback: branch on the single most confident cell (both values).
    const cell = conf[0];
    const order = bel[cell] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const g2 = grid.slice();
      g2[cell] = v;
      const sol = solveNode(p, g2, msgR, msgC, sc, state, limit, depth + 1);
      if (sol) return sol;
      if (state.work > limit) return null;
    }
    return null;
  }
  // No confident cells: full probe once, then cheap propagate-only DFS.
  const pr = probe(p, grid, sc, limit, state, 0);
  if (pr === 'solved') return grid;
  if (pr === 'contradiction') return null;
  if (state.work > limit) return null;
  bpSweeps(p, grid, msgR, msgC, sc, 15, 1e-4, state);
  beliefs(p, grid, msgR, msgC, bel);
  const dst = { work: 0, nodes: 0 };
  const sol = dfs(p, grid, bel, sc, limit - state.work, dst, 100000);
  state.work += dst.work;
  state.nodes += dst.nodes;
  return sol;
}

function solvePuzzle(p, budget) {
  const { W, H } = p;
  let maxK = 0;
  for (const c of p.rows) if (c.length > maxK) maxK = c.length;
  for (const c of p.cols) if (c.length > maxK) maxK = c.length;
  const sc = makeScratch(Math.max(W, H), Math.max(maxK, 1));
  const grid = new Int8Array(W * H);
  const msgR = new Float64Array(W * H).fill(0.5);
  const msgC = new Float64Array(W * H).fill(0.5);
  const state = { work: 0, nodes: 0, budget, bel: new Float64Array(W * H) };
  const sol = solveNode(p, grid, msgR, msgC, sc, state, budget, 0);
  return { solved: !!sol, grid: sol || grid, work: state.work };
}

// ---------- driver ----------
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const GLOBAL_BUDGET = 700000; // work units across the whole set (proxy for the 60s wall)
const PER_PUZZLE_BUDGET = 150000;
const ids = readdirSync(INPUT).sort();
let used = 0;
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx];
  let text;
  try {
    text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  let p;
  try {
    p = parsePuzzle(text);
  } catch {
    continue;
  }
  const left = ids.length - idx;
  const remaining = GLOBAL_BUDGET - used;
  const budget = Math.min(PER_PUZZLE_BUDGET, Math.max(2000, Math.floor(remaining / left)));
  let out;
  try {
    const r = solvePuzzle(p, budget);
    used += r.work;
    out = r.grid;
  } catch {
    out = new Int8Array(p.W * p.H);
  }
  const rows = [];
  for (let y = 0; y < p.H; y++) {
    let row = '';
    for (let x = 0; x < p.W; x++) row += out[y * p.W + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
