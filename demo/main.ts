import {
  DATASETS,
  EXTENT,
  makeDataset,
  makeSeries,
  type Dataset,
  type DatasetName,
} from './datasets';
import {
  SERIES,
  TABULAR,
  codeSample,
  defaults,
  findDetector,
  type DetectorSpec,
  type ParamSpec,
  type Params,
} from './detectors';
import type { Request, Result } from './worker';

// ---------------------------------------------------------------------------
// Small helpers

const $ = <T extends HTMLElement = HTMLElement>(sel: string): T => {
  const el = document.querySelector<T>(sel);
  if (!el) throw new Error(`Missing element ${sel}`);
  return el;
};

function fmtMs(ms: number | undefined): string {
  if (ms === undefined) return '–';
  if (ms < 1) return '<1 ms';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

function fmtAuc(auc: number | undefined): string {
  return auc === undefined || !Number.isFinite(auc) ? '–' : auc.toFixed(3);
}

function debounce<A extends unknown[]>(fn: (...a: A) => void, ms: number): (...a: A) => void {
  let t: ReturnType<typeof setTimeout> | undefined;
  return (...a: A) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...a), ms);
  };
}

const escapeHtml = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

function highlight(src: string): string {
  const re =
    /(\/\/.*$)|('(?:[^'\\]|\\.)*')|\b(import|from|const|new|true|false)\b|\b(\d+(?:\.\d+)?)\b/gm;
  let out = '';
  let last = 0;
  for (const m of src.matchAll(re)) {
    out += escapeHtml(src.slice(last, m.index));
    const cls = m[1] ? 't-com' : m[2] ? 't-str' : m[3] ? 't-kw' : 't-num';
    out += `<span class="${cls}">${escapeHtml(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + escapeHtml(src.slice(last));
}

/** Sizes a canvas's backing store to its CSS box and returns a context in CSS pixels. */
function fitCanvas(canvas: HTMLCanvasElement): {
  ctx: CanvasRenderingContext2D;
  w: number;
  h: number;
} {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

// ---------------------------------------------------------------------------
// Colours

const dark = window.matchMedia('(prefers-color-scheme: dark)');
const cssVar = (name: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

type RGB = [number, number, number];
function palette(): { inLow: RGB; inHigh: RGB; outLow: RGB; outHigh: RGB } {
  return dark.matches
    ? { inLow: [24, 30, 42], inHigh: [44, 68, 100], outLow: [38, 33, 34], outHigh: [84, 47, 34] }
    : {
        inLow: [244, 247, 251],
        inHigh: [190, 208, 230],
        outLow: [251, 240, 233],
        outHigh: [244, 190, 160],
      };
}
const lerp = (a: RGB, b: RGB, u: number): RGB => [
  a[0] + (b[0] - a[0]) * u,
  a[1] + (b[1] - a[1]) * u,
  a[2] + (b[2] - a[2]) * u,
];

function upperBound(sorted: number[], v: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] <= v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// ---------------------------------------------------------------------------
// Worker runner: one detector at a time; a new request cancels the running one.

class Runner {
  private worker: Worker | null = null;
  private pending: ((r: Result | null) => void) | null = null;

  run(req: Request): Promise<Result | null> {
    if (this.pending) {
      this.worker?.terminate();
      this.worker = null;
      this.pending(null);
      this.pending = null;
    }
    this.worker ??= new Worker('worker.js');
    const worker = this.worker;
    return new Promise((resolve) => {
      this.pending = resolve;
      worker.onmessage = (ev: MessageEvent<Result>) => {
        this.pending = null;
        resolve(ev.data);
      };
      worker.onerror = (ev) => {
        ev.preventDefault();
        this.pending = null;
        resolve({
          detector: req.detector,
          ok: false,
          error: ev.message || 'The detector crashed.',
        });
        this.worker?.terminate();
        this.worker = null;
      };
      worker.postMessage(req);
    });
  }
}

// ---------------------------------------------------------------------------
// 2-D plot rendering

interface PlotView {
  data: Dataset;
  result: Result | null;
  showTruth: boolean;
  pointRadius: number;
}

const toPx = (x: number, size: number) => ((x + EXTENT) / (2 * EXTENT)) * size;
const toPy = (y: number, size: number) => ((EXTENT - y) / (2 * EXTENT)) * size;

function drawPlot(canvas: HTMLCanvasElement, view: PlotView): void {
  const { ctx, w } = fitCanvas(canvas);
  const size = w;
  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = cssVar('--soft');
  ctx.fillRect(0, 0, size, size);

  const r = view.result;
  const ok = r?.ok && r.scores && r.threshold !== undefined;
  if (ok && r.grid && r.res) {
    const { res } = r;
    const grid = r.grid!;
    const thr = r.threshold!;
    const sorted = [...r.scores!].filter(Number.isFinite).sort((a, b) => a - b);
    const n = sorted.length;
    const tThr = Math.max(1, upperBound(sorted, thr)) / n;
    const pal = palette();
    const img = new ImageData(res, res);
    for (let i = 0; i < res * res; i++) {
      const s = grid[i];
      let rgb: RGB;
      if (!Number.isFinite(s)) rgb = [128, 128, 128];
      else {
        const t = upperBound(sorted, s) / n;
        if (s <= thr) rgb = lerp(pal.inLow, pal.inHigh, Math.pow(Math.min(1, t / tThr), 1.6));
        else
          rgb = lerp(
            pal.outLow,
            pal.outHigh,
            tThr >= 1 ? 1 : Math.min(1, Math.max(0, (t - tThr) / (1 - tThr))),
          );
      }
      img.data[i * 4] = rgb[0];
      img.data[i * 4 + 1] = rgb[1];
      img.data[i * 4 + 2] = rgb[2];
      img.data[i * 4 + 3] = 255;
    }
    const off = document.createElement('canvas');
    off.width = res;
    off.height = res;
    off.getContext('2d')!.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, size, size);
    drawContour(ctx, grid, res, thr, size);
  }

  // Points
  const { X, y } = view.data;
  const labels = ok && r.labels && r.labels.length === X.length ? r.labels : null;
  const inC = cssVar('--in');
  const outC = cssVar('--out');
  const ink = cssVar('--ink');
  const panel = cssVar('--panel');
  const rad = view.pointRadius;
  for (let i = 0; i < X.length; i++) {
    const px = toPx(X[i][0], size);
    const py = toPy(X[i][1], size);
    if (view.showTruth && y[i] === 1) {
      ctx.beginPath();
      ctx.arc(px, py, rad + 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1.25;
      ctx.stroke();
    }
    const flagged = labels?.[i] === 1;
    ctx.beginPath();
    ctx.arc(px, py, flagged ? rad + 0.8 : rad, 0, Math.PI * 2);
    ctx.fillStyle = flagged ? outC : inC;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = panel;
    ctx.stroke();
  }
}

/** Marching squares over the grid's cell centres, drawn as a dashed line at the threshold. */
function drawContour(
  ctx: CanvasRenderingContext2D,
  g: Float64Array,
  res: number,
  level: number,
  size: number,
): void {
  const cell = size / res;
  const at = (r: number, c: number) => g[r * res + c];
  const P = (r: number, c: number): [number, number] => [(c + 0.5) * cell, (r + 0.5) * cell];
  const interp = (
    a: [number, number],
    b: [number, number],
    va: number,
    vb: number,
  ): [number, number] => {
    const t = va === vb ? 0.5 : (level - va) / (vb - va);
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  };
  ctx.beginPath();
  for (let r = 0; r < res - 1; r++) {
    for (let c = 0; c < res - 1; c++) {
      const v = [at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)];
      if (!v.every(Number.isFinite)) continue;
      const p = [P(r, c), P(r, c + 1), P(r + 1, c + 1), P(r + 1, c)];
      const above = v.map((x) => x > level);
      const pts: [number, number][] = [];
      for (let e = 0; e < 4; e++) {
        const a = e;
        const b = (e + 1) % 4;
        if (above[a] !== above[b]) pts.push(interp(p[a], p[b], v[a], v[b]));
      }
      if (pts.length === 2) {
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
      } else if (pts.length === 4) {
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
        ctx.moveTo(pts[2][0], pts[2][1]);
        ctx.lineTo(pts[3][0], pts[3][1]);
      }
    }
  }
  ctx.setLineDash([5, 4]);
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = cssVar('--ink');
  ctx.globalAlpha = 0.75;
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.setLineDash([]);
}

// ---------------------------------------------------------------------------
// Shared controls

function detectorSelect(select: HTMLSelectElement, specs: DetectorSpec[], selected: string): void {
  select.innerHTML = '';
  const groups = new Map<string, DetectorSpec[]>();
  for (const s of specs) groups.set(s.group, [...(groups.get(s.group) ?? []), s]);
  for (const [group, list] of groups) {
    const og = document.createElement('optgroup');
    og.label = group;
    for (const s of list) {
      const o = document.createElement('option');
      o.value = s.id;
      o.textContent = `${s.name} — ${s.title}`;
      o.selected = s.id === selected;
      og.append(o);
    }
    select.append(og);
  }
  if (groups.size === 1) {
    // A single group needs no heading.
    const og = select.querySelector('optgroup')!;
    select.append(...og.children);
    og.remove();
  }
}

function renderParams(
  host: HTMLElement,
  spec: DetectorSpec,
  params: Params,
  onChange: () => void,
): void {
  host.innerHTML = '';
  for (const ps of spec.params) host.append(paramControl(ps, params, onChange));
}

function paramControl(ps: ParamSpec, params: Params, onChange: () => void): HTMLElement {
  const label = document.createElement('label');
  label.className = 'field';
  const head = document.createElement('span');
  head.textContent = ps.label;
  label.append(head);
  if (ps.kind === 'select') {
    const sel = document.createElement('select');
    for (const opt of ps.options ?? []) {
      const o = document.createElement('option');
      o.value = opt;
      o.textContent = opt;
      o.selected = params[ps.key] === opt;
      sel.append(o);
    }
    sel.addEventListener('change', () => {
      params[ps.key] = sel.value;
      onChange();
    });
    label.append(sel);
  } else {
    const out = document.createElement('output');
    out.textContent = String(params[ps.key]);
    head.append(out);
    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(ps.min);
    input.max = String(ps.max);
    input.step = String(ps.step);
    input.value = String(params[ps.key]);
    input.addEventListener('input', () => {
      params[ps.key] = Number(input.value);
      out.textContent = input.value;
      onChange();
    });
    label.append(input);
  }
  return label;
}

function datasetButtons(
  host: HTMLElement,
  selected: string,
  onPick: (d: DatasetName) => void,
): void {
  host.innerHTML = '';
  for (const [id, name] of Object.entries(DATASETS)) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = name;
    b.dataset.id = id;
    b.setAttribute('aria-pressed', String(id === selected));
    b.addEventListener('click', () => {
      for (const x of host.querySelectorAll('button')) x.setAttribute('aria-pressed', 'false');
      b.setAttribute('aria-pressed', 'true');
      onPick(id as DatasetName);
    });
    host.append(b);
  }
}

function flagged(r: Result | null): string {
  if (!r?.labels) return '–';
  const k = r.labels.reduce((a, b) => a + b, 0);
  return `${k}/${r.labels.length}`;
}

// ---------------------------------------------------------------------------
// Playground

const PLAY_RES = 64;
const play = {
  detector: 'knn',
  params: new Map<string, Params>(),
  contamination: 0.08,
  dataset: 'blobs' as DatasetName,
  data: makeDataset('blobs'),
  result: null as Result | null,
  showTruth: true,
  runner: new Runner(),
};
const paramsOf = (id: string) => {
  if (!play.params.has(id)) play.params.set(id, defaults(findDetector(id)));
  return play.params.get(id)!;
};

const plotCanvas = $<HTMLCanvasElement>('#plot-canvas');
const plotView = (): PlotView => ({
  data: play.data,
  result: play.result,
  showTruth: play.showTruth,
  pointRadius: 3.6,
});

function setPlayDetector(id: string): void {
  play.detector = id;
  const spec = findDetector(id);
  $<HTMLSelectElement>('#play-detector').value = id;
  $('#play-title').textContent = spec.title + (spec.random ? ' · randomised, seeded' : '');
  const note = $('#play-note');
  note.hidden = !spec.batch;
  note.textContent = spec.batch
    ? `As in PyOD, ${spec.name}.decisionFunction() scores a batch against itself, not against the training data, so there is no score map: only the points are scored.`
    : '';
  renderParams($('#play-params'), spec, paramsOf(id), debounce(runPlay, 120));
  void runPlay();
}

function setPlayDataset(d: DatasetName, run = true): void {
  for (const b of document.querySelectorAll<HTMLButtonElement>('#play-dataset button')) {
    b.setAttribute('aria-pressed', String(b.dataset.id === d));
  }
  play.dataset = d;
  play.data = makeDataset(d);
  play.result = null;
  drawPlot(plotCanvas, plotView());
  if (run) void runPlay();
}

function setPlayContamination(c: number): void {
  play.contamination = c;
  $<HTMLInputElement>('#play-cont').value = String(c);
  $('#play-cont-out').textContent = String(c);
}

async function runPlay(): Promise<void> {
  const spec = findDetector(play.detector);
  const params = paramsOf(play.detector);
  $('#play-code').innerHTML = highlight(codeSample(spec, params, play.contamination));
  $('#plot-busy').hidden = false;
  const r = await play.runner.run({
    type: 'grid',
    detector: play.detector,
    params: { ...params },
    contamination: play.contamination,
    X: play.data.X,
    y: play.data.y,
    res: PLAY_RES,
  });
  if (!r) return; // superseded
  $('#plot-busy').hidden = true;
  const err = $('#plot-error');
  err.hidden = r.ok;
  err.textContent = r.ok ? '' : `${spec.name} could not fit this data: ${r.error}`;
  play.result = r.ok ? r : null;
  drawPlot(plotCanvas, plotView());
  $('#st-auc').textContent = fmtAuc(r.auc);
  $('#st-flag').textContent = flagged(play.result);
  $('#st-fit').textContent = fmtMs(r.fitMs);
  $('#st-score').textContent = fmtMs(r.scoreMs);
  $('#st-score-label').textContent = r.res
    ? `Score ${(r.res * r.res).toLocaleString('en')} pts`
    : 'Score map';
}

function initPlay(): void {
  const sel = $<HTMLSelectElement>('#play-detector');
  detectorSelect(sel, TABULAR, play.detector);
  sel.addEventListener('change', () => setPlayDetector(sel.value));

  const cont = $<HTMLInputElement>('#play-cont');
  const contOut = $('#play-cont-out');
  contOut.textContent = cont.value;
  const rerun = debounce(runPlay, 120);
  cont.addEventListener('input', () => {
    play.contamination = Number(cont.value);
    contOut.textContent = cont.value;
    rerun();
  });

  datasetButtons($('#play-dataset'), play.dataset, (d) => setPlayDataset(d));

  $<HTMLInputElement>('#play-truth').addEventListener('change', (e) => {
    play.showTruth = (e.target as HTMLInputElement).checked;
    drawPlot(plotCanvas, plotView());
  });
  $('#play-reset').addEventListener('click', () => {
    play.data = makeDataset(play.dataset);
    void runPlay();
  });

  // Click to add, shift-click to remove.
  plotCanvas.addEventListener('click', (e) => {
    const rect = plotCanvas.getBoundingClientRect();
    const size = rect.width;
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (e.shiftKey) {
      let best = -1;
      let bestD = 12 * 12;
      play.data.X.forEach((p, i) => {
        const d = (toPx(p[0], size) - mx) ** 2 + (toPy(p[1], size) - my) ** 2;
        if (d < bestD) {
          bestD = d;
          best = i;
        }
      });
      if (best < 0 || play.data.X.length <= 30) return;
      play.data.X.splice(best, 1);
      play.data.y.splice(best, 1);
    } else {
      const x = (mx / size) * 2 * EXTENT - EXTENT;
      const y = EXTENT - (my / size) * 2 * EXTENT;
      play.data.X.push([x, y]);
      play.data.y.push(-1); // user points have no ground truth; ROC AUC ignores them
    }
    // Redraw at once without stale labels, then rescore.
    play.result = play.result ? { ...play.result, labels: undefined } : null;
    drawPlot(plotCanvas, plotView());
    void runPlay();
  });

  const tip = $('#plot-tip');
  plotCanvas.addEventListener('mousemove', (e) => {
    const r = play.result;
    if (!r?.grid || !r.res || r.threshold === undefined) {
      tip.hidden = true;
      return;
    }
    const res = r.res;
    const rect = plotCanvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const c = Math.min(res - 1, Math.max(0, Math.floor((mx / rect.width) * res)));
    const row = Math.min(res - 1, Math.max(0, Math.floor((my / rect.height) * res)));
    const s = r.grid[row * res + c];
    tip.hidden = false;
    tip.style.left = `${mx}px`;
    tip.style.top = `${my}px`;
    tip.textContent = `score ${Number.isFinite(s) ? s.toPrecision(4) : 'n/a'} · ${s > r.threshold ? 'outlier' : 'inlier'}`;
  });
  plotCanvas.addEventListener('mouseleave', () => (tip.hidden = true));

  setPlayDetector(play.detector);
}

// ---------------------------------------------------------------------------
// Compare

const CMP_RES = 40;
const cmp = {
  dataset: 'blobs' as DatasetName,
  contamination: 0.08,
  generation: 0,
  started: false,
  runner: new Runner(),
  results: new Map<string, Result>(),
};

function compareOrder(): DetectorSpec[] {
  return [...TABULAR.filter((d) => !d.slow), ...TABULAR.filter((d) => d.slow)];
}

async function runCompare(): Promise<void> {
  const gen = ++cmp.generation;
  const data = makeDataset(cmp.dataset);
  const grid = $('#cmp-grid');
  grid.innerHTML = '';
  const cells = new Map<string, { el: HTMLElement; canvas: HTMLCanvasElement }>();
  for (const spec of compareOrder()) {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = 'cell pending';
    el.innerHTML = `<canvas></canvas><div class="cell-head"><span class="cell-name">${spec.name}</span><span class="cell-auc">…</span></div><div class="cell-meta">${spec.title}</div>`;
    el.addEventListener('click', () => {
      selectTab('play');
      setPlayDataset(cmp.dataset, false);
      setPlayContamination(cmp.contamination);
      setPlayDetector(spec.id);
    });
    grid.append(el);
    const canvas = el.querySelector('canvas')!;
    cells.set(spec.id, { el, canvas });
    drawPlot(canvas, { data, result: null, showTruth: false, pointRadius: 2 });
  }

  let done = 0;
  const total = cells.size;
  const progress = $('#cmp-progress');
  for (const spec of compareOrder()) {
    if (gen !== cmp.generation) return;
    progress.textContent = `Running ${spec.name}… ${done}/${total}`;
    const r = await cmp.runner.run({
      type: 'grid',
      detector: spec.id,
      params: defaults(spec),
      contamination: cmp.contamination,
      X: data.X,
      y: data.y,
      res: CMP_RES,
    });
    if (!r || gen !== cmp.generation) return;
    done++;
    const cell = cells.get(spec.id)!;
    cell.el.classList.remove('pending');
    cmp.results.set(spec.id, r);
    drawPlot(cell.canvas, {
      data,
      result: r.ok ? r : null,
      showTruth: false,
      pointRadius: 2,
    });
    const aucEl = cell.el.querySelector('.cell-auc')!;
    const meta = cell.el.querySelector('.cell-meta')!;
    if (r.ok) {
      aucEl.textContent = `AUC ${fmtAuc(r.auc)}`;
      meta.textContent = r.grid
        ? `fit ${fmtMs(r.fitMs)} · map ${fmtMs(r.scoreMs)}`
        : `fit ${fmtMs(r.fitMs)} · scores batches only`;
    } else {
      cell.el.classList.add('failed');
      aucEl.textContent = 'failed';
      meta.textContent = r.error ?? '';
    }
  }
  progress.textContent = `${done} detectors · ${data.X.length} points`;
}

function initCompare(): void {
  datasetButtons($('#cmp-dataset'), cmp.dataset, (d) => {
    cmp.dataset = d;
    void runCompare();
  });
  const cont = $<HTMLInputElement>('#cmp-cont');
  const out = $('#cmp-cont-out');
  out.textContent = cont.value;
  const rerun = debounce(runCompare, 250);
  cont.addEventListener('input', () => {
    cmp.contamination = Number(cont.value);
    out.textContent = cont.value;
    rerun();
  });
}

// ---------------------------------------------------------------------------
// Time series

const ts = {
  detector: 'mp',
  params: new Map<string, Params>(),
  contamination: 0.1,
  data: makeSeries(),
  result: null as Result | null,
  started: false,
  runner: new Runner(),
};
const tsParamsOf = (id: string) => {
  if (!ts.params.has(id)) ts.params.set(id, defaults(findDetector(id)));
  return ts.params.get(id)!;
};

function setTsDetector(id: string): void {
  ts.detector = id;
  const spec = findDetector(id);
  $<HTMLSelectElement>('#ts-detector').value = id;
  $('#ts-title').textContent = spec.title + (spec.random ? ' · randomised, seeded' : '');
  renderParams($('#ts-params'), spec, tsParamsOf(id), debounce(runSeries, 120));
  void runSeries();
}

async function runSeries(): Promise<void> {
  const spec = findDetector(ts.detector);
  const params = tsParamsOf(ts.detector);
  $('#ts-code').innerHTML = highlight(codeSample(spec, params, ts.contamination, true));
  const r = await ts.runner.run({
    type: 'series',
    detector: ts.detector,
    params: { ...params },
    contamination: ts.contamination,
    series: ts.data.series,
    y: ts.data.y,
  });
  if (!r) return;
  const err = $('#series-error');
  err.hidden = r.ok;
  err.textContent = r.ok ? '' : `${spec.name} failed: ${r.error}`;
  ts.result = r.ok ? r : null;
  drawSeries();
  $('#ts-auc').textContent = fmtAuc(r.auc);
  $('#ts-flag').textContent = flagged(ts.result);
  $('#ts-fit').textContent = fmtMs(r.fitMs);
}

function drawSeries(): void {
  const canvas = $<HTMLCanvasElement>('#series-canvas');
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const { series, y } = ts.data;
  const N = series.length;
  const padL = 8;
  const padR = 8;
  const top = { y0: 18, y1: h * 0.6 };
  const bot = { y0: h * 0.6 + 26, y1: h - 6 };
  const X = (t: number) => padL + (t / (N - 1)) * (w - padL - padR);
  const ink = cssVar('--ink');
  const muted = cssVar('--muted');
  const outC = cssVar('--out');
  const inC = cssVar('--in');

  // Injected anomalies.
  ctx.fillStyle = outC;
  ctx.globalAlpha = 0.14;
  for (let t = 0; t < N; t++) {
    if (y[t] !== 1) continue;
    let e = t;
    while (e + 1 < N && y[e + 1] === 1) e++;
    const x0 = X(t) - 2;
    const x1 = X(e) + 2;
    ctx.fillRect(x0, top.y0 - 4, x1 - x0, bot.y1 - top.y0 + 4);
    t = e;
  }
  ctx.globalAlpha = 1;

  ctx.font = '12px system-ui, sans-serif';
  ctx.fillStyle = muted;
  ctx.fillText('Series', padL, 12);
  ctx.fillText('Anomaly score', padL, bot.y0 - 8);

  // Series line.
  const lo = Math.min(...series);
  const hi = Math.max(...series);
  const Y = (v: number) => top.y1 - ((v - lo) / (hi - lo)) * (top.y1 - top.y0);
  ctx.beginPath();
  series.forEach((v, t) => (t === 0 ? ctx.moveTo(X(t), Y(v)) : ctx.lineTo(X(t), Y(v))));
  ctx.strokeStyle = ink;
  ctx.globalAlpha = 0.7;
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.globalAlpha = 1;

  const r = ts.result;
  if (!r?.scores || r.threshold === undefined) return;
  // Flagged timestamps.
  ctx.fillStyle = outC;
  r.labels?.forEach((l, t) => {
    if (l !== 1) return;
    ctx.beginPath();
    ctx.arc(X(t), Y(series[t]), 2.6, 0, Math.PI * 2);
    ctx.fill();
  });

  // Scores.
  const finite = r.scores.filter(Number.isFinite);
  const sLo = Math.min(...finite);
  const sHi = Math.max(...finite);
  const S = (v: number) => bot.y1 - ((v - sLo) / (sHi - sLo || 1)) * (bot.y1 - bot.y0);
  ctx.beginPath();
  let pen = false;
  r.scores.forEach((v, t) => {
    if (!Number.isFinite(v)) {
      pen = false;
      return;
    }
    if (pen) ctx.lineTo(X(t), S(v));
    else ctx.moveTo(X(t), S(v));
    pen = true;
  });
  ctx.strokeStyle = inC;
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(padL, S(r.threshold));
  ctx.lineTo(w - padR, S(r.threshold));
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = ink;
  ctx.globalAlpha = 0.75;
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
}

function initSeries(): void {
  const sel = $<HTMLSelectElement>('#ts-detector');
  detectorSelect(sel, SERIES, ts.detector);
  sel.addEventListener('change', () => setTsDetector(sel.value));
  const cont = $<HTMLInputElement>('#ts-cont');
  const out = $('#ts-cont-out');
  out.textContent = cont.value;
  const rerun = debounce(runSeries, 120);
  cont.addEventListener('input', () => {
    ts.contamination = Number(cont.value);
    out.textContent = cont.value;
    rerun();
  });
}

// ---------------------------------------------------------------------------
// Tabs, copy buttons, resizing

type Tab = 'play' | 'compare' | 'series';
function selectTab(tab: Tab): void {
  for (const b of document.querySelectorAll<HTMLButtonElement>('.tabs button')) {
    b.setAttribute('aria-selected', String(b.dataset.tab === tab));
  }
  for (const t of ['play', 'compare', 'series'] as Tab[]) $(`#tab-${t}`).hidden = t !== tab;
  if (location.hash !== `#${tab}`)
    history.replaceState(null, '', tab === 'play' ? location.pathname : `#${tab}`);
  if (tab === 'play') drawPlot(plotCanvas, plotView());
  if (tab === 'compare' && !cmp.started) {
    cmp.started = true;
    void runCompare();
  }
  if (tab === 'series') {
    if (!ts.started) {
      ts.started = true;
      setTsDetector(ts.detector);
    } else drawSeries();
  }
}

for (const b of document.querySelectorAll<HTMLButtonElement>('.tabs button')) {
  b.addEventListener('click', () => selectTab(b.dataset.tab as Tab));
}

for (const b of document.querySelectorAll<HTMLButtonElement>('button.copy')) {
  b.addEventListener('click', async () => {
    const src = document.querySelector(b.dataset.copy!)?.textContent ?? '';
    try {
      await navigator.clipboard.writeText(src);
      b.textContent = 'Copied';
    } catch {
      b.textContent = 'Press ⌘C';
    }
    setTimeout(() => (b.textContent = 'Copy'), 1400);
  });
}

const redraw = () => {
  if (!$('#tab-play').hidden) drawPlot(plotCanvas, plotView());
  if (!$('#tab-series').hidden) drawSeries();
};
new ResizeObserver(debounce(redraw, 50)).observe(document.body);
dark.addEventListener('change', () => {
  redraw();
  if (cmp.started) void runCompare();
});

initPlay();
initCompare();
initSeries();
const initial = location.hash.slice(1);
if (initial === 'compare' || initial === 'series') selectTab(initial);
window.addEventListener('hashchange', () => {
  const h = location.hash.slice(1);
  selectTab(h === 'compare' || h === 'series' ? h : 'play');
});
