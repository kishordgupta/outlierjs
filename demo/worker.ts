import { rocAuc } from '../src/index';
import { findDetector, type Params } from './detectors';
import { EXTENT } from './datasets';

export interface GridRequest {
  type: 'grid';
  detector: string;
  params: Params;
  contamination: number;
  X: number[][];
  y: number[];
  res: number;
}

export interface SeriesRequest {
  type: 'series';
  detector: string;
  params: Params;
  contamination: number;
  series: number[];
  y: number[];
}

export type Request = GridRequest | SeriesRequest;

export interface Result {
  detector: string;
  ok: boolean;
  error?: string;
  scores?: number[];
  labels?: number[];
  threshold?: number;
  /** Row-major scores over the plane, row 0 at the top (only for 'grid'). */
  grid?: Float64Array;
  /** Side length of `grid`. */
  res?: number;
  fitMs?: number;
  scoreMs?: number;
  auc?: number;
}

// The demo's tsconfig uses the DOM lib, so describe the worker scope by hand.
const ctx = self as unknown as {
  onmessage: ((ev: MessageEvent<Request>) => void) | null;
  postMessage(message: Result, transfer: Transferable[]): void;
};

function finite(a: number[]): boolean {
  return a.every((v) => Number.isFinite(v));
}

function run(req: Request): Result {
  const spec = findDetector(req.detector);
  const det = spec.create(req.params, req.contamination);
  const data: number[][] | number[] = req.type === 'grid' ? req.X : req.series;
  let t0 = performance.now();
  det.fit(data as number[][]);
  const fitMs = performance.now() - t0;
  const scores = Array.from(det.decisionScores);
  const labels = Array.from(det.labels);
  // Points the user added by hand have y = -1 (no ground truth) and are left out.
  const keep = req.y.map((v, i) => (v >= 0 ? i : -1)).filter((i) => i >= 0);
  const yk = keep.map((i) => req.y[i]);
  const sk = keep.map((i) => scores[i]);
  const auc = finite(sk) && yk.includes(1) && yk.includes(0) ? rocAuc(yk, sk) : undefined;
  const out: Result = {
    detector: req.detector,
    ok: true,
    scores,
    labels,
    threshold: det.threshold,
    fitMs,
    auc,
  };
  if (req.type === 'grid' && !spec.batch) {
    const res = spec.gridRes ?? req.res;
    const step = (2 * EXTENT) / res;
    const pts: number[][] = [];
    for (let r = 0; r < res; r++) {
      const yv = EXTENT - (r + 0.5) * step;
      for (let c = 0; c < res; c++) pts.push([-EXTENT + (c + 0.5) * step, yv]);
    }
    t0 = performance.now();
    out.grid = Float64Array.from(det.decisionFunction(pts));
    out.scoreMs = performance.now() - t0;
    out.res = res;
  }
  return out;
}

ctx.onmessage = (ev: MessageEvent<Request>) => {
  let result: Result;
  try {
    result = run(ev.data);
  } catch (e) {
    result = {
      detector: ev.data.detector,
      ok: false,
      error: e instanceof Error ? e.message : String(e),
    };
  }
  const transfer = result.grid ? [result.grid.buffer] : [];
  ctx.postMessage(result, transfer);
};
