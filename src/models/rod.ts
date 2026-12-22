import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { quantileSorted } from '../utils/stats';

/** `np.finfo(float).eps`. */
const EPS = 2.220446049250313e-16;
const HALF_PI = Math.PI / 2;
/** `np.nan_to_num` replacement for +/-Infinity. */
const MAX_FLOAT = Number.MAX_VALUE;

export type RODOptions = DetectorOptions;

/** A fitted 1-D `MinMaxScaler` (`x * scale + min`), as in scikit-learn. */
export interface AngleScaler {
  scale: number;
  min: number;
}

/** Fitted state of one 3-D subspace. */
export interface RODSubspace {
  /** Feature indices of the subspace (into the (scaled) input). */
  features: [number, number, number];
  /** Geometric median of the training points in the subspace. */
  geometricMedian: Vector;
  /** Median of the training rotation costs (MAD centre). */
  median: number;
  /** Scaler of the angles in `[0, pi/2]`. */
  angleScaler1: AngleScaler;
  /** Scaler of the angles in `(pi/2, pi]`. */
  angleScaler2: AngleScaler;
}

/**
 * Rotation-based Outlier Detection (ROD).
 *
 * In 3-D, every sample is seen as a vector from the geometric median of the
 * data; the "rotation cost" `|v|^3 cos(g) sin(g)^2` (with `g` the scaled angle
 * between that vector and the geometric median) is turned into a modified
 * z-score with the median absolute deviation. Data with fewer than 3 features
 * is padded with zero columns. With more than 3 features the data is first
 * robust-scaled (median / IQR), every 3-feature subspace is scored this way,
 * squashed with a sigmoid, and the subspace scores are averaged.
 *
 * Port of `pyod.models.rod.ROD` (deterministic; scores match PyOD). As in
 * PyOD, scoring new data reuses the fitted geometric medians, MAD centres and
 * angle scalers, but the MAD denominator is the median deviation of the scored
 * batch itself, so a sample's score depends on the batch it is scored with.
 * PyOD's `parallel_execution` only affects speed and is omitted.
 *
 * Reference: Almardeny, Boujnah & Castiglione (2020), "A novel outlier
 * detection method for multivariate data", IEEE TKDE.
 *
 * @example
 * ```ts
 * const det = new ROD().fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class ROD extends BaseDetector {
  /** Fitted subspaces (one for data with at most 3 features). */
  subspaces: RODSubspace[] = [];
  /** Robust-scaler centre (per feature), used when there are more than 3 features. */
  scalerCenter: Vector | null = null;
  /** Robust-scaler scale (per feature), used when there are more than 3 features. */
  scalerScale: Vector | null = null;

  constructor(options: RODOptions = {}) {
    super(options);
  }

  protected _fit(X: Matrix): Vector {
    this.subspaces = [];
    this.scalerCenter = null;
    this.scalerScale = null;
    return this.score(X, true);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X, false);
  }

  private score(X: Matrix, fitting: boolean): Vector {
    const d = X[0].length;
    let Z: Matrix = d < 3 ? X.map((r) => [...r, ...new Array<number>(3 - d).fill(0)]) : X;
    if (Z[0].length === 3) {
      if (fitting) this.subspaces = [newSubspace([0, 1, 2])];
      return rod3D(Z, this.subspaces[0], fitting);
    }
    if (fitting) {
      const { center, scale } = robustScalerFit(Z);
      this.scalerCenter = center;
      this.scalerScale = scale;
    }
    const center = this.scalerCenter!;
    const scale = this.scalerScale!;
    Z = Z.map((r) => r.map((v, j) => (v - center[j]) / scale[j]));

    const dim = Z[0].length;
    if (fitting) {
      for (let a = 0; a < dim; a++)
        for (let b = a + 1; b < dim; b++)
          for (let c = b + 1; c < dim; c++) this.subspaces.push(newSubspace([a, b, c]));
    }
    const total = new Array<number>(Z.length).fill(0);
    for (const sub of this.subspaces) {
      const [a, b, c] = sub.features;
      const scores = rod3D(
        Z.map((r) => [r[a], r[b], r[c]]),
        sub,
        fitting,
      );
      for (let i = 0; i < Z.length; i++) total[i] += sigmoid(nanToNum(scores[i]));
    }
    return total.map((s) => s / this.subspaces.length);
  }
}

function newSubspace(features: [number, number, number]): RODSubspace {
  return {
    features,
    geometricMedian: [],
    median: NaN,
    angleScaler1: { scale: 1, min: 0 },
    angleScaler2: { scale: 1, min: 0 },
  };
}

/** PyOD's `rod_3D`: MAD scores of the rotation costs; fills `sub` when fitting. */
function rod3D(x: Matrix, sub: RODSubspace, fitting: boolean): Vector {
  if (fitting) sub.geometricMedian = geometricMedian(x);
  const gm = sub.geometricMedian;
  const normGm = Math.sqrt(gm[0] * gm[0] + gm[1] * gm[1] + gm[2] * gm[2]);
  const n = x.length;
  const centred = x.map((r) => [r[0] - gm[0], r[1] - gm[1], r[2] - gm[2]]);
  const vNorm = centred.map((r) => Math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
  const costs = new Array<number>(n).fill(0);
  if (normGm === 0) {
    const gammas = scaleAngles(new Array<number>(n).fill(HALF_PI), sub, fitting);
    for (let i = 0; i < n; i++) costs[i] = rotationCost(vNorm[i], gammas[i]);
  } else {
    const valid: number[] = [];
    const angles: number[] = [];
    for (let i = 0; i < n; i++) {
      const den = vNorm[i] * normGm;
      if (den > 0) {
        const r = centred[i];
        const cos = (r[0] * gm[0] + r[1] * gm[1] + r[2] * gm[2]) / den;
        valid.push(i);
        angles.push(Math.acos(Math.min(1, Math.max(-1, cos))));
      }
    }
    // Zero-length rows have no direction: they are left out of the scaler fit
    // and get the limiting cost 0.
    const gammas = scaleAngles(angles, sub, fitting);
    valid.forEach((i, k) => (costs[i] = rotationCost(vNorm[i], gammas[k])));
  }
  return mad(costs, sub, fitting);
}

function rotationCost(v: number, g: number): number {
  const s = Math.sin(g);
  return Math.pow(v, 3) * Math.cos(g) * (s * s);
}

/** PyOD's `mad`: modified z-scores; the centre is fitted, the MAD is not. */
function mad(costs: Vector, sub: RODSubspace, fitting: boolean): Vector {
  if (fitting) sub.median = median(costs.filter((c) => !Number.isNaN(c)));
  const diff = costs.map((c) => Math.abs(c - sub.median));
  const denom = median(diff);
  return diff.map((v) => (0.6745 * v) / denom);
}

/** NumPy median (mean of the two middle values); NaN if any value is NaN. */
function median(v: Vector): number {
  if (v.length === 0 || v.some(Number.isNaN)) return NaN;
  const s = Float64Array.from(v).sort();
  const h = s.length >> 1;
  return s.length % 2 === 1 ? s[h] : (s[h - 1] + s[h]) / 2;
}

/**
 * PyOD's `scale_angles`: angles up to `pi/2` and above it are min-max scaled
 * separately into `[0.001, 0.955]` and `[pi/2 + 0.001, 2.186]`; the range
 * bounds are added to the fitted data so train and test share the scale.
 */
function scaleAngles(gammas: Vector, sub: RODSubspace, fitting: boolean): Vector {
  if (fitting) {
    const first = gammas.filter((g) => g <= HALF_PI);
    const second = gammas.filter((g) => !(g <= HALF_PI));
    sub.angleScaler1 = minMaxFit(first, 0.001, 0.955);
    sub.angleScaler2 = minMaxFit(second, HALF_PI + 0.001, 2.186);
  }
  const s1 = sub.angleScaler1;
  const s2 = sub.angleScaler2;
  return gammas.map((g) => (g <= HALF_PI ? g * s1.scale + s1.min : g * s2.scale + s2.min));
}

function minMaxFit(values: Vector, lo: number, hi: number): AngleScaler {
  let dMin = Math.min(lo, hi);
  let dMax = Math.max(lo, hi);
  for (const v of values) {
    if (v < dMin) dMin = v;
    if (v > dMax) dMax = v;
  }
  let range = dMax - dMin;
  if (range < 10 * EPS) range = 1;
  const scale = (hi - lo) / range;
  return { scale, min: lo - dMin * scale };
}

/** Geometric median by Weiszfeld's algorithm (Vardi & Zhang variant), as in PyOD. */
function geometricMedian(x: Matrix, eps = 1e-5): Vector {
  const points = uniqueRows(x);
  const n = points.length;
  let gm = [0, 0, 0];
  for (const p of points) for (let k = 0; k < 3; k++) gm[k] += p[k];
  gm = gm.map((v) => v / n);
  const D = new Float64Array(n);
  for (;;) {
    let nonZeros = 0;
    for (let i = 0; i < n; i++) {
      D[i] = euclid3(points[i], gm);
      if (D[i] !== 0) nonZeros++;
    }
    const numZeros = n - nonZeros;
    if (numZeros === n) return gm;
    let dinvs = 0;
    for (let i = 0; i < n; i++) if (D[i] !== 0) dinvs += 1 / D[i];
    const T = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      if (D[i] === 0) continue;
      const w = 1 / D[i] / dinvs;
      for (let k = 0; k < 3; k++) T[k] += w * points[i][k];
    }
    let gm1: Vector;
    if (numZeros === 0) gm1 = T;
    else {
      const R = T.map((t, k) => (t - gm[k]) * dinvs);
      const r = Math.sqrt(R[0] * R[0] + R[1] * R[1] + R[2] * R[2]);
      const rInv = r === 0 ? 0 : numZeros / r;
      gm1 = T.map((t, k) => Math.max(0, 1 - rInv) * t + Math.min(1, rInv) * gm[k]);
    }
    if (euclid3(gm, gm1) < eps) return gm1;
    gm = gm1;
  }
}

function euclid3(a: ArrayLike<number>, b: ArrayLike<number>): number {
  return Math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2);
}

/** `np.unique(x, axis=0)`: lexicographically sorted distinct rows. */
function uniqueRows(x: Matrix): Matrix {
  const sortedRows = x.slice().sort((a, b) => {
    for (let k = 0; k < a.length; k++) if (a[k] !== b[k]) return a[k] - b[k];
    return 0;
  });
  const out: Matrix = [];
  for (const r of sortedRows) {
    const prev = out[out.length - 1];
    if (!prev || r.some((v, k) => v !== prev[k])) out.push(r);
  }
  return out;
}

/** scikit-learn `RobustScaler` statistics (median and IQR per feature). */
function robustScalerFit(X: Matrix): { center: Vector; scale: Vector } {
  const d = X[0].length;
  const center: Vector = [];
  const scale: Vector = [];
  for (let j = 0; j < d; j++) {
    const col = Float64Array.from(X, (r) => r[j]).sort();
    center.push(median(Array.from(col)));
    let iqr = quantileSorted(col, 0.75) - quantileSorted(col, 0.25);
    if (iqr < 10 * EPS) iqr = 1;
    scale.push(iqr);
  }
  return { center, scale };
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

function nanToNum(x: number): number {
  if (Number.isNaN(x)) return 0;
  if (x === Infinity) return MAX_FLOAT;
  if (x === -Infinity) return -MAX_FLOAT;
  return x;
}
