import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { NearestNeighbors } from '../utils/neighbors';
import { checkMetric, checkNNeighbors } from './knn';

/** Variant of {@link ABOD}. */
export type ABODMethod = 'fast' | 'default';

export interface ABODOptions extends DetectorOptions {
  /**
   * Number of neighbours used by the `'fast'` method. Values `>= nSamples`
   * are reduced to `nSamples - 1` at fit time.
   * @defaultValue 5
   */
  nNeighbors?: number;
  /**
   * `'fast'` uses only the `nNeighbors` nearest neighbours (FastABOD,
   * `O(n k^2)`); `'default'` uses all training samples (`O(n^3)`).
   * @defaultValue 'fast'
   */
  method?: ABODMethod;
  /**
   * Distance metric for the neighbour search (`'fast'` only).
   * @defaultValue 'minkowski'
   */
  metric?: Metric | DistanceFn;
  /**
   * Power parameter of the Minkowski metric.
   * @defaultValue 2
   */
  p?: number;
}

/**
 * Angle-Based Outlier Detection (ABOD).
 *
 * Scores a sample by the variance of the distance-weighted cosines of the
 * angles it forms with pairs of other samples: outliers see the rest of the
 * data under a narrow range of angles, i.e. a low variance. The score is the
 * negated variance (higher is more abnormal).
 *
 * Port of `pyod.models.abod.ABOD`. Pairs containing a point identical to the
 * scored sample are skipped, as in PyOD; if no pair is left the score is `NaN`.
 *
 * Reference: Kriegel, Schubert & Zimek (2008), "Angle-based outlier detection
 * in high-dimensional data", KDD.
 *
 * @example
 * ```ts
 * const abod = new ABOD({ nNeighbors: 10 }).fit(Xtrain);
 * abod.predict(Xtest);
 * ```
 */
export class ABOD extends BaseDetector {
  readonly nNeighbors: number;
  readonly method: ABODMethod;
  readonly metric: Metric | DistanceFn;
  readonly p: number;
  /** Number of neighbours actually used by `'fast'` (`min(nNeighbors, nTrain - 1)`). */
  nNeighborsFit = 0;
  /** Training samples. */
  XTrain: Matrix = [];
  /** Fitted neighbour index (`'fast'` only). */
  neigh: NearestNeighbors | null = null;

  constructor({
    nNeighbors = 5,
    method = 'fast',
    metric = 'minkowski',
    p = 2,
    ...rest
  }: ABODOptions = {}) {
    super(rest);
    checkNNeighbors(nNeighbors);
    if (method !== 'fast' && method !== 'default') {
      throw new RangeError(`method must be 'fast' or 'default', got '${String(method)}'.`);
    }
    checkMetric(metric, p);
    this.nNeighbors = nNeighbors;
    this.method = method;
    this.metric = metric;
    this.p = p;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    if (n < 2) throw new RangeError('ABOD needs at least 2 training samples.');
    this.XTrain = X;
    if (this.method === 'default') {
      const all = Array.from({ length: n }, (_, j) => j);
      return X.map(
        (x, i) =>
          -wcosVariance(
            x,
            X,
            all.filter((j) => j !== i),
          ),
      );
    }
    this.nNeighborsFit = Math.min(this.nNeighbors, n - 1);
    this.neigh = new NearestNeighbors({
      nNeighbors: this.nNeighborsFit,
      metric: this.metric,
      p: this.p,
    }).fit(X);
    const { indices } = this.neigh.kneighbors();
    return X.map((x, i) => -wcosVariance(x, X, indices[i]));
  }

  protected _decisionFunction(X: Matrix): Vector {
    const train = this.XTrain;
    if (this.method === 'default') {
      const all = Array.from({ length: train.length }, (_, j) => j);
      return X.map((x) => -wcosVariance(x, train, all));
    }
    const { indices } = (this.neigh as NearestNeighbors).kneighbors(X);
    return X.map((x, i) => -wcosVariance(x, train, indices[i]));
  }
}

/** Variance of the weighted cosines over all pairs of `ind` (PyOD `_calculate_wocs`). */
function wcosVariance(curr: Vector, X: Matrix, ind: ArrayLike<number>): number {
  const d = curr.length;
  const m = ind.length;
  // differences to the current point, and whether each row equals it
  const diffs: Float64Array[] = new Array(m);
  const sq = new Float64Array(m);
  const same = new Uint8Array(m);
  for (let a = 0; a < m; a++) {
    const row = X[ind[a]];
    const v = new Float64Array(d);
    let s = 0;
    let eq = 1;
    for (let j = 0; j < d; j++) {
      v[j] = row[j] - curr[j];
      s += v[j] * v[j];
      if (row[j] !== curr[j]) eq = 0;
    }
    diffs[a] = v;
    // np.linalg.norm(v) ** 2
    const nrm = Math.sqrt(s);
    sq[a] = nrm * nrm;
    same[a] = eq;
  }
  const vals: number[] = [];
  for (let a = 0; a < m; a++) {
    if (same[a]) continue;
    const va = diffs[a];
    for (let b = a + 1; b < m; b++) {
      if (same[b]) continue;
      const vb = diffs[b];
      let dot = 0;
      for (let j = 0; j < d; j++) dot += va[j] * vb[j];
      vals.push(dot / sq[a] / sq[b]);
    }
  }
  if (vals.length === 0) return NaN;
  let mean = 0;
  for (const v of vals) mean += v;
  mean /= vals.length;
  let s = 0;
  for (const v of vals) s += (v - mean) * (v - mean);
  return s / vals.length;
}
