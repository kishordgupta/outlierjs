import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { euclidean } from '../utils/distance';
import { checkNNeighbors } from './knn';

/** Memory/speed trade-off of {@link COF}. */
export type COFMethod = 'fast' | 'memory';

export interface COFOptions extends DetectorOptions {
  /**
   * Number of neighbours `k` along the set-based nearest path. Values
   * `>= nSamples` are reduced to `nSamples - 1` at fit time.
   * @defaultValue 20
   */
  nNeighbors?: number;
  /**
   * `'fast'` precomputes the full `n x n` distance matrix (`O(n^2)` memory);
   * `'memory'` recomputes distances row by row (`O(n)` extra memory, slower).
   * Both give the same scores.
   * @defaultValue 'fast'
   */
  method?: COFMethod;
}

/**
 * Connectivity-Based Outlier Factor (COF).
 *
 * Like LOF, but density is measured by the average chaining distance along
 * the set-based nearest path to the `k` nearest neighbours, which handles
 * outliers lying near low-density linear patterns. Uses Euclidean distance.
 *
 * Port of `pyod.models.cof.COF`. As in PyOD, {@link decisionFunction} scores a
 * new batch on its own (the neighbours of each new sample are taken from the
 * same batch, not from the training data); only the fitted `nNeighbors` value
 * is reused, and the batch needs more than `nNeighborsFit` samples.
 *
 * Reference: Tang, Chen, Fu & Cheung (2002), "Enhancing effectiveness of
 * outlier detections for low density patterns", PAKDD.
 *
 * @example
 * ```ts
 * const cof = new COF({ nNeighbors: 10 }).fit(X);
 * cof.labels; // 1 = outlier
 * ```
 */
export class COF extends BaseDetector {
  readonly nNeighbors: number;
  readonly method: COFMethod;
  /** Number of training samples. */
  nTrain = 0;
  /** Number of neighbours actually used (`min(nNeighbors, nTrain - 1)`). */
  nNeighborsFit = 0;

  constructor({ nNeighbors = 20, method = 'fast', ...rest }: COFOptions = {}) {
    super(rest);
    checkNNeighbors(nNeighbors);
    if (method !== 'fast' && method !== 'memory') {
      throw new RangeError(`method must be 'fast' or 'memory', got '${String(method)}'.`);
    }
    this.nNeighbors = nNeighbors;
    this.method = method;
  }

  protected _fit(X: Matrix): Vector {
    this.nTrain = X.length;
    if (this.nTrain < 2) throw new RangeError('COF needs at least 2 training samples.');
    this.nNeighborsFit = Math.min(this.nNeighbors, this.nTrain - 1);
    return this.cof(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    if (X.length <= this.nNeighborsFit) {
      throw new RangeError(
        `COF scores a batch on its own and needs more than ${this.nNeighborsFit} samples, got ${X.length}.`,
      );
    }
    return this.cof(X);
  }

  private cof(X: Matrix): Vector {
    const n = X.length;
    const k = this.nNeighborsFit;
    const fast = this.method === 'fast';
    const D: Matrix | null = fast ? X.map((a) => X.map((b) => euclidean(a, b))) : null;
    const row = (i: number): ArrayLike<number> =>
      fast ? (D as Matrix)[i] : X.map((b) => euclidean(X[i], b));

    const sbn: number[][] = new Array(n);
    const acDist = new Float64Array(n);
    const order = Array.from({ length: n }, (_, j) => j);
    for (let i = 0; i < n; i++) {
      const di = row(i);
      const path = order.slice().sort((a, b) => di[a] - di[b] || a - b);
      sbn[i] = path.slice(1, k + 1);
      let ac = 0;
      for (let j = 0; j < k; j++) {
        // cost of the (j+1)-th edge: min distance from path[j+1] to path[0..j]
        const dj = row(path[j + 1]);
        let c = Infinity;
        for (let h = 0; h <= j; h++) if (dj[path[h]] < c) c = dj[path[h]];
        ac += ((2.0 * (k + 1 - (j + 1))) / ((k + 1) * k)) * c;
      }
      acDist[i] = ac;
    }
    const out = new Array<number>(n);
    for (let g = 0; g < n; g++) {
      let s = 0;
      for (const j of sbn[g]) s += acDist[j];
      const v = (acDist[g] * k) / s;
      out[g] = nanToNum(v);
    }
    return out;
  }
}

/** `numpy.nan_to_num`: NaN -> 0, +/-Infinity -> +/-max double. */
function nanToNum(v: number): number {
  if (Number.isNaN(v)) return 0;
  if (v === Infinity) return Number.MAX_VALUE;
  if (v === -Infinity) return -Number.MAX_VALUE;
  return v;
}
