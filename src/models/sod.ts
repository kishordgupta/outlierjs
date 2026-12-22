import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { NearestNeighbors } from '../utils/neighbors';
import { checkParameter } from '../utils/validation';
import { checkMetric, checkNNeighbors } from './knn';

export interface SODOptions extends DetectorOptions {
  /**
   * Number of nearest neighbours used to compute shared-nearest-neighbour similarity.
   * @defaultValue 20
   */
  nNeighbors?: number;
  /**
   * Size of the reference set (the samples with the most shared neighbours);
   * must be in `[1, nNeighbors]`.
   * @defaultValue 10
   */
  refSet?: number;
  /**
   * A dimension is relevant when its variance in the reference set is below
   * `alpha` times the average variance per dimension. In `[0, 1]`.
   * @defaultValue 0.8
   */
  alpha?: number;
  /**
   * Distance metric for the neighbour search: a metric name or a custom function.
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
 * Subspace Outlier Detection (SOD).
 *
 * For each sample a reference set is chosen by shared-nearest-neighbour
 * similarity; the sample's score is its normalised distance to the reference
 * set's mean in the axis-parallel subspace where the reference set has low
 * variance.
 *
 * Port of `pyod.models.sod.SOD`. Reference sets are chosen with a port of the
 * Numba quicksort that PyOD's `argsort` uses, so ties in the shared-neighbour
 * counts are broken exactly as in PyOD. As in PyOD, {@link decisionFunction}
 * scores a new batch on its own (neighbours come from the same batch, not from
 * the training data), so the batch needs more than `nNeighbors` samples.
 *
 * Reference: Kriegel, Kröger, Schubert & Zimek (2009), "Outlier detection in
 * axis-parallel subspaces of high dimensional data", PAKDD.
 *
 * @example
 * ```ts
 * const sod = new SOD({ nNeighbors: 20, refSet: 10 }).fit(X);
 * sod.decisionScores;
 * ```
 */
export class SOD extends BaseDetector {
  readonly nNeighbors: number;
  readonly refSet: number;
  readonly alpha: number;
  readonly metric: Metric | DistanceFn;
  readonly p: number;

  constructor({
    nNeighbors = 20,
    refSet = 10,
    alpha = 0.8,
    metric = 'minkowski',
    p = 2,
    ...rest
  }: SODOptions = {}) {
    super(rest);
    checkNNeighbors(nNeighbors);
    checkNNeighbors(refSet, 'refSet');
    checkParameter(refSet, 'refSet', 1, nNeighbors);
    checkParameter(alpha, 'alpha', 0, 1);
    checkMetric(metric, p);
    this.nNeighbors = nNeighbors;
    this.refSet = refSet;
    this.alpha = alpha;
    this.metric = metric;
    this.p = p;
  }

  protected _fit(X: Matrix): Vector {
    return this.sod(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.sod(X);
  }

  /** Reference-set indices of every sample (shared-nearest-neighbour ranking). */
  private snn(X: Matrix): number[][] {
    const n = X.length;
    const { indices } = new NearestNeighbors({
      nNeighbors: this.nNeighbors,
      metric: this.metric,
      p: this.p,
    })
      .fit(X)
      .kneighbors();
    // membership[i] has the neighbours of i marked for O(1) lookups
    const member = indices.map((nb) => {
      const m = new Uint8Array(n);
      for (const j of nb) m[j] = 1;
      return m;
    });
    const out: number[][] = new Array(n);
    const temp = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const mi = member[i];
      for (let j = 0; j < n; j++) {
        // |set(ind[j]) & set(ind[i])|
        let c = 0;
        for (const q of indices[j]) c += mi[q];
        temp[j] = c;
      }
      temp[i] = 4294967295; // np.iinfo(np.uint32).max
      const order = numbaArgsort(temp);
      const ref = new Array<number>(this.refSet);
      // np.argsort(temp)[::-1][1:refSet + 1]
      for (let r = 0; r < this.refSet; r++) ref[r] = order[n - 2 - r];
      out[i] = ref;
    }
    return out;
  }

  private sod(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    if (n <= this.nNeighbors) {
      throw new RangeError(
        `SOD needs more than nNeighbors (${this.nNeighbors}) samples, got ${n}.`,
      );
    }
    const refInds = this.snn(X);
    const scores = new Array<number>(n).fill(0);
    const means = new Float64Array(d);
    const varActual = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      const ref = refInds[i];
      const m = ref.length;
      means.fill(0);
      for (const r of ref) for (let j = 0; j < d; j++) means[j] += X[r][j];
      for (let j = 0; j < d; j++) means[j] /= m;
      let total = 0;
      varActual.fill(0);
      for (const r of ref) {
        for (let j = 0; j < d; j++) {
          const c = X[r][j] - means[j];
          varActual[j] += c * c;
          total += c * c;
        }
      }
      for (let j = 0; j < d; j++) varActual[j] /= m;
      const varTotal = total / this.refSet;
      const varExpect = (this.alpha * varTotal) / d;
      let relDim = 0;
      let dot = 0;
      for (let j = 0; j < d; j++) {
        if (varActual[j] < varExpect) {
          relDim++;
          const c = X[i][j] - means[j];
          dot += c * c;
        }
      }
      if (relDim !== 0) scores[i] = Math.sqrt(dot / relDim);
    }
    return scores;
  }
}

const SMALL_QUICKSORT = 15;

/**
 * Port of Numba's default `np.argsort` (quicksort with median-of-three pivot
 * and insertion sort below 16 elements). Not stable: reproducing it keeps
 * tie-breaking identical to PyOD's Numba-compiled code.
 * @internal
 */
export function numbaArgsort(A: ArrayLike<number>): number[] {
  const n = A.length;
  const R = Array.from({ length: n }, (_, i) => i);
  if (n < 2) return R;
  const swap = (a: number, b: number): void => {
    const t = R[a];
    R[a] = R[b];
    R[b] = t;
  };
  const stack: [number, number][] = [[0, n - 1]];
  while (stack.length > 0) {
    let [low, high] = stack.pop() as [number, number];
    while (high - low >= SMALL_QUICKSORT) {
      // partition
      const mid = (low + high) >> 1;
      if (A[R[mid]] < A[R[low]]) swap(low, mid);
      if (A[R[high]] < A[R[mid]]) swap(high, mid);
      if (A[R[mid]] < A[R[low]]) swap(low, mid);
      const pivot = A[R[mid]];
      swap(high, mid);
      let i = low;
      let j = high - 1;
      while (true) {
        while (i < high && A[R[i]] < pivot) i++;
        while (j >= low && pivot < A[R[j]]) j--;
        if (i >= j) break;
        swap(i, j);
        i++;
        j--;
      }
      swap(i, high);
      if (high - i > i - low) {
        if (high > i) stack.push([i + 1, high]);
        high = i - 1;
      } else {
        if (i > low) stack.push([low, i - 1]);
        low = i + 1;
      }
    }
    // insertion sort R[low..high]
    for (let i = low + 1; i <= high; i++) {
      const k = R[i];
      const v = A[k];
      let j = i;
      while (j > low && v < A[R[j - 1]]) {
        R[j] = R[j - 1];
        j--;
      }
      R[j] = k;
    }
  }
  return R;
}
