import type { Matrix, MatrixLike } from '../core/types';
import type { DistanceFn, Metric } from './distance';
import { getDistance } from './distance';
import { checkArray, NotFittedError } from './validation';

export interface NearestNeighborsOptions {
  /** Default number of neighbours for {@link NearestNeighbors.kneighbors}. @defaultValue 5 */
  nNeighbors?: number;
  /** Distance metric. @defaultValue 'minkowski' (with `p = 2`, i.e. Euclidean) */
  metric?: Metric | DistanceFn;
  /** Power parameter for the Minkowski metric. @defaultValue 2 */
  p?: number;
}

/** Result of a k-nearest-neighbour query. Rows align with the query points. */
export interface KNeighborsResult {
  /** `distances[i][k]` is the distance from query `i` to its `k`-th neighbour, ascending. */
  distances: Matrix;
  /** `indices[i][k]` is the training-set index of that neighbour. */
  indices: Matrix;
}

/**
 * Exact (brute-force) nearest-neighbour search, mirroring scikit-learn's
 * `NearestNeighbors`. Calling {@link kneighbors} without a query uses the
 * training set and excludes each point from its own neighbours.
 */
export class NearestNeighbors {
  readonly nNeighbors: number;
  readonly metric: Metric | DistanceFn;
  readonly p: number;
  private X: Matrix | null = null;
  private dist: DistanceFn;

  constructor({ nNeighbors = 5, metric = 'minkowski', p = 2 }: NearestNeighborsOptions = {}) {
    this.nNeighbors = nNeighbors;
    this.metric = metric;
    this.p = p;
    this.dist = getDistance(metric, p);
  }

  fit(X: MatrixLike): this {
    this.X = checkArray(X);
    return this;
  }

  /** Number of fitted samples. */
  get nSamplesFit(): number {
    if (!this.X) throw new NotFittedError('NearestNeighbors');
    return this.X.length;
  }

  /**
   * Find the `k` nearest training points to each query row.
   * @param Y - Query points; omit to query the training set itself (self excluded).
   * @param k - Number of neighbours; defaults to `nNeighbors`.
   */
  kneighbors(Y?: MatrixLike, k = this.nNeighbors): KNeighborsResult {
    const X = this.X;
    if (!X) throw new NotFittedError('NearestNeighbors');
    const self = Y === undefined;
    const Q = self ? X : checkArray(Y);
    const nAvail = self ? X.length - 1 : X.length;
    if (k > nAvail) {
      throw new RangeError(`Expected k <= ${nAvail} (number of candidate neighbours), got ${k}.`);
    }
    const distances: Matrix = new Array(Q.length);
    const indices: Matrix = new Array(Q.length);
    const buf = new Float64Array(X.length);
    const idx = new Array<number>(X.length);
    for (let i = 0; i < Q.length; i++) {
      let m = 0;
      for (let j = 0; j < X.length; j++) {
        if (self && j === i) continue;
        buf[j] = this.dist(Q[i], X[j]);
        idx[m++] = j;
      }
      const cand = idx.slice(0, m);
      selectK(cand, buf, k);
      const top = cand.slice(0, k).sort((a, b) => buf[a] - buf[b] || a - b);
      indices[i] = top;
      distances[i] = top.map((j) => buf[j]);
    }
    return { distances, indices };
  }

  /** Indices of all training points within `radius` of each query row (self excluded when `Y` is omitted). */
  radiusNeighbors(Y: MatrixLike | undefined, radius: number): KNeighborsResult {
    const X = this.X;
    if (!X) throw new NotFittedError('NearestNeighbors');
    const self = Y === undefined;
    const Q = self ? X : checkArray(Y);
    const distances: Matrix = [];
    const indices: Matrix = [];
    for (let i = 0; i < Q.length; i++) {
      const pairs: [number, number][] = [];
      for (let j = 0; j < X.length; j++) {
        if (self && j === i) continue;
        const d = this.dist(Q[i], X[j]);
        if (d <= radius) pairs.push([d, j]);
      }
      pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      distances.push(pairs.map((p) => p[0]));
      indices.push(pairs.map((p) => p[1]));
    }
    return { distances, indices };
  }
}

/** Partially reorder `idx` so its first `k` entries have the smallest `key` values. */
function selectK(idx: number[], key: Float64Array, k: number): void {
  if (k >= idx.length) return;
  let lo = 0;
  let hi = idx.length - 1;
  while (lo < hi) {
    const pivot = key[idx[(lo + hi) >> 1]];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (key[idx[i]] < pivot) i++;
      while (key[idx[j]] > pivot) j--;
      if (i <= j) {
        const t = idx[i];
        idx[i] = idx[j];
        idx[j] = t;
        i++;
        j--;
      }
    }
    if (k - 1 <= j) hi = j;
    else if (k - 1 >= i) lo = i;
    else break;
  }
}
