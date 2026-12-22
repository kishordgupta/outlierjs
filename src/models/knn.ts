import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { getDistance } from '../utils/distance';
import { NearestNeighbors } from '../utils/neighbors';
import { checkParameter } from '../utils/validation';

/** How {@link KNN} turns the distances to the `k` nearest neighbours into a score. */
export type KNNMethod = 'largest' | 'mean' | 'median';

export interface KNNOptions extends DetectorOptions {
  /**
   * Number of neighbours `k` used for the score.
   * @defaultValue 5
   */
  nNeighbors?: number;
  /**
   * - `'largest'`: distance to the `k`-th nearest neighbour;
   * - `'mean'`: mean distance to the `k` nearest neighbours;
   * - `'median'`: median distance to the `k` nearest neighbours.
   * @defaultValue 'largest'
   */
  method?: KNNMethod;
  /**
   * Radius for radius-neighbour queries. Kept for parity with PyOD, where it is
   * stored on the neighbour model but does not affect the scores.
   * @defaultValue 1
   */
  radius?: number;
  /**
   * Distance metric: a metric name or a custom `(a, b) => number` function.
   * @defaultValue 'minkowski'
   */
  metric?: Metric | DistanceFn;
  /**
   * Power parameter of the Minkowski metric (`1` = Manhattan, `2` = Euclidean).
   * @defaultValue 2
   */
  p?: number;
}

/**
 * k-Nearest Neighbours (kNN) outlier detector.
 *
 * The outlier score of a sample is its distance to its `k`-th nearest
 * neighbour (`'largest'`), or the mean / median distance to its `k` nearest
 * neighbours. Training samples are not counted as their own neighbour.
 *
 * Port of `pyod.models.knn.KNN`. Neighbours are found by exact brute-force
 * search, so results equal PyOD's tree-based search (PyOD's `algorithm`,
 * `leaf_size` and `n_jobs` options only affect speed and are omitted).
 *
 * References: Ramaswamy, Rastogi & Shim (2000), "Efficient algorithms for
 * mining outliers from large data sets", SIGMOD; Angiulli & Pizzuti (2002),
 * "Fast outlier detection in high dimensional spaces", PKDD.
 *
 * @example
 * ```ts
 * const knn = new KNN({ nNeighbors: 10, method: 'mean' }).fit(Xtrain);
 * const scores = knn.decisionFunction(Xtest);
 * ```
 */
export class KNN extends BaseDetector {
  readonly nNeighbors: number;
  readonly method: KNNMethod;
  readonly radius: number;
  readonly metric: Metric | DistanceFn;
  readonly p: number;
  /** Fitted neighbour index over the training data. */
  neigh: NearestNeighbors | null = null;

  constructor({
    nNeighbors = 5,
    method = 'largest',
    radius = 1.0,
    metric = 'minkowski',
    p = 2,
    ...rest
  }: KNNOptions = {}) {
    super(rest);
    checkNNeighbors(nNeighbors);
    if (method !== 'largest' && method !== 'mean' && method !== 'median') {
      throw new RangeError(
        `method must be 'largest', 'mean' or 'median', got '${String(method)}'.`,
      );
    }
    checkParameter(radius, 'radius', 0, Infinity);
    checkMetric(metric, p);
    this.nNeighbors = nNeighbors;
    this.method = method;
    this.radius = radius;
    this.metric = metric;
    this.p = p;
  }

  protected _fit(X: Matrix): Vector {
    this.neigh = new NearestNeighbors({
      nNeighbors: this.nNeighbors,
      metric: this.metric,
      p: this.p,
    }).fit(X);
    return this.reduce(this.neigh.kneighbors().distances);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.reduce((this.neigh as NearestNeighbors).kneighbors(X).distances);
  }

  private reduce(dist: Matrix): Vector {
    const k = this.nNeighbors;
    switch (this.method) {
      case 'largest':
        return dist.map((r) => r[k - 1]);
      case 'mean':
        return dist.map((r) => {
          let s = 0;
          for (let i = 0; i < k; i++) s += r[i];
          return s / k;
        });
      default:
        // rows are sorted ascending
        return dist.map((r) => (k % 2 === 1 ? r[(k - 1) / 2] : (r[k / 2 - 1] + r[k / 2]) / 2));
    }
  }
}

/** @internal Validate an `nNeighbors`-style positive integer option. */
export function checkNNeighbors(value: number, name = 'nNeighbors'): void {
  if (!Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer, got ${String(value)}.`);
  }
  if (value < 1) throw new RangeError(`${name} must be >= 1, got ${value}.`);
}

/** @internal Validate a metric / Minkowski power pair. */
export function checkMetric(metric: Metric | DistanceFn, p: number): void {
  getDistance(metric, p); // throws on unknown names
  if (metric === 'minkowski' && !(p >= 1)) {
    throw new RangeError(`p must be >= 1 for the Minkowski metric, got ${p}.`);
  }
}
