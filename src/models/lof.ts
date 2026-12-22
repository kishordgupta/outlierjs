import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { NearestNeighbors } from '../utils/neighbors';
import { checkMetric, checkNNeighbors } from './knn';

export interface LOFOptions extends DetectorOptions {
  /**
   * Number of neighbours `k`. Values larger than `nSamples - 1` are reduced to
   * `nSamples - 1` at fit time (see {@link LOF.nNeighborsFit}).
   * @defaultValue 20
   */
  nNeighbors?: number;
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
 * Local Outlier Factor (LOF).
 *
 * Compares the local reachability density of a sample with the densities of
 * its `k` nearest neighbours; samples in sparser regions than their
 * neighbours get high scores (about 1 for inliers).
 *
 * Port of `pyod.models.lof.LOF`, which wraps scikit-learn's
 * `LocalOutlierFactor(novelty=True)`. The scikit-learn computation is
 * reproduced exactly, including the `1e-10` added to the mean reachability
 * distance in the local reachability density. Training scores are the LOF of
 * each training sample (self excluded from its neighbours); new samples are
 * scored against the training set.
 *
 * Reference: Breunig, Kriegel, Ng & Sander (2000), "LOF: identifying
 * density-based local outliers", SIGMOD.
 *
 * @example
 * ```ts
 * const lof = new LOF({ nNeighbors: 20 }).fit(Xtrain);
 * lof.decisionFunction(Xtest); // ~1 for inliers, larger for outliers
 * ```
 */
export class LOF extends BaseDetector {
  readonly nNeighbors: number;
  readonly metric: Metric | DistanceFn;
  readonly p: number;
  /** Number of neighbours actually used: `max(1, min(nNeighbors, nSamples - 1))`. */
  nNeighborsFit = 0;
  /** Fitted neighbour index over the training data. */
  neigh: NearestNeighbors | null = null;
  /** Negated LOF of the training samples (scikit-learn's `negative_outlier_factor_`). */
  negativeOutlierFactor: Vector = [];
  private distancesFit: Matrix = [];
  private lrd: Vector = [];

  constructor({ nNeighbors = 20, metric = 'minkowski', p = 2, ...rest }: LOFOptions = {}) {
    super(rest);
    checkNNeighbors(nNeighbors);
    checkMetric(metric, p);
    this.nNeighbors = nNeighbors;
    this.metric = metric;
    this.p = p;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    if (n < 2) throw new RangeError('LOF needs at least 2 training samples.');
    this.nNeighborsFit = Math.max(1, Math.min(this.nNeighbors, n - 1));
    this.neigh = new NearestNeighbors({
      nNeighbors: this.nNeighborsFit,
      metric: this.metric,
      p: this.p,
    }).fit(X);
    const { distances, indices } = this.neigh.kneighbors();
    this.distancesFit = distances;
    this.lrd = this.localReachabilityDensity(distances, indices);
    const scores = this.lofScores(this.lrd, indices);
    this.negativeOutlierFactor = scores.map((s) => -s);
    return scores;
  }

  protected _decisionFunction(X: Matrix): Vector {
    const { distances, indices } = (this.neigh as NearestNeighbors).kneighbors(X);
    return this.lofScores(this.localReachabilityDensity(distances, indices), indices);
  }

  /** mean over neighbours o of lrd(o) / lrd(x). */
  private lofScores(lrdX: Vector, indices: Matrix): Vector {
    const k = this.nNeighborsFit;
    const lrd = this.lrd;
    return indices.map((nb, i) => {
      let s = 0;
      for (let j = 0; j < k; j++) s += lrd[nb[j]] / lrdX[i];
      return s / k;
    });
  }

  private localReachabilityDensity(distances: Matrix, indices: Matrix): Vector {
    const k = this.nNeighborsFit;
    const dFit = this.distancesFit;
    return distances.map((d, i) => {
      let s = 0;
      for (let j = 0; j < k; j++) s += Math.max(d[j], dFit[indices[i][j]][k - 1]);
      return 1.0 / (s / k + 1e-10);
    });
  }
}
