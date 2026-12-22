import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { getDistance } from '../utils/distance';
import { RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';

export interface SamplingOptions extends DetectorOptions, RandomOptions {
  /**
   * Size of the random reference subset: a number in `(0, 1]` is a fraction
   * of the training samples (`floor(subsetSize * nSamples)`), an integer
   * `> 1` is a count (at most `nSamples`).
   * @defaultValue 20
   */
  subsetSize?: number;
  /**
   * Distance metric: a metric name or a custom `(a, b) => number` function.
   * @defaultValue 'minkowski'
   */
  metric?: Metric | DistanceFn;
  /**
   * Extra metric parameters; only `p` (the Minkowski power) is used.
   * @defaultValue `{ p: 2 }`
   */
  metricParams?: { p?: number };
}

/**
 * Outlier detection by random sampling.
 *
 * Draws a random subset of the training data once; the outlier score of a
 * sample is its distance to the nearest point of that subset. Training points
 * that belong to the subset therefore score 0.
 *
 * Port of `pyod.models.sampling.Sampling`. The subset is drawn with
 * outlierjs's own random generator, so scores match PyOD statistically rather
 * than exactly. Note on sizes: JavaScript has no int/float distinction, so
 * `subsetSize: 1` means "all samples" (PyOD's `1.0`), not one sample.
 *
 * Reference: Sugiyama & Borgwardt (2013), "Rapid distance-based outlier
 * detection via sampling", NIPS.
 *
 * @example
 * ```ts
 * const det = new Sampling({ subsetSize: 0.1, randomState: 1 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class Sampling extends BaseDetector {
  readonly subsetSize: number;
  readonly metric: Metric | DistanceFn;
  readonly metricParams?: { p?: number };
  readonly randomState?: number;

  /** The random reference subset (rows of the training data). */
  subset: Matrix = [];
  private readonly dist: DistanceFn;

  constructor({
    subsetSize = 20,
    metric = 'minkowski',
    metricParams,
    randomState,
    ...rest
  }: SamplingOptions = {}) {
    super(rest);
    if (typeof subsetSize !== 'number' || Number.isNaN(subsetSize)) {
      throw new TypeError(`subsetSize must be a number, got ${String(subsetSize)}.`);
    }
    if (subsetSize <= 1) checkParameter(subsetSize, 'subsetSize', 0, 1, { includeLo: false });
    else if (!Number.isInteger(subsetSize)) {
      throw new RangeError(
        `subsetSize must be a fraction in (0, 1] or an integer > 1, got ${subsetSize}.`,
      );
    }
    const p = metricParams?.p ?? 2;
    if (metric === 'minkowski') checkParameter(p, 'metricParams.p', 1, Infinity);
    this.dist = getDistance(metric, p);
    this.subsetSize = subsetSize;
    this.metric = metric;
    this.metricParams = metricParams;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    let size: number;
    if (this.subsetSize <= 1) size = Math.floor(this.subsetSize * n);
    else if (this.subsetSize > n) {
      throw new RangeError(`subsetSize=${this.subsetSize} must be between 0 and nSamples=${n}.`);
    } else size = this.subsetSize;
    if (size < 1) {
      throw new RangeError(`subsetSize=${this.subsetSize} selects no sample out of ${n}.`);
    }
    const rnd = new RandomState(this.randomState);
    this.subset = rnd.choice(n, size, false).map((i) => X[i].slice());
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    return X.map((x) => {
      let best = Infinity;
      for (const s of this.subset) {
        const d = this.dist(x, s);
        if (d < best) best = d;
      }
      return best;
    });
  }
}
