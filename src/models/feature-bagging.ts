import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { takeColumns } from '../utils/array';
import { RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';
import { LOF } from './lof';

/** How {@link FeatureBagging} combines the scores of its base detectors. */
export type FeatureBaggingCombination = 'average' | 'max';

/**
 * Factory for a fresh, unfitted base detector. It receives an integer seed
 * drawn for that ensemble member, which random detectors can use as their
 * `randomState` (PyOD sets `random_state` on each clone the same way).
 */
export type DetectorFactory = (randomState: number) => BaseDetector;

export interface FeatureBaggingOptions extends DetectorOptions, RandomOptions {
  /**
   * Factory creating each base detector, e.g. `() => new KNN({ nNeighbors: 10 })`.
   * @defaultValue `() => new LOF()`
   */
  baseEstimator?: DetectorFactory;
  /**
   * Number of base detectors in the ensemble.
   * @defaultValue 10
   */
  nEstimators?: number;
  /**
   * Upper bound on the number of features given to each base detector: a
   * fraction of the features when `<= 1`, otherwise an absolute count. Each
   * detector gets a random number of features in `[floor(d / 2), maxFeatures]`.
   * @defaultValue 1
   */
  maxFeatures?: number;
  /**
   * Draw the features of each detector with replacement.
   * @defaultValue false
   */
  bootstrapFeatures?: boolean;
  /**
   * `'average'` takes the mean of the base scores, `'max'` the maximum.
   * @defaultValue 'average'
   */
  combination?: FeatureBaggingCombination;
}

const MAX_INT = 2147483647; // np.iinfo(np.int32).max

/**
 * Feature Bagging.
 *
 * Fits several base detectors (LOF by default), each on a random subset of
 * the features, and combines their scores by averaging or taking the maximum.
 * Scores of the base detectors are combined without normalisation, as in PyOD.
 *
 * Port of `pyod.models.feature_bagging.FeatureBagging`. The random number
 * generator differs from NumPy's, so the feature subsets (and the scores)
 * differ from PyOD's for the same seed; the procedure is the same. Python-only
 * options (`n_jobs`, `verbose`, `check_estimator`, `estimator_params`) are
 * omitted: configure the base detector inside the factory instead.
 *
 * Reference: Lazarevic & Kumar (2005), "Feature bagging for outlier
 * detection", KDD.
 *
 * @example
 * ```ts
 * const fb = new FeatureBagging({
 *   baseEstimator: () => new KNN({ nNeighbors: 10 }),
 *   nEstimators: 20,
 *   randomState: 42,
 * }).fit(Xtrain);
 * fb.decisionFunction(Xtest);
 * ```
 */
export class FeatureBagging extends BaseDetector {
  readonly baseEstimator: DetectorFactory;
  readonly nEstimators: number;
  readonly maxFeatures: number;
  readonly bootstrapFeatures: boolean;
  readonly combination: FeatureBaggingCombination;
  readonly randomState: number | undefined;
  /** Fitted base detectors. */
  estimators: BaseDetector[] = [];
  /** Feature indices used by each base detector. */
  estimatorsFeatures: number[][] = [];
  /** Smallest number of features drawn: `floor(nFeatures / 2)`. */
  minFeatures = 0;
  /** Largest number of features drawn. */
  maxFeaturesFit = 0;

  constructor({
    baseEstimator = () => new LOF(),
    nEstimators = 10,
    maxFeatures = 1.0,
    bootstrapFeatures = false,
    combination = 'average',
    randomState,
    ...rest
  }: FeatureBaggingOptions = {}) {
    super(rest);
    if (typeof baseEstimator !== 'function') {
      throw new TypeError('baseEstimator must be a function returning a new detector.');
    }
    if (!Number.isInteger(nEstimators)) {
      throw new TypeError(`nEstimators must be an integer, got ${String(nEstimators)}.`);
    }
    if (nEstimators <= 0) {
      throw new RangeError(`nEstimators must be greater than zero, got ${nEstimators}.`);
    }
    checkParameter(maxFeatures, 'maxFeatures', 0, Infinity, { includeLo: false });
    if (maxFeatures > 1 && !Number.isInteger(maxFeatures)) {
      throw new TypeError(
        `maxFeatures must be a fraction in (0, 1] or an integer count, got ${maxFeatures}.`,
      );
    }
    if (combination !== 'average' && combination !== 'max') {
      throw new RangeError(`combination must be 'average' or 'max', got '${String(combination)}'.`);
    }
    this.baseEstimator = baseEstimator;
    this.nEstimators = nEstimators;
    this.maxFeatures = maxFeatures;
    this.bootstrapFeatures = bootstrapFeatures;
    this.combination = combination;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const rng = new RandomState(this.randomState);
    const d = X[0].length;
    if (d < 2) throw new RangeError(`FeatureBagging needs at least 2 features, got ${d}.`);
    this.minFeatures = Math.trunc(0.5 * d);
    this.maxFeaturesFit =
      this.maxFeatures > 1 ? this.maxFeatures : Math.trunc(this.maxFeatures * d);
    checkParameter(this.maxFeaturesFit, 'maxFeatures (as a feature count)', this.minFeatures, d);

    const seeds = Array.from({ length: this.nEstimators }, () => rng.randint(MAX_INT));
    this.estimators = [];
    this.estimatorsFeatures = [];
    const all: Vector[] = [];
    for (let i = 0; i < this.nEstimators; i++) {
      const r = new RandomState(seeds[i]);
      const nf = r.randint(this.minFeatures, this.maxFeaturesFit + 1);
      const features = this.bootstrapFeatures
        ? Array.from({ length: nf }, () => r.randint(0, d))
        : r.choice(d, nf);
      const est = this.baseEstimator(r.randint(MAX_INT));
      if (!(est instanceof BaseDetector)) {
        throw new TypeError('baseEstimator must return a BaseDetector instance.');
      }
      est.fit(takeColumns(X, features));
      this.estimators.push(est);
      this.estimatorsFeatures.push(features);
      all.push(est.decisionScores);
    }
    return this.combine(all);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.combine(
      this.estimators.map((est, i) =>
        est.decisionFunction(takeColumns(X, this.estimatorsFeatures[i])),
      ),
    );
  }

  /** Combine per-estimator score vectors (`scores[e][i]`) into one vector. */
  private combine(scores: Vector[]): Vector {
    const n = scores[0].length;
    const m = scores.length;
    const out = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      if (this.combination === 'average') {
        let s = 0;
        for (let e = 0; e < m; e++) s += scores[e][i];
        out[i] = s / m;
      } else {
        let mx = -Infinity;
        for (let e = 0; e < m; e++) {
          const v = scores[e][i];
          if (v > mx || Number.isNaN(v)) mx = v;
          if (Number.isNaN(mx)) break;
        }
        out[i] = mx;
      }
    }
    return out;
  }
}
