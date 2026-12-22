import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { RandomState } from '../utils/random';
import { percentile } from '../utils/stats';
import { averagePathLength, IsolationTree } from '../utils/tree';
import { checkParameter } from '../utils/validation';

export interface IForestOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of isolation trees in the ensemble.
   * @defaultValue 100
   */
  nEstimators?: number;
  /**
   * Number of samples drawn to grow each tree:
   * - `'auto'`: `min(256, nSamples)`;
   * - a number in `(0, 1]`: that fraction of the training samples
   *   (`floor(maxSamples * nSamples)`);
   * - an integer `> 1`: that many samples (capped at `nSamples`).
   * @defaultValue 'auto'
   */
  maxSamples?: 'auto' | number;
  /**
   * Number of features drawn (without replacement) for each tree:
   * a number in `(0, 1]` is a fraction of the features
   * (`max(1, floor(maxFeatures * nFeatures))`), an integer `> 1` is a count.
   * @defaultValue 1.0
   */
  maxFeatures?: number;
  /**
   * Draw the samples of each tree with replacement (bootstrap) instead of without.
   * @defaultValue false
   */
  bootstrap?: boolean;
}

/**
 * Isolation Forest (iForest) outlier detector.
 *
 * Builds an ensemble of random trees: each tree recursively splits a random
 * subsample on a random feature at a random threshold between the feature's
 * minimum and maximum. Anomalies are isolated in fewer splits, so the average
 * path length over the forest (normalised by `c(maxSamples)`, the average
 * path length of an unsuccessful binary-search-tree search) measures
 * normality. The score is `2^(-E[h(x)] / c(maxSamples))` shifted by
 * {@link offset} (higher = more abnormal).
 *
 * Port of `pyod.models.iforest.IForest`, which wraps scikit-learn's
 * `IsolationForest`; the trees port scikit-learn's `ExtraTreeRegressor`
 * (random splitter, one feature per split, depth limit
 * `ceil(log2(maxSamples))`, random regression targets), including its
 * float32 rounding of the input. The random streams differ from NumPy's, so
 * scores match PyOD statistically, not exactly. Note on sizes: JavaScript has
 * no int/float distinction, so `1` means "100%" (as PyOD's `1.0`).
 *
 * Reference: Liu, Ting & Zhou (2008), "Isolation forest", ICDM; Liu, Ting &
 * Zhou (2012), "Isolation-based anomaly detection", ACM TKDD.
 *
 * @example
 * ```ts
 * const det = new IForest({ nEstimators: 200, randomState: 42 }).fit(Xtrain);
 * det.decisionFunction(Xtest); // higher = more abnormal
 * det.predict(Xtest);          // 0 / 1 labels
 * ```
 */
export class IForest extends BaseDetector {
  readonly nEstimators: number;
  readonly maxSamples: 'auto' | number;
  readonly maxFeatures: number;
  readonly bootstrap: boolean;
  readonly randomState?: number;

  /** The fitted isolation trees. */
  estimators: IsolationTree[] = [];
  /** Feature indices used by each tree. */
  estimatorsFeatures: number[][] = [];
  /** Training-row indices drawn for each tree (with repeats when bootstrapping). */
  estimatorsSamples: number[][] = [];
  /** Actual number of samples drawn per tree. */
  maxSamplesFitted = 0;
  /** Actual number of features drawn per tree. */
  maxFeaturesFitted = 0;
  /**
   * scikit-learn's `offset_`: the `100 * contamination` percentile of the
   * training `score_samples`. PyOD's score is `-(score_samples - offset)`.
   */
  offset = NaN;

  private leafValues: Float64Array[] = [];

  constructor({
    nEstimators = 100,
    maxSamples = 'auto',
    maxFeatures = 1.0,
    bootstrap = false,
    randomState,
    ...rest
  }: IForestOptions = {}) {
    super(rest);
    checkCount(nEstimators, 'nEstimators');
    if (maxSamples !== 'auto') checkSize(maxSamples, 'maxSamples');
    checkSize(maxFeatures, 'maxFeatures');
    if (typeof bootstrap !== 'boolean') {
      throw new TypeError(`bootstrap must be a boolean, got ${String(bootstrap)}.`);
    }
    this.nEstimators = nEstimators;
    this.maxSamples = maxSamples;
    this.maxFeatures = maxFeatures;
    this.bootstrap = bootstrap;
    this.randomState = randomState;
  }

  /**
   * Mean impurity-based feature importances over the trees with more than one
   * node, normalised to sum to 1 (all zeros if every tree is a single leaf).
   * As in scikit-learn, the impurity is measured on the random regression
   * targets the trees are grown on.
   */
  get featureImportances(): number[] {
    this.checkFitted();
    const d = this.nFeatures;
    const acc = new Array<number>(d).fill(0);
    let count = 0;
    this.estimators.forEach((tree, t) => {
      if (tree.nodeCount <= 1) return;
      // Trees see a subset of the columns; map their importances back.
      const feats = this.estimatorsFeatures[t];
      const local = tree.featureImportances(d);
      for (const j of feats) acc[j] += local[j];
      count++;
    });
    if (count === 0) return acc;
    let total = 0;
    for (let j = 0; j < d; j++) {
      acc[j] /= count;
      total += acc[j];
    }
    return acc.map((v) => v / total);
  }

  protected _fit(X: Matrix): Vector {
    const Xf = toFloat32(X);
    const n = Xf.length;
    const d = Xf[0].length;
    const rnd = new RandomState(this.randomState);
    const y = Array.from({ length: n }, () => rnd.random());

    let maxSamples: number;
    if (this.maxSamples === 'auto') maxSamples = Math.min(256, n);
    else if (this.maxSamples <= 1) maxSamples = Math.floor(this.maxSamples * n);
    else maxSamples = Math.min(this.maxSamples, n);
    if (maxSamples < 1) {
      throw new RangeError(
        `maxSamples=${String(this.maxSamples)} selects no sample out of ${n}; increase it.`,
      );
    }
    const maxFeatures =
      this.maxFeatures <= 1 ? Math.max(1, Math.floor(this.maxFeatures * d)) : this.maxFeatures;
    if (maxFeatures > d) {
      throw new RangeError(`maxFeatures (${maxFeatures}) must be <= nFeatures (${d}).`);
    }
    this.maxSamplesFitted = maxSamples;
    this.maxFeaturesFitted = maxFeatures;
    const maxDepth = Math.ceil(Math.log2(Math.max(maxSamples, 2)));

    this.estimators = [];
    this.estimatorsFeatures = [];
    this.estimatorsSamples = [];
    this.leafValues = [];
    for (let t = 0; t < this.nEstimators; t++) {
      const features = rnd.choice(d, maxFeatures, false);
      const samples = this.bootstrap
        ? rnd.choice(n, maxSamples, true)
        : rnd.choice(n, maxSamples, false);
      const tree = new IsolationTree().fit(Xf, {
        features,
        sampleIndices: samples,
        maxDepth,
        y,
        random: rnd,
      });
      // Path length of a leaf: its depth plus c(n) for the samples it still holds.
      const values = new Float64Array(tree.nodeCount);
      for (let k = 0; k < tree.nodeCount; k++) {
        values[k] = tree.depth[k] + averagePathLength(tree.nNodeSamples[k]);
      }
      this.estimators.push(tree);
      this.estimatorsFeatures.push(features);
      this.estimatorsSamples.push(samples);
      this.leafValues.push(values);
    }

    const scoreSamples = this.scoreSamples(Xf);
    this.offset = percentile(scoreSamples, 100 * this.contamination);
    return scoreSamples.map((s) => this.offset - s);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.scoreSamples(toFloat32(X)).map((s) => this.offset - s);
  }

  /** scikit-learn's `score_samples`: `-2^(-E[h(x)] / c(maxSamples))` (lower = more abnormal). */
  private scoreSamples(X: Matrix): Vector {
    const denom = this.estimators.length * averagePathLength(this.maxSamplesFitted);
    return X.map((x) => {
      let depth = 0;
      for (let t = 0; t < this.estimators.length; t++) {
        depth += this.leafValues[t][this.estimators[t].apply(x)];
      }
      return -Math.pow(2, -(denom !== 0 ? depth / denom : 1));
    });
  }
}

/** scikit-learn fits and scores isolation trees on float32 data. */
function toFloat32(X: Matrix): Matrix {
  return X.map((row) => row.map(Math.fround));
}

function checkCount(v: number, name: string): void {
  if (!Number.isInteger(v) || v < 1) {
    throw new RangeError(`${name} must be a positive integer, got ${v}.`);
  }
}

/** A size is a fraction in `(0, 1]` or an integer count `> 1`. */
function checkSize(v: number, name: string): void {
  if (typeof v !== 'number' || Number.isNaN(v)) {
    throw new TypeError(`${name} must be a number, got ${String(v)}.`);
  }
  if (v <= 1) checkParameter(v, name, 0, 1, { includeLo: false });
  else if (!Number.isInteger(v)) {
    throw new RangeError(`${name} must be a fraction in (0, 1] or an integer > 1, got ${v}.`);
  }
}
