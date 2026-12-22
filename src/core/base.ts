import type { Matrix, MatrixLike, ProbaMethod, Vector, DetectorOptions } from './types';
import { checkArray, checkParameter, NotFittedError } from '../utils/validation';
import { mean, percentile, std, erf } from '../utils/stats';

/**
 * Base class for every outlier detector, mirroring PyOD's `BaseDetector`.
 *
 * Convention: **higher scores mean more abnormal**.
 *
 * Subclasses implement {@link _fit} (which must return the training scores) and
 * {@link _decisionFunction}. The base class validates input, derives
 * {@link threshold} and {@link labels} from `contamination`, and provides
 * {@link predict}, {@link predictProba} and {@link predictConfidence}.
 *
 * @example
 * ```ts
 * const det = new ECOD({ contamination: 0.05 }).fit(Xtrain);
 * det.labels;                 // 0 = inlier, 1 = outlier (training data)
 * det.decisionFunction(Xtest); // raw outlier scores
 * det.predict(Xtest);          // 0 / 1 labels
 * ```
 */
export abstract class BaseDetector {
  /** Expected proportion of outliers in the training data. */
  readonly contamination: number;

  /** Outlier scores of the training data (higher is more abnormal). Set by {@link fit}. */
  decisionScores: Vector = [];
  /** Score above which a sample is labelled an outlier. Set by {@link fit}. */
  threshold = NaN;
  /** Binary labels of the training data (0 inlier, 1 outlier). Set by {@link fit}. */
  labels: Vector = [];

  /** Number of features seen during {@link fit}. */
  nFeatures = 0;

  private fitted = false;
  private scoreMean = 0;
  private scoreStd = 1;

  constructor({ contamination = 0.1 }: DetectorOptions = {}) {
    checkParameter(contamination, 'contamination', 0, 0.5, { includeLo: false });
    this.contamination = contamination;
  }

  /** Human-readable detector name (defaults to the class name). */
  get name(): string {
    return this.constructor.name;
  }

  /**
   * Fit the detector on unlabelled training data.
   * @param X - Training samples, shape `[nSamples, nFeatures]`.
   * @param y - Ignored by unsupervised detectors; kept for API compatibility.
   */
  fit(X: MatrixLike, y?: ArrayLike<number>): this {
    const Xc = checkArray(X);
    this.nFeatures = Xc[0].length;
    const scores = this._fit(Xc, y);
    this.processDecisionScores(scores);
    return this;
  }

  /**
   * Raw outlier scores for `X` using the fitted detector (higher is more abnormal).
   */
  decisionFunction(X: MatrixLike): Vector {
    this.checkFitted();
    const Xc = checkArray(X);
    if (Xc[0].length !== this.nFeatures) {
      throw new RangeError(
        `X has ${Xc[0].length} features; the detector was fitted with ${this.nFeatures}.`,
      );
    }
    return this._decisionFunction(Xc);
  }

  /** Binary labels for `X`: 1 if the score exceeds {@link threshold}, else 0. */
  predict(X: MatrixLike): Vector {
    return this.decisionFunction(X).map((s) => (s > this.threshold ? 1 : 0));
  }

  /** Fit on `X` and return the training labels. */
  fitPredict(X: MatrixLike, y?: ArrayLike<number>): Vector {
    return this.fit(X, y).labels;
  }

  /**
   * Probability of each sample being an inlier / outlier: `[[pInlier, pOutlier], ...]`.
   * @param method - `'linear'` min-max scales the scores by the training range;
   *   `'unify'` uses the Gaussian scaling of Kriegel et al. (2011).
   */
  predictProba(X: MatrixLike, method: ProbaMethod = 'linear'): Matrix {
    const test = this.decisionFunction(X);
    const train = this.decisionScores;
    let p: Vector;
    if (method === 'linear') {
      let lo = Infinity;
      let hi = -Infinity;
      for (const s of train) {
        if (s < lo) lo = s;
        if (s > hi) hi = s;
      }
      const r = hi - lo === 0 ? 1 : hi - lo;
      p = test.map((s) => Math.min(1, Math.max(0, (s - lo) / r)));
    } else if (method === 'unify') {
      p = test.map((s) => {
        const c = s - this.scoreMean;
        const z =
          this.scoreStd > 0
            ? c / (this.scoreStd * Math.SQRT2)
            : c > 0
              ? Infinity
              : c < 0
                ? -Infinity
                : 0;
        return Math.min(1, Math.max(0, erf(z)));
      });
    } else {
      throw new RangeError(`Unknown method '${String(method)}'; use 'linear' or 'unify'.`);
    }
    return p.map((q) => [1 - q, q]);
  }

  /**
   * Confidence of each prediction in `[0, 1]`, following Perini et al. (2020),
   * "Quantifying the confidence of anomaly detectors in their example-wise predictions".
   */
  predictConfidence(X: MatrixLike): Vector {
    const test = this.decisionFunction(X);
    const train = this.decisionScores;
    const n = train.length;
    const sortedTrain = [...train].sort((a, b) => a - b);
    const k = n - Math.floor(n * this.contamination);
    return test.map((s) => {
      // Bayesian estimate of P(score_train <= s), i.e. (count + 1) / (n + 2)
      let lo = 0;
      let hi = n;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (sortedTrain[mid] <= s) lo = mid + 1;
        else hi = mid;
      }
      const pr = (lo + 1) / (n + 2);
      const conf = 1 - binomCdf(k, n, pr);
      const label = s > this.threshold ? 1 : 0;
      return label === 1 ? conf : 1 - conf;
    });
  }

  /** Throws {@link NotFittedError} unless {@link fit} has been called. */
  protected checkFitted(): void {
    if (!this.fitted) throw new NotFittedError(this.name);
  }

  /** Set {@link decisionScores}, {@link threshold} and {@link labels} from training scores. */
  protected processDecisionScores(scores: Vector): void {
    this.decisionScores = scores;
    this.threshold = percentile(scores, 100 * (1 - this.contamination));
    this.labels = scores.map((s) => (s > this.threshold ? 1 : 0));
    this.scoreMean = mean(scores);
    this.scoreStd = std(scores);
    this.fitted = true;
  }

  /** Fit on validated data and return the outlier scores of the training samples. */
  protected abstract _fit(X: Matrix, y?: ArrayLike<number>): Vector;

  /** Score validated data with the fitted model. */
  protected abstract _decisionFunction(X: Matrix): Vector;
}

/** Binomial CDF `P(K <= k)` for `K ~ Bin(n, p)`, computed in log space. */
function binomCdf(k: number, n: number, p: number): number {
  if (k < 0) return 0;
  if (k >= n) return 1;
  if (p <= 0) return 1;
  if (p >= 1) return 0;
  const lp = Math.log(p);
  const lq = Math.log1p(-p);
  let logC = 0; // log C(n, 0)
  let total = 0;
  for (let i = 0; i <= k; i++) {
    if (i > 0) logC += Math.log((n - i + 1) / i);
    total += Math.exp(logC + i * lp + (n - i) * lq);
  }
  return Math.min(1, total);
}
