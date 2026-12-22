import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { median } from '../utils/stats';

export interface MADOptions extends DetectorOptions {
  /**
   * Modified z-score above which a sample is labelled an outlier.
   * MAD uses this fixed cut-off instead of `contamination`.
   * @defaultValue 3.5
   */
  threshold?: number;
}

/**
 * Median Absolute Deviation (MAD) detector for **univariate** data.
 *
 * Scores are modified z-scores `0.6745 * |x - median| / MAD`
 * (Iglewicz & Hoaglin, 1993).
 *
 * Port of `pyod.models.mad.MAD`.
 */
export class MAD extends BaseDetector {
  private readonly zThreshold: number;
  /** Median of the training data. */
  median = NaN;
  /** Median absolute deviation of the training data. */
  medianDiff = NaN;

  constructor({ threshold = 3.5, ...rest }: MADOptions = {}) {
    super(rest);
    this.zThreshold = threshold;
  }

  protected _fit(X: Matrix): Vector {
    checkUnivariate(X);
    const obs = X.map((r) => r[0]);
    this.median = median(obs);
    this.medianDiff = median(obs.map((v) => Math.abs(v - this.median)));
    return this.score(obs);
  }

  protected _decisionFunction(X: Matrix): Vector {
    checkUnivariate(X);
    return this.score(X.map((r) => r[0]));
  }

  protected override processDecisionScores(scores: Vector): void {
    super.processDecisionScores(scores);
    this.threshold = this.zThreshold;
    this.labels = scores.map((s) => (s > this.zThreshold ? 1 : 0));
  }

  private score(obs: Vector): Vector {
    // PyOD divides by the raw MAD; a zero MAD gives Infinity / NaN there too.
    return obs.map((v) => (0.6745 * Math.abs(v - this.median)) / this.medianDiff);
  }
}

function checkUnivariate(X: Matrix): void {
  if (X[0].length !== 1) {
    throw new RangeError(`MAD only supports univariate data; got ${X[0].length} features.`);
  }
}
