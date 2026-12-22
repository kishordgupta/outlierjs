import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { ecdfTails, pairwiseSum } from '../utils/ecdf';

/** Options for {@link COPOD}. COPOD has no hyper-parameters besides `contamination`. */
export type COPODOptions = DetectorOptions;

/**
 * Copula-Based Outlier Detection (COPOD).
 *
 * COPOD models the joint distribution with an empirical copula: for every
 * feature it computes the left- and right-tail empirical CDF probabilities of
 * each sample plus a skewness-corrected tail, and the per-feature score is
 * `max(skewTail, (leftTail + rightTail) / 2)` in `-log` space. The sample
 * score is the sum over features. Parameter-free and deterministic.
 *
 * Scoring new data concatenates it with the training data and recomputes the
 * ECDFs on the union (exactly as PyOD does), so the score of a test sample
 * depends on the other samples in the same batch.
 *
 * Port of `pyod.models.copod.COPOD` (plotting / `explain_outlier` and `n_jobs` are omitted).
 *
 * Reference: Li, Z., Zhao, Y., Botta, N., Ionescu, C. & Hu, X. (2020).
 * COPOD: Copula-Based Outlier Detection. IEEE International Conference on
 * Data Mining (ICDM).
 *
 * @example
 * ```ts
 * const det = new COPOD({ contamination: 0.05 }).fit(Xtrain);
 * det.labels;                  // 0 / 1 training labels
 * det.decisionFunction(Xtest); // higher = more abnormal
 * ```
 */
export class COPOD extends BaseDetector {
  /**
   * Per-feature outlier scores of the training data, `[nSamples][nFeatures]`
   * (PyOD's `O` after `fit`). Row sums equal {@link decisionScores}.
   */
  featureScores: Matrix = [];
  private xTrain: Matrix = [];

  constructor(options: COPODOptions = {}) {
    super(options);
  }

  protected _fit(X: Matrix): Vector {
    this.xTrain = [];
    const { scores, O } = this.compute(X);
    this.featureScores = O;
    this.xTrain = X;
    return scores;
  }

  protected _decisionFunction(X: Matrix): Vector {
    const all = this.xTrain.concat(X);
    return this.compute(all).scores.slice(this.xTrain.length);
  }

  private compute(X: Matrix): { scores: Vector; O: Matrix } {
    const { uL, uR, uSkew } = ecdfTails(X);
    const n = X.length;
    const d = X[0].length;
    const scores = new Array<number>(n);
    const O: Matrix = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array<number>(d);
      for (let j = 0; j < d; j++) {
        const o = Math.max(uSkew[i][j], (uL[i][j] + uR[i][j]) / 2);
        row[j] = o;
      }
      O[i] = row;
      scores[i] = pairwiseSum(row);
    }
    return { scores, O };
  }
}
