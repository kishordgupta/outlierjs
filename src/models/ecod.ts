import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { ecdfTails, pairwiseSum } from '../utils/ecdf';

/** Options for {@link ECOD}. ECOD has no hyper-parameters besides `contamination`. */
export type ECODOptions = DetectorOptions;

/**
 * Unsupervised Outlier Detection Using Empirical Cumulative Distribution
 * Functions (ECOD).
 *
 * For every feature ECOD estimates the left- and right-tail probabilities of
 * each sample with the empirical CDF, picks the tail suggested by the
 * feature's skewness, and sums `-log(tail probability)` over features.
 * Parameter-free and deterministic.
 *
 * Scoring new data concatenates it with the training data and recomputes the
 * ECDFs on the union (exactly as PyOD does), so the score of a test sample
 * depends on the other samples in the same batch.
 *
 * Port of `pyod.models.ecod.ECOD` (plotting / `explain_outlier` and `n_jobs` are omitted).
 *
 * Reference: Li, Z., Zhao, Y., Hu, X., Botta, N., Ionescu, C. & Chen, G. H.
 * (2022). ECOD: Unsupervised Outlier Detection Using Empirical Cumulative
 * Distribution Functions. IEEE Transactions on Knowledge and Data Engineering.
 *
 * @example
 * ```ts
 * const det = new ECOD({ contamination: 0.05 }).fit(Xtrain);
 * det.labels;                  // 0 / 1 training labels
 * det.decisionFunction(Xtest); // higher = more abnormal
 * ```
 */
export class ECOD extends BaseDetector {
  /**
   * Per-feature outlier scores of the training data, `[nSamples][nFeatures]`
   * (PyOD's `O` after `fit`). Row sums equal {@link decisionScores}.
   */
  featureScores: Matrix = [];
  private xTrain: Matrix = [];

  constructor(options: ECODOptions = {}) {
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
        const o = Math.max(uSkew[i][j], Math.max(uL[i][j], uR[i][j]));
        row[j] = o;
      }
      O[i] = row;
      scores[i] = pairwiseSum(row);
    }
    return { scores, O };
  }
}
