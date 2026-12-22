import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { kurtosisScipy, skewScipy } from '../utils/ecdf';

/** Options for {@link QMCD}. QMCD has no hyper-parameters besides `contamination`. */
export type QMCDOptions = DetectorOptions;

/**
 * Quasi-Monte Carlo Discrepancy (QMCD) outlier detector.
 *
 * Min-max scales the data to the unit hypercube and scores each sample by its
 * wrap-around L2 discrepancy with respect to the training samples, a
 * kernel-based measure of how much the sample departs from a uniform filling
 * of the space. If the training scores are left-skewed (or right-skewed with
 * negative kurtosis) they are flipped so that higher always means more abnormal.
 *
 * Port of `pyod.models.qmcd.QMCD`. PyOD compiles the discrepancy with
 * `numba` (`fastmath`, parallel reduction), so scores agree to floating-point
 * rounding rather than bit for bit.
 *
 * Reference: Fang, K.-T. & Ma, C.-X. (2001). Wrap-around L2-discrepancy of
 * random sampling, Latin hypercube and uniform designs. Journal of Complexity,
 * 17(4), 608-624.
 *
 * @example
 * ```ts
 * const det = new QMCD().fit(Xtrain);
 * det.decisionFunction(Xtest); // higher = more abnormal
 * ```
 */
export class QMCD extends BaseDetector {
  /** Whether the training scores were flipped (`max + min - score`). Set by `fit`. */
  isFlipped = false;
  /** Per-feature scale of the min-max scaler (scikit-learn `scale_`). */
  scalerScale: Vector = [];
  /** Per-feature offset of the min-max scaler (scikit-learn `min_`). */
  scalerMin: Vector = [];
  private fittedData: Matrix = [];

  constructor(options: QMCDOptions = {}) {
    super(options);
  }

  protected _fit(X: Matrix): Vector {
    this.fitScaler(X);
    const Xn = this.scale(X);
    this.fittedData = Xn;
    let scores = wrapAroundDiscrepancy(Xn, Xn);
    this.isFlipped = false;
    const sk = skewScipy(scores);
    const ku = kurtosisScipy(scores);
    if (sk < 0 || (sk >= 0 && ku < 0)) {
      const [lo, hi] = minMax(scores);
      scores = scores.map((s) => hi + lo - s);
      this.isFlipped = true;
    }
    return scores;
  }

  protected _decisionFunction(X: Matrix): Vector {
    let scores = wrapAroundDiscrepancy(this.fittedData, this.scale(X));
    if (this.isFlipped) {
      const [lo, hi] = minMax(this.decisionScores);
      scores = scores.map((s) => hi + lo - s);
    }
    return scores;
  }

  /** scikit-learn `MinMaxScaler().fit(X)` with its exact arithmetic. */
  private fitScaler(X: Matrix): void {
    const d = X[0].length;
    this.scalerScale = new Array<number>(d);
    this.scalerMin = new Array<number>(d);
    for (let j = 0; j < d; j++) {
      let lo = Infinity;
      let hi = -Infinity;
      for (const row of X) {
        if (row[j] < lo) lo = row[j];
        if (row[j] > hi) hi = row[j];
      }
      let range = hi - lo;
      if (range < 10 * Number.EPSILON) range = 1;
      const scale = 1 / range;
      this.scalerScale[j] = scale;
      this.scalerMin[j] = 0 - lo * scale;
    }
  }

  private scale(X: Matrix): Matrix {
    const { scalerScale: s, scalerMin: m } = this;
    return X.map((row) => row.map((v, j) => v * s[j] + m[j]));
  }
}

function wrapAroundDiscrepancy(data: Matrix, check: Matrix): Vector {
  const n = data.length;
  const d = data[0].length;
  const base = -((4 / 3) ** d);
  const inv = 1 / n ** 2;
  return check.map((c) => {
    let dc = 0;
    for (let j = 0; j < n; j++) {
      const r = data[j];
      let prod = 1;
      for (let k = 0; k < d; k++) {
        const x = Math.abs(c[k] - r[k]);
        prod *= 3 / 2 - x + x * x;
      }
      dc += prod;
    }
    return base + inv * dc;
  });
}

function minMax(v: Vector): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const x of v) {
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
}
