import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { getDistance } from '../utils/distance';
import { checkParameter } from '../utils/validation';

export interface SOSOptions extends DetectorOptions {
  /**
   * Perplexity of the affinity distributions, roughly the effective number of
   * neighbours each sample considers. Must be positive (typically `< nSamples`).
   * @defaultValue 4.5
   */
  perplexity?: number;
  /**
   * Dissimilarity: `'euclidean'`, any other metric name or a custom function,
   * or `'none'` when `X` already is a square dissimilarity matrix.
   * @defaultValue 'euclidean'
   */
  metric?: Metric | DistanceFn | 'none';
  /**
   * Tolerance of the binary search for the precision that matches the perplexity.
   * @defaultValue 1e-5
   */
  eps?: number;
}

/**
 * Stochastic Outlier Selection (SOS).
 *
 * Builds an affinity matrix whose rows have a fixed perplexity (as in t-SNE),
 * turns it into binding probabilities, and scores each sample by the
 * probability that no other sample binds to it.
 *
 * Port of `pyod.models.sos.SOS`, including PyOD's Euclidean distance formula
 * (`sqrt(|x|^2 + |y|^2 - 2 x.y)`) and its safeguards in the perplexity search.
 * As in PyOD, {@link decisionFunction} scores a new batch on its own (affinities
 * are computed within the batch, not against the training data).
 *
 * Reference: Janssens, Huszár, Postma & van den Herik (2012), "Stochastic
 * outlier selection", Technical report TiCC TR 2012-001.
 *
 * @example
 * ```ts
 * const sos = new SOS({ perplexity: 4.5 }).fit(X);
 * sos.decisionScores; // outlier probabilities in [0, 1]
 * ```
 */
export class SOS extends BaseDetector {
  readonly perplexity: number;
  readonly metric: Metric | DistanceFn | 'none';
  readonly eps: number;

  constructor({ perplexity = 4.5, metric = 'euclidean', eps = 1e-5, ...rest }: SOSOptions = {}) {
    super(rest);
    checkParameter(perplexity, 'perplexity', 0, Infinity, { includeLo: false });
    checkParameter(eps, 'eps', 0, Infinity, { includeLo: false });
    if (typeof metric === 'string' && metric.toLowerCase() !== 'none') {
      getDistance(metric.toLowerCase() as Metric); // throws on unknown names
    }
    this.perplexity = perplexity;
    this.metric = metric;
    this.eps = eps;
  }

  protected _fit(X: Matrix): Vector {
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    return this.b2o(this.d2a(this.x2d(X)));
  }

  private x2d(X: Matrix): Matrix {
    const n = X.length;
    const d = X[0].length;
    const metric = typeof this.metric === 'string' ? this.metric.toLowerCase() : this.metric;
    if (metric === 'none') {
      if (n !== d) {
        throw new RangeError(
          "With metric 'none' the data set must be a square dissimilarity matrix.",
        );
      }
      return X;
    }
    const D: Matrix = new Array(n);
    if (metric === 'euclidean') {
      const sumX = X.map((r) => {
        let s = 0;
        for (let j = 0; j < d; j++) s += r[j] * r[j];
        return s;
      });
      for (let i = 0; i < n; i++) {
        const row = new Array<number>(n);
        for (let j = 0; j < n; j++) {
          let dot = 0;
          for (let q = 0; q < d; q++) dot += X[i][q] * X[j][q];
          row[j] = Math.sqrt(Math.abs(-2 * dot + sumX[i] + sumX[j]));
        }
        D[i] = row;
      }
      return D;
    }
    const dist = getDistance(metric as Metric | DistanceFn);
    for (let i = 0; i < n; i++) D[i] = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const v = dist(X[i], X[j]);
        D[i][j] = v;
        D[j][i] = v;
      }
    }
    return D;
  }

  /** Affinity matrix with per-row perplexity `this.perplexity`. */
  private d2a(D: Matrix): Matrix {
    const n = D.length;
    const logU = Math.log(this.perplexity);
    const A: Matrix = new Array(n);
    const Di = new Float64Array(n - 1);
    for (let i = 0; i < n; i++) {
      for (let j = 0, q = 0; j < n; j++) if (j !== i) Di[q++] = D[i][j];
      let beta = 1;
      let betamin = -Infinity;
      let betamax = Infinity;
      let { H, P: thisA } = perplexity(Di, beta);
      let Hdiff = H - logU;
      let tries = 0;
      let lastFinite: Float64Array | null = null;
      while ((Number.isNaN(Hdiff) || Math.abs(Hdiff) > this.eps) && tries < 5000) {
        if (!Number.isNaN(Hdiff)) lastFinite = thisA;
        if (Number.isNaN(Hdiff)) {
          beta = beta / 10.0;
        } else if (Hdiff > 0) {
          betamin = beta;
          if (betamax === Infinity || betamax === -Infinity) {
            if (beta > Number.MAX_VALUE / 2) break;
            beta = beta * 2.0;
          } else {
            beta = (beta + betamax) / 2.0;
          }
        } else {
          betamax = beta;
          if (betamin === Infinity || betamin === -Infinity) beta = beta / 2.0;
          else beta = (beta + betamin) / 2.0;
        }
        ({ H, P: thisA } = perplexity(Di, beta));
        Hdiff = H - logU;
        tries++;
      }
      let finite = true;
      let total = 0;
      for (const v of thisA) {
        if (!Number.isFinite(v)) finite = false;
        total += v;
      }
      if (!finite || total <= 0) {
        if (lastFinite !== null) {
          thisA = lastFinite;
        } else if (Di.length > 0) {
          let mn = Infinity;
          for (const v of Di) if (v < mn) mn = v;
          thisA = Di.map((v) => (v === mn ? 1 : 0));
        }
      }
      const row = new Array<number>(n).fill(0);
      for (let j = 0, q = 0; j < n; j++) if (j !== i) row[j] = thisA[q++];
      A[i] = row;
    }
    return A;
  }

  /** Normalise rows into binding probabilities and return `prod_i (1 - B[i][j])`. */
  private b2o(A: Matrix): Vector {
    const n = A.length;
    const O = new Array<number>(n).fill(1);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0; j < n; j++) s += A[i][j];
      for (let j = 0; j < n; j++) O[j] *= 1 - A[i][j] / s;
    }
    return O;
  }
}

/** Entropy `H` and unnormalised affinities `exp(-D * beta)` (PyOD `_get_perplexity`). */
function perplexity(D: Float64Array, beta: number): { H: number; P: Float64Array } {
  const P = new Float64Array(D.length);
  let sumP = 0;
  let sumDP = 0;
  for (let j = 0; j < D.length; j++) {
    P[j] = Math.exp(-D[j] * beta);
    sumP += P[j];
    sumDP += D[j] * P[j];
  }
  return { H: Math.log(sumP) + (beta * sumDP) / sumP, P };
}
