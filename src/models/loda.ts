import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { getOptimalNBins, histogram, pairwiseSum, searchSorted } from '../utils/ecdf';
import { checkRandomState, type RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';

export interface LODAOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of histogram bins per random projection (integer `>= 1`), or
   * `'auto'` to choose it per projection with the Birgé-Rozenblac method.
   * @defaultValue 10
   */
  nBins?: number | 'auto';
  /**
   * Number of sparse random projections (one-dimensional histograms).
   * @defaultValue 100
   */
  nRandomCuts?: number;
}

/**
 * Lightweight On-line Detector of Anomalies (LODA).
 *
 * Projects the data onto `nRandomCuts` sparse random directions (Gaussian
 * weights, with all but `floor(sqrt(d))` coordinates zeroed), builds an
 * equal-width histogram of each projection and scores a sample by the average
 * negative log-probability of its bins.
 *
 * Port of `pyod.models.loda.LODA`. Like PyOD, the per-projection weight is
 * `1 / nRandomCuts` and the sum is divided by `nRandomCuts` once more, so
 * scores are `mean(-log p) / nRandomCuts`. Random projections come from
 * outlierjs's own generator, so scores differ from PyOD's for the same seed;
 * given the same projections they are identical.
 *
 * Reference: Pevný, T. (2016). Loda: Lightweight on-line detector of
 * anomalies. Machine Learning, 102(2), 275-304.
 *
 * @example
 * ```ts
 * const det = new LODA({ nRandomCuts: 200, randomState: 42 }).fit(Xtrain);
 * det.decisionFunction(Xtest); // higher = more abnormal
 * ```
 */
export class LODA extends BaseDetector {
  /** Bins per projection, or `'auto'`. */
  readonly nBins: number | 'auto';
  /** Number of random projections. */
  readonly nRandomCuts: number;
  /** Seed of the random generator. */
  readonly randomState?: number;
  /** Weight of each projection (`1 / nRandomCuts`). */
  readonly weights: Vector;
  /** Projection vectors, `[nRandomCuts][nFeatures]`. Set by `fit`. */
  projections: Matrix = [];
  /** Normalised bin probabilities of each projection's histogram. Set by `fit`. */
  histograms: Matrix = [];
  /** Bin edges of each projection's histogram. Set by `fit`. */
  limits: Matrix = [];
  /** Bins used per projection (meaningful when `nBins` is `'auto'`). Set by `fit`. */
  nBinsPerCut: Vector = [];

  constructor({ nBins = 10, nRandomCuts = 100, randomState, ...rest }: LODAOptions = {}) {
    super(rest);
    if (nBins !== 'auto') {
      if (typeof nBins !== 'number' || !Number.isInteger(nBins)) {
        throw new TypeError(`nBins must be an integer or 'auto', got ${String(nBins)}.`);
      }
      checkParameter(nBins, 'nBins', 1, Infinity);
    }
    if (!Number.isInteger(nRandomCuts)) {
      throw new TypeError(`nRandomCuts must be an integer, got ${String(nRandomCuts)}.`);
    }
    checkParameter(nRandomCuts, 'nRandomCuts', 1, Infinity);
    this.nBins = nBins;
    this.nRandomCuts = nRandomCuts;
    this.randomState = randomState;
    this.weights = new Array<number>(nRandomCuts).fill(1 / nRandomCuts);
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    const rng = checkRandomState(this.randomState);
    this.projections = this.generateProjections(d, rng);
    this.histograms = [];
    this.limits = [];
    this.nBinsPerCut = [];
    const projected = new Array<number>(n);
    for (let c = 0; c < this.nRandomCuts; c++) {
      project(X, this.projections[c], projected);
      const bins = this.nBins === 'auto' ? getOptimalNBins(projected) : this.nBins;
      const { hist, edges } = histogram(projected, bins);
      for (let b = 0; b < bins; b++) hist[b] += 1e-12;
      const total = pairwiseSum(hist);
      for (let b = 0; b < bins; b++) hist[b] /= total;
      this.histograms.push(hist);
      this.limits.push(edges);
      this.nBinsPerCut.push(bins);
    }
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  /**
   * Draw the sparse projection matrix, consuming the generator in PyOD's
   * order: a `nRandomCuts x d` standard-normal matrix, then one permutation per
   * projection whose first `d - floor(sqrt(d))` indices are zeroed.
   */
  protected generateProjections(d: number, rng: RandomState): Matrix {
    const nZero = d - Math.trunc(Math.sqrt(d));
    const P: Matrix = [];
    for (let c = 0; c < this.nRandomCuts; c++) P.push(rng.normals(d));
    for (let c = 0; c < this.nRandomCuts; c++) {
      const perm = rng.permutation(d);
      for (let k = 0; k < nZero; k++) P[c][perm[k]] = 0;
    }
    return P;
  }

  private score(X: Matrix): Vector {
    const n = X.length;
    const out = new Array<number>(n).fill(0);
    const projected = new Array<number>(n);
    for (let c = 0; c < this.nRandomCuts; c++) {
      project(X, this.projections[c], projected);
      const hist = this.histograms[c];
      const edges = this.limits[c];
      // np.searchsorted(limits[1:-1], x, side='right') on the inner edges
      const inner = edges.slice(1, -1);
      const w = this.weights[c];
      for (let i = 0; i < n; i++) {
        out[i] += -w * Math.log(hist[searchSorted(inner, projected[i], 'right')]);
      }
    }
    for (let i = 0; i < n; i++) out[i] /= this.nRandomCuts;
    return out;
  }
}

function project(X: Matrix, w: Vector, out: Vector): void {
  const d = w.length;
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    let s = 0;
    for (let j = 0; j < d; j++) s += w[j] * row[j];
    out[i] = s;
  }
}
