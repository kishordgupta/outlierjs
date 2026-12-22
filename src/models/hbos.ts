import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { checkParameter } from '../utils/validation';
import { getOptimalNBins, histogram, searchSorted } from '../utils/ecdf';

export interface HBOSOptions extends DetectorOptions {
  /**
   * Number of histogram bins per feature (an integer `> 2`), or `'auto'` to
   * pick an optimal number per feature with the Birgé-Rozenblac method.
   * @defaultValue 10
   */
  nBins?: number | 'auto';
  /**
   * Regulariser added to the bin densities before taking `log2`, in `(0, 1)`.
   * @defaultValue 0.1
   */
  alpha?: number;
  /**
   * Flexibility for samples that fall outside the training range, in `(0, 1)`:
   * a sample within `tol * binWidth` of the outer edge gets the edge bin's
   * score; farther samples get the lowest-density score.
   * @defaultValue 0.5
   */
  tol?: number;
}

/**
 * Histogram-based Outlier Score (HBOS).
 *
 * Builds one equal-width histogram per feature (assuming feature
 * independence) and scores a sample by `-sum_j log2(density_j(x_j) + alpha)`.
 *
 * Port of `pyod.models.hbos.HBOS`.
 *
 * Reference: Goldstein, M. & Dengel, A. (2012). Histogram-based outlier score
 * (HBOS): A fast unsupervised anomaly detection algorithm. KI-2012 poster and
 * demo track. Automatic bins: Birgé, L. & Rozenholc, Y. (2006). How many bins
 * should be put in a regular histogram? ESAIM: Probability and Statistics.
 *
 * @example
 * ```ts
 * const det = new HBOS({ nBins: 'auto' }).fit(Xtrain);
 * det.decisionFunction(Xtest); // higher = more abnormal
 * ```
 */
export class HBOS extends BaseDetector {
  /** Number of bins (`'auto'` picks one per feature). */
  readonly nBins: number | 'auto';
  /** Density regulariser. */
  readonly alpha: number;
  /** Out-of-range tolerance. */
  readonly tol: number;
  /** Histogram densities per feature: `hist[j]` has one entry per bin of feature `j`. */
  hist: Matrix = [];
  /** Bin edges per feature: `binEdges[j]` has `hist[j].length + 1` entries. */
  binEdges: Matrix = [];

  constructor({ nBins = 10, alpha = 0.1, tol = 0.5, ...rest }: HBOSOptions = {}) {
    super(rest);
    if (nBins !== 'auto') {
      if (typeof nBins !== 'number' || !Number.isInteger(nBins)) {
        throw new TypeError(`nBins must be an integer > 2 or 'auto', got ${String(nBins)}.`);
      }
      // PyOD's check_parameter bounds are exclusive: n_bins in (2, inf).
      checkParameter(nBins, 'nBins', 2, Infinity, { includeLo: false });
    }
    checkParameter(alpha, 'alpha', 0, 1, { includeLo: false, includeHi: false });
    checkParameter(tol, 'tol', 0, 1, { includeLo: false, includeHi: false });
    this.nBins = nBins;
    this.alpha = alpha;
    this.tol = tol;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    this.hist = [];
    this.binEdges = [];
    const col = new Array<number>(n);
    for (let j = 0; j < d; j++) {
      for (let i = 0; i < n; i++) col[i] = X[i][j];
      const bins = this.nBins === 'auto' ? getOptimalNBins(col) : this.nBins;
      const { hist, edges } = histogram(col, bins, true);
      this.hist.push(hist);
      this.binEdges.push(edges);
    }
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    const { alpha, tol } = this;
    const out = new Array<number>(n).fill(0);
    for (let j = 0; j < d; j++) {
      const hist = this.hist[j];
      const edges = this.binEdges[j];
      const nb = hist.length;
      const logDensity = hist.map((h) => Math.log2(h + alpha));
      let minScore = Infinity;
      for (const s of logDensity) if (s < minScore) minScore = s;
      const firstWidth = edges[1] - edges[0];
      const lastWidth = edges[nb] - edges[nb - 1];
      for (let i = 0; i < n; i++) {
        const x = X[i][j];
        // np.digitize(x, edges, right=True) == searchsorted(edges, x, 'left')
        const b = searchSorted(edges, x, 'left');
        let s: number;
        if (b === 0) {
          s = edges[0] - x <= firstWidth * tol ? logDensity[0] : minScore;
        } else if (b === nb + 1) {
          s = x - edges[nb] <= lastWidth * tol ? logDensity[nb - 1] : minScore;
        } else {
          s = logDensity[b - 1];
        }
        out[i] += s;
      }
    }
    for (let i = 0; i < n; i++) out[i] = -out[i];
    return out;
  }
}
