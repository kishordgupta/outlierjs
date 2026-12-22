import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { euclidean } from '../utils/distance';
import { checkParameter } from '../utils/validation';

export interface LOCIOptions extends DetectorOptions {
  /**
   * Ratio between the counting neighbourhood and the sampling neighbourhood
   * radius, in `(0, 1]`.
   * @defaultValue 0.5
   */
  alpha?: number;
  /**
   * A sample is flagged (and the radius scan stops) once its MDEF exceeds
   * `k` standard deviations.
   * @defaultValue 3
   */
  k?: number;
}

/**
 * Local Correlation Integral (LOCI).
 *
 * For every sample and every critical radius `r`, compares the number of
 * samples within `alpha * r` (its counting neighbourhood) with the average
 * count of the samples within `r` (its sampling neighbourhood). The score is
 * the multi-granularity deviation factor (MDEF) divided by its standard
 * deviation, taken at the last radius scanned (sampling neighbourhoods of at
 * least 20 samples only). Uses Euclidean distance.
 *
 * Port of `pyod.models.loci.LOCI`, with identical results. PyOD recounts
 * neighbourhoods with full distance-row scans (`O(n^4)` worst case); this port
 * counts them by binary search on sorted distance rows (`O(n^3 log n)` worst
 * case). It still keeps an `n x n` distance matrix and scans `O(n)` radii per
 * sample, so it is meant for small data sets (a few hundred samples).
 * As in PyOD, {@link decisionFunction} scores a new batch on its own (the
 * neighbourhoods are taken from the same batch, not from the training data).
 *
 * Reference: Papadimitriou, Kitagawa, Gibbons & Faloutsos (2003), "LOCI: Fast
 * outlier detection using the local correlation integral", ICDE.
 *
 * @example
 * ```ts
 * const loci = new LOCI({ alpha: 0.5, k: 3 }).fit(X); // X: a few hundred rows at most
 * loci.labels;
 * ```
 */
export class LOCI extends BaseDetector {
  readonly alpha: number;
  readonly k: number;

  constructor({ alpha = 0.5, k = 3, ...rest }: LOCIOptions = {}) {
    super(rest);
    checkParameter(alpha, 'alpha', 0, 1, { includeLo: false });
    checkParameter(k, 'k', 0, Infinity);
    this.alpha = alpha;
    this.k = k;
  }

  protected _fit(X: Matrix): Vector {
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    const n = X.length;
    const alpha = this.alpha;
    const D: Float64Array[] = new Array(n);
    for (let i = 0; i < n; i++) D[i] = new Float64Array(n);
    let maxDist = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const d = euclidean(X[i], X[j]);
        D[i][j] = d;
        D[j][i] = d;
        if (d > maxDist) maxDist = d;
      }
    }
    const sortedRows = D.map((r) => Float64Array.from(r).sort());
    const rMax = maxDist / alpha;
    const scores = new Array<number>(n).fill(0);
    const nValues = new Float64Array(n);
    const sq = new Float64Array(n);

    for (let p = 0; p < n; p++) {
      const dp = D[p];
      // critical values: distances in (0, rMax] and the same divided by alpha
      const cv: number[] = [];
      for (let j = 0; j < n; j++) if (dp[j] > 0 && dp[j] <= rMax) cv.push(dp[j]);
      const m = cv.length;
      for (let j = 0; j < m; j++) cv.push(cv[j] / alpha);
      cv.sort((a, b) => a - b);

      for (const r of cv) {
        const ar = r * alpha;
        // n_values: alpha-counts of every sample within r of p
        let cnt = 0;
        for (let j = 0; j < n; j++) {
          if (dp[j] <= r) nValues[cnt++] = countBelow(sortedRows[j], ar);
        }
        const cur = countBelow(sortedRows[p], ar);
        const nHat = pairwiseSum(nValues, 0, cnt) / cnt;
        for (let j = 0; j < cnt; j++) {
          const c = nValues[j] - nHat;
          sq[j] = c * c;
        }
        const mdef = 1 - cur / nHat;
        const sigma = Math.sqrt(pairwiseSum(sq, 0, cnt) / cnt) / nHat;
        if (nHat >= 20) {
          scores[p] = mdef / sigma;
          if (mdef > this.k * sigma) break;
        }
      }
    }
    return scores;
  }
}

/** Number of entries of the ascending array `s` strictly below `x`. */
function countBelow(s: Float64Array, x: number): number {
  let lo = 0;
  let hi = s.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (s[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * NumPy's pairwise summation of `a[start, start + n)`, so that sums (and
 * therefore the stopping test) round exactly as in `numpy.mean` / `numpy.std`.
 */
function pairwiseSum(a: Float64Array, start: number, n: number): number {
  if (n < 8) {
    let res = 0;
    for (let i = start; i < start + n; i++) res += a[i];
    return res;
  }
  if (n <= 128) {
    const r = [a[start], a[start + 1], a[start + 2], a[start + 3]];
    const r2 = [a[start + 4], a[start + 5], a[start + 6], a[start + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) {
      const o = start + i;
      r[0] += a[o];
      r[1] += a[o + 1];
      r[2] += a[o + 2];
      r[3] += a[o + 3];
      r2[0] += a[o + 4];
      r2[1] += a[o + 5];
      r2[2] += a[o + 6];
      r2[3] += a[o + 7];
    }
    let res = r[0] + r[1] + (r[2] + r[3]) + (r2[0] + r2[1] + (r2[2] + r2[3]));
    for (; i < n; i++) res += a[start + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwiseSum(a, start, n2) + pairwiseSum(a, start + n2, n - n2);
}
