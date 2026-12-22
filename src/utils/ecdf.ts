/**
 * Empirical-distribution helpers (ECDF, histograms, skewness) that reproduce
 * the exact floating-point behaviour of the NumPy / SciPy routines PyOD uses.
 *
 * @packageDocumentation
 */
import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';

/**
 * `numpy.linspace(start, stop, num)` (endpoint included), with NumPy's exact
 * arithmetic: `y[i] = i * ((stop - start) / (num - 1)) + start`, `y[num-1] = stop`.
 */
export function linspace(start: number, stop: number, num: number): Vector {
  const out = new Array<number>(num);
  const div = num - 1;
  const delta = stop - start;
  if (div > 0) {
    const step = delta / div;
    if (step === 0) {
      for (let i = 0; i < num; i++) out[i] = (i / div) * delta + start;
    } else {
      for (let i = 0; i < num; i++) out[i] = i * step + start;
    }
    out[num - 1] = stop;
  } else {
    for (let i = 0; i < num; i++) out[i] = i * delta + start;
  }
  return out;
}

/**
 * Column-wise empirical CDF of a matrix: `out[i][j] = P(X[:, j] <= X[i][j])`.
 * Port of `pyod.utils.stat_models.column_ecdf` (ties get the probability of
 * the last tied element, i.e. the ECDF is right-continuous).
 */
export function columnEcdf(X: MatrixLike): Matrix {
  const n = X.length;
  const d = X[0].length;
  const out: Matrix = new Array(n);
  for (let i = 0; i < n; i++) out[i] = new Array<number>(d);
  const probs = linspace(1 / n, 1, n);
  const idx = new Array<number>(n);
  const col = new Float64Array(n);
  for (let j = 0; j < d; j++) {
    for (let i = 0; i < n; i++) {
      idx[i] = i;
      col[i] = X[i][j];
    }
    idx.sort((a, b) => col[a] - col[b]);
    // Walk the sorted column backwards so equal values share the last probability.
    let p = probs[n - 1];
    out[idx[n - 1]][j] = p;
    for (let r = n - 2; r >= 0; r--) {
      if (col[idx[r]] !== col[idx[r + 1]]) p = probs[r];
      out[idx[r]][j] = p;
    }
  }
  return out;
}

/**
 * NumPy's pairwise summation (`np.sum` / `np.add.reduce` on a contiguous
 * float64 array), reproduced operation for operation so results are bit-identical.
 */
export function pairwiseSum(a: VectorLike, start = 0, n = a.length - start): number {
  if (n < 8) {
    let res = -0;
    for (let i = 0; i < n; i++) res += a[start + i];
    return res;
  }
  if (n <= 128) {
    let r0 = a[start];
    let r1 = a[start + 1];
    let r2 = a[start + 2];
    let r3 = a[start + 3];
    let r4 = a[start + 4];
    let r5 = a[start + 5];
    let r6 = a[start + 6];
    let r7 = a[start + 7];
    let i = 8;
    const stop = n - (n % 8);
    for (; i < stop; i += 8) {
      const k = start + i;
      r0 += a[k];
      r1 += a[k + 1];
      r2 += a[k + 2];
      r3 += a[k + 3];
      r4 += a[k + 4];
      r5 += a[k + 5];
      r6 += a[k + 6];
      r7 += a[k + 7];
    }
    let res = r0 + r1 + (r2 + r3) + (r4 + r5 + (r6 + r7));
    for (; i < n; i++) res += a[start + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return pairwiseSum(a, start, n2) + pairwiseSum(a, start + n2, n - n2);
}

/**
 * Sample skewness matching `scipy.stats.skew(v)` (biased) wrapped in
 * `numpy.nan_to_num`, as PyOD's ECOD / COPOD do: (near-)constant input gives 0.
 */
export function skewScipy(v: VectorLike): number {
  const n = v.length;
  const m = pairwiseSum(v) / n;
  const d2 = new Float64Array(n);
  const d3 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = v[i] - m;
    d2[i] = d * d;
    d3[i] = d * d * d;
  }
  const m2 = pairwiseSum(d2) / n;
  const m3 = pairwiseSum(d3) / n;
  // SciPy: zero = m2 <= (eps * mean)**2 -> NaN, which nan_to_num maps to 0.
  if (m2 <= (Number.EPSILON * m) ** 2) return 0;
  return m3 / m2 ** 1.5;
}

/** Fisher (excess) kurtosis matching `scipy.stats.kurtosis(v)` (biased); NaN for constant input. */
export function kurtosisScipy(v: VectorLike): number {
  const n = v.length;
  const m = pairwiseSum(v) / n;
  const d2 = new Float64Array(n);
  const d4 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = v[i] - m;
    const s = d * d;
    d2[i] = s;
    d4[i] = s * s;
  }
  const m2 = pairwiseSum(d2) / n;
  const m4 = pairwiseSum(d4) / n;
  if (m2 <= (Number.EPSILON * m) ** 2) return NaN;
  return m4 / m2 ** 2 - 3;
}

/**
 * Index of the first element of the ascending `sorted` array for which the
 * comparison fails, like `numpy.searchsorted(sorted, x, side)`.
 */
export function searchSorted(
  sorted: VectorLike,
  x: number,
  side: 'left' | 'right' = 'left',
): number {
  let lo = 0;
  let hi = sorted.length;
  if (side === 'left') {
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (sorted[mid] < x) lo = mid + 1;
      else hi = mid;
    }
  } else {
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (sorted[mid] <= x) lo = mid + 1;
      else hi = mid;
    }
  }
  return lo;
}

/** Result of {@link histogram}. */
export interface Histogram {
  /** Bin counts (or densities when `density` is true), length `bins`. */
  hist: Vector;
  /** Bin edges, length `bins + 1`. */
  edges: Vector;
}

/**
 * Equal-width histogram identical to `numpy.histogram(v, bins)` with the
 * data range: same edges, same bin assignment of values that fall on an edge,
 * and the same density normalisation (`counts / widths / total`).
 */
export function histogram(v: VectorLike, bins: number, density = false): Histogram {
  const n = v.length;
  let first = Infinity;
  let last = -Infinity;
  for (let i = 0; i < n; i++) {
    if (v[i] < first) first = v[i];
    if (v[i] > last) last = v[i];
  }
  if (n === 0) {
    first = 0;
    last = 1;
  }
  if (first === last) {
    first -= 0.5;
    last += 0.5;
  }
  const edges = linspace(first, last, bins + 1);
  for (let b = 0; b < bins; b++) {
    if (!(edges[b] < edges[b + 1])) {
      throw new RangeError(
        `Too many bins for data range. Cannot create ${bins} finite-sized bins.`,
      );
    }
  }
  const counts = new Array<number>(bins).fill(0);
  const denom = last - first;
  for (let i = 0; i < n; i++) {
    const x = v[i];
    let k = Math.trunc(((x - first) / denom) * bins);
    if (k === bins) k -= 1;
    if (x < edges[k]) k -= 1;
    if (x >= edges[k + 1] && k !== bins - 1) k += 1;
    counts[k]++;
  }
  if (!density) return { hist: counts, edges };
  const hist = new Array<number>(bins);
  for (let b = 0; b < bins; b++) hist[b] = counts[b] / (edges[b + 1] - edges[b]) / n;
  return { hist, edges };
}

/**
 * Optimal number of histogram bins by the Birgé-Rozenblac penalised
 * likelihood, port of `pyod.utils.utility.get_optimal_n_bins`
 * (candidates `1 .. max(2, floor(sqrt(n))) - 1`).
 */
export function getOptimalNBins(v: VectorLike, upperBound?: number, epsilon = 1): number {
  const n = v.length;
  if (n === 0) throw new RangeError('X must contain at least one sample');
  const ub = upperBound ?? Math.max(2, Math.trunc(Math.sqrt(n)));
  let best = 1;
  let bestLik = -Infinity;
  const terms: number[] = [];
  for (let b = 1; b < ub; b++) {
    const { hist } = histogram(v, b);
    const penalty = b - 1 + Math.log(b) ** 2.5;
    terms.length = b;
    for (let k = 0; k < b; k++) {
      terms[k] = hist[k] * Math.log((b * hist[k]) / n + epsilon) - penalty;
    }
    const lik = pairwiseSum(terms, 0, b);
    if (lik > bestLik || b === 1) {
      bestLik = lik;
      best = b;
    }
  }
  return best;
}

/** Per-feature tail probabilities used by ECOD and COPOD. */
export interface EcdfTails {
  /** `-log(ECDF(x))`: left-tail outlyingness, `[nSamples][nFeatures]`. */
  uL: Matrix;
  /** `-log(ECDF(-x))`: right-tail outlyingness, `[nSamples][nFeatures]`. */
  uR: Matrix;
  /**
   * Skewness-corrected tail: `uR` for right-skewed features, `uL` for
   * left-skewed features and `uL + uR` for symmetric ones.
   */
  uSkew: Matrix;
}

/**
 * Left / right / skewness-corrected empirical tail probabilities of every
 * sample, exactly as computed in `pyod.models.ecod.ECOD.decision_function`
 * and `pyod.models.copod.COPOD.decision_function`.
 */
export function ecdfTails(X: MatrixLike): EcdfTails {
  const n = X.length;
  const d = X[0].length;
  const negX: Matrix = Array.from(X, (row) => Array.from(row, (v) => -v));
  const uL = columnEcdf(X);
  const uR = columnEcdf(negX);
  const sgnL = new Array<number>(d);
  const sgnR = new Array<number>(d);
  const col = new Array<number>(n);
  for (let j = 0; j < d; j++) {
    for (let i = 0; i < n; i++) col[i] = X[i][j];
    const s = Math.sign(skewScipy(col));
    sgnL[j] = -1 * Math.sign(s - 1);
    sgnR[j] = Math.sign(s + 1);
  }
  const uSkew: Matrix = new Array(n);
  for (let i = 0; i < n; i++) {
    const l = uL[i];
    const r = uR[i];
    const k = new Array<number>(d);
    for (let j = 0; j < d; j++) {
      l[j] = -Math.log(l[j]);
      r[j] = -Math.log(r[j]);
      k[j] = l[j] * sgnL[j] + r[j] * sgnR[j];
    }
    uSkew[i] = k;
  }
  return { uL, uR, uSkew };
}
