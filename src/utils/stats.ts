/* eslint-disable no-loss-of-precision -- published coefficients kept verbatim */
import type { MatrixLike, Vector, VectorLike } from '../core/types';
import { zeros } from './array';

/** Sum of `v`. */
export function sum(v: VectorLike): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s;
}

/** Arithmetic mean of `v`. */
export function mean(v: VectorLike): number {
  return v.length === 0 ? NaN : sum(v) / v.length;
}

/** Variance of `v` with `ddof` delta degrees of freedom (numpy semantics, default 0). */
export function variance(v: VectorLike, ddof = 0): number {
  const n = v.length;
  if (n - ddof <= 0) return NaN;
  const m = mean(v);
  let s = 0;
  for (let i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
  return s / (n - ddof);
}

/** Standard deviation of `v` with `ddof` delta degrees of freedom (default 0). */
export function std(v: VectorLike, ddof = 0): number {
  return Math.sqrt(variance(v, ddof));
}

/** Minimum of `v`. */
export function min(v: VectorLike): number {
  let m = Infinity;
  for (let i = 0; i < v.length; i++) if (v[i] < m) m = v[i];
  return m;
}

/** Maximum of `v`. */
export function max(v: VectorLike): number {
  let m = -Infinity;
  for (let i = 0; i < v.length; i++) if (v[i] > m) m = v[i];
  return m;
}

/** Ascending sorted copy of `v`. */
export function sorted(v: VectorLike): Vector {
  return Array.from(Float64Array.from(v as ArrayLike<number>).sort());
}

/**
 * The `q`-th percentile (`0 <= q <= 100`) of `v` with linear interpolation,
 * matching `numpy.percentile(v, q)`.
 */
export function percentile(v: VectorLike, q: number): number {
  return quantileSorted(sorted(v), q / 100);
}

/** The `p`-quantile (`0 <= p <= 1`) of `v`, matching `numpy.quantile`. */
export function quantile(v: VectorLike, p: number): number {
  return quantileSorted(sorted(v), p);
}

/** The `p`-quantile of an already ascending-sorted vector (linear interpolation). */
export function quantileSorted(s: VectorLike, p: number): number {
  const n = s.length;
  if (n === 0) return NaN;
  const h = (n - 1) * p;
  const lo = Math.floor(h);
  const hi = Math.min(lo + 1, n - 1);
  const t = h - lo;
  const diff = s[hi] - s[lo];
  // NumPy's _lerp: use the upper endpoint for t >= 0.5 for identical rounding.
  return t >= 0.5 ? s[hi] - diff * (1 - t) : s[lo] + diff * t;
}

/** Median of `v`. */
export function median(v: VectorLike): number {
  return quantile(v, 0.5);
}

/** Per-column mean of `X`. */
export function columnMeans(X: MatrixLike): Vector {
  const d = X[0].length;
  const out = zeros(d);
  for (const row of X) for (let j = 0; j < d; j++) out[j] += row[j];
  for (let j = 0; j < d; j++) out[j] /= X.length;
  return out;
}

/** Per-column standard deviation of `X` (ddof = 0 by default). */
export function columnStds(X: MatrixLike, ddof = 0): Vector {
  const d = X[0].length;
  const m = columnMeans(X);
  const out = zeros(d);
  for (const row of X) for (let j = 0; j < d; j++) out[j] += (row[j] - m[j]) ** 2;
  for (let j = 0; j < d; j++) out[j] = Math.sqrt(out[j] / (X.length - ddof));
  return out;
}

/**
 * Sample skewness of `v`, matching `scipy.stats.skew(v)` (biased, Fisher-Pearson).
 * Returns 0 for constant input.
 */
export function skew(v: VectorLike): number {
  const n = v.length;
  const m = mean(v);
  let m2 = 0;
  let m3 = 0;
  for (let i = 0; i < n; i++) {
    const d = v[i] - m;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n;
  m3 /= n;
  if (m2 <= (Number.EPSILON * m) ** 2) return 0; // scipy's near-constant check
  return m3 / Math.pow(m2, 1.5);
}

/**
 * Error function, accurate to about 1e-15 (W. J. Cody's rational approximations).
 */
export function erf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x === Infinity) return 1;
  if (x === -Infinity) return -1;
  const ax = Math.abs(x);
  if (ax < 0.5) {
    const t = x * x;
    const num =
      (((1.85777706184603153e-1 * t + 3.1611237438705656) * t + 1.13864154151050156e2) * t +
        3.77485237685302021e2) *
        t +
      3.20937758913846947e3;
    const den =
      (((t + 2.36012909523441209e1) * t + 2.44024637934444173e2) * t + 1.28261652607737228e3) * t +
      2.84423683343917062e3;
    return (x * num) / den;
  }
  return x < 0 ? -(1 - erfcPositive(ax)) : 1 - erfcPositive(ax);
}

/** Complementary error function `1 - erf(x)`. */
export function erfc(x: number): number {
  if (Number.isNaN(x)) return NaN;
  if (x < 0.5) return 1 - erf(x);
  return erfcPositive(x);
}

function erfcPositive(x: number): number {
  // x >= 0.5
  let r: number;
  if (x <= 4) {
    const num =
      (((((((2.15311535474403846e-8 * x + 5.64188496988670089e-1) * x + 8.88314979438837594) * x +
        6.61191906371416295e1) *
        x +
        2.98635138197400131e2) *
        x +
        8.8195222124176909e2) *
        x +
        1.71204761263407058e3) *
        x +
        2.05107837782607147e3) *
        x +
      1.23033935479799725e3;
    const den =
      (((((((x + 1.57449261107098347e1) * x + 1.17693950891312499e2) * x + 5.37181101862009858e2) *
        x +
        1.62138957456669019e3) *
        x +
        3.29079923573345963e3) *
        x +
        4.36261909014324716e3) *
        x +
        3.43936767414372164e3) *
        x +
      1.23033935480374942e3;
    r = num / den;
  } else {
    const z = 1 / (x * x);
    const num =
      ((((1.63153871373020978e-2 * z + 3.05326634961232344e-1) * z + 3.60344899949804439e-1) * z +
        1.25781726111229246e-1) *
        z +
        1.60837851487422766e-2) *
        z +
      6.58749161529837803e-4;
    const den =
      ((((z + 2.56852019228982242) * z + 1.87295284992346725) * z + 5.27905102951428412e-1) * z +
        6.05183413124413191e-2) *
        z +
      2.33520497626869185e-3;
    r = (1 / Math.sqrt(Math.PI) - (z * num) / den) / x;
  }
  // multiply by exp(-x^2) with extra precision
  const xsq = Math.trunc(x * 16) / 16;
  const del = (x - xsq) * (x + xsq);
  return Math.exp(-xsq * xsq) * Math.exp(-del) * r;
}

/** Standard normal cumulative distribution function. */
export function normalCdf(x: number, loc = 0, scale = 1): number {
  return 0.5 * erfc(-(x - loc) / (scale * Math.SQRT2));
}

/** Standard normal probability density function. */
export function normalPdf(x: number, loc = 0, scale = 1): number {
  const z = (x - loc) / scale;
  return Math.exp(-0.5 * z * z) / (scale * Math.sqrt(2 * Math.PI));
}

/** Natural log of the gamma function (Lanczos approximation). */
export function logGamma(x: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - logGamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + g + 0.5;
  for (let i = 1; i < g + 2; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

/** Rank data (average ranks for ties, 1-based), matching `scipy.stats.rankdata`. */
export function rankdata(v: VectorLike): Vector {
  const n = v.length;
  const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => v[a] - v[b]);
  const ranks = zeros(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && v[idx[j + 1]] === v[idx[i]]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[idx[k]] = r;
    i = j + 1;
  }
  return ranks;
}

/** Pearson correlation coefficient of two equal-length vectors. */
export function pearson(a: VectorLike, b: VectorLike): number {
  const ma = mean(a);
  const mb = mean(b);
  let sab = 0;
  let saa = 0;
  let sbb = 0;
  for (let i = 0; i < a.length; i++) {
    const da = a[i] - ma;
    const db = b[i] - mb;
    sab += da * db;
    saa += da * da;
    sbb += db * db;
  }
  return sab / Math.sqrt(saa * sbb);
}
