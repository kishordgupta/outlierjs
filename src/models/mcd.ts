import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { covariance as empiricalCov, eigh, mahalanobisSq } from '../utils/linalg';
import { checkRandomState, type RandomState } from '../utils/random';
import { columnMeans, logGamma } from '../utils/stats';
import { checkParameter } from '../utils/validation';

export interface MCDOptions extends DetectorOptions, RandomOptions {
  /**
   * Compute the robust location and covariance assuming data centred at the
   * origin (location fixed to 0).
   * @defaultValue false
   */
  assumeCentered?: boolean;
  /**
   * Fraction of points included in the support of the raw MCD estimate, in
   * `(0, 1]`. `null` uses the minimum `(nSamples + nFeatures + 1) / 2`.
   * @defaultValue null
   */
  supportFraction?: number | null;
}

/**
 * Minimum Covariance Determinant (MCD) outlier detector.
 *
 * Finds the subset of `h` samples whose covariance matrix has the smallest
 * determinant (FastMCD), applies the consistency correction and a reweighting
 * step, and scores samples by their squared Mahalanobis distance to the robust
 * location under the robust covariance.
 *
 * Port of `pyod.models.mcd.MCD` (scikit-learn `MinCovDet` / `fast_mcd`,
 * including the C-steps, candidate selection, the large-sample subset scheme,
 * the consistency correction and the reweighting step). Random subsets come
 * from outlierjs's own generator, so multivariate results match PyOD only
 * statistically (often exactly, when FastMCD finds the same optimum).
 * Univariate data uses scikit-learn's exact algorithm and matches PyOD.
 *
 * References: Rousseeuw, P.J. (1984), "Least median of squares regression";
 * Rousseeuw, P.J. and Van Driessen, K. (1999), "A fast algorithm for the
 * minimum covariance determinant estimator", Technometrics 41(3).
 *
 * @example
 * ```ts
 * const det = new MCD({ randomState: 42 }).fit(Xtrain);
 * det.decisionFunction(Xtest); // squared robust Mahalanobis distances
 * ```
 */
export class MCD extends BaseDetector {
  readonly assumeCentered: boolean;
  readonly supportFraction: number | null;
  readonly randomState?: number;

  /** Raw robust location (before reweighting). */
  rawLocation: Vector = [];
  /** Raw robust covariance (before correction and reweighting). */
  rawCovariance: Matrix = [];
  /** Mask of the samples in the raw support. */
  rawSupport: boolean[] = [];
  /** Robust location. */
  location: Vector = [];
  /** Robust covariance. */
  covariance: Matrix = [];
  /** Inverse of {@link covariance}. */
  precision: Matrix = [];
  /** Mask of the samples used for the final (reweighted) estimate. */
  support: boolean[] = [];
  /** Squared Mahalanobis distances of the training samples. */
  dist: Vector = [];

  constructor({
    assumeCentered = false,
    supportFraction = null,
    randomState,
    ...rest
  }: MCDOptions = {}) {
    super(rest);
    if (supportFraction !== null) {
      checkParameter(supportFraction, 'supportFraction', 0, 1, { includeLo: false });
    }
    this.assumeCentered = assumeCentered;
    this.supportFraction = supportFraction;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const p = X[0].length;
    if (n < 2) throw new RangeError(`MCD needs at least 2 samples, got ${n}.`);
    const rng = checkRandomState(this.randomState);
    const raw = fastMcd(X, this.supportFraction, rng);
    const support = raw.support;
    let { location, covariance, dist } = raw;
    if (this.assumeCentered) {
      location = new Array<number>(p).fill(0);
      covariance = empirical(
        X.filter((_, i) => support[i]),
        true,
      );
      dist = mahalanobisSq(X, location, pinvh(covariance));
    }
    this.rawLocation = location;
    this.rawCovariance = covariance;
    this.rawSupport = support;
    this.location = location;
    this.support = support;

    // correct_covariance (scikit-learn only rescales the distances)
    const nSupport = support.filter(Boolean).length;
    if (nSupport < n && covariance.every((r) => r.every((v) => Math.abs(v) <= 1e-8))) {
      throw new RangeError(
        'The covariance matrix of the support data is equal to 0, try to increase supportFraction.',
      );
    }
    const cf = consistencyFactor(p, nSupport / n);
    dist = dist.map((v) => v / cf);

    // reweight_covariance
    const thr = chi2Ppf(1 - 0.025, p);
    const mask = dist.map((v) => v < thr);
    const Xm = X.filter((_, i) => mask[i]);
    const loc = this.assumeCentered ? new Array<number>(p).fill(0) : columnMeans(Xm);
    const cov = empirical(Xm, this.assumeCentered);
    const cf2 = consistencyFactor(p, 1 - 0.025);
    this.covariance = cov.map((r) => r.map((v) => v * cf2));
    this.precision = pinvh(this.covariance);
    this.location = loc;
    this.support = mask;
    this.dist = mahalanobisSq(X, loc, this.precision);
    return this.dist.slice();
  }

  protected _decisionFunction(X: Matrix): Vector {
    return mahalanobisSq(X, this.location, this.precision);
  }
}

// ---------------------------------------------------------------- FastMCD

interface Estimate {
  location: Vector;
  covariance: Matrix;
  det: number;
  support: boolean[];
  dist: Vector;
}

/** `sklearn.covariance.empirical_covariance` (biased, ddof = 0). */
function empirical(X: Matrix, assumeCentered = false): Matrix {
  const p = X[0].length;
  if (!assumeCentered) return empiricalCov(X, 0);
  const C: Matrix = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  for (const r of X) for (let a = 0; a < p; a++) for (let b = 0; b < p; b++) C[a][b] += r[a] * r[b];
  return C.map((r) => r.map((v) => v / X.length));
}

/** `scipy.linalg.pinvh`: pseudo-inverse of a symmetric matrix via its eigendecomposition. */
function pinvh(A: Matrix): Matrix {
  const p = A.length;
  const { values, vectors } = eigh(A);
  let maxAbs = 0;
  for (const v of values) if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  const cutoff = p * Number.EPSILON * maxAbs;
  const inv = values.map((v) => (Math.abs(v) > cutoff ? 1 / v : 0));
  const P: Matrix = Array.from({ length: p }, () => new Array<number>(p).fill(0));
  for (let k = 0; k < p; k++) {
    if (inv[k] === 0) continue;
    for (let a = 0; a < p; a++) {
      const va = vectors[a][k] * inv[k];
      for (let b = 0; b < p; b++) P[a][b] += va * vectors[b][k];
    }
  }
  return P;
}

/** `sklearn.utils.extmath.fast_logdet`: log-determinant, `-Infinity` unless positive definite. */
function fastLogdet(A: Matrix): number {
  // LU with partial pivoting, like numpy.linalg.slogdet
  const n = A.length;
  const M = A.map((r) => r.slice());
  let sign = 1;
  let logdet = 0;
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    if (M[piv][c] === 0) return -Infinity;
    if (piv !== c) {
      const t = M[piv];
      M[piv] = M[c];
      M[c] = t;
      sign = -sign;
    }
    const d = M[c][c];
    if (d < 0) sign = -sign;
    logdet += Math.log(Math.abs(d));
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / d;
      if (f === 0) continue;
      for (let k = c; k < n; k++) M[r][k] -= f * M[c][k];
    }
  }
  return sign > 0 ? logdet : -Infinity;
}

/** Indices of the `k` smallest values (`np.argpartition(v, k - 1)[:k]`, as a set). */
function smallestK(v: Vector, k: number): number[] {
  return v
    .map((_, i) => i)
    .sort((a, b) => v[a] - v[b] || a - b)
    .slice(0, k);
}

function toMask(idx: number[], n: number): boolean[] {
  const m = new Array<boolean>(n).fill(false);
  for (const i of idx) m[i] = true;
  return m;
}

function allclose(a: number, b: number): boolean {
  if (a === b) return true;
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  return Math.abs(a - b) <= 1e-8 + 1e-5 * Math.abs(b);
}

/** One concentration run (`sklearn.covariance._robust_covariance._c_step`). */
function cStep(
  X: Matrix,
  nSupport: number,
  rng: RandomState,
  remaining: number,
  initial?: [Vector, Matrix],
): Estimate {
  const n = X.length;
  let dist: Vector = new Array<number>(n).fill(Infinity);
  let supportIdx: number[];
  if (!initial) {
    supportIdx = rng.permutation(n).slice(0, nSupport);
  } else {
    const prec = pinvh(initial[1]);
    dist = mahalanobisSq(X, initial[0], prec);
    supportIdx = smallestK(dist, nSupport);
  }
  let Xs = supportIdx.map((i) => X[i]);
  let location = columnMeans(Xs);
  let covariance = empirical(Xs);
  let det = fastLogdet(covariance);
  let precision: Matrix = [];
  if (!Number.isFinite(det)) precision = pinvh(covariance);

  let prevDet = Infinity;
  let prevLocation = location;
  let prevCovariance = covariance;
  let prevSupportIdx = supportIdx;
  while (det < prevDet && remaining > 0 && Number.isFinite(det)) {
    prevLocation = location;
    prevCovariance = covariance;
    prevDet = det;
    prevSupportIdx = supportIdx;
    precision = pinvh(covariance);
    dist = mahalanobisSq(X, location, precision);
    supportIdx = smallestK(dist, nSupport);
    Xs = supportIdx.map((i) => X[i]);
    location = columnMeans(Xs);
    covariance = empirical(Xs);
    det = fastLogdet(covariance);
    remaining--;
  }
  const prevDist = dist;
  dist = mahalanobisSq(X, location, precision);

  const current: Estimate = {
    location,
    covariance,
    det,
    support: toMask(supportIdx, n),
    dist,
  };
  let result: Estimate | null = null;
  if (!Number.isFinite(det)) result = current;
  const sameSupport =
    Number.isFinite(prevDet) &&
    [...supportIdx].sort((a, b) => a - b).join() ===
      [...prevSupportIdx].sort((a, b) => a - b).join();
  if (allclose(det, prevDet) || sameSupport) {
    result = current;
  } else if (det > prevDet) {
    result = {
      location: prevLocation,
      covariance: prevCovariance,
      det: prevDet,
      support: toMask(prevSupportIdx, n),
      dist: prevDist,
    };
  }
  if (remaining === 0) result = current;
  return result ?? current;
}

/** `select_candidates`: run C-steps from random subsets or from given estimates, keep the best. */
function selectCandidates(
  X: Matrix,
  nSupport: number,
  trials: number | [Vector, Matrix][],
  select: number,
  rng: RandomState,
  nIter = 30,
): Estimate[] {
  const all: Estimate[] = [];
  if (typeof trials === 'number') {
    for (let j = 0; j < trials; j++) all.push(cStep(X, nSupport, rng, nIter));
  } else {
    for (const init of trials) all.push(cStep(X, nSupport, rng, nIter, init));
  }
  const order = all.map((_, i) => i).sort((a, b) => all[a].det - all[b].det || a - b);
  return order.slice(0, select).map((i) => all[i]);
}

/** `sklearn.covariance.fast_mcd`. */
function fastMcd(
  X: Matrix,
  supportFraction: number | null,
  rng: RandomState,
): { location: Vector; covariance: Matrix; support: boolean[]; dist: Vector } {
  const n = X.length;
  const p = X[0].length;
  const nSupport =
    supportFraction === null
      ? Math.min(Math.ceil(0.5 * (n + p + 1)), n)
      : Math.floor(supportFraction * n);

  if (p === 1) {
    const x = X.map((r) => r[0]);
    let location: number;
    let support: boolean[];
    if (nSupport < n) {
      const s = x.slice().sort((a, b) => a - b);
      const diff: Vector = [];
      for (let i = 0; i < n - nSupport; i++) diff.push(s[nSupport + i] - s[i]);
      const dmin = Math.min(...diff);
      const starts = diff.map((d, i) => (d === dmin ? i : -1)).filter((i) => i >= 0);
      let m = 0;
      for (const h of starts) m += s[nSupport + h] + s[h];
      location = 0.5 * (m / starts.length);
      const order = x
        .map((_, i) => i)
        .sort((a, b) => Math.abs(x[a] - location) - Math.abs(x[b] - location) || a - b);
      support = toMask(order.slice(0, nSupport), n);
    } else {
      support = new Array<boolean>(n).fill(true);
      location = x.reduce((a, b) => a + b, 0) / n;
    }
    const xs = x.filter((_, i) => support[i]);
    const mu = xs.reduce((a, b) => a + b, 0) / xs.length;
    const v = xs.reduce((a, b) => a + (b - mu) ** 2, 0) / xs.length;
    const covariance = [[v]];
    const prec = pinvh(covariance);
    const dist = x.map((xi) => (xi - location) * prec[0][0] * (xi - location));
    return { location: [location], covariance, support, dist };
  }

  if (n > 500) {
    const nSubsets = Math.floor(n / 300);
    const nSamplesSubsets = Math.floor(n / nSubsets);
    const shuffle = rng.permutation(n);
    const hSubset = Math.ceil(nSamplesSubsets * (nSupport / n));
    const nTrialsTot = 500;
    const nBestSub = 10;
    const nTrials = Math.max(10, Math.floor(nTrialsTot / nSubsets));
    const best: [Vector, Matrix][] = [];
    for (let i = 0; i < nSubsets; i++) {
      const sub = shuffle.slice(i * nSamplesSubsets, (i + 1) * nSamplesSubsets).map((k) => X[k]);
      const cands = selectCandidates(sub, hSubset, nTrials, nBestSub, rng, 2);
      for (const c of cands) best.push([c.location, c.covariance]);
    }
    const nMerged = Math.min(1500, n);
    const hMerged = Math.ceil(nMerged * (nSupport / n));
    const nBestMerged = n > 1500 ? 10 : 1;
    const selection = rng.permutation(n).slice(0, nMerged);
    const merged = selectCandidates(
      selection.map((k) => X[k]),
      hMerged,
      best,
      nBestMerged,
      rng,
    );
    if (n < 1500) {
      const support = new Array<boolean>(n).fill(false);
      const dist = new Array<number>(n).fill(0);
      selection.forEach((k, j) => {
        support[k] = merged[0].support[j];
        dist[k] = merged[0].dist[j];
      });
      return { location: merged[0].location, covariance: merged[0].covariance, support, dist };
    }
    const full = selectCandidates(
      X,
      nSupport,
      merged.map((c) => [c.location, c.covariance] as [Vector, Matrix]),
      1,
      rng,
    )[0];
    return full;
  }

  const bestInit = selectCandidates(X, nSupport, 30, 10, rng, 2);
  return selectCandidates(
    X,
    nSupport,
    bestInit.map((c) => [c.location, c.covariance] as [Vector, Matrix]),
    1,
    rng,
  )[0];
}

// ---------------------------------------------------------------- chi-square

/** Regularised lower incomplete gamma function `P(a, x)`. */
function gammaP(a: number, x: number): number {
  if (x <= 0) return 0;
  const lnPre = a * Math.log(x) - x - logGamma(a);
  if (x < a + 1) {
    let sum = 1 / a;
    let term = sum;
    for (let k = 1; k < 1000; k++) {
      term *= x / (a + k);
      sum += term;
      if (Math.abs(term) < Math.abs(sum) * 1e-17) break;
    }
    return sum * Math.exp(lnPre);
  }
  // continued fraction for Q(a, x) (modified Lentz)
  const tiny = 1e-300;
  let b = x + 1 - a;
  let c = 1 / tiny;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 1000; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < tiny) d = tiny;
    c = b + an / c;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-17) break;
  }
  return 1 - Math.exp(lnPre) * h;
}

/** Chi-square CDF with `k` degrees of freedom. */
function chi2Cdf(x: number, k: number): number {
  return gammaP(k / 2, x / 2);
}

/** Chi-square quantile function (inverse CDF) with `k` degrees of freedom. */
function chi2Ppf(q: number, k: number): number {
  if (q <= 0) return 0;
  if (q >= 1) return Infinity;
  let lo = 0;
  let hi = Math.max(1, k);
  while (chi2Cdf(hi, k) < q) hi *= 2;
  for (let i = 0; i < 200 && hi - lo > 1e-15 * hi; i++) {
    const mid = 0.5 * (lo + hi);
    if (chi2Cdf(mid, k) < q) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** `_consistency_factor`: makes the MCD covariance consistent at the normal model. */
function consistencyFactor(p: number, alpha: number): number {
  return alpha / chi2Cdf(chi2Ppf(alpha, p), p + 2);
}
