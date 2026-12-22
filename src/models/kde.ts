import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, MatrixLike, Vector, VectorLike } from '../core/types';
import { inv } from '../utils/linalg';
import { logGamma } from '../utils/stats';
import { checkParameter } from '../utils/validation';

/** Kernels supported by {@link KDE} (the kernels of scikit-learn's `KernelDensity`). */
export type KDEKernel =
  'gaussian' | 'tophat' | 'epanechnikov' | 'exponential' | 'linear' | 'cosine';

/**
 * Distance metrics supported by {@link KDE}: every metric scikit-learn's
 * `KDTree` / `BallTree` accept for kernel density estimation.
 */
export type KDEMetric =
  | 'euclidean'
  | 'l2'
  | 'minkowski'
  | 'p'
  | 'manhattan'
  | 'cityblock'
  | 'l1'
  | 'chebyshev'
  | 'infinity'
  | 'seuclidean'
  | 'mahalanobis'
  | 'hamming'
  | 'canberra'
  | 'braycurtis'
  | 'jaccard'
  | 'dice'
  | 'rogerstanimoto'
  | 'russellrao'
  | 'sokalmichener'
  | 'haversine';

/** Extra parameters for the distance metric (scikit-learn's `metric_params`). */
export interface KDEMetricParams {
  /** Power of the Minkowski metric (`> 0`). @defaultValue 2 */
  p?: number;
  /** Non-negative per-feature weights of the weighted Minkowski metric. */
  w?: ArrayLike<number>;
  /** Per-feature variances for `'seuclidean'`, or covariance matrix for `'mahalanobis'`. */
  V?: ArrayLike<number> | ReadonlyArray<ArrayLike<number>>;
  /** Inverse covariance matrix for `'mahalanobis'` (takes precedence over `V`). */
  VI?: ReadonlyArray<ArrayLike<number>>;
}

export interface KDEOptions extends DetectorOptions {
  /**
   * Kernel bandwidth (`> 0`), or `'scott'` / `'silverman'` for the rules of
   * thumb `n^(-1/(d+4))` and `(n(d+2)/4)^(-1/(d+4))`.
   * @defaultValue 1.0
   */
  bandwidth?: number | 'scott' | 'silverman';
  /**
   * Kernel. PyOD always uses scikit-learn's default `'gaussian'`; the other
   * scikit-learn kernels are an outlierjs extension.
   * @defaultValue 'gaussian'
   */
  kernel?: KDEKernel;
  /**
   * Distance metric, or a custom function `(a, b) => distance`.
   * `'minkowski'` with the default `p = 2` is the Euclidean distance.
   * @defaultValue 'minkowski'
   */
  metric?: KDEMetric | ((a: VectorLike, b: VectorLike) => number);
  /**
   * Parameters of the metric: `p` and `w` for Minkowski, `V` for
   * `'seuclidean'`, `V` or `VI` for `'mahalanobis'`.
   * @defaultValue undefined
   */
  metricParams?: KDEMetricParams;
}

type Dist = (a: VectorLike, b: VectorLike) => number;

const KERNELS: readonly KDEKernel[] = [
  'gaussian',
  'tophat',
  'epanechnikov',
  'exponential',
  'linear',
  'cosine',
];

/**
 * Kernel Density Estimation (KDE) outlier detector: the score of a sample is
 * its negative log-density under a kernel density estimate of the training data.
 *
 * Port of `pyod.models.kde.KDE`, including scikit-learn's
 * `KernelDensity.score_samples`. scikit-learn evaluates the density with a
 * KD-tree / ball-tree; with its default `atol = rtol = 0` that traversal visits
 * every point, so outlierjs evaluates the same sum directly (brute force, in
 * log space with a max-shift). For well-supported points the results agree to
 * about 1e-10; for points whose density underflows far below the largest
 * kernel bound, scikit-learn's running bound subtraction loses precision
 * (e.g. it returns about -37 where a compact kernel's exact log-density is
 * `-Infinity`), and outlierjs returns the exact value. The tree-only options
 * `algorithm` and `leaf_size` are therefore not needed.
 *
 * Reference: Latecki, L. J., Lazarevic, A. & Pokrajac, D. (2007). Outlier
 * detection with kernel density functions. International Workshop on Machine
 * Learning and Data Mining in Pattern Recognition.
 *
 * @example
 * ```ts
 * const det = new KDE({ bandwidth: 0.5 }).fit(Xtrain);
 * det.decisionFunction(Xtest); // -log density: higher = more abnormal
 * ```
 */
export class KDE extends BaseDetector {
  /** Requested bandwidth. */
  readonly bandwidth: number | 'scott' | 'silverman';
  /** Kernel. */
  readonly kernel: KDEKernel;
  /** Distance metric. */
  readonly metric: KDEMetric | ((a: VectorLike, b: VectorLike) => number);
  /** Metric parameters. */
  readonly metricParams?: KDEMetricParams;
  /** Bandwidth actually used (resolves `'scott'` / `'silverman'`). Set by `fit`. */
  bandwidthValue = NaN;
  private xTrain: Matrix = [];
  private dist: Dist = () => NaN;
  private logNorm = 0;

  constructor({
    bandwidth = 1.0,
    kernel = 'gaussian',
    metric = 'minkowski',
    metricParams,
    ...rest
  }: KDEOptions = {}) {
    super(rest);
    if (typeof bandwidth === 'number') {
      checkParameter(bandwidth, 'bandwidth', 0, Infinity, { includeLo: false });
    } else if (bandwidth !== 'scott' && bandwidth !== 'silverman') {
      throw new RangeError(
        `bandwidth must be a positive number, 'scott' or 'silverman', got ${String(bandwidth)}.`,
      );
    }
    if (!KERNELS.includes(kernel)) {
      throw new RangeError(`kernel must be one of ${KERNELS.join(', ')}; got '${String(kernel)}'.`);
    }
    if (typeof metric !== 'function') makeDistance(metric, metricParams, undefined);
    this.bandwidth = bandwidth;
    this.kernel = kernel;
    this.metric = metric;
    this.metricParams = metricParams;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    this.bandwidthValue =
      this.bandwidth === 'scott'
        ? n ** (-1 / (d + 4))
        : this.bandwidth === 'silverman'
          ? ((n * (d + 2)) / 4) ** (-1 / (d + 4))
          : this.bandwidth;
    this.dist =
      typeof this.metric === 'function'
        ? this.metric
        : makeDistance(this.metric, this.metricParams, d);
    this.logNorm = logKernelNorm(this.bandwidthValue, d, this.kernel);
    this.xTrain = X;
    return this.logDensity(X).map((v) => -v);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.logDensity(X).map((v) => -v);
  }

  /**
   * Log-density of each sample of `X` under the fitted model, like
   * scikit-learn's `KernelDensity.score_samples` (decision scores are its negation).
   */
  scoreSamples(X: MatrixLike): Vector {
    return this.decisionFunction(X).map((v) => -v);
  }

  private logDensity(X: Matrix): Vector {
    const train = this.xTrain;
    const n = train.length;
    const logK = kernelFn(this.kernel, this.bandwidthValue);
    const dist = this.dist;
    const lk = new Float64Array(n);
    const offset = this.logNorm - Math.log(n);
    return X.map((x) => {
      let m = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = logK(dist(x, train[i]));
        lk[i] = v;
        if (v > m) m = v;
      }
      if (m === -Infinity) return -Infinity;
      let s = 0;
      for (let i = 0; i < n; i++) s += Math.exp(lk[i] - m);
      return m + Math.log(s) + offset;
    });
  }
}

function kernelFn(kernel: KDEKernel, h: number): (dist: number) => number {
  switch (kernel) {
    case 'gaussian':
      return (r) => (-0.5 * (r * r)) / (h * h);
    case 'tophat':
      return (r) => (r < h ? 0 : -Infinity);
    case 'epanechnikov':
      return (r) => (r < h ? Math.log(1 - (r * r) / (h * h)) : -Infinity);
    case 'exponential':
      return (r) => -r / h;
    case 'linear':
      return (r) => (r < h ? Math.log(1 - r / h) : -Infinity);
    case 'cosine':
      return (r) => (r < h ? Math.log(Math.cos((0.5 * Math.PI * r) / h)) : -Infinity);
  }
}

const LOG_PI = Math.log(Math.PI);
const LOG_2PI = Math.log(2 * Math.PI);

function logVn(n: number): number {
  return 0.5 * n * LOG_PI - logGamma(0.5 * n + 1);
}

function logSn(n: number): number {
  return LOG_2PI + logVn(n - 1);
}

/** Log of the kernel normalisation constant (scikit-learn's `_log_kernel_norm`). */
export function logKernelNorm(h: number, d: number, kernel: KDEKernel): number {
  let factor: number;
  switch (kernel) {
    case 'gaussian':
      factor = 0.5 * d * LOG_2PI;
      break;
    case 'tophat':
      factor = logVn(d);
      break;
    case 'epanechnikov':
      factor = logVn(d) + Math.log(2 / (d + 2));
      break;
    case 'exponential':
      factor = logSn(d - 1) + logGamma(d);
      break;
    case 'linear':
      factor = logVn(d) - Math.log(d + 1);
      break;
    case 'cosine': {
      factor = 0;
      let tmp = 2 / Math.PI;
      for (let k = 1; k < d + 1; k += 2) {
        factor += tmp;
        tmp *= -(d - k) * (d - k - 1) * (2 / Math.PI) ** 2;
      }
      factor = Math.log(factor) + logSn(d - 1);
      break;
    }
  }
  return -factor - d * Math.log(h);
}

function toVector(v: unknown, name: string, d: number | undefined): number[] {
  if (!v || typeof (v as ArrayLike<number>).length !== 'number') {
    throw new TypeError(`metricParams.${name} must be an array.`);
  }
  const out = Array.from(v as ArrayLike<number>, Number);
  if (out.some((x) => !Number.isFinite(x))) {
    throw new TypeError(`metricParams.${name} must contain finite numbers.`);
  }
  if (d !== undefined && out.length !== d) {
    throw new RangeError(`metricParams.${name} has length ${out.length}; X has ${d} features.`);
  }
  return out;
}

function toSquare(v: unknown, name: string, d: number | undefined): number[][] {
  const rows = Array.from(v as ArrayLike<ArrayLike<number>>, (r) => toVector(r, name, undefined));
  if (rows.length === 0 || rows.some((r) => r.length !== rows.length)) {
    throw new RangeError(`metricParams.${name} must be a square matrix.`);
  }
  if (d !== undefined && rows.length !== d) {
    throw new RangeError(
      `metricParams.${name} is ${rows.length}x${rows.length}; X has ${d} features.`,
    );
  }
  return rows;
}

/**
 * Build a scikit-learn `DistanceMetric` equivalent. `d` (number of features)
 * is `undefined` when only validating options before `fit`.
 */
function makeDistance(
  metric: KDEMetric,
  params: KDEMetricParams = {},
  d: number | undefined,
): Dist {
  switch (metric) {
    case 'minkowski':
    case 'p': {
      const p = params.p ?? 2;
      if (typeof p !== 'number' || Number.isNaN(p) || p <= 0) {
        throw new RangeError(`metricParams.p must be > 0, got ${String(p)}.`);
      }
      if (params.w === undefined) {
        if (p === 1) return manhattan;
        if (p === 2) return euclidean;
        if (p === Infinity) return chebyshev;
        return (a, b) => {
          let s = 0;
          for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]) ** p;
          return s ** (1 / p);
        };
      }
      if (p === Infinity) {
        throw new RangeError('Weighted Minkowski with p = Infinity is not supported.');
      }
      const w = toVector(params.w, 'w', d);
      if (w.some((x) => x < 0)) throw new RangeError('metricParams.w must be non-negative.');
      return (a, b) => {
        let s = 0;
        for (let j = 0; j < a.length; j++) s += w[j] * Math.abs(a[j] - b[j]) ** p;
        return s ** (1 / p);
      };
    }
    case 'euclidean':
    case 'l2':
      return euclidean;
    case 'manhattan':
    case 'cityblock':
    case 'l1':
      return manhattan;
    case 'chebyshev':
    case 'infinity':
      return chebyshev;
    case 'seuclidean': {
      if (params.V === undefined)
        throw new TypeError("metric 'seuclidean' requires metricParams.V.");
      const V = toVector(params.V, 'V', d);
      return (a, b) => {
        let s = 0;
        for (let j = 0; j < a.length; j++) {
          const t = a[j] - b[j];
          s += (t * t) / V[j];
        }
        return Math.sqrt(s);
      };
    }
    case 'mahalanobis': {
      let VI: number[][];
      if (params.VI !== undefined) VI = toSquare(params.VI, 'VI', d);
      else if (params.V !== undefined) VI = inv(toSquare(params.V, 'V', d));
      else throw new TypeError("metric 'mahalanobis' requires metricParams.V or metricParams.VI.");
      const m = VI.length;
      const buf = new Float64Array(m);
      return (a, b) => {
        for (let i = 0; i < m; i++) buf[i] = a[i] - b[i];
        let s = 0;
        for (let i = 0; i < m; i++) {
          let t = 0;
          const row = VI[i];
          for (let j = 0; j < m; j++) t += row[j] * buf[j];
          s += t * buf[i];
        }
        return Math.sqrt(s);
      };
    }
    case 'hamming':
      return (a, b) => {
        let k = 0;
        for (let j = 0; j < a.length; j++) if (a[j] !== b[j]) k++;
        return k / a.length;
      };
    case 'canberra':
      return (a, b) => {
        let s = 0;
        for (let j = 0; j < a.length; j++) {
          const den = Math.abs(a[j]) + Math.abs(b[j]);
          if (den > 0) s += Math.abs(a[j] - b[j]) / den;
        }
        return s;
      };
    case 'braycurtis':
      return (a, b) => {
        let num = 0;
        let den = 0;
        for (let j = 0; j < a.length; j++) {
          num += Math.abs(a[j] - b[j]);
          den += Math.abs(a[j]) + Math.abs(b[j]);
        }
        return den > 0 ? num / den : 0;
      };
    case 'jaccard':
      return (a, b) => {
        let nnz = 0;
        let eq = 0;
        for (let j = 0; j < a.length; j++) {
          const t1 = a[j] !== 0;
          const t2 = b[j] !== 0;
          if (t1 || t2) nnz++;
          if (t1 && t2) eq++;
        }
        return nnz === 0 ? 0 : (nnz - eq) / nnz;
      };
    case 'dice':
      return (a, b) => {
        let tt = 0;
        let neq = 0;
        for (let j = 0; j < a.length; j++) {
          const t1 = a[j] !== 0;
          const t2 = b[j] !== 0;
          if (t1 && t2) tt++;
          if (t1 !== t2) neq++;
        }
        return neq / (2 * tt + neq);
      };
    case 'rogerstanimoto':
    case 'sokalmichener':
      return (a, b) => {
        let neq = 0;
        for (let j = 0; j < a.length; j++) if ((a[j] !== 0) !== (b[j] !== 0)) neq++;
        return (2 * neq) / (a.length + neq);
      };
    case 'russellrao':
      return (a, b) => {
        let tt = 0;
        for (let j = 0; j < a.length; j++) if (a[j] !== 0 && b[j] !== 0) tt++;
        return (a.length - tt) / a.length;
      };
    case 'haversine':
      if (d !== undefined && d !== 2) {
        throw new RangeError(
          `metric 'haversine' needs 2 features (latitude, longitude); got ${d}.`,
        );
      }
      return (a, b) => {
        const s0 = Math.sin(0.5 * (a[0] - b[0]));
        const s1 = Math.sin(0.5 * (a[1] - b[1]));
        return 2 * Math.asin(Math.sqrt(s0 * s0 + Math.cos(a[0]) * Math.cos(b[0]) * s1 * s1));
      };
    default:
      throw new RangeError(`Unknown metric '${String(metric)}'.`);
  }
}

function euclidean(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) {
    const t = a[j] - b[j];
    s += t * t;
  }
  return Math.sqrt(s);
}

function manhattan(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]);
  return s;
}

function chebyshev(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) s = Math.max(s, Math.abs(a[j] - b[j]));
  return s;
}
