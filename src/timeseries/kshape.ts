import type { DetectorOptions, Matrix, RandomOptions, Vector, VectorLike } from '../core/types';
import { column } from '../utils/array';
import { eigh } from '../utils/linalg';
import { RandomState } from '../utils/random';
import { fftReal, ifft, nextPowerOfTwo, type ComplexArray } from './fft';
import {
  BaseTimeSeriesDetector,
  checkAggregation,
  checkInteger,
  combineChannels,
  mapScoresToTimestamps,
  maskScores,
  slidingWindows1d,
  type ScoreAggregation,
  type TimestampScores,
} from './ts-utils';

/**
 * The random draws k-Shape needs. {@link RandomState} implements it; a custom
 * implementation can replay a fixed sequence of draws.
 */
export interface ShapeRandom {
  /** `size` distinct integers from `[0, n)` (only called with `replace = false`). */
  choice(n: number, size: number, replace?: boolean): number[];
  /** A uniform integer in `[0, n)`. */
  randint(n: number): number;
}

/** Z-normalise `x` (population std); a vector with std `< 1e-10` becomes all zeros. */
export function znormalize(x: VectorLike): Vector {
  const n = x.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += x[i];
  m /= n;
  let v = 0;
  for (let i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
  const s = Math.sqrt(v / n);
  const out = new Array<number>(n);
  if (s < 1e-10) return out.fill(0);
  for (let i = 0; i < n; i++) out[i] = (x[i] - m) / s;
  return out;
}

/**
 * A sequence prepared for repeated shape-based distance computations: its
 * zero-padded FFT and its Euclidean norm.
 */
export interface SbdSeries {
  values: Vector;
  spectrum: ComplexArray;
  norm: number;
}

/** Precompute what {@link sbd} needs for `x` (FFT length: next power of two `>= 2m - 1`). */
export function prepareSbd(x: VectorLike): SbdSeries {
  const m = x.length;
  const size = nextPowerOfTwo(2 * m - 1);
  let ss = 0;
  for (let i = 0; i < m; i++) ss += x[i] * x[i];
  return { values: Array.from(x), spectrum: fftReal(x, size), norm: Math.sqrt(ss) };
}

/**
 * Shape-based distance `1 - max_w NCC_w(x, y)` in `[0, 2]` and the lag that
 * maximises the normalised cross-correlation (port of PyOD's `_sbd`).
 */
export function sbd(x: SbdSeries, y: SbdSeries): { dist: number; shift: number } {
  const m = x.values.length;
  const norm = x.norm * y.norm;
  if (norm < 1e-10) return { dist: 2, shift: 0 };
  const X = x.spectrum;
  const Y = y.spectrum;
  const P = X.re.length;
  const re = new Float64Array(P);
  const im = new Float64Array(P);
  for (let k = 0; k < P; k++) {
    // X * conj(Y)
    re[k] = X.re[k] * Y.re[k] + X.im[k] * Y.im[k];
    im[k] = X.im[k] * Y.re[k] - X.re[k] * Y.im[k];
  }
  const cc = ifft(re, im).re;
  // lags -(m-1)..(m-1): cc[P-m+1..P-1] then cc[0..m-1]; first maximum wins
  let best = -Infinity;
  let idx = 0;
  for (let l = 0; l < 2 * m - 1; l++) {
    const v = (l < m - 1 ? cc[P - (m - 1) + l] : cc[l - (m - 1)]) / norm;
    if (v > best) {
      best = v;
      idx = l;
    }
  }
  const dist = Math.max(0, Math.min(2, 1 - best));
  return { dist, shift: idx - (m - 1) };
}

/** Shift `x` by `shift` (positive = right), zero-padding (PyOD's `_shift_align`). */
export function shiftAlign(x: VectorLike, shift: number, m: number): Vector {
  const out = new Array<number>(m).fill(0);
  if (shift >= 0) {
    const end = Math.min(m, m - shift);
    for (let i = 0; i < end; i++) out[shift + i] = x[i];
  } else {
    const start = -shift;
    const end = Math.min(m, m + shift);
    for (let i = 0; i < end; i++) out[i] = x[start + i];
  }
  return out;
}

/**
 * k-Shape centroid of z-normalised, aligned members: the eigenvector of the
 * smallest eigenvalue of `I - XᵀX / n`, oriented towards the members' mean and
 * z-normalised (PyOD's `_compute_centroid`).
 */
export function computeCentroid(members: Matrix, m: number): Vector {
  const n = members.length;
  if (n === 0) return new Array<number>(m).fill(0);
  if (n === 1) return znormalize(members[0]);
  const M: Matrix = new Array(m);
  for (let a = 0; a < m; a++) M[a] = new Array<number>(m).fill(0);
  for (const r of members) {
    for (let a = 0; a < m; a++) {
      const ra = r[a];
      if (ra === 0) continue;
      const Ma = M[a];
      for (let b = a; b < m; b++) Ma[b] += ra * r[b];
    }
  }
  for (let a = 0; a < m; a++) {
    for (let b = a; b < m; b++) {
      const v = (a === b ? 1 : 0) - M[a][b] / n;
      M[a][b] = v;
      M[b][a] = v;
    }
  }
  const { vectors } = eigh(M);
  const centroid = vectors.map((row) => row[0]);
  let dotMean = 0;
  for (let a = 0; a < m; a++) {
    let s = 0;
    for (const r of members) s += r[a];
    dotMean += (s / n) * centroid[a];
  }
  if (dotMean < 0) for (let a = 0; a < m; a++) centroid[a] = -centroid[a];
  return znormalize(centroid);
}

/** Result of {@link kshape}. */
export interface KShapeResult {
  /** Cluster centroids, `[nClusters, m]` (z-normalised). */
  centroids: Matrix;
  /** Cluster of each subsequence. */
  labels: number[];
  /** SBD of each subsequence to its nearest final centroid. */
  distances: Vector;
}

function nearest(x: SbdSeries, centroids: readonly SbdSeries[]): { dist: number; label: number } {
  let dist = Infinity;
  let label = 0;
  for (let k = 0; k < centroids.length; k++) {
    const d = sbd(x, centroids[k]).dist;
    if (d < dist) {
      dist = d;
      label = k;
    }
  }
  return { dist, label };
}

/**
 * k-Shape clustering of z-normalised subsequences (port of PyOD's `_kshape`):
 * random initial centroids, then Lloyd iterations of SBD assignment and
 * shift-aligned eigenvector centroid updates until the labels stop changing.
 */
export function kshape(
  subsequences: Matrix,
  nClusters: number,
  maxIter: number,
  random: ShapeRandom,
  prepared?: SbdSeries[],
): KShapeResult {
  const n = subsequences.length;
  const m = subsequences[0].length;
  const subs = prepared ?? subsequences.map(prepareSbd);
  const init = random.choice(n, nClusters, false);
  const centroids: Matrix = init.map((i) => znormalize(subsequences[i]));
  let cents = centroids.map(prepareSbd);

  let labels = new Array<number>(n).fill(-1);
  const distances = new Array<number>(n).fill(Infinity);

  for (let iter = 0; iter < maxIter; iter++) {
    const old = labels;
    labels = new Array<number>(n);
    let changed = false;
    for (let i = 0; i < n; i++) {
      const { dist, label } = nearest(subs[i], cents);
      labels[i] = label;
      distances[i] = dist;
      if (label !== old[i]) changed = true;
    }
    if (!changed) break;

    for (let k = 0; k < nClusters; k++) {
      const aligned: Matrix = [];
      for (let i = 0; i < n; i++) {
        if (labels[i] !== k) continue;
        const { shift } = sbd(subs[i], cents[k]);
        aligned.push(znormalize(shiftAlign(subsequences[i], -shift, m)));
      }
      if (aligned.length === 0) {
        centroids[k] = znormalize(subsequences[random.randint(n)]);
        continue;
      }
      centroids[k] = computeCentroid(aligned, m);
    }
    cents = centroids.map(prepareSbd);
  }

  for (let i = 0; i < n; i++) distances[i] = nearest(subs[i], cents).dist;
  return { centroids, labels, distances };
}

/** Nearest-centroid SBD of every subsequence. */
export function scoreSubsequences(subs: readonly SbdSeries[], centroids: Matrix): Vector {
  const cents = centroids.map(prepareSbd);
  return subs.map((s) => nearest(s, cents).dist);
}

/** Options for {@link KShape}. */
export interface KShapeOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of k-Shape clusters.
   * @defaultValue 3
   */
  nClusters?: number;
  /**
   * Length of the sliding-window subsequences.
   * @defaultValue 50
   */
  windowSize?: number;
  /**
   * Maximum number of k-Shape (Lloyd) iterations.
   * @defaultValue 100
   */
  maxIter?: number;
  /**
   * How per-channel scores are combined for multivariate input.
   * @defaultValue 'max'
   */
  channelAggregation?: ScoreAggregation;
  /**
   * Seed for the centroid initialisation. As in PyOD, every channel starts from
   * a generator seeded with this value.
   * @defaultValue 42
   */
  randomState?: number;
}

/**
 * k-Shape clustering-based time-series anomaly detector.
 *
 * Extracts z-normalised sliding-window subsequences of each channel, clusters
 * them with k-Shape (shape-based distance + eigenvector centroids), and scores
 * every subsequence by its SBD to the nearest centroid. A timestamp takes the
 * maximum score of the windows that cover it; channels are z-normalised and
 * aggregated. **Inductive**: {@link decisionFunction} scores new series against
 * the learned centroids.
 *
 * Port of `pyod.models.ts_kshape.KShape`. The initial centroids are drawn with
 * outlierjs's {@link RandomState}, not NumPy's generator, so the clusters (and
 * scores) differ from PyOD's for the same seed; given the same initial centroids
 * the algorithm is identical.
 *
 * Reference: Paparrizos, J. and Gravano, L., 2015. k-Shape: efficient and
 * accurate clustering of time series. SIGMOD, pp. 1855-1870.
 *
 * @example
 * ```ts
 * const det = new KShape({ nClusters: 3, windowSize: 20 }).fit(trainSeries);
 * det.decisionScores;               // per-timestamp training scores
 * det.decisionFunction(testSeries); // per-timestamp scores of new data
 * ```
 */
export class KShape extends BaseTimeSeriesDetector {
  readonly nClusters: number;
  readonly windowSize: number;
  readonly maxIter: number;
  readonly channelAggregation: ScoreAggregation;
  readonly randomState: number;
  /** Learned centroids of each channel, `[nChannels][nClusters][windowSize]`. */
  centroids: Matrix[] = [];

  constructor({
    nClusters = 3,
    windowSize = 50,
    maxIter = 100,
    channelAggregation = 'max',
    randomState = 42,
    ...rest
  }: KShapeOptions = {}) {
    super(rest);
    checkInteger(nClusters, 'nClusters', 1);
    checkInteger(windowSize, 'windowSize', 1);
    checkInteger(maxIter, 'maxIter', 0);
    checkAggregation(channelAggregation, 'channelAggregation');
    this.nClusters = nClusters;
    this.windowSize = windowSize;
    this.maxIter = maxIter;
    this.channelAggregation = channelAggregation;
    this.randomState = randomState;
  }

  /** Generator for one channel's initialisation (PyOD seeds one per channel). */
  protected createRandom(): ShapeRandom {
    return new RandomState(this.randomState);
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const nWindows = n - this.windowSize + 1;
    if (nWindows < 1) {
      throw new RangeError(
        `Time series length ${n} is too short for windowSize=${this.windowSize}. ` +
          `Need at least ${this.windowSize + 1} timestamps.`,
      );
    }
    if (nWindows < this.nClusters) {
      throw new RangeError(
        `Not enough subsequences (${nWindows}) for nClusters=${this.nClusters}. ` +
          'Need a longer series or fewer clusters.',
      );
    }
    this.centroids = [];
    const perChannel: TimestampScores[] = [];
    for (let c = 0; c < X[0].length; c++) {
      const windows = slidingWindows1d(column(X, c), this.windowSize).map(znormalize);
      const res = kshape(windows, this.nClusters, this.maxIter, this.createRandom());
      this.centroids.push(res.centroids);
      perChannel.push(mapScoresToTimestamps(res.distances, this.windowSize, 1, n, 'max'));
    }
    return maskScores(combineChannels(perChannel, this.channelAggregation));
  }

  protected _decisionFunction(X: Matrix): Vector {
    const n = X.length;
    const perChannel: TimestampScores[] = [];
    for (let c = 0; c < X[0].length; c++) {
      const windows = slidingWindows1d(column(X, c), this.windowSize).map((w) =>
        prepareSbd(znormalize(w)),
      );
      const dist = scoreSubsequences(windows, this.centroids[c]);
      perChannel.push(mapScoresToTimestamps(dist, this.windowSize, 1, n, 'max'));
    }
    return maskScores(combineChannels(perChannel, this.channelAggregation));
  }
}
