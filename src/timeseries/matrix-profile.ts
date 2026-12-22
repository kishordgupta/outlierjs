import type { DetectorOptions, Matrix, ProbaMethod, Vector, VectorLike } from '../core/types';
import { column } from '../utils/array';
import { irfft, nextPowerOfTwo, rfft } from './fft';
import {
  BaseTimeSeriesDetector,
  checkAggregation,
  checkInteger,
  combineChannels,
  mapScoresToTimestamps,
  maskScores,
  type ScoreAggregation,
  type SeriesLike,
  type TimestampScores,
} from './ts-utils';

/** Options for {@link MatrixProfile}. */
export interface MatrixProfileOptions extends DetectorOptions {
  /**
   * Subsequence length `m`. The series needs at least `m + 1` timestamps.
   * @defaultValue 50
   */
  windowSize?: number;
  /**
   * How subsequence scores are mapped to timestamps and how channels are
   * combined for multivariate input: `'max'` or `'mean'`.
   * @defaultValue 'max'
   */
  channelAggregation?: ScoreAggregation;
}

/**
 * Compute the Matrix Profile of a univariate series with STOMP: for every
 * subsequence of length `m`, the z-normalised Euclidean distance to its nearest
 * non-trivial match (exclusion zone `floor(m / 4)`). Constant subsequences get
 * `Infinity`.
 *
 * Port of `pyod.models.ts_matrix_profile._compute_matrix_profile`.
 *
 * @returns The profile, length `n - m + 1`.
 */
export function computeMatrixProfile(T: VectorLike, m: number): Vector {
  const n = T.length;
  const nSub = n - m + 1;
  const excl = Math.floor(m / 4);

  // rolling mean / std from cumulative sums (same formula as PyOD)
  const cumsum = new Float64Array(n);
  const cumsum2 = new Float64Array(n);
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i++) {
    s1 += T[i];
    s2 += T[i] * T[i];
    cumsum[i] = s1;
    cumsum2[i] = s2;
  }
  const mu = new Float64Array(nSub);
  const sigma = new Float64Array(nSub);
  const isConst = new Uint8Array(nSub);
  for (let i = 0; i < nSub; i++) {
    const a = i === 0 ? cumsum[m - 1] : cumsum[i + m - 1] - cumsum[i - 1];
    const b = i === 0 ? cumsum2[m - 1] : cumsum2[i + m - 1] - cumsum2[i - 1];
    mu[i] = a / m;
    const v = b / m - mu[i] * mu[i];
    sigma[i] = Math.sqrt(Math.max(v, 0));
    isConst[i] = sigma[i] < 1e-10 ? 1 : 0;
  }

  const mp = new Array<number>(nSub).fill(Infinity);

  // first column with MASS (FFT): QT[i] = dot(T[i:i+m], T[0:m])
  const size = nextPowerOfTwo(2 * n);
  const Tf = rfft(T, size);
  const query = new Float64Array(m);
  for (let i = 0; i < m; i++) query[i] = T[m - 1 - i];
  const Qf = rfft(query, size);
  const pr = new Float64Array(Tf.re.length);
  const pi = new Float64Array(Tf.re.length);
  for (let k = 0; k < pr.length; k++) {
    pr[k] = Tf.re[k] * Qf.re[k] - Tf.im[k] * Qf.im[k];
    pi[k] = Tf.re[k] * Qf.im[k] + Tf.im[k] * Qf.re[k];
  }
  const full = irfft(pr, pi, size);
  let QT = new Float64Array(nSub);
  for (let i = 0; i < nSub; i++) QT[i] = full[m - 1 + i];
  updateProfile(mp, QT, mu, sigma, isConst, m, 0, excl);

  // STOMP: QT_j[i] = QT_{j-1}[i-1] - T[i-1] T[j-1] + T[i+m-1] T[j+m-1]
  let next = new Float64Array(nSub);
  for (let j = 1; j < nSub; j++) {
    let d0 = 0;
    for (let t = 0; t < m; t++) d0 += T[t] * T[j + t];
    next[0] = d0;
    const a = T[j - 1];
    const b = T[j + m - 1];
    for (let i = 1; i < nSub; i++) next[i] = QT[i - 1] - T[i - 1] * a + T[i + m - 1] * b;
    updateProfile(mp, next, mu, sigma, isConst, m, j, excl);
    const tmp = QT;
    QT = next;
    next = tmp;
  }
  return mp;
}

function updateProfile(
  mp: Vector,
  QT: Float64Array,
  mu: Float64Array,
  sigma: Float64Array,
  isConst: Uint8Array,
  m: number,
  j: number,
  excl: number,
): void {
  const nSub = mp.length;
  if (isConst[j]) return; // every distance is infinite
  const ezStart = Math.max(0, j - excl);
  const ezEnd = Math.min(nSub, j + excl + 1);
  const sj = sigma[j];
  const mj = mu[j];
  for (let i = 0; i < nSub; i++) {
    if (isConst[i] || (i >= ezStart && i < ezEnd)) continue;
    const denom = m * sigma[i] * sj;
    const corr = denom > 0 ? (QT[i] - m * mu[i] * mj) / denom : 0;
    const d = Math.sqrt(Math.max(2 * m * (1 - corr), 0));
    if (d < mp[i]) mp[i] = d;
  }
}

/**
 * Matrix Profile (STOMP) time-series anomaly detector.
 *
 * Scores each subsequence of length `windowSize` by the z-normalised Euclidean
 * distance to its nearest non-trivial neighbour (a *discord* has a large
 * distance) and maps subsequence scores to timestamps. Multivariate series are
 * profiled per channel and aggregated; channels that are exactly constant are
 * skipped (fitting throws if all are).
 *
 * This is a **transductive** detector: it only scores the training series.
 * Read {@link decisionScores} / {@link labels} after {@link fit};
 * `decisionFunction`, `predict`, `predictProba` and `predictConfidence` throw.
 *
 * Port of `pyod.models.ts_matrix_profile.MatrixProfile`.
 *
 * Reference: Yeh, C.C.M., Zhu, Y., Ulanova, L., et al., 2016. Matrix profile I:
 * all pairs similarity joins for time series. ICDM, pp. 1317-1322.
 *
 * @example
 * ```ts
 * const mp = new MatrixProfile({ windowSize: 20 }).fit(series);
 * mp.decisionScores; // per-timestamp discord scores
 * mp.labels;
 * ```
 */
export class MatrixProfile extends BaseTimeSeriesDetector {
  /** Subsequence length. */
  readonly windowSize: number;
  /** Window-to-timestamp and channel aggregation. */
  readonly channelAggregation: ScoreAggregation;

  constructor({ windowSize = 50, channelAggregation = 'max', ...rest }: MatrixProfileOptions = {}) {
    super(rest);
    checkInteger(windowSize, 'windowSize', 1);
    checkAggregation(channelAggregation, 'channelAggregation');
    this.windowSize = windowSize;
    this.channelAggregation = channelAggregation;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const m = this.windowSize;
    if (n < m + 1) {
      throw new RangeError(
        `Time series length ${n} is too short for windowSize=${m}. Need at least ${m + 1} timestamps.`,
      );
    }
    const perChannel: TimestampScores[] = [];
    for (let c = 0; c < X[0].length; c++) {
      const ts = column(X, c);
      if (ts.every((v) => v === ts[0])) continue; // exactly constant channel
      const mp = computeMatrixProfile(ts, m);
      perChannel.push(mapScoresToTimestamps(mp, m, 1, n, this.channelAggregation));
    }
    if (perChannel.length === 0) {
      throw new RangeError('MatrixProfile cannot score a series whose channels are all constant.');
    }
    return maskScores(combineChannels(perChannel, this.channelAggregation));
  }

  protected _decisionFunction(): Vector {
    throw transductive('decisionFunction');
  }

  /** Not supported: MatrixProfile only scores its training series. */
  override decisionFunction(_X?: SeriesLike): Vector {
    throw transductive('decisionFunction');
  }

  /** Not supported: use {@link labels} after {@link fit}. */
  override predict(_X?: SeriesLike): Vector {
    throw transductive('predict');
  }

  /** Not supported (transductive detector). */
  override predictProba(_X?: SeriesLike, _method?: ProbaMethod): Matrix {
    throw transductive('predictProba');
  }

  /** Not supported (transductive detector). */
  override predictConfidence(_X?: SeriesLike): Vector {
    throw transductive('predictConfidence');
  }
}

function transductive(method: string): Error {
  return new Error(
    `MatrixProfile is a transductive detector and does not support ${method} on new data. ` +
      'Read decisionScores / labels after fit().',
  );
}
