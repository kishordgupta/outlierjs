/**
 * Shared helpers for the time-series detectors (port of `pyod/models/_ts_utils.py`)
 * and {@link BaseTimeSeriesDetector}, their common base class.
 *
 * Time series are matrices with **rows = timestamps** and **columns = channels**.
 * A plain `number[]` is accepted as a univariate series.
 *
 * @module
 */
import { BaseDetector } from '../core/base';
import type { Matrix, MatrixLike, ProbaMethod, Vector, VectorLike } from '../core/types';
import { mean, std } from '../utils/stats';
import { checkParameter } from '../utils/validation';

/** How per-window or per-channel scores are combined: maximum or mean. */
export type ScoreAggregation = 'max' | 'mean';

/** A time series: `[nTimestamps, nChannels]` matrix, or a univariate `number[]`. */
export type SeriesLike = MatrixLike | VectorLike;

function isVectorLike(X: SeriesLike): X is VectorLike {
  if (X == null || typeof X.length !== 'number') return false;
  const first = (X as ArrayLike<unknown>)[0];
  return typeof first === 'number' || ArrayBuffer.isView(X);
}

/**
 * Normalise a time series to a `[nTimestamps, nChannels]` matrix, like PyOD's
 * `validate_ts_input`: a 1-D input becomes a single-channel series. Values are
 * not checked here; {@link BaseDetector.fit} validates them.
 */
export function validateTsInput(X: SeriesLike): MatrixLike {
  if (isVectorLike(X)) return Array.from(X, (v) => [v]);
  return X as MatrixLike;
}

/**
 * Sliding windows of a series, like PyOD's `sliding_windows`: each window of
 * `windowSize` consecutive timestamps is flattened row-major (all channels of
 * the first timestamp, then the next, ...).
 * @returns `[nWindows, windowSize * nChannels]` with `nWindows = max(0, floor((n - windowSize) / step) + 1)`.
 */
export function slidingWindows(X: MatrixLike, windowSize: number, step = 1): Matrix {
  const n = X.length;
  const d = n === 0 ? 0 : X[0].length;
  const nWindows = Math.max(0, Math.floor((n - windowSize) / step) + 1);
  const out: Matrix = new Array(nWindows);
  for (let i = 0; i < nWindows; i++) {
    const start = i * step;
    const w = new Array<number>(windowSize * d);
    let p = 0;
    for (let t = start; t < start + windowSize; t++) {
      const row = X[t];
      for (let j = 0; j < d; j++) w[p++] = row[j];
    }
    out[i] = w;
  }
  return out;
}

/** Sliding windows of a single channel: `[nWindows, windowSize]` (step 1 by default). */
export function slidingWindows1d(x: VectorLike, windowSize: number, step = 1): Matrix {
  const nWindows = Math.max(0, Math.floor((x.length - windowSize) / step) + 1);
  const out: Matrix = new Array(nWindows);
  for (let i = 0; i < nWindows; i++) {
    const start = i * step;
    const w = new Array<number>(windowSize);
    for (let t = 0; t < windowSize; t++) w[t] = x[start + t];
    out[i] = w;
  }
  return out;
}

/** Per-timestamp scores and the mask of timestamps covered by at least one window. */
export interface TimestampScores {
  /** Score of each timestamp; `NaN` where no window covers it. */
  scores: Vector;
  /** `true` where {@link scores} is defined. */
  validMask: boolean[];
}

/**
 * Map window scores back to timestamps, like PyOD's `map_scores_to_timestamps`.
 * A timestamp takes the max (or mean) of the scores of all windows covering it.
 */
export function mapScoresToTimestamps(
  windowScores: VectorLike,
  windowSize: number,
  step: number,
  nTimestamps: number,
  aggregation: ScoreAggregation = 'max',
): TimestampScores {
  const scores = new Array<number>(nTimestamps).fill(NaN);
  const counts = new Array<number>(nTimestamps).fill(0);
  for (let i = 0; i < windowScores.length; i++) {
    const score = windowScores[i];
    const start = i * step;
    const end = Math.min(start + windowSize, nTimestamps);
    if (aggregation === 'max') {
      for (let j = start; j < end; j++) {
        if (Number.isNaN(scores[j]) || score > scores[j]) scores[j] = score;
      }
    } else {
      for (let j = start; j < end; j++) {
        if (Number.isNaN(scores[j])) scores[j] = score;
        else scores[j] += score;
        counts[j] += 1;
      }
    }
  }
  if (aggregation === 'mean') {
    for (let j = 0; j < nTimestamps; j++) if (counts[j] > 0) scores[j] /= counts[j];
  }
  return { scores, validMask: scores.map((s) => !Number.isNaN(s)) };
}

/**
 * Aggregate per-channel scores, like PyOD's `aggregate_channel_scores`: each
 * channel is z-normalised (population std; only centred when the std is 0),
 * then the channels are combined by max or mean per timestamp.
 */
export function aggregateChannelScores(
  perChannel: ReadonlyArray<VectorLike>,
  method: ScoreAggregation = 'max',
): Vector {
  const n = perChannel[0].length;
  const out = new Array<number>(n).fill(method === 'max' ? -Infinity : 0);
  for (const ch of perChannel) {
    const mu = mean(ch);
    const sigma = std(ch);
    for (let i = 0; i < n; i++) {
      const z = sigma > 0 ? (ch[i] - mu) / sigma : ch[i] - mu;
      if (method === 'max') {
        // np.max propagates NaN
        if (z > out[i] || Number.isNaN(z)) out[i] = z;
      } else out[i] += z;
    }
  }
  if (method === 'mean') for (let i = 0; i < n; i++) out[i] /= perChannel.length;
  return out;
}

/**
 * Combine the per-channel {@link TimestampScores} of a multi-channel series the
 * way PyOD's windowed time-series detectors do: uncovered timestamps are filled
 * with 0, channels are aggregated with {@link aggregateChannelScores}, and a
 * timestamp stays valid only if it is valid in every channel. A single channel
 * is returned unchanged.
 */
export function combineChannels(
  perChannel: ReadonlyArray<TimestampScores>,
  method: ScoreAggregation,
): TimestampScores {
  if (perChannel.length === 1) return perChannel[0];
  const n = perChannel[0].scores.length;
  const validMask = perChannel[0].validMask.slice();
  const filled = perChannel.map(({ scores, validMask: m }) => {
    for (let i = 0; i < n; i++) validMask[i] = validMask[i] && m[i];
    return scores.map((s, i) => (m[i] ? s : 0));
  });
  return { scores: aggregateChannelScores(filled, method), validMask };
}

/** Throw unless `value` is one of `'max'` / `'mean'`. */
export function checkAggregation(value: unknown, name: string): asserts value is ScoreAggregation {
  if (value !== 'max' && value !== 'mean') {
    throw new RangeError(`${name} must be 'max' or 'mean', got '${String(value)}'.`);
  }
}

/** Throw unless `value` is an integer `>= lo`. */
export function checkInteger(value: number, name: string, lo: number): void {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer, got ${String(value)}.`);
  }
  checkParameter(value, name, lo);
}

/**
 * Base class of the time-series detectors.
 *
 * Inputs are series with rows = timestamps and columns = channels; every method
 * also accepts a plain `number[]` (or typed array) as a univariate series. Scores
 * are **per timestamp**.
 *
 * Windowed detectors cannot score every timestamp (for example the tail that no
 * window covers when `step > 1`). Subclasses mark such timestamps with `NaN` in
 * the scores they compute; as in PyOD's masked-score workflow, the threshold is
 * computed from the valid timestamps only, and `NaN` scores are then replaced by
 * the threshold (so they are labelled inliers).
 */
export abstract class BaseTimeSeriesDetector extends BaseDetector {
  /**
   * Fit on a training series.
   * @param X - `[nTimestamps, nChannels]` matrix, or a univariate `number[]`.
   */
  override fit(X: SeriesLike, y?: ArrayLike<number>): this {
    return super.fit(validateTsInput(X), y);
  }

  /** Per-timestamp outlier scores of a series (higher is more abnormal). */
  override decisionFunction(X: SeriesLike): Vector {
    const scores = super.decisionFunction(validateTsInput(X));
    return scores.map((s) => (Number.isNaN(s) ? this.threshold : s));
  }

  /** Per-timestamp binary labels (1 = outlier). */
  override predict(X: SeriesLike): Vector {
    return super.predict(validateTsInput(X));
  }

  /** Fit on `X` and return the per-timestamp training labels. */
  override fitPredict(X: SeriesLike, y?: ArrayLike<number>): Vector {
    return super.fitPredict(validateTsInput(X), y);
  }

  /** Per-timestamp `[pInlier, pOutlier]`; see {@link BaseDetector.predictProba}. */
  override predictProba(X: SeriesLike, method: ProbaMethod = 'linear'): Matrix {
    return super.predictProba(validateTsInput(X), method);
  }

  /** Per-timestamp prediction confidence; see {@link BaseDetector.predictConfidence}. */
  override predictConfidence(X: SeriesLike): Vector {
    return super.predictConfidence(validateTsInput(X));
  }

  /** Masked-score workflow: threshold from the valid (non-`NaN`) scores only. */
  protected override processDecisionScores(scores: Vector): void {
    let hasInvalid = false;
    for (const s of scores) if (Number.isNaN(s)) hasInvalid = true;
    if (!hasInvalid) {
      super.processDecisionScores(scores);
      return;
    }
    const valid = scores.filter((s) => !Number.isNaN(s));
    super.processDecisionScores(valid);
    const full = scores.map((s) => (Number.isNaN(s) ? this.threshold : s));
    this.decisionScores = full;
    this.labels = full.map((s) => (s > this.threshold ? 1 : 0));
  }
}

/** Return `scores` with the timestamps outside `validMask` set to `NaN`. */
export function maskScores({ scores, validMask }: TimestampScores): Vector {
  return scores.map((s, i) => (validMask[i] ? s : NaN));
}
