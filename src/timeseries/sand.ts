import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { column } from '../utils/array';
import { RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';
import {
  kshape,
  prepareSbd,
  scoreSubsequences,
  znormalize,
  type SbdSeries,
  type ShapeRandom,
} from './kshape';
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

/** Options for {@link SAND}. */
export interface SANDOptions extends DetectorOptions, RandomOptions {
  /**
   * Subsequence (sliding-window) length.
   * @defaultValue 50
   */
  windowSize?: number;
  /**
   * Number of centroids.
   * @defaultValue 5
   */
  nClusters?: number;
  /**
   * Smoothing factor of the centroid update,
   * `new = alpha * batchCentroid + (1 - alpha) * oldCentroid`, in `[0, 1]`.
   * @defaultValue 0.5
   */
  alpha?: number;
  /**
   * Number of subsequences between centroid updates (and size of the
   * initial k-Shape batch).
   * @defaultValue 100
   */
  batchSize?: number;
  /**
   * Maximum k-Shape iterations for each batch clustering.
   * @defaultValue 50
   */
  maxIter?: number;
  /**
   * How per-channel scores are combined for multivariate input.
   * @defaultValue 'max'
   */
  channelAggregation?: ScoreAggregation;
  /**
   * Seed for the k-Shape initialisations. As in PyOD, each batch clustering
   * starts from a generator freshly seeded with this value.
   * @defaultValue 42
   */
  randomState?: number;
}

/**
 * SAND streaming subsequence anomaly detector (simplified PyOD adaptation).
 *
 * Extracts z-normalised sliding-window subsequences, initialises `nClusters`
 * centroids with k-Shape on the first batch, then streams over the series in
 * batches of `batchSize`: each batch is scored by SBD to the nearest centroid,
 * after which the centroids are blended (`alpha`) with a k-Shape clustering of
 * that batch, which adapts the model to drift. Per-timestamp scores take the
 * maximum over covering windows; channels are processed independently and
 * aggregated. {@link decisionFunction} scores new series against the final
 * centroids (no further updates).
 *
 * Port of `pyod.models.ts_sand.SAND`. The k-Shape initialisations use
 * outlierjs's {@link RandomState} rather than NumPy's generator, so scores differ
 * from PyOD's for the same seed; given the same initial centroids the algorithm
 * is identical.
 *
 * Reference: Boniol, P., Paparrizos, J., Palpanas, T. and Franklin, M.J., 2021.
 * SAND: streaming subsequence anomaly detection. PVLDB 14(10), pp. 1717-1729.
 *
 * @example
 * ```ts
 * const det = new SAND({ windowSize: 20, nClusters: 3 }).fit(trainSeries);
 * det.labels;                       // per-timestamp training labels
 * det.decisionFunction(testSeries); // per-timestamp scores
 * ```
 */
export class SAND extends BaseTimeSeriesDetector {
  readonly windowSize: number;
  readonly nClusters: number;
  readonly alpha: number;
  readonly batchSize: number;
  readonly maxIter: number;
  readonly channelAggregation: ScoreAggregation;
  readonly randomState: number;
  /** Final centroids of each channel, `[nChannels][nClusters][windowSize]`. */
  centroids: Matrix[] = [];

  constructor({
    windowSize = 50,
    nClusters = 5,
    alpha = 0.5,
    batchSize = 100,
    maxIter = 50,
    channelAggregation = 'max',
    randomState = 42,
    ...rest
  }: SANDOptions = {}) {
    super(rest);
    checkInteger(windowSize, 'windowSize', 1);
    checkInteger(nClusters, 'nClusters', 1);
    checkParameter(alpha, 'alpha', 0, 1);
    checkInteger(batchSize, 'batchSize', 1);
    checkInteger(maxIter, 'maxIter', 0);
    checkAggregation(channelAggregation, 'channelAggregation');
    this.windowSize = windowSize;
    this.nClusters = nClusters;
    this.alpha = alpha;
    this.batchSize = batchSize;
    this.maxIter = maxIter;
    this.channelAggregation = channelAggregation;
    this.randomState = randomState;
  }

  /** Generator for one k-Shape run (PyOD re-seeds for the initial batch and every update). */
  protected createRandom(): ShapeRandom {
    return new RandomState(this.randomState);
  }

  /** Minimum series length: `windowSize + 1`. */
  get minLength(): number {
    return this.windowSize + 1;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    if (n < this.minLength) {
      throw new RangeError(
        `Time series length ${n} is shorter than minimum required length ${this.minLength} ` +
          `(windowSize=${this.windowSize}).`,
      );
    }
    const nWindows = n - this.windowSize + 1;
    const initBatch = Math.min(this.batchSize, nWindows);
    if (initBatch < this.nClusters) {
      throw new RangeError(
        `Not enough subsequences in initial batch (${initBatch}) for nClusters=${this.nClusters}. ` +
          'Need a longer series, larger batchSize, or fewer clusters.',
      );
    }
    this.centroids = [];
    const perChannel: TimestampScores[] = [];
    for (let c = 0; c < X[0].length; c++) {
      const windows = slidingWindows1d(column(X, c), this.windowSize).map(znormalize);
      const { scores, centroids } = this.streamChannel(windows);
      this.centroids.push(centroids);
      perChannel.push(mapScoresToTimestamps(scores, this.windowSize, 1, n, 'max'));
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
      const scores = scoreSubsequences(windows, this.centroids[c]);
      perChannel.push(mapScoresToTimestamps(scores, this.windowSize, 1, n, 'max'));
    }
    return maskScores(combineChannels(perChannel, this.channelAggregation));
  }

  /** PyOD's `_streaming_fit_channel`. */
  private streamChannel(windows: Matrix): { scores: Vector; centroids: Matrix } {
    const n = windows.length;
    const batchSize = Math.min(this.batchSize, n);
    const prepared: SbdSeries[] = windows.map(prepareSbd);
    const initRandom = this.createRandom();
    const centroids = kshape(
      windows.slice(0, batchSize),
      this.nClusters,
      this.maxIter,
      initRandom,
      prepared.slice(0, batchSize),
    ).centroids;

    const scores = new Array<number>(n);
    let pos = 0;
    while (pos < n) {
      const end = Math.min(pos + batchSize, n);
      const batch = prepared.slice(pos, end);
      const batchScores = scoreSubsequences(batch, centroids);
      for (let i = 0; i < batchScores.length; i++) scores[pos + i] = batchScores[i];

      if (end < n && batch.length >= this.nClusters) {
        const batchCentroids = kshape(
          windows.slice(pos, end),
          this.nClusters,
          this.maxIter,
          this.createRandom(),
          batch,
        ).centroids;
        for (let k = 0; k < this.nClusters; k++) {
          const updated = batchCentroids[k].map(
            (v, t) => this.alpha * v + (1 - this.alpha) * centroids[k][t],
          );
          centroids[k] = znormalize(updated);
        }
      }
      pos = end;
    }
    return { scores, centroids };
  }
}
