import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import {
  BaseTimeSeriesDetector,
  checkAggregation,
  checkInteger,
  mapScoresToTimestamps,
  maskScores,
  slidingWindows,
  type ScoreAggregation,
} from './ts-utils';

/** Options for {@link TimeSeriesOD}. */
export interface TimeSeriesODOptions extends DetectorOptions {
  /**
   * The tabular detector run on the window matrix: a detector instance (it is
   * fitted in place) or a factory returning a fresh one, e.g.
   * `() => new IForest({ randomState: 0 })`. A factory is called on every
   * {@link TimeSeriesOD.fit}, which keeps the wrapper re-fittable without side
   * effects, like PyOD's `clone`.
   *
   * Required: unlike PyOD there is no `'IForest'` string default.
   */
  detector: BaseDetector | (() => BaseDetector);
  /**
   * Sliding-window length.
   * @defaultValue 50
   */
  windowSize?: number;
  /**
   * Step between consecutive windows.
   * @defaultValue 1
   */
  step?: number;
  /**
   * How window scores are combined into timestamp scores: `'max'` or `'mean'`.
   * @defaultValue 'max'
   */
  scoreAggregation?: ScoreAggregation;
}

/**
 * Windowed bridge that turns any tabular detector into a time-series detector.
 *
 * Each window of `windowSize` consecutive timestamps (all channels, flattened
 * row-major) becomes one sample; the inner detector is fitted on / scores the
 * window matrix, and each timestamp takes the max (or mean) score of the windows
 * covering it. Timestamps that no window covers (the tail when `step > 1`) get
 * the threshold as score, which is computed from the covered timestamps only.
 *
 * Port of `pyod.models.ts_od.TimeSeriesOD`. Instead of PyOD's string shortcuts
 * (`detector='IForest'`), pass a detector instance or factory.
 *
 * @example
 * ```ts
 * const det = new TimeSeriesOD({
 *   detector: () => new KNN(),
 *   windowSize: 20,
 * }).fit(trainSeries);
 * det.decisionFunction(testSeries); // per-timestamp scores
 * ```
 */
export class TimeSeriesOD extends BaseTimeSeriesDetector {
  readonly windowSize: number;
  readonly step: number;
  readonly scoreAggregation: ScoreAggregation;
  /** The fitted inner detector (PyOD's `detector_`). Set by {@link fit}. */
  detector?: BaseDetector;
  private readonly detectorSpec: BaseDetector | (() => BaseDetector);

  constructor({
    detector,
    windowSize = 50,
    step = 1,
    scoreAggregation = 'max',
    ...rest
  }: TimeSeriesODOptions) {
    super(rest);
    if (!(detector instanceof BaseDetector) && typeof detector !== 'function') {
      throw new TypeError('detector must be a BaseDetector instance or a function returning one.');
    }
    checkInteger(windowSize, 'windowSize', 1);
    checkInteger(step, 'step', 1);
    checkAggregation(scoreAggregation, 'scoreAggregation');
    this.detectorSpec = detector;
    this.windowSize = windowSize;
    this.step = step;
    this.scoreAggregation = scoreAggregation;
  }

  /** Minimum series length: `windowSize`. */
  get minLength(): number {
    return this.windowSize;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    if (n < this.minLength) {
      throw new RangeError(
        `Time series length ${n} is shorter than minimum required length ${this.minLength} ` +
          `(windowSize=${this.windowSize}).`,
      );
    }
    const spec = this.detectorSpec;
    const det = spec instanceof BaseDetector ? spec : spec();
    if (!(det instanceof BaseDetector)) {
      throw new TypeError('The detector factory must return a BaseDetector instance.');
    }
    det.fit(slidingWindows(X, this.windowSize, this.step));
    this.detector = det;
    return maskScores(
      mapScoresToTimestamps(
        det.decisionScores,
        this.windowSize,
        this.step,
        n,
        this.scoreAggregation,
      ),
    );
  }

  protected _decisionFunction(X: Matrix): Vector {
    const n = X.length;
    const windows = slidingWindows(X, this.windowSize, this.step);
    const windowScores = windows.length > 0 ? this.detector!.decisionFunction(windows) : [];
    return maskScores(
      mapScoresToTimestamps(windowScores, this.windowSize, this.step, n, this.scoreAggregation),
    );
  }
}
