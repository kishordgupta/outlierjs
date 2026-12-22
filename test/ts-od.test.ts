import { describe, expect, it } from 'vitest';
import { BaseDetector, MAD } from '../src';
import type { Matrix, Vector } from '../src';
import { TimeSeriesOD, type TimeSeriesODOptions } from '../src/timeseries/ts-od';
import {
  aggregateChannelScores,
  mapScoresToTimestamps,
  slidingWindows,
  validateTsInput,
} from '../src/timeseries/ts-utils';
import { expectAllClose, loadFixture, type ScoreFixture } from './helpers';

interface Series {
  uni_train: number[];
  uni_test: number[];
  multi_train: number[][];
  multi_test: number[][];
}

const fx = loadFixture<
  Record<string, ScoreFixture & { test_scores: number[] }> & { series: Series }
>('ts_od');
const s = fx.series;

/** Euclidean distance to the training mean (same as the fixture's `MeanDist`). */
class MeanDist extends BaseDetector {
  mean: Vector = [];
  protected _fit(X: Matrix): Vector {
    const d = X[0].length;
    this.mean = new Array<number>(d).fill(0);
    for (const r of X) for (let j = 0; j < d; j++) this.mean[j] += r[j];
    for (let j = 0; j < d; j++) this.mean[j] /= X.length;
    return this._decisionFunction(X);
  }
  protected _decisionFunction(X: Matrix): Vector {
    return X.map((r) => Math.sqrt(r.reduce((a, v, j) => a + (v - this.mean[j]) ** 2, 0)));
  }
}

describe('TimeSeriesOD', () => {
  const cases: [string, Omit<TimeSeriesODOptions, 'detector'>, 'uni' | 'multi'][] = [
    ['default', {}, 'uni'],
    [
      'w10_step3_mean',
      { windowSize: 10, step: 3, scoreAggregation: 'mean', contamination: 0.05 },
      'uni',
    ],
    ['w7_step4_max', { windowSize: 7, step: 4 }, 'uni'],
    ['multi', { windowSize: 12, step: 2 }, 'multi'],
  ];

  for (const [key, opts, kind] of cases) {
    it(`matches PyOD with a distance-to-mean detector (${key})`, () => {
      const train = kind === 'uni' ? s.uni_train : s.multi_train;
      const test = kind === 'uni' ? s.uni_test : s.multi_test;
      const det = new TimeSeriesOD({ detector: () => new MeanDist(), ...opts }).fit(train);
      expectAllClose(det.decisionScores, fx[key].train_scores);
      expectAllClose(det.decisionFunction(test), fx[key].test_scores);
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 9);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  it('matches PyOD with MAD on single-timestamp windows', () => {
    const inner = new MAD();
    const det = new TimeSeriesOD({ detector: inner, windowSize: 1 }).fit(s.uni_train);
    expect(det.detector).toBe(inner);
    expectAllClose(det.decisionScores, fx.mad_w1.train_scores);
    expectAllClose(det.decisionFunction(s.uni_test), fx.mad_w1.test_scores);
    expect(det.threshold).toBeCloseTo(fx.mad_w1.threshold, 12);
    expect(det.labels).toEqual(fx.mad_w1.train_labels);
  });

  it('uncovered timestamps get the threshold and are inliers', () => {
    const det = new TimeSeriesOD({ detector: () => new MeanDist(), windowSize: 7, step: 4 }).fit(
      s.uni_train,
    );
    // 300 timestamps, windows start at 0, 4, ..., 292 and cover up to 298
    expect(det.decisionScores[299]).toBe(det.threshold);
    expect(det.labels[299]).toBe(0);
    const short = det.decisionFunction(s.uni_test.slice(0, 5));
    expect(short).toEqual(new Array(5).fill(det.threshold));
    const pred = det.predict(s.uni_test);
    expect(pred).toHaveLength(s.uni_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('a factory gives a fresh inner detector on every fit', () => {
    const det = new TimeSeriesOD({ detector: () => new MeanDist(), windowSize: 5 });
    det.fit(s.uni_train);
    const first = det.detector;
    det.fit(s.uni_test);
    expect(det.detector).not.toBe(first);
  });

  it('validates options and input', () => {
    const detector = () => new MeanDist();
    expect(() => new TimeSeriesOD({ detector: 'IForest' as unknown as BaseDetector })).toThrow(
      TypeError,
    );
    expect(() => new TimeSeriesOD({ detector, windowSize: 0 })).toThrow(RangeError);
    expect(() => new TimeSeriesOD({ detector, step: 1.5 })).toThrow(TypeError);
    expect(() => new TimeSeriesOD({ detector, scoreAggregation: 'x' as 'max' })).toThrow(
      RangeError,
    );
    expect(() => new TimeSeriesOD({ detector }).fit(s.uni_train.slice(0, 49))).toThrow(/minimum/);
    expect(() =>
      new TimeSeriesOD({ detector: () => ({}) as BaseDetector, windowSize: 2 }).fit([1, 2, 3]),
    ).toThrow(TypeError);
    const det = new TimeSeriesOD({ detector, windowSize: 5 }).fit(s.multi_train);
    expect(() => det.decisionFunction(s.uni_test)).toThrow(/features/);
  });
});

describe('ts-utils', () => {
  it('validateTsInput turns 1-D input into one channel', () => {
    expect(validateTsInput([1, 2])).toEqual([[1], [2]]);
    expect(validateTsInput(Float64Array.of(3))).toEqual([[3]]);
    const m = [[1, 2]];
    expect(validateTsInput(m)).toBe(m);
  });

  it('slidingWindows flattens row-major and respects step', () => {
    const X = [
      [1, 10],
      [2, 20],
      [3, 30],
      [4, 40],
    ];
    expect(slidingWindows(X, 2, 2)).toEqual([
      [1, 10, 2, 20],
      [3, 30, 4, 40],
    ]);
    expect(slidingWindows(X, 3, 1)).toHaveLength(2);
    expect(slidingWindows(X, 5, 1)).toEqual([]);
  });

  it('mapScoresToTimestamps (max / mean) and aggregateChannelScores', () => {
    const max = mapScoresToTimestamps([1, 3], 2, 2, 5, 'max');
    expect(max.scores.slice(0, 4)).toEqual([1, 1, 3, 3]);
    expect(max.scores[4]).toBeNaN();
    expect(max.validMask).toEqual([true, true, true, true, false]);
    expect(mapScoresToTimestamps([1, 3], 2, 1, 3, 'mean').scores).toEqual([1, 2, 3]);
    expect(
      aggregateChannelScores(
        [
          [1, 2, 3],
          [5, 5, 5],
        ],
        'max',
      ),
    ).toEqual([0, 0, 1.224744871391589]);
    expect(
      aggregateChannelScores(
        [
          [1, 3],
          [2, 2],
        ],
        'mean',
      ),
    ).toEqual([-0.5, 0.5]);
  });
});
