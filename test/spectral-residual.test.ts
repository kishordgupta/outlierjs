import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { SpectralResidual } from '../src/timeseries/spectral-residual';
import type { SpectralResidualOptions } from '../src/timeseries/spectral-residual';
import { expectAllClose, loadFixture, type ScoreFixture } from './helpers';

interface Series {
  uni_train: number[];
  uni_test: number[];
  y_uni_train: number[];
  y_uni_test: number[];
  multi_train: number[][];
  multi_test: number[][];
  y_multi_test: number[];
}

const fx = loadFixture<Record<string, ScoreFixture> & { series: Series }>('spectral_residual');
const s = fx.series;

describe('SpectralResidual', () => {
  const cases: [string, SpectralResidualOptions, 'uni' | 'multi'][] = [
    ['default', {}, 'uni'],
    ['window5', { scoreWindow: 5, contamination: 0.05 }, 'uni'],
    ['window1', { scoreWindow: 1 }, 'uni'],
    ['window4', { scoreWindow: 4 }, 'uni'],
    ['multi_max', {}, 'multi'],
    ['multi_mean', { channelAggregation: 'mean', scoreWindow: 7 }, 'multi'],
  ];

  for (const [key, opts, kind] of cases) {
    it(`matches PyOD (${key})`, () => {
      const train = kind === 'uni' ? s.uni_train : s.multi_train;
      const test = kind === 'uni' ? s.uni_test : s.multi_test;
      const det = new SpectralResidual(opts).fit(train);
      // FFT round-off differs from pocketfft at the 1e-13 level
      expectAllClose(det.decisionScores, fx[key].train_scores, 1e-9, 1e-12);
      expectAllClose(det.decisionFunction(test), fx[key].test_scores, 1e-9, 1e-12);
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 9);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  it('accepts a univariate series as number[] or as a column matrix', () => {
    const a = new SpectralResidual().fit(s.uni_train);
    const b = new SpectralResidual().fit(s.uni_train.map((v) => [v]));
    expect(a.decisionScores).toEqual(b.decisionScores);
    expect(a.decisionFunction(Float64Array.from(s.uni_test))).toEqual(
      b.decisionFunction(s.uni_test.map((v) => [v])),
    );
  });

  it('detects the injected anomalies and predicts 0/1 labels', () => {
    const det = new SpectralResidual().fit(s.uni_train);
    expect(rocAuc(s.y_uni_test, det.decisionFunction(s.uni_test))).toBeGreaterThan(0.6);
    const pred = det.predict(s.uni_test);
    expect(pred).toHaveLength(s.uni_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    const multi = new SpectralResidual().fit(s.multi_train);
    expect(multi.predict(s.multi_test)).toHaveLength(s.multi_test.length);
    expect(() => multi.decisionFunction(s.uni_test)).toThrow(/features/);
  });

  it('validates options and input length', () => {
    expect(() => new SpectralResidual({ scoreWindow: 0 })).toThrow(RangeError);
    expect(() => new SpectralResidual({ scoreWindow: 2.5 })).toThrow(TypeError);
    expect(
      () => new SpectralResidual({ channelAggregation: 'median' as unknown as 'max' }),
    ).toThrow(RangeError);
    expect(() => new SpectralResidual({ contamination: 0.7 })).toThrow(RangeError);
    expect(() => new SpectralResidual().fit([1])).toThrow(/minimum/);
    expect(() => new SpectralResidual({ scoreWindow: 5 }).fit([1, 2, 3, 4])).toThrow(/minimum/);
    expect(() => new SpectralResidual().decisionFunction([1, 2, 3])).toThrow(/not fitted/);
  });
});
