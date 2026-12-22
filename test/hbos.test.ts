import { describe, expect, it } from 'vitest';
import { HBOS, type HBOSOptions } from '../src/models/hbos';
import { rocAuc } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const fx = loadFixture<Record<string, ScoreFixture> & { auto_bins: number[] }>('hbos');

const cases: [string, 'data' | 'data_small' | 'data_1d', HBOSOptions][] = [
  ['data_default', 'data', {}],
  ['data_auto', 'data', { nBins: 'auto' }],
  ['data_small_default', 'data_small', {}],
  ['data_small_auto', 'data_small', { nBins: 'auto' }],
  ['data_1d_default', 'data_1d', {}],
  ['data_1d_auto', 'data_1d', { nBins: 'auto' }],
  ['data_bins5_alpha0.5_tol0.1', 'data', { nBins: 5, alpha: 0.5, tol: 0.1 }],
  [
    'data_bins30_alpha0.01_tol0.99',
    'data',
    { nBins: 30, alpha: 0.01, tol: 0.99, contamination: 0.2 },
  ],
];

describe('HBOS', () => {
  it.each(cases)('matches PyOD (%s)', (key, ds, opts) => {
    const data = loadDataset(ds);
    const det = new HBOS(opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it("chooses the same number of bins as PyOD with 'auto'", () => {
    const det = new HBOS({ nBins: 'auto' }).fit(loadDataset('data').X_train);
    expect(det.hist.map((h) => h.length)).toEqual(fx.auto_bins);
    for (let j = 0; j < det.hist.length; j++) {
      expect(det.binEdges[j]).toHaveLength(det.hist[j].length + 1);
    }
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const data = loadDataset('data');
    const det = new HBOS().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('validates options', () => {
    expect(() => new HBOS({ nBins: 2 })).toThrow(RangeError);
    expect(() => new HBOS({ nBins: 4.5 })).toThrow(TypeError);
    expect(() => new HBOS({ nBins: 'foo' as 'auto' })).toThrow(TypeError);
    expect(() => new HBOS({ alpha: 0 })).toThrow(RangeError);
    expect(() => new HBOS({ alpha: 1.5 })).toThrow(RangeError);
    expect(() => new HBOS({ tol: 1 })).toThrow(RangeError);
    expect(() => new HBOS().decisionFunction([[1]])).toThrow(/not fitted/);
    const det = new HBOS().fit(loadDataset('data').X_train);
    expect(() => det.decisionFunction([[1, 2]])).toThrow(RangeError);
  });

  it('handles a constant feature like numpy.histogram', () => {
    const X = Array.from({ length: 20 }, (_, i) => [i, 3]);
    const det = new HBOS().fit(X);
    expect(det.binEdges[1][0]).toBe(2.5);
    expect(det.binEdges[1][10]).toBe(3.5);
    expect(det.decisionScores.every(Number.isFinite)).toBe(true);
  });
});
