import { describe, expect, it } from 'vitest';
import { LMDD, type LMDDMeasure, type LMDDOptions } from '../src/models/lmdd';
import { rocAuc } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const fx = loadFixture<Record<string, ScoreFixture & { auc?: number }>>('lmdd');

const cases: [string, 'data' | 'data_small' | 'data_1d', LMDDOptions][] = [];
for (const m of ['aad', 'var', 'iqr'] as LMDDMeasure[]) {
  for (const seed of [0, 42])
    cases.push([`small_${m}_${seed}`, 'data_small', { disMeasure: m, randomState: seed }]);
  cases.push([`data_${m}_iter3`, 'data', { disMeasure: m, nIter: 3, randomState: 7 }]);
}
cases.push(['1d_aad_iter5', 'data_1d', { nIter: 5, randomState: 3 }]);

describe('LMDD', () => {
  // NumPy's Mersenne Twister and summation order are reproduced, so scores match exactly.
  it.each(cases)('matches PyOD for the same seed (%s)', (key, ds, opts) => {
    const data = loadDataset(ds);
    const det = new LMDD(opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('is reproducible for a seed and varies across seeds', () => {
    const { X_train } = loadDataset('data_small');
    const a = new LMDD({ randomState: 5 }).fit(X_train).decisionScores;
    const b = new LMDD({ randomState: 5 }).fit(X_train).decisionScores;
    const c = new LMDD({ randomState: 6 }).fit(X_train).decisionScores;
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts 0/1 labels and ranks outliers like PyOD', () => {
    const data = loadDataset('data_small');
    const det = new LMDD({ randomState: 42 }).fit(data.X_train);
    const test = det.decisionFunction(data.X_test);
    expect(rocAuc(data.y_test, test)).toBeCloseTo(fx.small_aad_42.auc!, 12);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new LMDD({ nIter: 1 })).toThrow(RangeError);
    expect(() => new LMDD({ nIter: 2.5 })).toThrow(TypeError);
    expect(() => new LMDD({ disMeasure: 'std' as LMDDMeasure })).toThrow(RangeError);
    expect(() => new LMDD({ disMeasure: 3 as unknown as LMDDMeasure })).toThrow(TypeError);
    expect(() => new LMDD({ randomState: -1 })).toThrow(RangeError);
    expect(() => new LMDD({ randomState: 2 ** 32 })).toThrow(RangeError);
    expect(() => new LMDD().decisionFunction([[1]])).toThrow(/not fitted/);
  });
});
