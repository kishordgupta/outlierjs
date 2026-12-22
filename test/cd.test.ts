import { describe, expect, it } from 'vitest';
import { CD } from '../src/models/cd';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('cd');

describe('CD', () => {
  it.each([
    ['default', {}, data],
    ['contamination_02', { contamination: 0.2 }, data],
    ['small', {}, small],
  ] as const)('matches PyOD (%s)', (key, opts, d) => {
    const det = new CD(opts).fit(d.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(d.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('detects the injected outliers', () => {
    const det = new CD().fit(data.X_train);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.8);
  });

  it('predict returns 0/1 labels', () => {
    const det = new CD().fit(data.X_train);
    const p = det.predict(data.X_test);
    expect(p).toHaveLength(data.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates input and options', () => {
    expect(() => new CD().fit([[1], [2], [3]])).toThrow(/at least 2 features/);
    expect(() => new CD({ contamination: 0.7 })).toThrow(RangeError);
  });
});
