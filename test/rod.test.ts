import { describe, expect, it } from 'vitest';
import { ROD } from '../src/models/rod';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const fx = loadFixture<Record<string, ScoreFixture>>('rod');

const cases: Array<[string, 'data' | 'data_small' | 'data_1d', number | null, number]> = [
  ['data', 'data', null, 0.1], // 5 features: robust scaling + 10 subspaces
  ['data_4d', 'data', 4, 0.1], // 4 features: 4 subspaces
  ['data_small', 'data_small', null, 0.1], // exactly 3 features
  ['data_small_2d', 'data_small', 2, 0.2], // padded with one zero column
  ['data_2d', 'data', 2, 0.2],
  ['data_1d', 'data_1d', null, 0.1], // padded with two zero columns
];

describe('ROD', () => {
  for (const [key, ds, cols, contamination] of cases) {
    it(`matches PyOD on ${key}`, () => {
      const data = loadDataset(ds);
      const take = (X: number[][]): number[][] => (cols ? X.map((r) => r.slice(0, cols)) : X);
      const det = new ROD({ contamination }).fit(take(data.X_train));
      expectAllClose(det.decisionScores, fx[key].train_scores);
      expectAllClose(det.decisionFunction(take(data.X_test)), fx[key].test_scores);
      expectAllClose([det.threshold], [fx[key].threshold]);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  it('exposes fitted subspaces and predicts binary labels', () => {
    const data = loadDataset('data');
    const det = new ROD().fit(data.X_train);
    expect(det.subspaces).toHaveLength(10);
    expect(det.scalerCenter).toHaveLength(5);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('rejects data with a different number of features', () => {
    const data = loadDataset('data');
    const det = new ROD().fit(data.X_train);
    expect(() => det.decisionFunction([[1, 2, 3]])).toThrow(RangeError);
    expect(() => new ROD({ contamination: 0.7 })).toThrow(RangeError);
  });
});
