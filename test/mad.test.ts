import { describe, expect, it } from 'vitest';
import { MAD, rocAuc } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data_1d');
const fx = loadFixture<Record<string, ScoreFixture>>('mad');

describe('MAD', () => {
  it('matches PyOD scores, threshold and labels', () => {
    for (const [key, opts] of [
      ['default', {}],
      ['threshold_2', { threshold: 2 }],
    ] as const) {
      const det = new MAD(opts).fit(data.X_train);
      expectAllClose(det.decisionScores, fx[key].train_scores);
      expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 12);
      expect(det.labels).toEqual(fx[key].train_labels);
    }
  });

  it('detects the injected outliers', () => {
    const det = new MAD().fit(data.X_train);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('rejects multivariate input', () => {
    expect(() => new MAD().fit([[1, 2]])).toThrow(/univariate/);
  });
});
