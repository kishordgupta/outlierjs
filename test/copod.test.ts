import { describe, expect, it } from 'vitest';
import { COPOD } from '../src/models/copod';
import { rocAuc, type Matrix } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const fx = loadFixture<
  Record<string, ScoreFixture> & { ties_X_train: Matrix; ties_X_test: Matrix }
>('copod');

describe('COPOD', () => {
  it.each(['data', 'data_small', 'data_1d'] as const)('matches PyOD on %s', (ds) => {
    const data = loadDataset(ds);
    const det = new COPOD().fit(data.X_train);
    expectAllClose(det.decisionScores, fx[ds].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[ds].test_scores);
    expect(det.threshold).toBeCloseTo(fx[ds].threshold, 10);
    expect(det.labels).toEqual(fx[ds].train_labels);
  });

  it('matches PyOD with ties and a constant feature', () => {
    const det = new COPOD({ contamination: 0.2 }).fit(fx.ties_X_train);
    expectAllClose(det.decisionScores, fx.ties.train_scores);
    expectAllClose(det.decisionFunction(fx.ties_X_test), fx.ties.test_scores);
    expect(det.labels).toEqual(fx.ties.train_labels);
  });

  it('exposes per-feature scores that sum to the decision scores', () => {
    const data = loadDataset('data');
    const det = new COPOD().fit(data.X_train);
    expect(det.featureScores).toHaveLength(data.X_train.length);
    det.featureScores.forEach((row, i) =>
      expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(det.decisionScores[i], 10),
    );
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const data = loadDataset('data');
    const det = new COPOD().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('validates options and input', () => {
    expect(() => new COPOD({ contamination: 0.7 })).toThrow(RangeError);
    expect(() => new COPOD().decisionFunction([[1]])).toThrow(/not fitted/);
    const det = new COPOD().fit(loadDataset('data').X_train);
    expect(() => det.decisionFunction([[1, 2]])).toThrow(RangeError);
  });
});
