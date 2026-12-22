import { describe, expect, it } from 'vitest';
import { QMCD } from '../src/models/qmcd';
import { rocAuc } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const fx = loadFixture<Record<string, ScoreFixture & { is_flipped?: boolean }>>('qmcd');

describe('QMCD', () => {
  it.each(['data', 'data_small', 'data_1d'] as const)('matches PyOD on %s', (ds) => {
    const data = loadDataset(ds);
    const det = new QMCD().fit(data.X_train);
    // PyOD's numba kernel uses fastmath + a parallel reduction: equal up to rounding.
    expectAllClose(det.decisionScores, fx[ds].train_scores, 1e-9);
    expectAllClose(det.decisionFunction(data.X_test), fx[ds].test_scores, 1e-9);
    expect(det.threshold).toBeCloseTo(fx[ds].threshold, 9);
    expect(det.labels).toEqual(fx[ds].train_labels);
    expect(det.isFlipped).toBe(fx[ds].is_flipped);
  });

  it('honours contamination', () => {
    const data = loadDataset('data');
    const det = new QMCD({ contamination: 0.2 }).fit(data.X_train);
    expect(det.threshold).toBeCloseTo(fx['data_cont0.2'].threshold, 9);
    expect(det.labels).toEqual(fx['data_cont0.2'].train_labels);
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const data = loadDataset('data');
    const det = new QMCD().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.8);
  });

  it('validates options and input', () => {
    expect(() => new QMCD({ contamination: 0 })).toThrow(RangeError);
    expect(() => new QMCD().decisionFunction([[1]])).toThrow(/not fitted/);
    const det = new QMCD().fit(loadDataset('data').X_train);
    expect(() => det.decisionFunction([[1, 2]])).toThrow(RangeError);
  });
});
