import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { KNN, type KNNOptions } from '../src/models/knn';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const fx = loadFixture<Record<string, ScoreFixture>>('knn');

const cases: [string, KNNOptions][] = [
  ['default', {}],
  ['mean_k10', { nNeighbors: 10, method: 'mean' }],
  ['median_k6', { nNeighbors: 6, method: 'median' }],
  ['median_k7', { nNeighbors: 7, method: 'median' }],
  ['manhattan', { metric: 'manhattan', contamination: 0.2 }],
  ['minkowski_p3', { p: 3 }],
  ['chebyshev', { metric: 'chebyshev', method: 'mean' }],
];

describe('KNN', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts) => {
    const det = new KNN(opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const det = new KNN().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('accepts a custom distance function', () => {
    const l1 = (a: ArrayLike<number>, b: ArrayLike<number>): number => {
      let s = 0;
      for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
      return s;
    };
    const a = new KNN({ metric: l1 }).fit(data.X_train).decisionScores;
    const b = new KNN({ metric: 'manhattan' }).fit(data.X_train).decisionScores;
    expectAllClose(a, b);
  });

  it('validates options', () => {
    expect(() => new KNN({ nNeighbors: 0 })).toThrow(RangeError);
    expect(() => new KNN({ nNeighbors: 2.5 })).toThrow(TypeError);
    // @ts-expect-error invalid method
    expect(() => new KNN({ method: 'max' })).toThrow(/method/);
    // @ts-expect-error invalid metric
    expect(() => new KNN({ metric: 'foo' })).toThrow(/metric/);
    expect(() => new KNN({ p: 0.5 })).toThrow(/p must be/);
    expect(() => new KNN({ nNeighbors: 10 }).fit(data.X_train.slice(0, 5))).toThrow(RangeError);
    expect(() => new KNN().decisionFunction(data.X_test)).toThrow(/not fitted/);
  });
});
