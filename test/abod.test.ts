import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { ABOD, type ABODOptions } from '../src/models/abod';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('abod');

const cases: [string, ABODOptions, 'data' | 'small'][] = [
  ['default', {}, 'data'],
  ['k10', { nNeighbors: 10 }, 'data'],
  ['manhattan', { metric: 'manhattan' }, 'data'],
  ['method_default', { method: 'default' }, 'small'],
  ['small_k100', { nNeighbors: 100 }, 'small'],
];

describe('ABOD', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds) => {
    const d = ds === 'data' ? data : small;
    const det = new ABOD(opts).fit(d.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(d.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const det = new ABOD().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('validates options', () => {
    expect(() => new ABOD({ nNeighbors: 0 })).toThrow(RangeError);
    expect(() => new ABOD({ nNeighbors: 1.2 })).toThrow(TypeError);
    // @ts-expect-error invalid method
    expect(() => new ABOD({ method: 'slow' })).toThrow(/method/);
  });
});
