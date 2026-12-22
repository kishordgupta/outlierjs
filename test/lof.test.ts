import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { LOF, type LOFOptions } from '../src/models/lof';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('lof');

const cases: [string, LOFOptions, 'data' | 'small'][] = [
  ['default', {}, 'data'],
  ['k5', { nNeighbors: 5 }, 'data'],
  ['manhattan_k10', { nNeighbors: 10, metric: 'manhattan' }, 'data'],
  ['p1_5', { nNeighbors: 15, p: 1.5 }, 'data'],
  ['small_k100', { nNeighbors: 100 }, 'small'],
];

describe('LOF', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds) => {
    const d = ds === 'data' ? data : small;
    const det = new LOF(opts).fit(d.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(d.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('reduces nNeighbors to nSamples - 1 and exposes negativeOutlierFactor', () => {
    const det = new LOF({ nNeighbors: 100 }).fit(small.X_train);
    expect(det.nNeighborsFit).toBe(small.X_train.length - 1);
    expectAllClose(
      det.negativeOutlierFactor,
      det.decisionScores.map((s) => -s),
    );
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const det = new LOF().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('validates options', () => {
    expect(() => new LOF({ nNeighbors: 0 })).toThrow(RangeError);
    expect(() => new LOF({ nNeighbors: 1.5 })).toThrow(TypeError);
    // @ts-expect-error invalid metric
    expect(() => new LOF({ metric: 'nope' })).toThrow(/metric/);
    expect(() => new LOF({ contamination: 0.7 })).toThrow(/contamination/);
    expect(() => new LOF().fit([[1, 2]])).toThrow(/at least 2/);
  });
});
