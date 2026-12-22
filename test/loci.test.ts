import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { LOCI, type LOCIOptions } from '../src/models/loci';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('loci');

describe('LOCI', () => {
  it.each([
    ['default', {}],
    ['alpha08_k2', { alpha: 0.8, k: 2 }],
    ['alpha03_k4', { alpha: 0.3, k: 4 }],
  ] as [string, LOCIOptions][])('matches PyOD (%s)', (key, opts) => {
    const det = new LOCI(opts).fit(small.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(small.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('predicts 0/1 labels and ranks outliers high', () => {
    const det = new LOCI().fit(small.X_train);
    const pred = det.predict(small.X_test);
    expect(pred).toHaveLength(small.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(small.y_train, det.decisionScores)).toBeGreaterThan(0.8);
  });

  it('validates options', () => {
    expect(() => new LOCI({ alpha: 0 })).toThrow(/alpha/);
    expect(() => new LOCI({ alpha: 1.5 })).toThrow(/alpha/);
    expect(() => new LOCI({ k: -1 })).toThrow(/k must/);
  });
});
