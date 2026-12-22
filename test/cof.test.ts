import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { COF, type COFOptions } from '../src/models/cof';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('cof');

describe('COF', () => {
  it.each([
    ['default', {}],
    ['memory', { method: 'memory' }],
    ['k5', { nNeighbors: 5 }],
  ] as [string, COFOptions][])('matches PyOD (%s)', (key, opts) => {
    const det = new COF(opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('reduces nNeighbors to nSamples - 1 like PyOD', () => {
    const det = new COF({ nNeighbors: 100 }).fit(small.X_train);
    expect(det.nNeighborsFit).toBe(small.X_train.length - 1);
    expectAllClose(det.decisionScores, fx.small_k100.train_scores);
    expectAllClose(det.decisionFunction(small.X_train), fx.small_k100.test_scores);
    expect(() => det.decisionFunction(small.X_test)).toThrow(/more than/);
  });

  it('fast and memory methods agree; predict gives 0/1', () => {
    const a = new COF({ method: 'fast' }).fit(data.X_train);
    const b = new COF({ method: 'memory' }).fit(data.X_train);
    expectAllClose(a.decisionScores, b.decisionScores, 1e-12);
    const pred = a.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(data.y_test, a.decisionFunction(data.X_test))).toBeGreaterThan(0.8);
  });

  it('validates options', () => {
    expect(() => new COF({ nNeighbors: 0 })).toThrow(RangeError);
    expect(() => new COF({ nNeighbors: 3.5 })).toThrow(TypeError);
    // @ts-expect-error invalid method
    expect(() => new COF({ method: 'slow' })).toThrow(/method/);
  });
});
