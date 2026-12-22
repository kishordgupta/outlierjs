import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { SOD, numbaArgsort, type SODOptions } from '../src/models/sod';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const fx = loadFixture<Record<string, ScoreFixture>>('sod');

describe('SOD', () => {
  it.each([
    ['default', {}],
    ['k10_ref5', { nNeighbors: 10, refSet: 5, alpha: 0.5 }],
    ['k30_ref20', { nNeighbors: 30, refSet: 20, alpha: 0.9 }],
    ['manhattan', { metric: 'manhattan' }],
  ] as [string, SODOptions][])('matches PyOD (%s)', (key, opts) => {
    const det = new SOD(opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it('predicts 0/1 labels and detects the injected outliers', () => {
    const det = new SOD().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.7); // PyOD: 0.759
  });

  it('numbaArgsort sorts', () => {
    const v = Array.from({ length: 200 }, (_, i) => (i * 7919) % 13);
    const order = numbaArgsort(v);
    for (let i = 1; i < v.length; i++) expect(v[order[i - 1]]).toBeLessThanOrEqual(v[order[i]]);
    expect([...order].sort((a, b) => a - b)).toEqual(v.map((_, i) => i));
  });

  it('validates options', () => {
    expect(() => new SOD({ nNeighbors: 0 })).toThrow(RangeError);
    expect(() => new SOD({ refSet: 30 })).toThrow(/refSet/);
    expect(() => new SOD({ refSet: 2.5 })).toThrow(TypeError);
    expect(() => new SOD({ alpha: 1.5 })).toThrow(/alpha/);
    expect(() => new SOD().fit(data.X_train.slice(0, 20))).toThrow(/more than/);
  });
});
