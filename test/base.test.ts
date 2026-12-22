import { describe, expect, it } from 'vitest';
import { BaseDetector, NotFittedError, type Matrix, type Vector } from '../src';
import { expectAllClose } from './helpers';

/** Scores each sample by the sum of its features. */
class SumDetector extends BaseDetector {
  protected _fit(X: Matrix): Vector {
    return this._decisionFunction(X);
  }
  protected _decisionFunction(X: Matrix): Vector {
    return X.map((r) => r.reduce((a, b) => a + b, 0));
  }
}

const X = Array.from({ length: 10 }, (_, i) => [i, 0]);

describe('BaseDetector', () => {
  it('derives threshold and labels from contamination like PyOD', () => {
    const det = new SumDetector({ contamination: 0.2 }).fit(X);
    // numpy.percentile([0..9], 80) = 7.2
    expect(det.threshold).toBeCloseTo(7.2, 12);
    expect(det.labels).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 1, 1]);
    expect(
      det.predict([
        [100, 0],
        [-1, 0],
      ]),
    ).toEqual([1, 0]);
  });

  it('predictProba linear and unify are valid probabilities', () => {
    const det = new SumDetector().fit(X);
    const lin = det.predictProba([
      [0, 0],
      [9, 0],
      [20, 0],
    ]);
    expectAllClose(
      lin.map((r) => r[1]),
      [0, 1, 1],
    );
    for (const r of det.predictProba(
      [
        [3, 0],
        [50, 0],
      ],
      'unify',
    )) {
      expect(r[0] + r[1]).toBeCloseTo(1, 12);
      expect(r[1]).toBeGreaterThanOrEqual(0);
    }
  });

  it('predictConfidence is in [0, 1]', () => {
    const det = new SumDetector().fit(X);
    for (const c of det.predictConfidence([
      [0, 0],
      [5, 0],
      [100, 0],
    ])) {
      expect(c).toBeGreaterThanOrEqual(0);
      expect(c).toBeLessThanOrEqual(1);
    }
  });

  it('validates input and fitted state', () => {
    expect(() => new SumDetector({ contamination: 0.7 })).toThrow(RangeError);
    expect(() => new SumDetector().decisionFunction(X)).toThrow(NotFittedError);
    const det = new SumDetector().fit(X);
    expect(() => det.decisionFunction([[1, 2, 3]])).toThrow(/features/);
    expect(() => det.fit([[1, NaN]])).toThrow(/non-finite/);
    expect(() => det.fit([[1, 2], [3]])).toThrow(/Row 1/);
  });
});
