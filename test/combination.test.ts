import { describe, expect, it } from 'vitest';
import { aom, average, majorityVote, maximization, median, moa } from '../src/models/combination';
import { expectAllClose, loadFixture } from './helpers';

const fx = loadFixture('combination');

describe('score combination', () => {
  it('matches combo for the deterministic combiners', () => {
    expectAllClose(average(fx.scores), fx.average);
    expectAllClose(average(fx.scores, fx.weights), fx.average_weighted);
    expectAllClose(maximization(fx.scores), fx.maximization);
    expectAllClose(median(fx.scores), fx.median);
    expectAllClose(median(fx.scores8), fx.median8);
    expect(majorityVote(fx.labels)).toEqual(fx.majority_vote);
    expect(majorityVote(fx.labels, fx.label_weights)).toEqual(fx.majority_vote_weighted);
    expect(majorityVote(fx.labels3)).toEqual(fx.majority_vote3);
  });

  it('matches combo for AOM / MOA with one detector per bucket', () => {
    expectAllClose(aom(fx.scores, { nBuckets: 6, randomState: 1 }), fx.aom_full);
    expectAllClose(moa(fx.scores, { nBuckets: 6, randomState: 1 }), fx.moa_full);
  });

  it('uses the combo formula for static buckets', () => {
    // Rebuild combo's buckets from its permutation and check the formula.
    const perm: number[] = fx.perm8;
    const S: number[][] = fx.scores8;
    const aomRef = S.map((r) => {
      let s = 0;
      for (let b = 0; b < 4; b++) s += Math.max(r[perm[2 * b]], r[perm[2 * b + 1]]);
      return s / 4;
    });
    const moaRef = S.map((r) => {
      const m = [0, 1].map((b) => perm.slice(4 * b, 4 * b + 4).reduce((a, j) => a + r[j], 0) / 4);
      return Math.max(...m);
    });
    expectAllClose(aomRef, fx.aom_static);
    expectAllClose(moaRef, fx.moa_static);
    // Our buckets come from our own generator: each row is a valid partition result.
    const ours = aom(S, { nBuckets: 4, randomState: 7 });
    for (let i = 0; i < S.length; i++) {
      expect(ours[i]).toBeLessThanOrEqual(Math.max(...S[i]) + 1e-12);
      expect(ours[i]).toBeGreaterThanOrEqual(average([S[i]])[0] - 1e-12);
    }
  });

  it('is reproducible and supports bootstrap / dynamic buckets', () => {
    const S: number[][] = fx.scores8;
    for (const opts of [
      { nBuckets: 4 },
      { nBuckets: 4, bootstrapEstimators: true },
      { nBuckets: 3, method: 'dynamic' as const },
    ]) {
      const a = aom(S, { ...opts, randomState: 3 });
      expect(aom(S, { ...opts, randomState: 3 })).toEqual(a);
      expect(a).toHaveLength(S.length);
      const m = moa(S, { ...opts, randomState: 3 });
      expect(m.every(Number.isFinite)).toBe(true);
    }
  });

  it('validates inputs', () => {
    expect(() => average([[1, 2]], [1])).toThrow(RangeError);
    expect(() => majorityVote([[0.5, 1]])).toThrow(TypeError);
    expect(() => majorityVote([[0, 1]], [1, 2, 3])).toThrow(RangeError);
    expect(() => aom(fx.scores, { nBuckets: 1 })).toThrow(RangeError);
    expect(() => aom(fx.scores, { nBuckets: 7 })).toThrow(RangeError);
    expect(() => aom(fx.scores, { nBuckets: 4 })).toThrow(/remainder/);
    expect(() => moa([[1, 2, 3, 4]], { nBuckets: 2, method: 'dynamic' })).toThrow(RangeError);
    expect(() => moa(fx.scores, { nBuckets: 2, method: 'x' as never })).toThrow(RangeError);
    expect(() => maximization([])).toThrow(RangeError);
  });
});
