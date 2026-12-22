import { describe, expect, it } from 'vitest';
import { RGraph, type RGraphOptions } from '../src/models/rgraph';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('rgraph');

const cases: [string, RGraphOptions, 'data' | 'data_small', number][] = [
  ['small_default', {}, 'data_small', 1e-7],
  // coordinate descent stops at a duality-gap tolerance, so coefficients agree to ~1e-6
  ['small_cd', { algorithm: 'lasso_cd' }, 'data_small', 1e-5],
  [
    'small_gamma',
    { gammaNz: false, gamma: 5, nNonzero: 5, transitionSteps: 20 },
    'data_small',
    1e-7,
  ],
  ['small_lr', { gamma: 1e4 }, 'data_small', 1e-7],
  ['small_noactive', { activeSupport: false, blocksizeTestData: 7 }, 'data_small', 1e-7],
  ['small_nopre', { preprocessing: false }, 'data_small', 1e-7],
  ['data_default', {}, 'data', 1e-7],
];

describe('RGraph', () => {
  it.each(cases)(
    'matches PyOD (%s)',
    (key, opts, ds, rtol) => {
      const d = ds === 'data' ? data : small;
      const f = fx[key];
      const det = new RGraph(opts).fit(d.X_train);
      expectAllClose(det.decisionScores, f.train_scores, rtol, 1e-12);
      expectAllClose(det.decisionFunction(d.X_test), f.test_scores, rtol, 1e-12);
      expect(det.threshold).toBeCloseTo(f.threshold, 10);
      expect(det.labels).toEqual(f.train_labels);
    },
    60_000,
  );

  it('active support + coordinate descent is close to PyOD', () => {
    // The visiting order of the active support comes from numpy's argpartition
    // (introselect), which is not reproduced; cyclic coordinate descent is
    // order-sensitive at its 1e-8 duality-gap tolerance, which moves the
    // scores of poorly represented samples (the outliers) by ~1%.
    const f = fx.data_knn;
    const det = new RGraph({ supportInit: 'knn', supportSize: 50, algorithm: 'lasso_cd' }).fit(
      data.X_train,
    );
    expect(spearman(det.decisionScores, f.train_scores)).toBeGreaterThan(0.95);
    const s = det.decisionFunction(data.X_test);
    expect(spearman(s, f.test_scores)).toBeGreaterThan(0.95);
    expect(Math.abs(rocAuc(data.y_test, s) - rocAuc(data.y_test, f.test_scores))).toBeLessThan(
      0.05,
    );
  }, 60_000);

  it('predict returns 0/1 labels', () => {
    const det = new RGraph().fit(small.X_train);
    const p = det.predict(small.X_test);
    expect(p).toHaveLength(small.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
    expect(det.transitionMatrix.length).toBe(small.X_train.length + 10);
  });

  it('validates options', () => {
    expect(() => new RGraph({ transitionSteps: 0 })).toThrow(RangeError);
    expect(() => new RGraph({ nNonzero: 1.5 })).toThrow(RangeError);
    expect(() => new RGraph({ gamma: 0 })).toThrow(RangeError);
    expect(() => new RGraph({ tau: 2 })).toThrow(RangeError);
    // @ts-expect-error invalid algorithm
    expect(() => new RGraph({ algorithm: 'omp' })).toThrow(RangeError);
    // @ts-expect-error invalid support init
    expect(() => new RGraph({ supportInit: 'foo' })).toThrow(RangeError);
    expect(() => new RGraph({ blocksizeTestData: 0 })).toThrow(RangeError);
  });
});
