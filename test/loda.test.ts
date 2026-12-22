import { describe, expect, it } from 'vitest';
import { LODA, type LODAOptions } from '../src/models/loda';
import { rocAuc, type Matrix } from '../src';
import type { RandomState } from '../src/utils/random';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

type Fx = ScoreFixture & { projections: Matrix; auc: number };
const fx = loadFixture<Record<string, Fx>>('loda');

const cases: [string, 'data' | 'data_small' | 'data_1d', LODAOptions][] = [
  ['data', 'data', {}],
  ['data_n_binsauto', 'data', { nBins: 'auto' }],
  [
    'data_n_bins5_n_random_cuts30_contamination0.2',
    'data',
    { nBins: 5, nRandomCuts: 30, contamination: 0.2 },
  ],
  ['data_small', 'data_small', {}],
  ['data_1d', 'data_1d', {}],
];

/** LODA fed with PyOD's projection matrix, to check the deterministic part exactly. */
class FixedLODA extends LODA {
  constructor(
    private readonly fixed: Matrix,
    opts: LODAOptions,
  ) {
    super(opts);
  }
  protected override generateProjections(_d: number, _rng: RandomState): Matrix {
    return this.fixed.map((r) => [...r]);
  }
}

describe('LODA', () => {
  it.each(cases)('matches PyOD exactly given its projections (%s)', (key, ds, opts) => {
    const data = loadDataset(ds);
    const det = new FixedLODA(fx[key].projections, opts).fit(data.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(data.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it.each(cases)('with its own projections, performs like PyOD (%s)', (key, ds, opts) => {
    const data = loadDataset(ds);
    const det = new LODA({ ...opts, randomState: 42 }).fit(data.X_train);
    const test = det.decisionFunction(data.X_test);
    const auc = rocAuc(data.y_test, test);
    expect(auc).toBeGreaterThanOrEqual(fx[key].auc - 0.05);
    expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.8);
  });

  it('draws sparse projections with floor(sqrt(d)) non-zero weights', () => {
    const det = new LODA({ randomState: 1 }).fit(loadDataset('data').X_train);
    expect(det.projections).toHaveLength(100);
    for (const p of det.projections) expect(p.filter((v) => v !== 0)).toHaveLength(2);
    expect(det.histograms[0].reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('is reproducible for a seed and varies across seeds', () => {
    const { X_train } = loadDataset('data');
    const a = new LODA({ randomState: 7 }).fit(X_train).decisionScores;
    const b = new LODA({ randomState: 7 }).fit(X_train).decisionScores;
    const c = new LODA({ randomState: 8 }).fit(X_train).decisionScores;
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts 0/1 labels', () => {
    const data = loadDataset('data');
    const pred = new LODA({ randomState: 0 }).fit(data.X_train).predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new LODA({ nBins: 0 })).toThrow(RangeError);
    expect(() => new LODA({ nBins: 2.5 })).toThrow(TypeError);
    expect(() => new LODA({ nBins: 'x' as 'auto' })).toThrow(TypeError);
    expect(() => new LODA({ nRandomCuts: 0 })).toThrow(RangeError);
    expect(() => new LODA({ nRandomCuts: 1.5 })).toThrow(TypeError);
    expect(() => new LODA().decisionFunction([[1]])).toThrow(/not fitted/);
  });
});
