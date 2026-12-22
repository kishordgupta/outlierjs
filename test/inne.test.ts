import { describe, expect, it } from 'vitest';
import { INNE, type INNEOptions } from '../src/models/inne';
import { rocAuc } from '../src/utils/metrics';
import { loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

type Fx = ScoreFixture & { test_auc: number; test_auc_mean: number };
const fx = loadFixture<Record<string, Fx>>('inne');
const data = loadDataset('data');
const small = loadDataset('data_small');

const cases: Array<[string, INNEOptions, boolean]> = [
  ['default', {}, false],
  ['small', {}, true],
  ['max_samples_16', { maxSamples: 16, nEstimators: 100 }, false],
  ['max_samples_frac', { maxSamples: 0.1, contamination: 0.2 }, false],
];

const mean = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length;

describe('INNE', () => {
  for (const [key, opts, isSmall] of cases) {
    it(`agrees with PyOD statistically (${key})`, () => {
      const d = isSmall ? small : data;
      const aucs: number[] = [];
      for (let seed = 0; seed < 5; seed++) {
        const det = new INNE({ ...opts, randomState: seed }).fit(d.X_train);
        const test = det.decisionFunction(d.X_test);
        aucs.push(rocAuc(d.y_test, test));
        // Our random stream differs from NumPy's: compare ranking, not values.
        expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.9);
        expect(spearman(det.decisionScores, fx[key].train_scores)).toBeGreaterThan(0.9);
      }
      // Mean over seeds vs PyOD's mean over seeds (single runs are noisy here).
      expect(mean(aucs)).toBeGreaterThanOrEqual(fx[key].test_auc_mean - 0.05);
    });
  }

  it('builds hyperspheres from the nearest other centre', () => {
    const det = new INNE({ randomState: 0, nEstimators: 3 }).fit(data.X_train);
    expect(det.maxSamplesFitted).toBe(8);
    expect(det.centroids).toHaveLength(3);
    for (let e = 0; e < 3; e++) {
      for (let c = 0; c < 8; c++) {
        expect(det.ratio[e][c]).toBeLessThan(1);
        expect(det.centroidsRadius[e][c]).toBeGreaterThan(0);
      }
    }
    // Points far away are covered by no hypersphere: isolation score 1.
    expect(det.decisionFunction([[1e6, 1e6, 1e6, 1e6, 1e6]])[0]).toBe(1);
  });

  it('is reproducible with randomState', () => {
    const a = new INNE({ randomState: 7 }).fit(data.X_train).decisionScores;
    const b = new INNE({ randomState: 7 }).fit(data.X_train).decisionScores;
    const c = new INNE({ randomState: 8 }).fit(data.X_train).decisionScores;
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts binary labels', () => {
    const det = new INNE({ randomState: 0 }).fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(100);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new INNE({ nEstimators: 0 })).toThrow(RangeError);
    expect(() => new INNE({ maxSamples: 0 })).toThrow(RangeError);
    expect(() => new INNE({ maxSamples: 3.5 })).toThrow(RangeError);
    expect(() => new INNE({ maxSamples: 'x' as never })).toThrow(TypeError);
    expect(() => new INNE({ maxSamples: 0.005 }).fit(data.X_train)).toThrow(RangeError);
    expect(() => new INNE().fit([[1, 2]])).toThrow(RangeError);
  });
});
