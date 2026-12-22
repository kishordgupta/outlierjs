import { describe, expect, it } from 'vitest';
import { IForest, type IForestOptions } from '../src/models/iforest';
import { rocAuc } from '../src/utils/metrics';
import { averagePathLength } from '../src/utils/tree';
import { loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

type Fx = ScoreFixture & {
  test_auc: number;
  test_auc_mean: number;
  offset: number;
  max_samples: number;
  feature_importances: number[];
};
const fx = loadFixture<Record<string, Fx>>('iforest');
const data = loadDataset('data');
const small = loadDataset('data_small');

const cases: Array<[string, IForestOptions, boolean]> = [
  ['default', {}, false],
  ['small', {}, true],
  ['max_samples_half', { maxSamples: 0.5, nEstimators: 150 }, false],
  ['max_samples_64', { maxSamples: 64 }, false],
  ['max_features', { maxFeatures: 0.6 }, false],
  ['bootstrap', { bootstrap: true, contamination: 0.2 }, false],
];

describe('IForest', () => {
  for (const [key, opts, isSmall] of cases) {
    it(`agrees with PyOD statistically (${key})`, () => {
      const d = isSmall ? small : data;
      const det = new IForest({ ...opts, randomState: 42 }).fit(d.X_train);
      const test = det.decisionFunction(d.X_test);
      // Our random stream differs from NumPy's: compare detection quality and ranking.
      expect(rocAuc(d.y_test, test)).toBeGreaterThanOrEqual(fx[key].test_auc_mean - 0.05);
      expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.85);
      expect(spearman(det.decisionScores, fx[key].train_scores)).toBeGreaterThan(0.85);
      expect(det.maxSamplesFitted).toBe(fx[key].max_samples);
      // The offset is a score percentile: close to PyOD's in value.
      expect(Math.abs(det.offset - fx[key].offset)).toBeLessThan(0.03);
      // Threshold / labels follow contamination.
      const nOut = det.labels.reduce((a, b) => a + b, 0);
      expect(nOut).toBe(fx[key].train_labels.reduce((a, b) => a + b, 0));
    });
  }

  it('scores are 2^(-E[h]/c(psi)) + offset, with sklearn-style trees', () => {
    const det = new IForest({ randomState: 1, nEstimators: 10 }).fit(data.X_train);
    expect(det.estimators).toHaveLength(10);
    const maxDepth = Math.ceil(Math.log2(det.maxSamplesFitted));
    for (const t of det.estimators) {
      expect(Math.max(...t.depth)).toBeLessThanOrEqual(maxDepth);
      expect(t.nNodeSamples[0]).toBe(det.maxSamplesFitted);
    }
    const x = data.X_test[0];
    const xf = x.map(Math.fround);
    let h = 0;
    for (const t of det.estimators) {
      const leaf = t.apply(xf);
      h += t.depth[leaf] + averagePathLength(t.nNodeSamples[leaf]);
    }
    const expected = Math.pow(2, -h / (10 * averagePathLength(det.maxSamplesFitted))) + det.offset;
    expect(det.decisionFunction([x])[0]).toBeCloseTo(expected, 12);
  });

  it('matches c(n) of scikit-learn', () => {
    expect(averagePathLength(0)).toBe(0);
    expect(averagePathLength(1)).toBe(0);
    expect(averagePathLength(2)).toBe(1);
    expect(averagePathLength(256)).toBe(10.244770920119917);
    expect(averagePathLength(3)).toBe(1.207392357589623);
  });

  it('exposes normalised feature importances', () => {
    const det = new IForest({ randomState: 0 }).fit(data.X_train);
    const fi = det.featureImportances;
    expect(fi).toHaveLength(5);
    expect(fi.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
    // Splits use every feature about equally, as in PyOD.
    for (let j = 0; j < 5; j++)
      expect(Math.abs(fi[j] - fx.default.feature_importances[j])).toBeLessThan(0.1);
    const sub = new IForest({ randomState: 0, maxFeatures: 0.4 }).fit(data.X_train);
    expect(sub.estimatorsFeatures.every((f) => f.length === 2)).toBe(true);
    expect(sub.featureImportances.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });

  it('bootstraps samples with replacement', () => {
    const det = new IForest({ randomState: 3, bootstrap: true, nEstimators: 5 }).fit(data.X_train);
    const s = det.estimatorsSamples[0];
    expect(s).toHaveLength(200);
    expect(new Set(s).size).toBeLessThan(200);
    expect(det.estimators[0].nNodeSamples[0]).toBe(new Set(s).size);
  });

  it('is reproducible with randomState', () => {
    const a = new IForest({ randomState: 7 }).fit(data.X_train).decisionFunction(data.X_test);
    const b = new IForest({ randomState: 7 }).fit(data.X_train).decisionFunction(data.X_test);
    const c = new IForest({ randomState: 8 }).fit(data.X_train).decisionFunction(data.X_test);
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts binary labels', () => {
    const det = new IForest({ randomState: 0 }).fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(100);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('handles constant features and tiny samples', () => {
    const X = Array.from({ length: 20 }, (_, i) => [1, i % 2 === 0 ? 0 : 1]);
    const det = new IForest({ randomState: 0 }).fit(X);
    expect(det.decisionScores.every(Number.isFinite)).toBe(true);
    expect(det.estimators.every((t) => t.feature.every((f) => f === -1 || f === 1))).toBe(true);
    const one = new IForest({ randomState: 0, maxSamples: 0.05 }).fit(X); // 1 sample per tree
    expect(one.decisionScores.every((s) => Math.abs(s - 0.5 - one.offset) < 1e-12)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new IForest({ nEstimators: 0 })).toThrow(RangeError);
    expect(() => new IForest({ nEstimators: 2.5 })).toThrow(RangeError);
    expect(() => new IForest({ maxSamples: 0 })).toThrow(RangeError);
    expect(() => new IForest({ maxSamples: 10.5 })).toThrow(RangeError);
    expect(() => new IForest({ maxSamples: 'x' as never })).toThrow(TypeError);
    expect(() => new IForest({ maxFeatures: -1 })).toThrow(RangeError);
    expect(() => new IForest({ bootstrap: 1 as never })).toThrow(TypeError);
    expect(() => new IForest({ maxFeatures: 9 }).fit(data.X_train)).toThrow(RangeError);
    expect(() => new IForest({ maxSamples: 0.001 }).fit(data.X_train)).toThrow(RangeError);
    expect(() => new IForest().decisionFunction(data.X_test)).toThrow(/not fitted/);
  });
});
