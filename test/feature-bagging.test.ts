import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { FeatureBagging, type FeatureBaggingOptions } from '../src/models/feature-bagging';
import { KNN } from '../src/models/knn';
import { LOF } from '../src/models/lof';
import { loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const fx = loadFixture<Record<string, ScoreFixture & { test_auc: number }>>('feature_bagging');

const cases: [string, FeatureBaggingOptions][] = [
  ['default', { randomState: 42 }],
  [
    'knn_max',
    { baseEstimator: () => new KNN(), combination: 'max', nEstimators: 15, randomState: 42 },
  ],
  ['bootstrap', { bootstrapFeatures: true, maxFeatures: 0.8, randomState: 42 }],
];

describe('FeatureBagging', () => {
  it.each(cases)('is close to PyOD (%s)', (key, opts) => {
    const det = new FeatureBagging(opts).fit(data.X_train);
    const test = det.decisionFunction(data.X_test);
    expect(rocAuc(data.y_test, test)).toBeGreaterThanOrEqual(fx[key].test_auc - 0.05);
    expect(spearman(det.decisionScores, fx[key].train_scores)).toBeGreaterThan(0.8);
    expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.8);
    expect(det.labels.reduce((a, b) => a + b, 0)).toBe(20);
  });

  it('draws feature subsets within [floor(d/2), maxFeatures]', () => {
    const det = new FeatureBagging({ nEstimators: 30, randomState: 1 }).fit(data.X_train);
    expect(det.estimators).toHaveLength(30);
    for (const f of det.estimatorsFeatures) {
      expect(f.length).toBeGreaterThanOrEqual(2);
      expect(f.length).toBeLessThanOrEqual(5);
      expect(new Set(f).size).toBe(f.length);
    }
    expect(det.estimators[0]).toBeInstanceOf(LOF);
  });

  it('is reproducible with randomState and varies with the seed', () => {
    const a = new FeatureBagging({ randomState: 7 }).fit(data.X_train);
    const b = new FeatureBagging({ randomState: 7 }).fit(data.X_train);
    const c = new FeatureBagging({ randomState: 8 }).fit(data.X_train);
    expect(a.decisionScores).toEqual(b.decisionScores);
    expect(a.decisionFunction(data.X_test)).toEqual(b.decisionFunction(data.X_test));
    expect(a.decisionScores).not.toEqual(c.decisionScores);
  });

  it('passes a per-estimator seed to the factory', () => {
    const seeds: number[] = [];
    new FeatureBagging({
      nEstimators: 4,
      randomState: 3,
      baseEstimator: (seed) => {
        seeds.push(seed);
        return new KNN();
      },
    }).fit(data.X_train);
    expect(seeds).toHaveLength(4);
    expect(new Set(seeds).size).toBe(4);
  });

  it('predicts 0/1 labels on new data', () => {
    const det = new FeatureBagging({ randomState: 0 }).fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(() => det.decisionFunction([[1, 2, 3]])).toThrow(/features/);
  });

  it('validates options', () => {
    expect(() => new FeatureBagging({ nEstimators: 0 })).toThrow(RangeError);
    expect(() => new FeatureBagging({ nEstimators: 1.5 })).toThrow(TypeError);
    expect(() => new FeatureBagging({ maxFeatures: 0 })).toThrow(/maxFeatures/);
    expect(() => new FeatureBagging({ maxFeatures: 2.5 })).toThrow(TypeError);
    // @ts-expect-error invalid combination
    expect(() => new FeatureBagging({ combination: 'median' })).toThrow(/combination/);
    // @ts-expect-error invalid factory
    expect(() => new FeatureBagging({ baseEstimator: new LOF() })).toThrow(TypeError);
    expect(() => new FeatureBagging().fit(data.X_train.map((r) => [r[0]]))).toThrow(/2 features/);
    expect(() => new FeatureBagging({ maxFeatures: 0.2 }).fit(data.X_train)).toThrow(/maxFeatures/);
    expect(() => new FeatureBagging({ maxFeatures: 6 }).fit(data.X_train)).toThrow(/maxFeatures/);
  });
});
