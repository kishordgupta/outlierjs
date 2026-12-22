import { describe, expect, it } from 'vitest';
import { HDBSCAN, type HDBSCANOptions } from '../src/models/hdbscan';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

type Fx = ScoreFixture & { cluster_labels: number[]; probabilities: number[] };
const fx = loadFixture<Record<string, Fx>>('hdbscan');

const params: Record<string, HDBSCANOptions> = {
  default: {},
  mcs10: { minClusterSize: 10 },
  ms3: { minSamples: 3 },
  mcs15: { minClusterSize: 15, contamination: 0.2 },
  alpha: { alpha: 0.7, minSamples: 4 },
  manhattan: { metric: 'manhattan' },
  cosine: { metric: 'cosine', alpha: 0.8 },
};

describe('HDBSCAN', () => {
  for (const ds of ['data', 'data_small', 'data_1d'] as const) {
    for (const [key, opts] of Object.entries(params)) {
      const name = `${ds}_${key}`;
      if (!fx[name]) continue;
      it(`matches PyOD on ${name}`, () => {
        const data = loadDataset(ds);
        const det = new HDBSCAN(opts).fit(data.X_train);
        expect(det.clusterLabels).toEqual(fx[name].cluster_labels);
        expectAllClose(det.probabilities, fx[name].probabilities);
        expectAllClose(det.decisionScores, fx[name].train_scores);
        expectAllClose(det.decisionFunction(data.X_test), fx[name].test_scores);
        expect(det.threshold).toBeCloseTo(fx[name].threshold, 9);
        expect(det.labels).toEqual(fx[name].train_labels);
      });
    }
  }

  it('predicts binary labels for new data', () => {
    const data = loadDataset('data');
    const det = new HDBSCAN().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(det.condensedTree.length).toBeGreaterThan(0);
  });

  it('validates options', () => {
    expect(() => new HDBSCAN({ minClusterSize: 1 })).toThrow(RangeError);
    expect(() => new HDBSCAN({ minSamples: 0 })).toThrow(RangeError);
    expect(() => new HDBSCAN({ alpha: 0 })).toThrow(RangeError);
    expect(() => new HDBSCAN({ metric: 'nope' as never })).toThrow(RangeError);
    expect(() => new HDBSCAN({ minSamples: 50 }).fit([[0], [1], [2]])).toThrow(RangeError);
    expect(() => new HDBSCAN().fit([[0]])).toThrow(RangeError);
  });
});
