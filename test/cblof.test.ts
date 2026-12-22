import { describe, expect, it } from 'vitest';
import { CBLOF, type CBLOFOptions, type ClusteringEstimator } from '../src/models/cblof';
import { KMeans } from '../src/utils/kmeans';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

type RunFx = ScoreFixture & {
  labels: number[];
  centers: number[][];
  test_labels: number[];
  test_auc: number;
  small: number[];
  large: number[];
};
interface KMeansFx {
  init: number[][];
  labels: number[];
  centers: number[][];
  inertia: number;
  n_iter: number;
}
const fx = loadFixture<
  Record<string, RunFx> & {
    kmeans: Record<string, KMeansFx>;
    kmeans_pp_inertia: Record<string, number[]>;
  }
>('cblof');
const data = loadDataset('data');
const small = loadDataset('data_small');

/** Replays PyOD's (scikit-learn) clustering so CBLOF itself can be compared exactly. */
function replay(f: RunFx, Xtest: number[][]): ClusteringEstimator {
  return {
    fit: () => ({ labels: f.labels, centers: f.centers }),
    predict: (X) => {
      expect(X).toEqual(Xtest);
      return f.test_labels;
    },
  };
}

const runs: Array<[string, CBLOFOptions, 'data' | 'data_small']> = [
  ['default', {}, 'data'],
  ['weights', { useWeights: true }, 'data'],
  ['alpha_beta', { nClusters: 6, alpha: 0.8, beta: 3 }, 'data'],
  ['small', { nClusters: 4 }, 'data_small'],
];

describe('CBLOF', () => {
  for (const [key, opts, ds] of runs) {
    it(`matches PyOD given the same clustering (${key})`, () => {
      const d = ds === 'data' ? data : small;
      const det = new CBLOF({ ...opts, clusteringEstimator: replay(fx[key], d.X_test) }).fit(
        d.X_train,
      );
      expect(det.smallClusterLabels).toEqual(fx[key].small);
      expect(det.largeClusterLabels).toEqual(fx[key].large);
      expectAllClose(det.decisionScores, fx[key].train_scores);
      expectAllClose(det.decisionFunction(d.X_test), fx[key].test_scores);
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 9);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  it('computes centres as cluster means when the estimator gives none', () => {
    const f = fx.default;
    const det = new CBLOF({ clusteringEstimator: { fit: () => ({ labels: f.labels }) } }).fit(
      data.X_train,
    );
    for (let c = 0; c < f.centers.length; c++) expectAllClose(det.clusterCenters[c], f.centers[c]);
    // Without predict, new samples go to the nearest centre (= KMeans.predict).
    expectAllClose(det.decisionFunction(data.X_test), f.test_scores, 1e-9);
  });

  it('default k-means CBLOF detects outliers like PyOD', () => {
    for (const [key, opts] of [
      ['default', { randomState: 0 }],
      ['weights', { randomState: 1, useWeights: true }],
      ['alpha_beta', { randomState: 2, nClusters: 6, alpha: 0.8, beta: 3 }],
    ] as const) {
      const det = new CBLOF(opts).fit(data.X_train);
      const test = det.decisionFunction(data.X_test);
      expect(rocAuc(data.y_test, test)).toBeGreaterThanOrEqual(fx[key].test_auc - 0.05);
      if (key !== 'weights') expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.8);
    }
  });

  it('is reproducible with randomState', () => {
    const a = new CBLOF({ randomState: 5 }).fit(data.X_train).decisionScores;
    const b = new CBLOF({ randomState: 5 }).fit(data.X_train).decisionScores;
    const c = new CBLOF({ randomState: 6 }).fit(data.X_train).decisionScores;
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts binary labels', () => {
    const det = new CBLOF({ randomState: 0 }).fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new CBLOF({ alpha: 1 })).toThrow(RangeError);
    expect(() => new CBLOF({ alpha: 0 })).toThrow(RangeError);
    expect(() => new CBLOF({ beta: 1 })).toThrow(RangeError);
    expect(() => new CBLOF({ nClusters: 1 })).toThrow(RangeError);
    expect(() => new CBLOF({ clusteringEstimator: {} as never })).toThrow(TypeError);
    const bad = new CBLOF({ clusteringEstimator: { fit: () => ({ labels: [0, -1] }) } });
    expect(() => bad.fit([[0], [1]])).toThrow(RangeError);
    // two equal clusters: no valid large/small separation
    const flat = new CBLOF({ clusteringEstimator: { fit: () => ({ labels: [0, 0, 1, 1] }) } });
    expect(() => flat.fit([[0], [0.1], [5], [5.1]])).toThrow(/cluster separation/);
  });
});

describe('KMeans', () => {
  for (const [key, opts, ds] of [
    ['k8', {}, 'data'],
    ['k3', {}, 'data'],
    ['k5_tol0', { tol: 0 }, 'data'],
    ['k4_iter2', { maxIter: 2 }, 'data_small'],
  ] as const) {
    it(`matches scikit-learn from fixed initial centres (${key})`, () => {
      const f = fx.kmeans[key];
      const X = (ds === 'data' ? data : small).X_train;
      const km = new KMeans({ nClusters: f.init.length, init: f.init, ...opts }).fit(X);
      expect(km.labels).toEqual(f.labels);
      for (let c = 0; c < f.centers.length; c++) expectAllClose(km.clusterCenters[c], f.centers[c]);
      expectAllClose([km.inertia], [f.inertia]);
      expect(km.nIter).toBe(f.n_iter);
      expect(km.predict(X)).toEqual(f.labels);
    });
  }

  it('k-means++ reaches inertias comparable to scikit-learn', () => {
    for (const k of [3, 8]) {
      const ref = fx.kmeans_pp_inertia[String(k)];
      const ours = Array.from(
        { length: 10 },
        (_, s) => new KMeans({ nClusters: k, randomState: s }).fit(data.X_train).inertia,
      );
      const mean = (v: number[]): number => v.reduce((a, b) => a + b, 0) / v.length;
      expect(mean(ours)).toBeLessThan(mean(ref) * 1.1);
      expect(Math.min(...ours)).toBeLessThan(Math.min(...ref) * 1.02);
    }
  });

  it('keeps the best of several random initialisations', () => {
    const one = new KMeans({ nClusters: 8, init: 'random', nInit: 1, randomState: 3 }).fit(
      data.X_train,
    );
    const many = new KMeans({ nClusters: 8, init: 'random', randomState: 3 }).fit(data.X_train);
    expect(many.inertia).toBeLessThanOrEqual(one.inertia);
  });

  it('relocates empty clusters', () => {
    // Two identical initial centres: one cluster is empty after the first assignment.
    const X = [[0], [0.1], [0.2], [10], [10.1], [10.2]];
    const km = new KMeans({ nClusters: 3, init: [[0], [0], [10]] }).fit(X);
    expect(new Set(km.labels).size).toBe(3);
  });

  it('validates options', () => {
    expect(() => new KMeans({ nClusters: 0 })).toThrow(RangeError);
    expect(() => new KMeans({ nInit: 0 })).toThrow(RangeError);
    expect(() => new KMeans({ maxIter: 0 })).toThrow(RangeError);
    expect(() => new KMeans({ tol: -1 })).toThrow(RangeError);
    expect(() => new KMeans({ init: 'bad' as never })).toThrow(RangeError);
    expect(() => new KMeans({ nClusters: 3 }).fit([[1], [2]])).toThrow(RangeError);
    expect(() => new KMeans({ nClusters: 2, init: [[1]] }).fit([[1], [2]])).toThrow(RangeError);
    expect(() => new KMeans().predict([[1]])).toThrow(/not fitted/);
  });
});
