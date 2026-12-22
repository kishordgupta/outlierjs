import { describe, expect, it } from 'vitest';
import * as od from '../src';
import { loadDataset } from './helpers';

const big = loadDataset('data');

/** Every tabular detector with constructor options suitable for the 200x5 dataset. */
const tabular: [string, () => od.BaseDetector][] = [
  ['ABOD', () => new od.ABOD()],
  ['CBLOF', () => new od.CBLOF({ randomState: 0 })],
  ['CD', () => new od.CD()],
  ['COF', () => new od.COF()],
  ['COPOD', () => new od.COPOD()],
  ['ECOD', () => new od.ECOD()],
  ['FeatureBagging', () => new od.FeatureBagging({ randomState: 0 })],
  ['GMM', () => new od.GMM({ randomState: 0 })],
  ['HBOS', () => new od.HBOS()],
  ['HDBSCAN', () => new od.HDBSCAN()],
  ['IForest', () => new od.IForest({ randomState: 0 })],
  ['INNE', () => new od.INNE({ randomState: 0 })],
  ['KDE', () => new od.KDE()],
  ['KNN', () => new od.KNN()],
  ['KPCA', () => new od.KPCA({ randomState: 0 })],
  ['LMDD', () => new od.LMDD({ randomState: 0 })],
  ['LODA', () => new od.LODA({ randomState: 0 })],
  ['LOF', () => new od.LOF()],
  ['LSCP', () => new od.LSCP({ detectorList: [new od.LOF(), new od.KNN()], randomState: 0 })],
  ['MCD', () => new od.MCD({ randomState: 0 })],
  ['OCSVM', () => new od.OCSVM()],
  ['PCA', () => new od.PCA()],
  ['QMCD', () => new od.QMCD()],
  ['ROD', () => new od.ROD()],
  ['Sampling', () => new od.Sampling({ randomState: 0 })],
  ['SOD', () => new od.SOD()],
  ['SOS', () => new od.SOS()],
  // Slower (O(n^3)) detectors run on the 60x3 dataset
  ['LOCI', () => new od.LOCI()],
  ['RGraph', () => new od.RGraph()],
];

const SMALL = new Set(['LOCI', 'RGraph']);
const small = loadDataset('data_small');

describe('every tabular detector', () => {
  it.each(tabular)('%s fits, scores and predicts', (name, make) => {
    const data = SMALL.has(name) ? small : big;
    const det = make().fit(data.X_train);
    expect(det.decisionScores).toHaveLength(data.X_train.length);
    expect(det.labels.every((l) => l === 0 || l === 1)).toBe(true);
    expect(Number.isFinite(det.threshold)).toBe(true);
    const scores = det.decisionFunction(data.X_test);
    expect(scores).toHaveLength(data.X_test.length);
    expect(scores.every((s) => !Number.isNaN(s))).toBe(true);
    const proba = det.predictProba(data.X_test);
    expect(proba.every(([a, b]) => Math.abs(a + b - 1) < 1e-12)).toBe(true);
    expect(det.predict(data.X_test).every((l) => l === 0 || l === 1)).toBe(true);
  });

  it('covers every exported BaseDetector subclass', () => {
    const tested = new Set<string>(tabular.map(([n]) => n));
    const exported = Object.entries(od)
      .filter(
        ([, v]) =>
          typeof v === 'function' &&
          v.prototype instanceof od.BaseDetector &&
          !(v.prototype instanceof od.BaseTimeSeriesDetector),
      )
      .map(([n]) => n)
      .filter((n) => n !== 'MAD' && n !== 'BaseTimeSeriesDetector');
    expect(exported.filter((n) => !tested.has(n))).toEqual([]);
  });
});
