import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { KNN } from '../src/models/knn';
import { LOF } from '../src/models/lof';
import { LSCP, type LSCPOptions } from '../src/models/lscp';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const fx = loadFixture<Record<string, ScoreFixture & { test_auc: number }>>('lscp');

const lofList = (): LOF[] => [5, 10, 15, 20, 30, 40].map((k) => new LOF({ nNeighbors: k }));
const mixed = (): Omit<LSCPOptions, 'randomState'> => ({
  detectorList: [
    new LOF({ nNeighbors: 15 }),
    new KNN({ nNeighbors: 10 }),
    new KNN({ nNeighbors: 20, method: 'mean' }),
  ],
  localRegionSize: 50,
  localMaxFeatures: 0.8,
});

describe('LSCP', () => {
  it.each([
    ['lof', () => ({ detectorList: lofList(), randomState: 42 })],
    ['mixed', () => ({ ...mixed(), randomState: 42 })],
  ] as [string, () => LSCPOptions][])('is close to PyOD (%s)', (key, make) => {
    const det = new LSCP(make()).fit(data.X_train);
    const test = det.decisionFunction(data.X_test);
    expect(rocAuc(data.y_test, test)).toBeGreaterThanOrEqual(fx[key].test_auc - 0.05);
    expect(spearman(det.decisionScores, fx[key].train_scores)).toBeGreaterThan(0.7);
    expect(spearman(test, fx[key].test_scores)).toBeGreaterThan(0.7);
  });

  it('is reproducible with randomState and varies with the seed', () => {
    const run = (seed: number): number[][] => {
      const det = new LSCP({ ...mixed(), randomState: seed }).fit(data.X_train);
      return [det.decisionScores, det.decisionFunction(data.X_test)];
    };
    const [a, b, c] = [run(1), run(1), run(2)];
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('matches PyOD exactly when no random projections are drawn', () => {
    // localMaxFeatures === localMinFeatures (0.5): every local region uses all features
    const f = fx.all_features;
    const det = new LSCP({
      detectorList: [...lofList(), new KNN({ nNeighbors: 5 }), new KNN({ nNeighbors: 15 })],
      localMaxFeatures: 0.5,
      nBins: 4,
    }).fit(data.X_train);
    expectAllClose(det.decisionScores, f.train_scores);
    expectAllClose(det.decisionFunction(data.X_test), f.test_scores);
    expect(det.threshold).toBeCloseTo(f.threshold, 10);
    expect(det.labels).toEqual(f.train_labels);
  });

  it('predicts 0/1 labels on new data', () => {
    const det = new LSCP({ detectorList: lofList(), randomState: 0 }).fit(data.X_train);
    expect(det.nBinsFit).toBe(6);
    expect(det.trainingPseudoLabel).toHaveLength(data.X_train.length);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new LSCP({ detectorList: [new LOF()] })).toThrow(/at least 2/);
    // @ts-expect-error invalid detector
    expect(() => new LSCP({ detectorList: [new LOF(), {}] })).toThrow(TypeError);
    expect(() => new LSCP({ detectorList: lofList(), localRegionSize: 0 })).toThrow(
      /localRegionSize/,
    );
    expect(() => new LSCP({ detectorList: lofList(), nBins: 0 })).toThrow(/nBins/);
    expect(() => new LSCP({ detectorList: lofList(), localMaxFeatures: 0 })).toThrow(
      /localMaxFeatures/,
    );
  });
});
