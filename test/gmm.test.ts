import { describe, expect, it } from 'vitest';
import {
  GMM,
  type GMMCovarianceType,
  type GMMCovariances,
  type GMMOptions,
} from '../src/models/gmm';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');

interface GMMFixture extends ScoreFixture {
  n_iter_?: number;
  lower_bound_?: number;
  auc?: number;
  init?: { weights_init: number[]; means_init: number[][]; precisions_init: GMMCovariances };
  weights_?: number[];
  means_?: number[][];
  precisions_?: GMMCovariances;
}
const fx = loadFixture<Record<string, GMMFixture>>('gmm');
const types: GMMCovarianceType[] = ['full', 'tied', 'diag', 'spherical'];

function check(det: GMM, f: GMMFixture, Xtest: number[][], rtol = 1e-7): void {
  expectAllClose(det.decisionScores, f.train_scores, rtol);
  expectAllClose(det.decisionFunction(Xtest), f.test_scores, rtol);
  expect(det.threshold).toBeCloseTo(f.threshold, 6);
  expect(det.labels).toEqual(f.train_labels);
}

describe('GMM', () => {
  it.each(types)('single component matches PyOD (%s)', (ct) => {
    const f = fx[`k1_${ct}`];
    const det = new GMM({ covarianceType: ct }).fit(data.X_train);
    check(det, f, data.X_test);
    expect(det.nIter).toBe(f.n_iter_);
    expect(det.lowerBound).toBeCloseTo(f.lower_bound_!, 10);
    expect(det.converged).toBe(true);
  });

  it('single component with regCovar / tol / random init matches PyOD', () => {
    const det = new GMM({ regCovar: 0.1, tol: 1e-6, initParams: 'random' }).fit(small.X_train);
    check(det, fx.k1_reg, small.X_test);
  });

  it.each(types)('explicit initial parameters match PyOD (%s)', (ct) => {
    const f = fx[`init_${ct}`];
    const opts: GMMOptions = {
      nComponents: 3,
      covarianceType: ct,
      tol: 1e-6,
      weightsInit: f.init!.weights_init,
      meansInit: f.init!.means_init,
      precisionsInit: f.init!.precisions_init,
    };
    const det = new GMM(opts).fit(data.X_train);
    // EM is deterministic from a fixed start; allow for accumulated rounding over the iterations
    check(det, f, data.X_test, 1e-6);
    expect(det.nIter).toBe(f.n_iter_);
    expectAllClose(det.weights, f.weights_!, 1e-6);
    expectAllClose(det.means.flat(), f.means_!.flat(), 1e-6);
    expectAllClose(
      (det.precisions as number[]).flat(2) as number[],
      (f.precisions_ as number[]).flat(2) as number[],
      1e-5,
    );
    // scoreSamples is the log-likelihood, i.e. -decisionFunction
    const ll = det.scoreSamples(data.X_test);
    expectAllClose(
      ll.map((v) => -v),
      f.test_scores,
      1e-6,
    );
  });

  it.each(['full', 'diag'] as const)('random 3-component fit is close to PyOD (%s)', (ct) => {
    const f = fx[`k3_${ct}`];
    const opts: GMMOptions = { nComponents: 3, covarianceType: ct, randomState: 42 };
    const det = new GMM(opts).fit(data.X_train);
    const s = det.decisionFunction(data.X_test);
    expect(rocAuc(data.y_test, s)).toBeGreaterThanOrEqual(f.auc! - 0.05);
    expect(spearman(s, f.test_scores)).toBeGreaterThan(0.8);
    const again = new GMM(opts).fit(data.X_train);
    expect(again.decisionScores).toEqual(det.decisionScores);
    const other = new GMM({ ...opts, randomState: 7 }).fit(data.X_train);
    expect(other.decisionScores).not.toEqual(det.decisionScores);
  });

  it.each(['kmeans', 'k-means++', 'random', 'random_from_data'] as const)(
    'init %s detects outliers',
    (initParams) => {
      const det = new GMM({ nComponents: 2, initParams, nInit: 2, randomState: 1 }).fit(
        data.X_train,
      );
      expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
      const p = det.predict(data.X_test);
      expect(p).toHaveLength(data.X_test.length);
      expect(p.every((v) => v === 0 || v === 1)).toBe(true);
      expect(det.predictComponent(data.X_test).every((c) => c === 0 || c === 1)).toBe(true);
    },
  );

  it('warm start continues from the previous solution', () => {
    const det = new GMM({ nComponents: 2, warmStart: true, maxIter: 2, randomState: 0 });
    det.fit(data.X_train);
    const lb1 = det.lowerBound;
    det.fit(data.X_train);
    expect(det.lowerBound).toBeGreaterThanOrEqual(lb1 - 1e-9);
  });

  it('validates options', () => {
    expect(() => new GMM({ nComponents: 0 })).toThrow(RangeError);
    // @ts-expect-error invalid covariance type
    expect(() => new GMM({ covarianceType: 'foo' })).toThrow(RangeError);
    expect(() => new GMM({ tol: -1 })).toThrow(RangeError);
    expect(() => new GMM({ regCovar: -1 })).toThrow(RangeError);
    expect(() => new GMM({ nInit: 0 })).toThrow(RangeError);
    // @ts-expect-error invalid init
    expect(() => new GMM({ initParams: 'foo' })).toThrow(RangeError);
    expect(() => new GMM({ nComponents: 2, weightsInit: [0.5, 0.6] })).toThrow(RangeError);
    expect(() => new GMM({ nComponents: 2, meansInit: [[0, 0]] })).toThrow(RangeError);
    expect(() => new GMM({ nComponents: 300 }).fit(data.X_train)).toThrow(RangeError);
    expect(() =>
      new GMM({ covarianceType: 'diag', precisionsInit: [[1, 1, 1, 1, -1]] }).fit(data.X_train),
    ).toThrow(RangeError);
  });
});
