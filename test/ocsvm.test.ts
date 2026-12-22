import { describe, expect, it } from 'vitest';
import { OCSVM, type OCSVMOptions } from '../src/models/ocsvm';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');

interface OCSVMFixture extends ScoreFixture {
  support_: number[];
  dual_coef_: number[];
  intercept_: number;
  n_iter_: number;
}
const fx = loadFixture<Record<string, OCSVMFixture>>('ocsvm');

const cases: [string, OCSVMOptions, 'data' | 'data_small'][] = [
  ['default', {}, 'data'],
  ['nu01', { nu: 0.1 }, 'data'],
  ['scale', { gamma: 'scale', nu: 0.2 }, 'data'],
  ['gamma2', { gamma: 2, nu: 0.3 }, 'data'],
  ['linear', { kernel: 'linear', nu: 0.2 }, 'data'],
  ['poly', { kernel: 'poly', degree: 2, coef0: 1, nu: 0.15 }, 'data'],
  ['sigmoid', { kernel: 'sigmoid', gamma: 0.1, coef0: 0.5, nu: 0.3 }, 'data_small'],
  ['noshrink', { shrinking: false, nu: 0.25 }, 'data'],
  ['tol', { tol: 1e-6, nu: 0.05 }, 'data'],
  ['small', {}, 'data_small'],
];

describe('OCSVM', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds) => {
    const d = ds === 'data' ? data : small;
    const f = fx[key];
    const det = new OCSVM(opts).fit(d.X_train);
    // The SMO path is replicated step by step (same working sets, float32 kernel cache),
    // so the solution agrees with LIBSVM up to floating-point summation order.
    expect(det.nIter).toBe(f.n_iter_);
    expect(det.support).toEqual(f.support_);
    expectAllClose(det.dualCoef, f.dual_coef_, 1e-6, 1e-9);
    expect(det.intercept).toBeCloseTo(f.intercept_, 6);
    expectAllClose(det.decisionScores, f.train_scores, 1e-6, 1e-8);
    expectAllClose(det.decisionFunction(d.X_test), f.test_scores, 1e-6, 1e-8);
    expect(det.threshold).toBeCloseTo(f.threshold, 6);
    expect(det.labels).toEqual(f.train_labels);
  });

  it('gives the same solution with a tiny kernel cache', () => {
    const a = new OCSVM({ nu: 0.1 }).fit(data.X_train);
    const b = new OCSVM({ nu: 0.1, cacheSize: 0.001 }).fit(data.X_train);
    expect(b.decisionScores).toEqual(a.decisionScores);
  });

  it('linear kernel exposes coef consistent with the decision function', () => {
    const det = new OCSVM({ kernel: 'linear', nu: 0.2 }).fit(data.X_train);
    const x = data.X_test[0];
    const f = x.reduce((s, v, j) => s + v * det.coef![j], 0) + det.intercept;
    expect(det.decisionFunction([x])[0]).toBeCloseTo(-f, 6);
  });

  it('stops at maxIter', () => {
    const det = new OCSVM({ maxIter: 5 }).fit(data.X_train);
    expect(det.nIter).toBe(5);
  });

  it('detects the injected outliers', () => {
    const det = new OCSVM().fit(data.X_train);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('predict returns 0/1 labels', () => {
    const det = new OCSVM().fit(data.X_train);
    const p = det.predict(data.X_test);
    expect(p).toHaveLength(data.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    // @ts-expect-error invalid kernel
    expect(() => new OCSVM({ kernel: 'foo' })).toThrow(RangeError);
    expect(() => new OCSVM({ nu: 0 })).toThrow(RangeError);
    expect(() => new OCSVM({ nu: 1.5 })).toThrow(RangeError);
    expect(() => new OCSVM({ gamma: -1 })).toThrow(RangeError);
    expect(() => new OCSVM({ tol: 0 })).toThrow(RangeError);
    expect(() => new OCSVM({ degree: 1.5 })).toThrow(RangeError);
    expect(() => new OCSVM({ maxIter: 0 })).toThrow(RangeError);
    expect(() => new OCSVM({ cacheSize: 0 })).toThrow(RangeError);
  });
});
