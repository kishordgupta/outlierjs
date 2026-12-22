import { describe, expect, it } from 'vitest';
import { KPCA, type KPCAOptions } from '../src/models/kpca';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture & { auc?: number }>>('kpca');

// With all components kept (nComponents = null) the training reconstruction
// error is exactly 0, so PyOD's training scores are floating-point noise
// (~1e-15): compare them with an absolute tolerance and skip threshold/labels.
const cases: [string, KPCAOptions, 'data' | 'data_small', boolean][] = [
  ['default', {}, 'data', false],
  ['n10', { nComponents: 10 }, 'data', true],
  ['n10_sel5', { nComponents: 10, nSelectedComponents: 5 }, 'data', true],
  ['gamma', { gamma: 0.5, nComponents: 20 }, 'data', true],
  ['poly', { kernel: 'poly', nComponents: 10 }, 'data', true],
  ['linear', { kernel: 'linear', nComponents: 3 }, 'data', true],
  ['cosine', { kernel: 'cosine', nComponents: 4 }, 'data', true],
  ['sigmoid', { kernel: 'sigmoid', gamma: 0.05, coef0: 0, nComponents: 3 }, 'data_small', true],
  ['small', {}, 'data_small', false],
];

describe('KPCA', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds, checkLabels) => {
    const d = ds === 'data' ? data : small;
    const f = fx[key];
    const det = new KPCA(opts).fit(d.X_train);
    expectAllClose(det.decisionScores, f.train_scores, 1e-7, 1e-9);
    expectAllClose(det.decisionFunction(d.X_test), f.test_scores);
    if (checkLabels) {
      expect(det.threshold).toBeCloseTo(f.threshold, 8);
      expect(det.labels).toEqual(f.train_labels);
    }
  });

  it('sampling: AUC close to PyOD, reproducible with randomState', () => {
    const f = fx.sampling;
    const opts: KPCAOptions = { sampling: true, subsetSize: 50, randomState: 0 };
    const a = new KPCA(opts).fit(data.X_train);
    const testScores = a.decisionFunction(data.X_test);
    expect(rocAuc(data.y_test, testScores)).toBeGreaterThanOrEqual(f.auc! - 0.05);
    expect(spearman(testScores, f.test_scores)).toBeGreaterThan(0.8);
    const b = new KPCA(opts).fit(data.X_train);
    expect(b.decisionScores).toEqual(a.decisionScores);
    const c = new KPCA({ ...opts, randomState: 1 }).fit(data.X_train);
    expect(c.decisionScores).not.toEqual(a.decisionScores);
    const frac = new KPCA({ sampling: true, subsetSize: 0.25, randomState: 0 }).fit(data.X_train);
    expect(frac.xFit).toHaveLength(50);
  });

  it('detects the injected outliers', () => {
    const det = new KPCA({ nComponents: 10 }).fit(data.X_train);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('predict returns 0/1 labels', () => {
    const det = new KPCA({ nComponents: 10 }).fit(data.X_train);
    const p = det.predict(data.X_test);
    expect(p).toHaveLength(data.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new KPCA({ nComponents: 0 })).toThrow(RangeError);
    expect(() => new KPCA({ nSelectedComponents: 0 })).toThrow(RangeError);
    // @ts-expect-error invalid kernel
    expect(() => new KPCA({ kernel: 'foo' })).toThrow(RangeError);
    expect(() => new KPCA({ gamma: -1 })).toThrow(RangeError);
    expect(() => new KPCA({ subsetSize: 1.5 })).toThrow(RangeError);
    expect(() => new KPCA({ sampling: true, subsetSize: 500 }).fit(data.X_train)).toThrow(
      RangeError,
    );
    expect(() => new KPCA({ nComponents: 3, nSelectedComponents: 4 }).fit(data.X_train)).toThrow(
      RangeError,
    );
  });
});
