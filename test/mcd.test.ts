import { describe, expect, it } from 'vitest';
import { MCD, type MCDOptions } from '../src/models/mcd';
import { rocAuc } from '../src/utils/metrics';
import { RandomState } from '../src/utils/random';
import { expectAllClose, loadDataset, loadFixture, spearman, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const data1 = loadDataset('data_1d');
const small = loadDataset('data_small');

interface MCDFixture extends ScoreFixture {
  location_: number[];
  covariance_: number[][];
  auc?: number;
}
const fx = loadFixture<Record<string, MCDFixture>>('mcd');

describe('MCD', () => {
  it.each([
    ['uni', {}],
    ['uni_sf', { supportFraction: 0.7 }],
  ] as const)('univariate (deterministic) matches PyOD (%s)', (key, opts) => {
    const f = fx[key];
    const det = new MCD(opts).fit(data1.X_train);
    expectAllClose(det.decisionScores, f.train_scores);
    expectAllClose(det.decisionFunction(data1.X_test), f.test_scores);
    expectAllClose(det.location, f.location_);
    expectAllClose(det.covariance.flat(), f.covariance_.flat());
    expect(det.threshold).toBeCloseTo(f.threshold, 8);
    expect(det.labels).toEqual(f.train_labels);
  });

  it.each([
    ['default', { randomState: 0 }, data],
    ['sf08', { supportFraction: 0.8, randomState: 0 }, data],
    ['centered', { assumeCentered: true, randomState: 0 }, data],
    ['small', { randomState: 0 }, small],
  ] as const)('multivariate is close to PyOD (%s)', (key, opts: MCDOptions, d) => {
    const f = fx[key];
    const det = new MCD(opts).fit(d.X_train);
    const s = det.decisionFunction(d.X_test);
    expect(rocAuc(d.y_test, s)).toBeGreaterThanOrEqual(f.auc! - 0.05);
    expect(spearman(s, f.test_scores)).toBeGreaterThan(0.95);
    expect(spearman(det.decisionScores, f.train_scores)).toBeGreaterThan(0.95);
  });

  it('same seed reproduces, other seeds may differ', () => {
    const a = new MCD({ randomState: 3 }).fit(small.X_train);
    const b = new MCD({ randomState: 3 }).fit(small.X_train);
    expect(b.decisionScores).toEqual(a.decisionScores);
    const supports = new Set<string>();
    for (let seed = 0; seed < 20; seed++) {
      const det = new MCD({ randomState: seed, supportFraction: 0.55 }).fit(small.X_train);
      supports.add(det.rawSupport.map(Number).join(''));
    }
    expect(supports.size).toBeGreaterThanOrEqual(1);
  });

  it('uses the subset scheme for more than 500 samples', () => {
    const rng = new RandomState(0);
    const X: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < 700; i++) {
      const out = i >= 650;
      X.push(rng.normals(3, out ? 6 : 0, 1));
      y.push(out ? 1 : 0);
    }
    const det = new MCD({ randomState: 0 }).fit(X);
    expect(rocAuc(y, det.decisionScores)).toBeGreaterThan(0.95);
  });

  it('predict returns 0/1 labels', () => {
    const det = new MCD({ randomState: 0 }).fit(data.X_train);
    const p = det.predict(data.X_test);
    expect(p).toHaveLength(data.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new MCD({ supportFraction: 0 })).toThrow(RangeError);
    expect(() => new MCD({ supportFraction: 1.2 })).toThrow(RangeError);
    expect(() => new MCD().fit([[1, 2]])).toThrow(RangeError);
  });
});
