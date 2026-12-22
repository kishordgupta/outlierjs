import { describe, expect, it } from 'vitest';
import { PCA, type PCAOptions } from '../src/models/pca';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');

interface PCAFixture extends ScoreFixture {
  n_components_: number;
  explained_variance_: number[];
  components_: number[][];
  noise_variance_: number;
}
const fx = loadFixture<Record<string, PCAFixture>>('pca');

const cases: [string, PCAOptions, 'data' | 'data_small'][] = [
  ['default', {}, 'data'],
  ['n3', { nComponents: 3 }, 'data'],
  ['n3_sel2', { nComponents: 3, nSelectedComponents: 2 }, 'data'],
  ['frac', { nComponents: 0.7 }, 'data'],
  ['mle', { nComponents: 'mle' }, 'data'],
  ['unweighted', { weighted: false }, 'data'],
  ['nostd', { standardization: false }, 'data'],
  ['whiten', { whiten: true, nComponents: 4 }, 'data'],
  ['full', { svdSolver: 'full' }, 'data'],
  ['small', {}, 'data_small'],
];

describe('PCA', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds) => {
    const d = ds === 'data' ? data : small;
    const f = fx[key];
    const det = new PCA(opts).fit(d.X_train);
    expect(det.nComponentsFit).toBe(f.n_components_);
    expectAllClose(det.explainedVariance, f.explained_variance_);
    expectAllClose(det.components.flat(), f.components_.flat(), 1e-7, 1e-10);
    expect(det.noiseVariance).toBeCloseTo(f.noise_variance_, 10);
    expectAllClose(det.decisionScores, f.train_scores);
    expectAllClose(det.decisionFunction(d.X_test), f.test_scores);
    expect(det.threshold).toBeCloseTo(f.threshold, 8);
    expect(det.labels).toEqual(f.train_labels);
  });

  it('detects the injected outliers', () => {
    const det = new PCA().fit(data.X_train);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
  });

  it('predict returns 0/1 labels', () => {
    const det = new PCA().fit(data.X_train);
    const p = det.predict(data.X_test);
    expect(p).toHaveLength(data.X_test.length);
    expect(p.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new PCA({ nComponents: 0 })).toThrow(RangeError);
    expect(() => new PCA({ nComponents: 1.5 })).toThrow(RangeError);
    expect(() => new PCA({ nSelectedComponents: 0 })).toThrow(RangeError);
    // @ts-expect-error invalid solver
    expect(() => new PCA({ svdSolver: 'foo' })).toThrow(RangeError);
    expect(() => new PCA({ nComponents: 10 }).fit(data.X_train)).toThrow(RangeError);
    expect(() => new PCA({ nComponents: 2, nSelectedComponents: 3 }).fit(data.X_train)).toThrow(
      RangeError,
    );
    expect(() => new PCA({ svdSolver: 'arpack', nComponents: 5 }).fit(data.X_train)).toThrow(
      RangeError,
    );
  });
});
