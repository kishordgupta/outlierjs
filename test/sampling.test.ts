import { describe, expect, it } from 'vitest';
import { Sampling, type SamplingOptions } from '../src/models/sampling';
import { manhattan } from '../src/utils/distance';
import { rocAuc } from '../src/utils/metrics';
import { loadDataset, loadFixture, type ScoreFixture } from './helpers';

type Fx = ScoreFixture & { test_auc: number; test_auc_mean: number };
const fx = loadFixture<Record<string, Fx>>('sampling');
const data = loadDataset('data');
const small = loadDataset('data_small');

const cases: Array<[string, SamplingOptions, boolean]> = [
  ['default', {}, false],
  ['small', { subsetSize: 10 }, true],
  ['frac', { subsetSize: 0.25 }, false],
  ['manhattan', { metric: 'manhattan' }, false],
  ['minkowski_p3', { metricParams: { p: 3 } }, false],
];

describe('Sampling', () => {
  for (const [key, opts, isSmall] of cases) {
    it(`agrees with PyOD statistically (${key})`, () => {
      const d = isSmall ? small : data;
      const aucs: number[] = [];
      for (let seed = 0; seed < 5; seed++) {
        const det = new Sampling({ ...opts, randomState: seed }).fit(d.X_train);
        aucs.push(rocAuc(d.y_test, det.decisionFunction(d.X_test)));
        expect(det.labels.reduce((a, b) => a + b, 0)).toBe(
          fx[key].train_labels.reduce((a, b) => a + b, 0),
        );
      }
      const mean = aucs.reduce((a, b) => a + b, 0) / aucs.length;
      expect(mean).toBeGreaterThanOrEqual(fx[key].test_auc_mean - 0.05);
    });
  }

  it('scores the distance to the nearest subset point', () => {
    const det = new Sampling({ randomState: 0, metric: 'manhattan' }).fit(data.X_train);
    expect(det.subset).toHaveLength(20);
    // Subset members score 0 on the training data.
    expect(det.decisionScores.filter((s) => s === 0).length).toBeGreaterThanOrEqual(20);
    const x = data.X_test[3];
    const expected = Math.min(...det.subset.map((s) => manhattan(x, s)));
    expect(det.decisionFunction([x])[0]).toBe(expected);
    const custom = new Sampling({ randomState: 0, metric: manhattan }).fit(data.X_train);
    expect(custom.decisionScores).toEqual(det.decisionScores);
  });

  it('is reproducible with randomState', () => {
    const a = new Sampling({ randomState: 7 }).fit(data.X_train).decisionFunction(data.X_test);
    const b = new Sampling({ randomState: 7 }).fit(data.X_train).decisionFunction(data.X_test);
    const c = new Sampling({ randomState: 8 }).fit(data.X_train).decisionFunction(data.X_test);
    expect(a).toEqual(b);
    expect(a).not.toEqual(c);
  });

  it('predicts binary labels', () => {
    const det = new Sampling({ randomState: 0 }).fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(100);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new Sampling({ subsetSize: 0 })).toThrow(RangeError);
    expect(() => new Sampling({ subsetSize: 2.5 })).toThrow(RangeError);
    expect(() => new Sampling({ subsetSize: 'x' as never })).toThrow(TypeError);
    expect(() => new Sampling({ metric: 'nope' as never })).toThrow(RangeError);
    expect(() => new Sampling({ metricParams: { p: 0.5 } })).toThrow(RangeError);
    expect(() => new Sampling({ subsetSize: 500 }).fit(data.X_train)).toThrow(RangeError);
    expect(() => new Sampling({ subsetSize: 0.001 }).fit(data.X_train)).toThrow(RangeError);
  });
});
