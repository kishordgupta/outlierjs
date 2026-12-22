import { describe, expect, it } from 'vitest';
import { pairwiseDistances, rocAuc } from '../src';
import { SOS, type SOSOptions } from '../src/models/sos';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

const data = loadDataset('data');
const small = loadDataset('data_small');
const fx = loadFixture<Record<string, ScoreFixture>>('sos');

const cases: [string, SOSOptions, 'data' | 'small'][] = [
  ['default', {}, 'data'],
  ['perplexity10', { perplexity: 10, eps: 1e-6 }, 'data'],
  ['cityblock', { metric: 'cityblock' }, 'data'],
  ['small', { perplexity: 3 }, 'small'],
];

describe('SOS', () => {
  it.each(cases)('matches PyOD (%s)', (key, opts, ds) => {
    const d = ds === 'data' ? data : small;
    const det = new SOS(opts).fit(d.X_train);
    expectAllClose(det.decisionScores, fx[key].train_scores);
    expectAllClose(det.decisionFunction(d.X_test), fx[key].test_scores);
    expect(det.threshold).toBeCloseTo(fx[key].threshold, 10);
    expect(det.labels).toEqual(fx[key].train_labels);
  });

  it("accepts a precomputed dissimilarity matrix with metric 'none'", () => {
    const D = pairwiseDistances(small.X_train, undefined, 'manhattan');
    const a = new SOS({ metric: 'none' }).fit(D).decisionScores;
    const b = new SOS({ metric: 'manhattan' }).fit(small.X_train).decisionScores;
    expectAllClose(a, b, 1e-10);
    expect(() => new SOS({ metric: 'none' }).fit(small.X_train)).toThrow(/square/);
  });

  it('predicts 0/1 labels; scores are probabilities', () => {
    const det = new SOS().fit(data.X_train);
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(det.decisionScores.every((s) => s >= 0 && s <= 1)).toBe(true);
  });

  it('separates a far-away point', () => {
    const X = [...small.X_train, [50, 50, 50]];
    const s = new SOS().fit(X).decisionScores;
    expect(
      rocAuc(
        X.map((_, i) => (i === X.length - 1 ? 1 : 0)),
        s,
      ),
    ).toBe(1);
  });

  it('validates options', () => {
    expect(() => new SOS({ perplexity: 0 })).toThrow(/perplexity/);
    expect(() => new SOS({ eps: -1 })).toThrow(/eps/);
    // @ts-expect-error invalid metric
    expect(() => new SOS({ metric: 'foo' })).toThrow(/metric/);
  });
});
