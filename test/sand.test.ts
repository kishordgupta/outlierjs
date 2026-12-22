import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import type { ShapeRandom } from '../src/timeseries/kshape';
import { SAND, type SANDOptions } from '../src/timeseries/sand';
import { expectAllClose, loadFixture, spearman, type ScoreFixture } from './helpers';

interface Series {
  uni_train: number[];
  uni_test: number[];
  y_uni_test: number[];
  multi_train: number[][];
  multi_test: number[][];
  y_multi_test: number[];
}
type Draw = ['choice', number[]] | ['randint', number];
interface SFixture extends ScoreFixture {
  test_scores: number[];
  centroids: number[][][];
  draws: Draw[];
  test_auc?: number;
}

const fx = loadFixture<Record<string, SFixture> & { series: Series }>('sand');
const s = fx.series;

/** Replays NumPy's logged draws (shared across all k-Shape runs of one fit). */
function replay(draws: Draw[]): ShapeRandom {
  let i = 0;
  const next = (kind: Draw[0]): Draw => {
    const d = draws[i++];
    if (!d || d[0] !== kind) throw new Error(`Unexpected draw ${kind} at ${i - 1}`);
    return d;
  };
  return {
    choice: () => (next('choice')[1] as number[]).slice(),
    randint: () => next('randint')[1] as number,
  };
}

class ReplaySAND extends SAND {
  constructor(
    opts: SANDOptions,
    private readonly rng: ShapeRandom,
  ) {
    super(opts);
  }
  protected override createRandom(): ShapeRandom {
    return this.rng;
  }
}

const cases: [string, SANDOptions, 'uni' | 'multi'][] = [
  ['w20', { windowSize: 20, nClusters: 3, batchSize: 60 }, 'uni'],
  ['default', {}, 'uni'],
  [
    'alpha',
    { windowSize: 16, nClusters: 4, alpha: 0.2, batchSize: 50, maxIter: 5, contamination: 0.05 },
    'uni',
  ],
  [
    'multi_mean',
    { windowSize: 20, nClusters: 3, batchSize: 70, channelAggregation: 'mean' },
    'multi',
  ],
];
const data = (kind: 'uni' | 'multi') =>
  kind === 'uni' ? [s.uni_train, s.uni_test] : [s.multi_train, s.multi_test];

describe('SAND', () => {
  for (const [key, opts, kind] of cases) {
    it(`matches PyOD given NumPy's initial centroids (${key})`, () => {
      const [train, test] = data(kind);
      const det = new ReplaySAND(opts, replay(fx[key].draws)).fit(train);
      // eigenvector centroids (ml-matrix vs LAPACK) agree to ~1e-12
      expectAllClose(det.decisionScores, fx[key].train_scores, 1e-7, 1e-9);
      expectAllClose(det.decisionFunction(test), fx[key].test_scores, 1e-7, 1e-9);
      det.centroids.forEach((c, ch) =>
        c.forEach((row, k) => expectAllClose(row, fx[key].centroids[ch][k], 1e-6, 1e-8)),
      );
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 7);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  // w20 is dominated by the initial draw: NumPy's seed-42 draw is unlucky there
  // (PyOD AUC 0.23; our seeds give 0.68-0.81), so only the AUC floor is checked.
  for (const [key, minRho] of [
    ['w20', -1],
    ['default', 0.5],
    ['multi_mean', 0.5],
  ] as const) {
    it(`seeded run is comparable with PyOD (${key})`, () => {
      const [, opts, kind] = cases.find((c) => c[0] === key)!;
      const [train, test] = data(kind);
      const y = kind === 'uni' ? s.y_uni_test : s.y_multi_test;
      const scores = new SAND(opts).fit(train).decisionFunction(test);
      expect(rocAuc(y, scores)).toBeGreaterThanOrEqual(fx[key].test_auc! - 0.1);
      expect(spearman(scores, fx[key].test_scores)).toBeGreaterThan(minRho);
    });
  }

  it('is reproducible for a seed and changes with it', () => {
    const opts = { windowSize: 20, nClusters: 3, batchSize: 60 };
    const a = new SAND({ ...opts, randomState: 1 }).fit(s.uni_train);
    const b = new SAND({ ...opts, randomState: 1 }).fit(s.uni_train);
    const c = new SAND({ ...opts, randomState: 2 }).fit(s.uni_train);
    expect(a.decisionScores).toEqual(b.decisionScores);
    expect(a.decisionScores).not.toEqual(c.decisionScores);
  });

  it('predicts 0/1 labels per timestamp', () => {
    const det = new SAND({ windowSize: 20, nClusters: 3 }).fit(s.multi_train);
    const pred = det.predict(s.multi_test);
    expect(pred).toHaveLength(s.multi_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    expect(det.centroids).toHaveLength(3);
  });

  it('validates options and input', () => {
    expect(() => new SAND({ alpha: 1.5 })).toThrow(RangeError);
    expect(() => new SAND({ batchSize: 0 })).toThrow(RangeError);
    expect(() => new SAND({ nClusters: 2.5 })).toThrow(TypeError);
    expect(() => new SAND({ maxIter: -1 })).toThrow(RangeError);
    expect(() => new SAND({ channelAggregation: 'x' as 'max' })).toThrow(RangeError);
    expect(() => new SAND({ windowSize: 50 }).fit(s.uni_train.slice(0, 50))).toThrow(/minimum/);
    expect(() => new SAND({ windowSize: 20, nClusters: 5, batchSize: 4 }).fit(s.uni_train)).toThrow(
      /Not enough/,
    );
    const det = new SAND({ windowSize: 20, nClusters: 3 }).fit(s.uni_train);
    expect(() => det.decisionFunction(s.multi_test)).toThrow(/features/);
  });
});
