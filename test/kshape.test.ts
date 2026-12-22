import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import {
  KShape,
  computeCentroid,
  prepareSbd,
  sbd,
  shiftAlign,
  znormalize,
  type KShapeOptions,
  type ShapeRandom,
} from '../src/timeseries/kshape';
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
interface KFixture extends ScoreFixture {
  test_scores: number[];
  centroids: number[][][];
  draws: Draw[];
  test_auc?: number;
}

const fx = loadFixture<Record<string, KFixture> & { series: Series }>('kshape');
const s = fx.series;

/** Replays NumPy's logged draws so the algorithm can be compared exactly. */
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

class ReplayKShape extends KShape {
  constructor(
    opts: KShapeOptions,
    private readonly rng: ShapeRandom,
  ) {
    super(opts);
  }
  protected override createRandom(): ShapeRandom {
    return this.rng;
  }
}

const cases: [string, KShapeOptions, 'uni' | 'multi'][] = [
  ['w20', { windowSize: 20 }, 'uni'],
  ['default', {}, 'uni'],
  ['k5_iter3', { nClusters: 5, windowSize: 16, maxIter: 3, contamination: 0.05 }, 'uni'],
  ['multi_max', { windowSize: 20, nClusters: 2 }, 'multi'],
  ['multi_mean', { windowSize: 12, channelAggregation: 'mean', randomState: 7 }, 'multi'],
];
const data = (kind: 'uni' | 'multi') =>
  kind === 'uni' ? [s.uni_train, s.uni_test] : [s.multi_train, s.multi_test];

describe('KShape', () => {
  for (const [key, opts, kind] of cases) {
    it(`matches PyOD given NumPy's initial centroids (${key})`, () => {
      const [train, test] = data(kind);
      const det = new ReplayKShape(opts, replay(fx[key].draws)).fit(train);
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

  for (const key of ['w20', 'default', 'multi_max']) {
    it(`seeded run is comparable with PyOD (${key})`, () => {
      const [, opts, kind] = cases.find((c) => c[0] === key)!;
      const [train, test] = data(kind);
      const y = kind === 'uni' ? s.y_uni_test : s.y_multi_test;
      const scores = new KShape(opts).fit(train).decisionFunction(test);
      const auc = rocAuc(y, scores);
      expect(auc).toBeGreaterThanOrEqual(fx[key].test_auc! - 0.1);
      expect(spearman(scores, fx[key].test_scores)).toBeGreaterThan(0.5);
    });
  }

  it('is reproducible for a seed and changes with it', () => {
    const a = new KShape({ windowSize: 20, randomState: 1 }).fit(s.uni_train);
    const b = new KShape({ windowSize: 20, randomState: 1 }).fit(s.uni_train);
    const c = new KShape({ windowSize: 20, randomState: 2 }).fit(s.uni_train);
    expect(a.decisionScores).toEqual(b.decisionScores);
    expect(a.decisionScores).not.toEqual(c.decisionScores);
  });

  it('predicts 0/1 labels per timestamp', () => {
    const det = new KShape({ windowSize: 20 }).fit(s.multi_train);
    const pred = det.predict(s.multi_test);
    expect(pred).toHaveLength(s.multi_test.length);
    expect(pred.every((v) => v === 0 || v === 1)).toBe(true);
    // a series shorter than the window gets the threshold everywhere
    expect(det.decisionFunction(s.multi_test.slice(0, 5))).toEqual(
      new Array(5).fill(det.threshold),
    );
  });

  it('helpers behave like PyOD', () => {
    expect(znormalize([2, 2, 2])).toEqual([0, 0, 0]);
    expect(shiftAlign([1, 2, 3, 4], 1, 4)).toEqual([0, 1, 2, 3]);
    expect(shiftAlign([1, 2, 3, 4], -2, 4)).toEqual([3, 4, 0, 0]);
    const x = znormalize([0, 1, 3, 1, 0, 0, 0, 0]);
    const y = znormalize([0, 0, 0, 1, 3, 1, 0, 0]);
    const r = sbd(prepareSbd(x), prepareSbd(y));
    expect(r.dist).toBeCloseTo(0.09920634920634908, 12); // PyOD _sbd
    expect(r.shift).toBe(-2);
    expect(sbd(prepareSbd([0, 0, 0]), prepareSbd(x.slice(0, 3))).dist).toBe(2);
    expect(computeCentroid([x], 8)).toEqual(znormalize(x));
  });

  it('validates options and input', () => {
    expect(() => new KShape({ nClusters: 0 })).toThrow(RangeError);
    expect(() => new KShape({ windowSize: 1.5 })).toThrow(TypeError);
    expect(() => new KShape({ maxIter: -1 })).toThrow(RangeError);
    expect(() => new KShape({ channelAggregation: 'x' as 'max' })).toThrow(RangeError);
    expect(() => new KShape({ windowSize: 50 }).fit(s.uni_train.slice(0, 40))).toThrow(/too short/);
    expect(() =>
      new KShape({ windowSize: 50, nClusters: 3 }).fit(s.uni_train.slice(0, 51)),
    ).toThrow(/Not enough/);
    const det = new KShape({ windowSize: 20 }).fit(s.uni_train);
    expect(() => det.decisionFunction(s.multi_test)).toThrow(/features/);
  });
});
