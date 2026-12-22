import { describe, expect, it } from 'vitest';
import { rocAuc } from '../src';
import { MatrixProfile, computeMatrixProfile } from '../src/timeseries/matrix-profile';
import type { MatrixProfileOptions } from '../src/timeseries/matrix-profile';
import { expectAllClose, loadFixture } from './helpers';

interface Series {
  uni_train: number[];
  uni_test: number[];
  y_uni_train: number[];
  multi_train: number[][];
  multi_const: number[][];
}
interface MPFixture {
  train_scores: number[];
  threshold: number;
  train_labels: number[];
}

const fx = loadFixture<Record<string, MPFixture> & { series: Series }>('matrix_profile');
const s = fx.series;

describe('MatrixProfile', () => {
  const cases: [string, MatrixProfileOptions, keyof Series][] = [
    ['default', {}, 'uni_train'],
    ['w20', { windowSize: 20 }, 'uni_train'],
    ['w7_mean', { windowSize: 7, channelAggregation: 'mean', contamination: 0.05 }, 'uni_test'],
    ['w3', { windowSize: 3 }, 'uni_test'],
    ['multi_max', { windowSize: 20 }, 'multi_train'],
    ['multi_mean', { windowSize: 15, channelAggregation: 'mean' }, 'multi_train'],
    ['multi_const', { windowSize: 20 }, 'multi_const'],
  ];

  for (const [key, opts, input] of cases) {
    it(`matches PyOD (${key})`, () => {
      const det = new MatrixProfile(opts).fit(s[input]);
      expectAllClose(det.decisionScores, fx[key].train_scores);
      expect(det.threshold).toBeCloseTo(fx[key].threshold, 7);
      expect(det.labels).toEqual(fx[key].train_labels);
    });
  }

  it('finds the injected discords', () => {
    const det = new MatrixProfile({ windowSize: 20 }).fit(s.uni_train);
    expect(rocAuc(s.y_uni_train, det.decisionScores)).toBeGreaterThan(0.7);
    expect(det.fitPredict(s.uni_train)).toEqual(det.labels);
    expect(det.labels.every((v) => v === 0 || v === 1)).toBe(true);
  });

  it('is transductive: scoring new data throws', () => {
    const det = new MatrixProfile({ windowSize: 20 }).fit(s.uni_train);
    expect(() => det.decisionFunction(s.uni_test)).toThrow(/transductive/);
    expect(() => det.predict(s.uni_test)).toThrow(/transductive/);
    expect(() => det.predictProba(s.uni_test)).toThrow(/transductive/);
    expect(() => det.predictConfidence(s.uni_test)).toThrow(/transductive/);
  });

  it('matches a brute-force profile', () => {
    const T = s.uni_test.slice(0, 60);
    const m = 8;
    const mp = computeMatrixProfile(T, m);
    const z = (i: number): number[] => {
      const w = T.slice(i, i + m);
      const mu = w.reduce((a, b) => a + b, 0) / m;
      const sd = Math.sqrt(w.reduce((a, b) => a + (b - mu) ** 2, 0) / m);
      return w.map((v) => (v - mu) / sd);
    };
    const brute = mp.map((_, i) => {
      let best = Infinity;
      for (let j = 0; j < mp.length; j++) {
        if (Math.abs(i - j) <= Math.floor(m / 4)) continue;
        const a = z(i);
        const b = z(j);
        best = Math.min(best, Math.sqrt(a.reduce((acc, v, t) => acc + (v - b[t]) ** 2, 0)));
      }
      return best;
    });
    expectAllClose(mp, brute, 1e-6, 1e-6);
  });

  it('validates options and input', () => {
    expect(() => new MatrixProfile({ windowSize: 0 })).toThrow(RangeError);
    expect(() => new MatrixProfile({ windowSize: 3.5 })).toThrow(TypeError);
    expect(() => new MatrixProfile({ channelAggregation: 'sum' as 'max' })).toThrow(RangeError);
    expect(() => new MatrixProfile({ windowSize: 10 }).fit(s.uni_train.slice(0, 10))).toThrow(
      /too short/,
    );
    const flat = Array.from({ length: 40 }, () => [1, 2]);
    expect(() => new MatrixProfile({ windowSize: 5 }).fit(flat)).toThrow(/constant/);
  });
});
