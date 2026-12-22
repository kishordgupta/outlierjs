import { describe, expect, it } from 'vitest';
import { NearestNeighbors, RandomState, rocAuc } from '../src';
import { erf, percentile, skew, median } from '../src/utils/stats';
import { eigh, inv, covariance } from '../src/utils/linalg';

describe('stats', () => {
  it('percentile matches numpy linear interpolation', () => {
    expect(percentile([1, 2, 3, 4], 50)).toBeCloseTo(2.5, 12);
    expect(percentile([5, 1, 3], 90)).toBeCloseTo(4.6, 12);
    expect(median([3, 1, 2])).toBe(2);
  });
  it('erf matches reference values', () => {
    expect(erf(0)).toBe(0);
    expect(erf(0.5)).toBeCloseTo(0.5204998778130465, 14);
    expect(erf(1)).toBeCloseTo(0.8427007929497149, 14);
    expect(erf(-2.5)).toBeCloseTo(-0.999593047982555, 14);
    expect(erf(5)).toBeCloseTo(0.9999999999984626, 14);
  });
  it('skew matches scipy.stats.skew', () => {
    expect(skew([1, 2, 3, 10])).toBeCloseTo(1.0182337649086284, 12);
    expect(skew([2, 2, 2])).toBe(0);
  });
});

describe('RandomState', () => {
  it('is reproducible', () => {
    const a = new RandomState(1);
    const b = new RandomState(1);
    expect(Array.from({ length: 5 }, () => a.random())).toEqual(
      Array.from({ length: 5 }, () => b.random()),
    );
  });
  it('choice without replacement returns unique indices', () => {
    const c = new RandomState(3).choice(50, 20);
    expect(new Set(c).size).toBe(20);
  });
});

describe('NearestNeighbors', () => {
  it('excludes self when querying the training set', () => {
    const nn = new NearestNeighbors({ nNeighbors: 1 }).fit([[0], [1], [3]]);
    const { distances, indices } = nn.kneighbors();
    expect(indices).toEqual([[1], [0], [1]]);
    expect(distances).toEqual([[1], [1], [2]]);
  });
});

describe('linalg', () => {
  it('eigh returns ascending eigenvalues', () => {
    const { values } = eigh([
      [2, 0],
      [0, 1],
    ]);
    expect(values[0]).toBeCloseTo(1, 12);
    expect(values[1]).toBeCloseTo(2, 12);
  });
  it('inv and covariance', () => {
    expect(
      inv([
        [2, 0],
        [0, 4],
      ]),
    ).toEqual([
      [0.5, 0],
      [0, 0.25],
    ]);
    expect(
      covariance([
        [1, 2],
        [3, 6],
      ])[0][1],
    ).toBeCloseTo(4, 12);
  });
});

describe('metrics', () => {
  it('rocAuc', () => {
    expect(rocAuc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])).toBeCloseTo(0.75, 12);
  });
});
