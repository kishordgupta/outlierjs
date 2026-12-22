import type { Matrix, MatrixLike, VectorLike } from '../core/types';
import { zerosMatrix } from './array';

/** Distance metrics supported by neighbour-based detectors. */
export type Metric =
  | 'euclidean'
  | 'sqeuclidean'
  | 'manhattan'
  | 'cityblock'
  | 'l1'
  | 'l2'
  | 'chebyshev'
  | 'minkowski'
  | 'cosine';

/** A distance function between two equal-length vectors. */
export type DistanceFn = (a: VectorLike, b: VectorLike) => number;

export function euclidean(a: VectorLike, b: VectorLike): number {
  return Math.sqrt(sqeuclidean(a, b));
}

export function sqeuclidean(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

export function manhattan(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s;
}

export function chebyshev(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s = Math.max(s, Math.abs(a[i] - b[i]));
  return s;
}

export function minkowski(a: VectorLike, b: VectorLike, p = 2): number {
  if (p === 1) return manhattan(a, b);
  if (p === 2) return euclidean(a, b);
  if (p === Infinity) return chebyshev(a, b);
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]) ** p;
  return s ** (1 / p);
}

export function cosine(a: VectorLike, b: VectorLike): number {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  if (aa === 0 || bb === 0) return 0;
  return 1 - ab / Math.sqrt(aa * bb);
}

/** Resolve a metric name (or custom function) into a distance function. */
export function getDistance(metric: Metric | DistanceFn = 'euclidean', p = 2): DistanceFn {
  if (typeof metric === 'function') return metric;
  switch (metric) {
    case 'euclidean':
    case 'l2':
      return euclidean;
    case 'sqeuclidean':
      return sqeuclidean;
    case 'manhattan':
    case 'cityblock':
    case 'l1':
      return manhattan;
    case 'chebyshev':
      return chebyshev;
    case 'minkowski':
      return (a, b) => minkowski(a, b, p);
    case 'cosine':
      return cosine;
    default:
      throw new RangeError(`Unknown metric '${String(metric)}'.`);
  }
}

/**
 * Pairwise distance matrix between rows of `X` and rows of `Y`
 * (`Y` defaults to `X`), like `scipy.spatial.distance.cdist`.
 */
export function pairwiseDistances(
  X: MatrixLike,
  Y?: MatrixLike,
  metric: Metric | DistanceFn = 'euclidean',
  p = 2,
): Matrix {
  const dist = getDistance(metric, p);
  const symmetric = Y === undefined;
  const B = Y ?? X;
  const out = zerosMatrix(X.length, B.length);
  for (let i = 0; i < X.length; i++) {
    for (let j = symmetric ? i + 1 : 0; j < B.length; j++) {
      const d = dist(X[i], B[j]);
      out[i][j] = d;
      if (symmetric) out[j][i] = d;
    }
  }
  return out;
}
