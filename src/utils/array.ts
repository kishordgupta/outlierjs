import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';

/** A vector of `n` zeros. */
export function zeros(n: number): Vector {
  return new Array<number>(n).fill(0);
}

/** A vector of `n` copies of `value`. */
export function full(n: number, value: number): Vector {
  return new Array<number>(n).fill(value);
}

/** A `rows x cols` matrix of zeros. */
export function zerosMatrix(rows: number, cols: number): Matrix {
  const out: Matrix = new Array(rows);
  for (let i = 0; i < rows; i++) out[i] = zeros(cols);
  return out;
}

/** `[start, start + 1, ..., stop - 1]`. */
export function range(start: number, stop?: number): Vector {
  if (stop === undefined) {
    stop = start;
    start = 0;
  }
  const out: Vector = [];
  for (let i = start; i < stop; i++) out.push(i);
  return out;
}

/** Column `j` of `X`. */
export function column(X: MatrixLike, j: number): Vector {
  const out = new Array<number>(X.length);
  for (let i = 0; i < X.length; i++) out[i] = X[i][j];
  return out;
}

/** Transpose of `X`. */
export function transpose(X: MatrixLike): Matrix {
  const n = X.length;
  const d = n === 0 ? 0 : X[0].length;
  const out = zerosMatrix(d, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) out[j][i] = X[i][j];
  return out;
}

/** Deep copy of `X` into plain arrays. */
export function copyMatrix(X: MatrixLike): Matrix {
  return Array.from(X, (row) => Array.from(row));
}

/** Rows of `X` selected by `indices`. */
export function takeRows(X: MatrixLike, indices: VectorLike): Matrix {
  const out: Matrix = new Array(indices.length);
  for (let i = 0; i < indices.length; i++) out[i] = Array.from(X[indices[i]]);
  return out;
}

/** Columns of `X` selected by `indices`. */
export function takeColumns(X: MatrixLike, indices: VectorLike): Matrix {
  return Array.from(X, (row) => Array.from(indices as ArrayLike<number>, (j) => row[j]));
}

/** Indices that sort `v` ascending (stable). */
export function argsort(v: VectorLike): Vector {
  const idx = range(v.length);
  idx.sort((a, b) => v[a] - v[b] || a - b);
  return idx;
}

/** Index of the largest element (first on ties). */
export function argmax(v: VectorLike): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

/** Index of the smallest element (first on ties). */
export function argmin(v: VectorLike): number {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] < v[best]) best = i;
  return best;
}

/** Dot product of two equal-length vectors. */
export function dot(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Matrix product `A @ B`. */
export function matmul(A: MatrixLike, B: MatrixLike): Matrix {
  const n = A.length;
  const m = B.length;
  const p = m === 0 ? 0 : B[0].length;
  const out = zerosMatrix(n, p);
  for (let i = 0; i < n; i++) {
    const ai = A[i];
    const oi = out[i];
    for (let k = 0; k < m; k++) {
      const a = ai[k];
      if (a === 0) continue;
      const bk = B[k];
      for (let j = 0; j < p; j++) oi[j] += a * bk[j];
    }
  }
  return out;
}

/** Matrix-vector product `A @ v`. */
export function matvec(A: MatrixLike, v: VectorLike): Vector {
  return Array.from(A, (row) => dot(row, v));
}

/** Clip every element of `v` to `[lo, hi]`. */
export function clip(v: VectorLike, lo: number, hi: number): Vector {
  return Array.from(v, (x) => (x < lo ? lo : x > hi ? hi : x));
}
