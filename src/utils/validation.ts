import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';

/** Thrown when a method that needs a fitted model is called before `fit`. */
export class NotFittedError extends Error {
  constructor(name: string) {
    super(`This ${name} instance is not fitted yet. Call 'fit' first.`);
    this.name = 'NotFittedError';
  }
}

/**
 * Validate a 2-D input and return it as a fresh `number[][]`.
 * Accepts arrays of arrays or arrays of typed arrays.
 * @throws TypeError / RangeError if the input is empty, ragged or not finite.
 */
export function checkArray(
  X: MatrixLike,
  {
    allowNonFinite = false,
    minSamples = 1,
  }: { allowNonFinite?: boolean; minSamples?: number } = {},
): Matrix {
  if (!X || typeof X.length !== 'number') {
    throw new TypeError('Expected a 2-D array (array of rows).');
  }
  if (X.length < minSamples) {
    throw new RangeError(`Expected at least ${minSamples} sample(s), got ${X.length}.`);
  }
  const d = X[0]?.length;
  if (typeof d !== 'number' || d < 1) {
    throw new RangeError('Expected at least one feature per sample.');
  }
  const out: Matrix = new Array(X.length);
  for (let i = 0; i < X.length; i++) {
    const row = X[i];
    if (!row || row.length !== d) {
      throw new RangeError(`Row ${i} has ${row?.length} features; expected ${d}.`);
    }
    const r = new Array<number>(d);
    for (let j = 0; j < d; j++) {
      const v = Number(row[j]);
      if (!allowNonFinite && !Number.isFinite(v)) {
        throw new RangeError(`Input contains a non-finite value at [${i}][${j}].`);
      }
      r[j] = v;
    }
    out[i] = r;
  }
  return out;
}

/** Validate a 1-D numeric input and return it as a fresh `number[]`. */
export function checkVector(v: VectorLike, { allowNonFinite = false } = {}): Vector {
  if (!v || typeof v.length !== 'number' || v.length === 0) {
    throw new TypeError('Expected a non-empty 1-D array.');
  }
  const out = new Array<number>(v.length);
  for (let i = 0; i < v.length; i++) {
    const x = Number(v[i]);
    if (!allowNonFinite && !Number.isFinite(x)) {
      throw new RangeError(`Input contains a non-finite value at [${i}].`);
    }
    out[i] = x;
  }
  return out;
}

/** Throw a `RangeError` unless `lo <= value <= hi` (bounds inclusive unless stated). */
export function checkParameter(
  value: number,
  name: string,
  lo = -Infinity,
  hi = Infinity,
  { includeLo = true, includeHi = true } = {},
): void {
  const okLo = includeLo ? value >= lo : value > lo;
  const okHi = includeHi ? value <= hi : value < hi;
  if (!Number.isFinite(value) && Number.isFinite(lo) && Number.isFinite(hi)) {
    throw new RangeError(`${name} must be a finite number, got ${value}.`);
  }
  if (!okLo || !okHi) {
    const l = includeLo ? '[' : '(';
    const h = includeHi ? ']' : ')';
    throw new RangeError(`${name} must be in ${l}${lo}, ${hi}${h}, got ${value}.`);
  }
}
