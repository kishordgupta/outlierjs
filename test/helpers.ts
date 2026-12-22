import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { expect } from 'vitest';
import type { Matrix, Vector } from '../src';

const FIXTURES = join(dirname(fileURLToPath(import.meta.url)), 'fixtures');

/** Load `test/fixtures/<name>.json` (generated from PyOD). */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function loadFixture<T = any>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURES, `${name}.json`), 'utf8')) as T;
}

export interface Dataset {
  X_train: Matrix;
  X_test: Matrix;
  y_train: Vector;
  y_test: Vector;
}

/** A shared dataset: `data` (200x5), `data_1d` (200x1) or `data_small` (60x3). */
export function loadDataset(name: 'data' | 'data_1d' | 'data_small' = 'data'): Dataset {
  return loadFixture<Dataset>(name);
}

/** Standard payload written by `scripts/fixtures/common.py::scores`. */
export interface ScoreFixture {
  train_scores: Vector;
  test_scores: Vector;
  threshold: number;
  train_labels: Vector;
}

/** Assert two vectors are element-wise close: |a - b| <= atol + rtol * |b|. */
export function expectAllClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  rtol = 1e-7,
  atol = 1e-9,
): void {
  expect(actual.length).toBe(expected.length);
  let worst = -1;
  let worstErr = 0;
  for (let i = 0; i < expected.length; i++) {
    const a = actual[i];
    const b = expected[i];
    if (Number.isNaN(b) || b === null) {
      expect(Number.isNaN(a) || a === null).toBe(true);
      continue;
    }
    if (!Number.isFinite(b)) {
      expect(a).toBe(b);
      continue;
    }
    const err = Math.abs(a - b) - (atol + rtol * Math.abs(b));
    if (err > worstErr) {
      worstErr = err;
      worst = i;
    }
  }
  if (worst >= 0) {
    throw new Error(
      `Arrays differ at index ${worst}: actual ${actual[worst]}, expected ${expected[worst]} (rtol=${rtol}, atol=${atol})`,
    );
  }
}

/** Spearman rank correlation, for comparing scores of randomised detectors. */
export function spearman(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const rank = (v: ArrayLike<number>): number[] => {
    const idx = Array.from({ length: v.length }, (_, i) => i).sort((x, y) => v[x] - v[y]);
    const r = new Array<number>(v.length);
    idx.forEach((k, i) => (r[k] = i));
    return r;
  };
  const ra = rank(a);
  const rb = rank(b);
  const n = a.length;
  let d2 = 0;
  for (let i = 0; i < n; i++) d2 += (ra[i] - rb[i]) ** 2;
  return 1 - (6 * d2) / (n * (n * n - 1));
}
