import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';
import { column } from './array';
import { columnMeans, columnStds, quantile, median } from './stats';
import { NotFittedError } from './validation';

/** scikit-learn's `_handle_zeros_in_scale`: near-zero scales become 1. */
function handleZero(s: number): number {
  return s < 10 * Number.EPSILON ? 1 : s;
}

/** Zero-mean, unit-variance scaling per feature (scikit-learn `StandardScaler`). */
export class StandardScaler {
  mean: Vector | null = null;
  scale: Vector | null = null;

  fit(X: MatrixLike): this {
    this.mean = columnMeans(X);
    this.scale = columnStds(X).map(handleZero);
    return this;
  }

  transform(X: MatrixLike): Matrix {
    const { mean, scale } = this;
    if (!mean || !scale) throw new NotFittedError('StandardScaler');
    return Array.from(X, (row) => Array.from(row, (v, j) => (v - mean[j]) / scale[j]));
  }

  fitTransform(X: MatrixLike): Matrix {
    return this.fit(X).transform(X);
  }
}

/** Scale each feature to `[min, max]` (scikit-learn `MinMaxScaler`). */
export class MinMaxScaler {
  dataMin: Vector | null = null;
  dataMax: Vector | null = null;

  constructor(readonly featureRange: [number, number] = [0, 1]) {}

  fit(X: MatrixLike): this {
    const d = X[0].length;
    this.dataMin = Array.from({ length: d }, () => Infinity);
    this.dataMax = Array.from({ length: d }, () => -Infinity);
    for (const row of X) {
      for (let j = 0; j < d; j++) {
        if (row[j] < this.dataMin[j]) this.dataMin[j] = row[j];
        if (row[j] > this.dataMax[j]) this.dataMax[j] = row[j];
      }
    }
    return this;
  }

  transform(X: MatrixLike): Matrix {
    const { dataMin, dataMax } = this;
    if (!dataMin || !dataMax) throw new NotFittedError('MinMaxScaler');
    const [a, b] = this.featureRange;
    // Same arithmetic as scikit-learn: X * scale_ + min_
    const scale = dataMin.map((lo, j) => {
      const r = dataMax[j] - lo;
      return (b - a) / (r === 0 ? 1 : r);
    });
    const offset = dataMin.map((lo, j) => a - lo * scale[j]);
    return Array.from(X, (row) => Array.from(row, (v, j) => v * scale[j] + offset[j]));
  }

  fitTransform(X: MatrixLike): Matrix {
    return this.fit(X).transform(X);
  }
}

/** Median / inter-quartile-range scaling (scikit-learn `RobustScaler`). */
export class RobustScaler {
  center: Vector | null = null;
  scale: Vector | null = null;

  constructor(readonly quantileRange: [number, number] = [25, 75]) {}

  fit(X: MatrixLike): this {
    const d = X[0].length;
    this.center = [];
    this.scale = [];
    for (let j = 0; j < d; j++) {
      const c = column(X, j);
      this.center.push(median(c));
      const iqr =
        quantile(c, this.quantileRange[1] / 100) - quantile(c, this.quantileRange[0] / 100);
      this.scale.push(handleZero(iqr));
    }
    return this;
  }

  transform(X: MatrixLike): Matrix {
    const { center, scale } = this;
    if (!center || !scale) throw new NotFittedError('RobustScaler');
    return Array.from(X, (row) => Array.from(row, (v, j) => (v - center[j]) / scale[j]));
  }

  fitTransform(X: MatrixLike): Matrix {
    return this.fit(X).transform(X);
  }
}

/** Scale a 1-D score vector to `[0, 1]` using the min/max of `ref` (defaults to itself). */
export function minMaxScale(v: VectorLike, ref: VectorLike = v): Vector {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < ref.length; i++) {
    if (ref[i] < lo) lo = ref[i];
    if (ref[i] > hi) hi = ref[i];
  }
  const r = hi - lo === 0 ? 1 : hi - lo;
  return Array.from(v, (x) => (x - lo) / r);
}

/**
 * Z-normalise columns of `X` (and optionally `Xt` with `X`'s statistics),
 * like `pyod.utils.utility.standardizer`.
 */
export function standardizer(X: MatrixLike, Xt?: MatrixLike): [Matrix, Matrix | undefined] {
  const s = new StandardScaler().fit(X);
  return [s.transform(X), Xt ? s.transform(Xt) : undefined];
}
