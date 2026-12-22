import {
  Matrix as MlMatrix,
  EigenvalueDecomposition,
  SingularValueDecomposition,
  CholeskyDecomposition,
  inverse as mlInverse,
  pseudoInverse as mlPseudoInverse,
  solve as mlSolve,
  determinant as mlDeterminant,
} from 'ml-matrix';
import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';
import { columnMeans } from './stats';
import { zerosMatrix } from './array';

/**
 * Thin wrappers over `ml-matrix` returning plain arrays. These are the only
 * linear-algebra entry points the detectors use, so the backing library can be
 * swapped in one place.
 */

function ml(X: MatrixLike): MlMatrix {
  return new MlMatrix(Array.from(X, (r) => Array.from(r)));
}

/** Eigen-decomposition of a symmetric matrix. Eigenvalues ascending (like `numpy.linalg.eigh`); `vectors[:, i]` pairs with `values[i]`. */
export function eigh(A: MatrixLike): { values: Vector; vectors: Matrix } {
  const e = new EigenvalueDecomposition(ml(A), { assumeSymmetric: true });
  const vals = e.realEigenvalues;
  const V = e.eigenvectorMatrix.to2DArray();
  const order = vals.map((_, i) => i).sort((a, b) => vals[a] - vals[b]);
  return {
    values: order.map((i) => vals[i]),
    vectors: V.map((row) => order.map((i) => row[i])),
  };
}

/** Thin SVD `A = U diag(s) V^T`, singular values descending. */
export function svd(A: MatrixLike): { U: Matrix; s: Vector; V: Matrix } {
  const d = new SingularValueDecomposition(ml(A), { autoTranspose: true });
  return {
    U: d.leftSingularVectors.to2DArray(),
    s: d.diagonal,
    V: d.rightSingularVectors.to2DArray(),
  };
}

/** Matrix inverse. */
export function inv(A: MatrixLike): Matrix {
  return mlInverse(ml(A)).to2DArray();
}

/** Moore-Penrose pseudo-inverse. */
export function pinv(A: MatrixLike, threshold = 1e-15): Matrix {
  return mlPseudoInverse(ml(A), threshold).to2DArray();
}

/** Solve `A x = b` (least squares when `A` is not square). `b` may be a vector or matrix. */
export function solve(A: MatrixLike, b: VectorLike | MatrixLike): Vector | Matrix {
  const isVec = typeof (b as ArrayLike<unknown>)[0] === 'number';
  const B = isVec ? MlMatrix.columnVector(Array.from(b as VectorLike)) : ml(b as MatrixLike);
  const x = mlSolve(ml(A), B).to2DArray();
  return isVec ? x.map((r) => r[0]) : x;
}

/** Determinant. */
export function det(A: MatrixLike): number {
  return mlDeterminant(ml(A));
}

/** Cholesky factor `L` with `A = L L^T`, or `null` if `A` is not positive definite. */
export function cholesky(A: MatrixLike): Matrix | null {
  // Symmetrise first: matrices that are symmetric only up to rounding make ml-matrix throw.
  const M = ml(A);
  const S = M.add(M.transpose()).div(2);
  try {
    const c = new CholeskyDecomposition(S);
    return c.isPositiveDefinite() ? c.lowerTriangularMatrix.to2DArray() : null;
  } catch {
    return null;
  }
}

/** Natural log of the determinant of a symmetric positive-definite matrix, or `-Infinity`. */
export function logdetSPD(A: MatrixLike): number {
  const L = cholesky(A);
  if (!L) return -Infinity;
  let s = 0;
  for (let i = 0; i < L.length; i++) s += Math.log(L[i][i]);
  return 2 * s;
}

/** Covariance matrix of the rows of `X` (features in columns), `ddof` default 1 like `numpy.cov`. */
export function covariance(X: MatrixLike, ddof = 1): Matrix {
  const n = X.length;
  const d = X[0].length;
  const m = columnMeans(X);
  const C = zerosMatrix(d, d);
  for (const row of X) {
    for (let a = 0; a < d; a++) {
      const da = row[a] - m[a];
      for (let b = a; b < d; b++) C[a][b] += da * (row[b] - m[b]);
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      C[a][b] /= n - ddof;
      C[b][a] = C[a][b];
    }
  }
  return C;
}

/** Squared Mahalanobis distance of each row of `X` to `center` given the inverse covariance `precision`. */
export function mahalanobisSq(X: MatrixLike, center: VectorLike, precision: MatrixLike): Vector {
  const d = center.length;
  return Array.from(X, (row) => {
    const diff = new Array<number>(d);
    for (let j = 0; j < d; j++) diff[j] = row[j] - center[j];
    let s = 0;
    for (let a = 0; a < d; a++) {
      let t = 0;
      for (let b = 0; b < d; b++) t += precision[a][b] * diff[b];
      s += diff[a] * t;
    }
    return s;
  });
}
