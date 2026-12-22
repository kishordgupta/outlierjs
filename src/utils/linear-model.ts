import type { Matrix, MatrixLike, Vector, VectorLike } from '../core/types';
import { pinv } from './linalg';

/**
 * Linear models used by the detectors: ordinary least squares
 * (`sklearn.linear_model.LinearRegression`), the Lasso solved by LARS
 * (`sklearn.linear_model.lars_path` with `method='lasso'` and a precomputed Gram
 * matrix) or by coordinate descent (`sklearn.linear_model._cd_fast.enet_coordinate_descent_gram`),
 * and `sklearn.decomposition.sparse_encode` built on top of them.
 */

const FLT_TINY = 1.1754943508222875e-38; // np.finfo(np.float32).tiny
const FLT_EPS = 1.1920928955078125e-7; // np.finfo(np.float32).eps
const DBL_MAX = Number.MAX_VALUE;

/** Ordinary least squares (`sklearn.linear_model.LinearRegression`), solved with the minimum-norm pseudo-inverse. */
export class LinearRegression {
  /** Coefficients, one per feature. */
  coef: Vector = [];
  /** Intercept (0 when `fitIntercept` is false). */
  intercept = 0;

  constructor(readonly fitIntercept = true) {}

  /** Fit on `X` (`[nSamples, nFeatures]`) and target `y`. */
  fit(X: MatrixLike, y: VectorLike): this {
    const n = X.length;
    const d = X[0].length;
    const xm = new Array<number>(d).fill(0);
    let ym = 0;
    if (this.fitIntercept) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < d; j++) xm[j] += X[i][j];
        ym += y[i];
      }
      for (let j = 0; j < d; j++) xm[j] /= n;
      ym /= n;
    }
    const Xc: Matrix = Array.from(X, (r) => Array.from(r, (v, j) => v - xm[j]));
    const P = pinv(Xc, Number.EPSILON); // d x n
    const coef = new Array<number>(d).fill(0);
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += P[j][i] * (y[i] - ym);
      coef[j] = s;
    }
    this.coef = coef;
    let b = ym;
    for (let j = 0; j < d; j++) b -= xm[j] * coef[j];
    this.intercept = this.fitIntercept ? b : 0;
    return this;
  }

  /** Predictions for each row of `X`. */
  predict(X: MatrixLike): Vector {
    return Array.from(X, (r) => {
      let s = this.intercept;
      for (let j = 0; j < this.coef.length; j++) s += r[j] * this.coef[j];
      return s;
    });
  }
}

/** Smallest strictly positive value, or `Number.MAX_VALUE` (`sklearn.utils.arrayfuncs.min_pos`). */
function minPos(v: ArrayLike<number>): number {
  let m = DBL_MAX;
  for (let i = 0; i < v.length; i++) if (v[i] > 0 && v[i] < m) m = v[i];
  return m;
}

/** `np.around(x, 15)`: scale, round half to even, unscale. */
function around15(x: number): number {
  const f = 1e15;
  const y = x * f;
  let r = Math.round(y);
  if (Math.abs(y - Math.trunc(y)) === 0.5 && r % 2 !== 0) r -= 1;
  return r / f;
}

/** Solve `L L^T x = b` for lower-triangular `L` (first `n` rows/cols), LAPACK `potrs`. */
function potrs(L: Matrix, b: VectorLike, n: number): Vector {
  const y = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let k = i + 1; k < n; k++) s -= L[k][i] * y[k];
    y[i] = s / L[i][i];
  }
  return y;
}

/** BLAS `drotg`. */
function rotg(a: number, b: number): { r: number; z: number; c: number; s: number } {
  const anorm = Math.abs(a);
  const bnorm = Math.abs(b);
  if (bnorm === 0) return { r: a, z: 0, c: 1, s: 0 };
  if (anorm === 0) return { r: b, z: 1, c: 0, s: 1 };
  const scl = Math.max(anorm, bnorm);
  const sigma = anorm > bnorm ? Math.sign(a) : Math.sign(b);
  const r = sigma * (scl * Math.sqrt((a / scl) ** 2 + (b / scl) ** 2));
  const c = a / r;
  const s = b / r;
  const z = anorm > bnorm ? s : c !== 0 ? 1 / c : 1;
  return { r, z, c, s };
}

/** Remove row/column `goOut` from the `n x n` Cholesky factor `L` in place (`arrayfuncs.cholesky_delete`). */
function choleskyDelete(L: Matrix, n: number, goOut: number): void {
  for (let i = goOut; i < n - 1; i++) {
    for (let k = 0; k < i + 2; k++) L[i][k] = L[i + 1][k];
  }
  for (let i = goOut; i < n - 1; i++) {
    const g = rotg(L[i][i], L[i][i + 1]);
    let { c, s } = g;
    L[i][i] = g.r;
    if (L[i][i] < 0) {
      L[i][i] = Math.abs(L[i][i]);
      c = -c;
      s = -s;
    }
    L[i][i + 1] = 0;
    for (let r = i + 1; r < n - 1; r++) {
      const x = L[r][i];
      const y = L[r][i + 1];
      L[r][i] = c * x + s * y;
      L[r][i + 1] = c * y - s * x;
    }
  }
}

function swapRowsCols(G: Matrix, a: number, b: number): void {
  if (a === b) return;
  const t = G[a];
  G[a] = G[b];
  G[b] = t;
  for (const row of G) {
    const u = row[a];
    row[a] = row[b];
    row[b] = u;
  }
}

/**
 * Lasso coefficients at `alphaMin` by the LARS-Lasso algorithm with a precomputed
 * Gram matrix. Port of `sklearn.linear_model._least_angle._lars_path_solver`
 * with `method='lasso'`, `return_path=False`.
 *
 * @param gram - `X^T X`, shape `[p, p]`.
 * @param xy - `X^T y`, length `p`.
 * @param nSamples - Number of rows of `X` (the Lasso objective is scaled by `1 / nSamples`).
 * @param alphaMin - Regularisation at which to stop.
 * @param maxIter - Maximum number of LARS steps.
 */
export function lassoLarsGram(
  gram: MatrixLike,
  xy: VectorLike,
  nSamples: number,
  alphaMin: number,
  maxIter = 500,
  eps = Number.EPSILON,
): Vector {
  const p = xy.length;
  let cov: Vector = Array.from(xy);
  const covCopy: Vector = Array.from(xy);
  const G: Matrix = Array.from(gram, (r) => Array.from(r));
  const maxFeatures = Math.min(maxIter, p);
  let coef: Vector = new Array<number>(p).fill(0);
  let prevCoef: Vector = new Array<number>(p).fill(0);
  let alpha: number;
  let prevAlpha = 0;
  let nIter = 0;
  let nActive = 0;
  const active: number[] = [];
  const indices = Array.from({ length: p }, (_, i) => i);
  let signActive: number[] = new Array<number>(maxFeatures).fill(0);
  let drop = false;
  const L: Matrix = Array.from({ length: maxFeatures }, () =>
    new Array<number>(maxFeatures).fill(0),
  );

  for (;;) {
    let C = 0;
    let Cv = 0;
    let Cidx = 0;
    if (cov.length) {
      let best = -1;
      for (let j = 0; j < cov.length; j++) {
        const a = Math.abs(cov[j]);
        if (a > best) {
          best = a;
          Cidx = j;
        }
      }
      Cv = cov[Cidx];
      C = Math.abs(Cv);
    }
    alpha = C / nSamples;
    if (alpha <= alphaMin + FLT_EPS) {
      if (Math.abs(alpha - alphaMin) > FLT_EPS) {
        if (nIter > 0) {
          const ss = (prevAlpha - alphaMin) / (prevAlpha - alpha);
          for (let j = 0; j < p; j++) coef[j] = prevCoef[j] + ss * (coef[j] - prevCoef[j]);
        }
      }
      break;
    }
    if (nIter >= maxIter || nActive >= p) break;

    if (!drop) {
      signActive[nActive] = Math.sign(Cv);
      const m = nActive;
      const n = Cidx + nActive;
      let t = cov[Cidx];
      cov[Cidx] = cov[0];
      cov[0] = t;
      t = indices[n];
      indices[n] = indices[m];
      indices[m] = t;
      const covNotShortened = cov;
      cov = cov.slice(1);
      swapRowsCols(G, m, n);
      const c = G[nActive][nActive];
      const Ln = L[nActive];
      for (let k = 0; k < nActive; k++) Ln[k] = G[nActive][k];
      // forward substitution L[:n,:n] x = L[n,:n]
      for (let i = 0; i < nActive; i++) {
        let s = Ln[i];
        for (let k = 0; k < i; k++) s -= L[i][k] * Ln[k];
        Ln[i] = s / L[i][i];
      }
      let v = 0;
      for (let k = 0; k < nActive; k++) v += Ln[k] * Ln[k];
      const diag = Math.max(Math.sqrt(Math.abs(c - v)), eps);
      Ln[nActive] = diag;
      if (diag < 1e-7) {
        // Degenerate regressor: mirror scikit-learn and skip it.
        cov = covNotShortened;
        cov[0] = 0;
        t = cov[Cidx];
        cov[Cidx] = cov[0];
        cov[0] = t;
        continue;
      }
      active.push(indices[nActive]);
      nActive++;
    }

    if (nIter > 0 && prevAlpha < alpha) break; // residues too small, alpha no longer controlled

    const sa = signActive.slice(0, nActive);
    let ls = potrs(L, sa, nActive);
    let AA: number;
    if (ls.length === 1 && ls[0] === 0) {
      ls[0] = 1;
      AA = 1;
    } else {
      let ssum = 0;
      for (let k = 0; k < nActive; k++) ssum += ls[k] * sa[k];
      AA = 1 / Math.sqrt(ssum);
      if (!Number.isFinite(AA)) {
        let i = 0;
        const L2 = L.slice(0, nActive).map((r) => r.slice(0, nActive));
        while (!Number.isFinite(AA)) {
          for (let k = 0; k < nActive; k++) L2[k][k] += 2 ** i * eps;
          ls = potrs(L2, sa, nActive);
          let tmp = 0;
          for (let k = 0; k < nActive; k++) tmp += ls[k] * sa[k];
          AA = 1 / Math.sqrt(Math.max(tmp, eps));
          i++;
        }
      }
      for (let k = 0; k < nActive; k++) ls[k] *= AA;
    }

    const nInactive = p - nActive;
    const corr = new Array<number>(nInactive);
    for (let j = 0; j < nInactive; j++) {
      let s = 0;
      for (let k = 0; k < nActive; k++) s += G[k][nActive + j] * ls[k];
      corr[j] = around15(s);
    }
    let g1 = DBL_MAX;
    let g2 = DBL_MAX;
    for (let j = 0; j < nInactive; j++) {
      const a = (C - cov[j]) / (AA - corr[j] + FLT_TINY);
      if (a > 0 && a < g1) g1 = a;
      const b = (C + cov[j]) / (AA + corr[j] + FLT_TINY);
      if (b > 0 && b < g2) g2 = b;
    }
    let gamma = Math.min(g1, g2, C / AA);

    drop = false;
    const z = active.map((a, k) => -coef[a] / (ls[k] + FLT_TINY));
    const zPos = minPos(z);
    let idx: number[] = [];
    if (zPos < gamma) {
      for (let k = z.length - 1; k >= 0; k--) if (z[k] === zPos) idx.push(k);
      for (const k of idx) signActive[k] = -signActive[k];
      gamma = zPos;
      drop = true;
    }

    nIter++;
    prevCoef = coef;
    prevAlpha = alpha;
    coef = new Array<number>(p).fill(0);
    for (let k = 0; k < active.length; k++) coef[active[k]] = prevCoef[active[k]] + gamma * ls[k];
    for (let j = 0; j < nInactive; j++) cov[j] -= gamma * corr[j];

    if (drop) {
      for (const ii of idx) choleskyDelete(L, nActive, ii);
      nActive--;
      const dropIdx = idx.map((ii) => active.splice(ii, 1)[0]);
      for (const ii of idx) {
        for (let i = ii; i < nActive; i++) {
          const t = indices[i];
          indices[i] = indices[i + 1];
          indices[i + 1] = t;
          swapRowsCols(G, i, i + 1);
        }
      }
      const temp = dropIdx.map((d) => {
        let s = covCopy[d];
        const gd = gram[d];
        for (let j = 0; j < p; j++) s -= gd[j] * coef[j];
        return s;
      });
      cov = temp.concat(cov);
      const keep = signActive.filter((_, k) => !idx.includes(k));
      keep.push(0);
      signActive = keep;
      idx = [];
    }
  }
  return coef;
}

/**
 * Elastic-net coordinate descent on a precomputed Gram matrix, minimising
 * `0.5 w^T Q w - q^T w + alpha ||w||_1 + 0.5 beta ||w||^2`, with gap-safe
 * screening. Port of `sklearn.linear_model._cd_fast.enet_coordinate_descent_gram`
 * (cyclic selection). `w` is updated in place and returned.
 */
export function enetCoordinateDescentGram(
  w: Vector,
  alpha: number,
  beta: number,
  Q: MatrixLike,
  q: VectorLike,
  yNorm2: number,
  maxIter: number,
  tol: number,
): Vector {
  const p = q.length;
  const XtA = new Array<number>(p).fill(0);
  const Qw = new Array<number>(p).fill(0);
  for (let i = 0; i < p; i++) {
    let s = 0;
    for (let j = 0; j < p; j++) s += Q[i][j] * w[j];
    Qw[i] = s;
  }
  const doScreening = alpha !== 0;
  const activeSet = new Array<number>(p);
  const excluded = new Uint8Array(p);
  let nActive = p;
  const dTol = tol;
  tol *= yNorm2;

  const gapFn = (smallerEps: boolean): [number, number] => {
    let l2 = 0;
    if (beta > 0) for (let j = 0; j < p; j++) l2 += w[j] * w[j];
    let qw = 0;
    let wQw = 0;
    for (let j = 0; j < p; j++) {
      qw += w[j] * q[j];
      wQw += w[j] * Qw[j];
    }
    const R2 = yNorm2 + wQw - 2 * qw;
    const Ry = yNorm2 - qw;
    if (alpha === 0) {
      let dn = 0;
      for (let j = 0; j < p; j++) {
        XtA[j] = q[j] - Qw[j];
        dn += XtA[j] * XtA[j];
      }
      if (beta === 0) return [dn, dn];
      const primal = 0.5 * (R2 + beta * l2);
      const dual = -0.5 * R2 + Ry - (1 / (2 * beta)) * dn;
      let gap = primal - dual;
      if (smallerEps && Math.abs(gap) <= 2 * Number.EPSILON * primal) gap = 0;
      return [gap, dn];
    }
    let dn = 0;
    let l1 = 0;
    for (let j = 0; j < p; j++) {
      XtA[j] = q[j] - Qw[j] - beta * w[j];
      if (Math.abs(XtA[j]) > dn) dn = Math.abs(XtA[j]);
      l1 += Math.abs(w[j]);
    }
    const primal = 0.5 * (R2 + beta * l2) + alpha * l1;
    const scale = dn > alpha ? alpha / dn : 1;
    const dual = -0.5 * scale ** 2 * (R2 + beta * l2) + scale * Ry;
    let gap = primal - dual;
    if (smallerEps && Math.abs(gap) <= 2 * Number.EPSILON * primal) gap = 0;
    return [gap, dn];
  };
  const axpy = (a: number, j: number): void => {
    const Qj = Q[j];
    for (let k = 0; k < p; k++) Qw[k] += a * Qj[k];
  };
  const screen = (gap: number, dn: number, first: boolean): void => {
    const radius = Math.sqrt(2 * (Math.abs(gap) + 4 * Number.EPSILON * yNorm2)) / alpha;
    nActive = 0;
    for (let j = 0; j < p; j++) {
      if (first && Q[j][j] === 0) {
        w[j] = 0;
        excluded[j] = 1;
        continue;
      }
      if (!first && excluded[j]) continue;
      const xt = XtA[j] / Math.max(alpha, dn);
      const dj = (1 - Math.abs(xt)) / Math.sqrt(Q[j][j] + beta);
      if (dj <= radius) {
        activeSet[nActive++] = j;
        excluded[j] = 0;
      } else {
        if (w[j] !== 0) {
          axpy(-w[j], j);
          w[j] = 0;
        }
        excluded[j] = 1;
      }
    }
  };

  let [gap, dn] = gapFn(false);
  if (gap >= 0 && gap <= tol) return w;
  if (doScreening) screen(gap, dn, true);

  for (let it = 0; it < maxIter; it++) {
    let wMax = 0;
    let dwMax = 0;
    for (let f = 0; f < nActive; f++) {
      const j = doScreening ? activeSet[f] : f;
      const Qjj = Q[j][j];
      if (Qjj === 0) continue;
      const wj = w[j];
      const tmp = q[j] - Qw[j] + wj * Qjj;
      w[j] = (Math.sign(tmp) * Math.max(Math.abs(tmp) - alpha, 0)) / (Qjj + beta);
      if (w[j] !== wj) axpy(w[j] - wj, j);
      const d = Math.abs(w[j] - wj);
      if (d > dwMax) dwMax = d;
      if (Math.abs(w[j]) > wMax) wMax = Math.abs(w[j]);
    }
    if (wMax === 0 || dwMax / wMax <= dTol || it === maxIter - 1 || nActive <= 1) {
      [gap, dn] = gapFn(true);
      if (gap <= tol) break;
      if (doScreening) screen(gap, dn, false);
    }
  }
  return w;
}

/** Sparse-coding algorithms supported by `sparseEncode`. */
export type SparseEncodeAlgorithm = 'lasso_lars' | 'lasso_cd';

/**
 * Sparse code of the single signal `y` (length `d`) over the dictionary atoms
 * (rows of `D`, shape `[k, d]`): the Lasso solution of
 * `(1 / (2 d)) ||y - c D||^2 + (alpha / d) ||c||_1`.
 * Port of `sklearn.decomposition.sparse_encode` for one sample.
 */
export function sparseEncode(
  y: VectorLike,
  D: MatrixLike,
  algorithm: SparseEncodeAlgorithm,
  alpha: number,
  maxIter = 1000,
): Vector {
  const k = D.length;
  const d = y.length;
  const gram: Matrix = Array.from({ length: k }, () => new Array<number>(k));
  for (let a = 0; a < k; a++) {
    const Da = D[a];
    for (let b = a; b < k; b++) {
      const Db = D[b];
      let s = 0;
      for (let j = 0; j < d; j++) s += Da[j] * Db[j];
      gram[a][b] = s;
      gram[b][a] = s;
    }
  }
  const cov = new Array<number>(k);
  for (let a = 0; a < k; a++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += D[a][j] * y[j];
    cov[a] = s;
  }
  if (algorithm === 'lasso_lars') {
    return lassoLarsGram(gram, cov, d, alpha / d, maxIter);
  }
  let yy = 0;
  for (let j = 0; j < d; j++) yy += y[j] * y[j];
  // Lasso(alpha / d) => l1_reg = (alpha / d) * n_samples, with n_samples = d.
  return enetCoordinateDescentGram(
    new Array<number>(k).fill(0),
    (alpha / d) * d,
    0,
    gram,
    cov,
    yy,
    maxIter,
    1e-8,
  );
}
