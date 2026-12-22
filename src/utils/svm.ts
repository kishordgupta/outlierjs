import type { MatrixLike, Vector, VectorLike } from '../core/types';

/**
 * A port of the parts of LIBSVM (as vendored and modified by scikit-learn,
 * `sklearn/svm/src/libsvm/svm.cpp`) needed for the one-class SVM: kernels,
 * the kernel-row cache, and the SMO `Solver` with WSS3 working-set selection
 * (Fan, Chen & Lin, 2005), shrinking and gradient reconstruction.
 *
 * Kernel values of the training Gram matrix are stored in single precision
 * (`Qfloat = float` in LIBSVM) so that the optimisation path matches.
 */

/** Kernels supported by the SVM solver. */
export type SVMKernel = 'linear' | 'poly' | 'rbf' | 'sigmoid';

/** Kernel hyper-parameters (LIBSVM `svm_parameter`). */
export interface SVMKernelParams {
  kernel: SVMKernel;
  degree: number;
  gamma: number;
  coef0: number;
}

const TAU = 1e-12;
const INF = Infinity;
const LOWER_BOUND = 0;
const UPPER_BOUND = 1;
const FREE = 2;

/** LIBSVM `powi`: integer power by repeated squaring. */
function powi(base: number, times: number): number {
  let tmp = base;
  let ret = 1.0;
  for (let t = times; t > 0; t = Math.floor(t / 2)) {
    if (t % 2 === 1) ret *= tmp;
    tmp = tmp * tmp;
  }
  return ret;
}

function dot(a: VectorLike, b: VectorLike): number {
  let s = 0;
  for (let k = 0; k < a.length; k++) s += a[k] * b[k];
  return s;
}

/**
 * Kernel `k(x, y)` as evaluated at prediction time (LIBSVM `Kernel::k_function`).
 */
export function kernelFunction(params: SVMKernelParams): (x: VectorLike, y: VectorLike) => number {
  const { kernel, degree, gamma, coef0 } = params;
  switch (kernel) {
    case 'linear':
      return dot;
    case 'poly':
      return (x, y) => powi(gamma * dot(x, y) + coef0, degree);
    case 'sigmoid':
      return (x, y) => Math.tanh(gamma * dot(x, y) + coef0);
    case 'rbf':
    default:
      return (x, y) => {
        let s = 0;
        for (let k = 0; k < x.length; k++) {
          const d = x[k] - y[k];
          s += d * d;
        }
        return Math.exp(-gamma * s);
      };
  }
}

/** Training kernel `K(i, j)` (LIBSVM `Kernel::kernel_*`, rbf via the squared-norm expansion). */
function trainingKernel(
  X: MatrixLike,
  params: SVMKernelParams,
): { k: (i: number, j: number) => number } {
  const { kernel, degree, gamma, coef0 } = params;
  switch (kernel) {
    case 'linear':
      return { k: (i, j) => dot(X[i], X[j]) };
    case 'poly':
      return { k: (i, j) => powi(gamma * dot(X[i], X[j]) + coef0, degree) };
    case 'sigmoid':
      return { k: (i, j) => Math.tanh(gamma * dot(X[i], X[j]) + coef0) };
    case 'rbf':
    default: {
      const sq = Array.from(X, (r) => dot(r, r));
      return { k: (i, j) => Math.exp(-gamma * (sq[i] + sq[j] - 2 * dot(X[i], X[j]))) };
    }
  }
}

/** Least-recently-used cache of single-precision kernel rows (indexed by original sample). */
class RowCache {
  private readonly rows = new Map<number, Float32Array>();
  private readonly maxRows: number;

  constructor(
    private readonly l: number,
    cacheSizeMB: number,
    private readonly compute: (i: number, out: Float32Array) => void,
  ) {
    this.maxRows = Math.max(2, Math.floor((cacheSizeMB * (1 << 20)) / (4 * Math.max(l, 1))));
  }

  get(i: number): Float32Array {
    let row = this.rows.get(i);
    if (row) {
      this.rows.delete(i);
      this.rows.set(i, row);
      return row;
    }
    if (this.rows.size >= this.maxRows) {
      const first = this.rows.keys().next().value as number;
      row = this.rows.get(first)!;
      this.rows.delete(first);
    } else {
      row = new Float32Array(this.l);
    }
    this.compute(i, row);
    this.rows.set(i, row);
    return row;
  }
}

/** Result of {@link solveOneClass}. */
export interface OneClassSolution {
  /** Dual coefficients, one per training sample (0 for non-support vectors). */
  alpha: Float64Array;
  /** Offset `rho` of the decision function `sum_i alpha_i K(x_i, x) - rho`. */
  rho: number;
  /** Number of SMO iterations. */
  nIter: number;
  /** Whether `maxIter` was reached before convergence. */
  timedOut: boolean;
}

/** Options of {@link solveOneClass}. */
export interface OneClassSolverOptions {
  nu: number;
  tol: number;
  shrinking: boolean;
  /** `-1` for no limit. */
  maxIter: number;
  /** Kernel cache size in MB. */
  cacheSize: number;
  /** Per-sample weights (upper bounds `C_i`); defaults to ones. */
  sampleWeight?: VectorLike;
}

/**
 * Train a one-class SVM (Schölkopf et al., 2001): LIBSVM `solve_one_class`
 * followed by `Solver::Solve`.
 */
export function solveOneClass(
  X: MatrixLike,
  params: SVMKernelParams,
  opts: OneClassSolverOptions,
): OneClassSolution {
  const l = X.length;
  const { k } = trainingKernel(X, params);
  const cache = new RowCache(l, opts.cacheSize, (i, out) => {
    for (let j = 0; j < l; j++) out[j] = k(i, j);
  });
  const QD = new Float64Array(l);
  for (let i = 0; i < l; i++) QD[i] = k(i, i);

  const C = new Float64Array(l);
  let nuL = 0;
  for (let i = 0; i < l; i++) {
    C[i] = opts.sampleWeight ? opts.sampleWeight[i] : 1;
    nuL += C[i] * opts.nu;
  }
  const alpha = new Float64Array(l);
  let i0 = 0;
  while (nuL > 0 && i0 < l) {
    alpha[i0] = Math.min(C[i0], nuL);
    nuL -= alpha[i0];
    ++i0;
  }
  const y = new Int8Array(l).fill(1);
  const p = new Float64Array(l);
  return solve(l, (i) => cache.get(i), QD, p, y, alpha, C, opts.tol, opts.shrinking, opts.maxIter);
}

/**
 * LIBSVM `Solver::Solve`: SMO for
 * `min 0.5 a^T Q a + p^T a  s.t.  y^T a = const, 0 <= a_i <= C_i`.
 * `getRow(i)` returns row `i` of `Q` (in original sample order).
 */
function solve(
  l: number,
  getRow: (i: number) => Float32Array,
  QD0: Float64Array,
  p0: Float64Array,
  y0: Int8Array,
  alpha0: Float64Array,
  C0: Float64Array,
  eps: number,
  shrinking: boolean,
  maxIter: number,
): OneClassSolution {
  // working copies, permuted by shrinking (position -> sample via activeSet)
  const QD = Float64Array.from(QD0);
  const p = Float64Array.from(p0);
  const y = Int8Array.from(y0);
  const alpha = Float64Array.from(alpha0);
  const C = Float64Array.from(C0);
  const status = new Uint8Array(l);
  const activeSet = new Int32Array(l);
  const G = new Float64Array(l);
  const Gbar = new Float64Array(l);
  let activeSize = l;
  let unshrink = false;

  const updateStatus = (i: number): void => {
    if (alpha[i] >= C[i]) status[i] = UPPER_BOUND;
    else if (alpha[i] <= 0) status[i] = LOWER_BOUND;
    else status[i] = FREE;
  };
  const isUpper = (i: number): boolean => status[i] === UPPER_BOUND;
  const isLower = (i: number): boolean => status[i] === LOWER_BOUND;
  const isFree = (i: number): boolean => status[i] === FREE;
  const swapF = (a: Float64Array, i: number, j: number): void => {
    const t = a[i];
    a[i] = a[j];
    a[j] = t;
  };
  const swapIndex = (i: number, j: number): void => {
    swapF(QD, i, j);
    let t = y[i];
    y[i] = y[j];
    y[j] = t;
    swapF(G, i, j);
    t = status[i];
    status[i] = status[j];
    status[j] = t;
    swapF(alpha, i, j);
    swapF(p, i, j);
    t = activeSet[i];
    activeSet[i] = activeSet[j];
    activeSet[j] = t;
    swapF(Gbar, i, j);
    swapF(C, i, j);
  };
  /** Row of Q for position `i`; index it with `activeSet[k]`. */
  const row = (i: number): Float32Array => getRow(activeSet[i]);

  const reconstructGradient = (): void => {
    if (activeSize === l) return;
    let nrFree = 0;
    for (let j = activeSize; j < l; j++) G[j] = Gbar[j] + p[j];
    for (let j = 0; j < activeSize; j++) if (isFree(j)) nrFree++;
    if (nrFree * l > 2 * activeSize * (l - activeSize)) {
      for (let i = activeSize; i < l; i++) {
        const Qi = row(i);
        for (let j = 0; j < activeSize; j++) {
          if (isFree(j)) G[i] += alpha[j] * Qi[activeSet[j]];
        }
      }
    } else {
      for (let i = 0; i < activeSize; i++) {
        if (isFree(i)) {
          const Qi = row(i);
          const ai = alpha[i];
          for (let j = activeSize; j < l; j++) G[j] += ai * Qi[activeSet[j]];
        }
      }
    }
  };

  // select_working_set: returns [i, j] or null when optimal
  const selectWorkingSet = (): [number, number] | null => {
    let Gmax = -INF;
    let Gmax2 = -INF;
    let GmaxIdx = -1;
    let GminIdx = -1;
    let objDiffMin = INF;
    for (let t = 0; t < activeSize; t++) {
      if (y[t] === 1) {
        if (!isUpper(t) && -G[t] >= Gmax) {
          Gmax = -G[t];
          GmaxIdx = t;
        }
      } else if (!isLower(t) && G[t] >= Gmax) {
        Gmax = G[t];
        GmaxIdx = t;
      }
    }
    const i = GmaxIdx;
    const Qi = i !== -1 ? row(i) : null;
    for (let j = 0; j < activeSize; j++) {
      if (y[j] === 1) {
        if (!isLower(j)) {
          const gradDiff = Gmax + G[j];
          if (G[j] >= Gmax2) Gmax2 = G[j];
          if (gradDiff > 0) {
            const quad = QD[i] + QD[j] - 2.0 * y[i] * Qi![activeSet[j]];
            const objDiff = quad > 0 ? -(gradDiff * gradDiff) / quad : -(gradDiff * gradDiff) / TAU;
            if (objDiff <= objDiffMin) {
              GminIdx = j;
              objDiffMin = objDiff;
            }
          }
        }
      } else if (!isUpper(j)) {
        const gradDiff = Gmax - G[j];
        if (-G[j] >= Gmax2) Gmax2 = -G[j];
        if (gradDiff > 0) {
          const quad = QD[i] + QD[j] + 2.0 * y[i] * Qi![activeSet[j]];
          const objDiff = quad > 0 ? -(gradDiff * gradDiff) / quad : -(gradDiff * gradDiff) / TAU;
          if (objDiff <= objDiffMin) {
            GminIdx = j;
            objDiffMin = objDiff;
          }
        }
      }
    }
    if (Gmax + Gmax2 < eps || GminIdx === -1) return null;
    return [GmaxIdx, GminIdx];
  };

  const beShrunk = (i: number, Gmax1: number, Gmax2: number): boolean => {
    if (isUpper(i)) return y[i] === 1 ? -G[i] > Gmax1 : -G[i] > Gmax2;
    if (isLower(i)) return y[i] === 1 ? G[i] > Gmax2 : G[i] > Gmax1;
    return false;
  };

  const doShrinking = (): void => {
    let Gmax1 = -INF;
    let Gmax2 = -INF;
    for (let i = 0; i < activeSize; i++) {
      if (y[i] === 1) {
        if (!isUpper(i) && -G[i] >= Gmax1) Gmax1 = -G[i];
        if (!isLower(i) && G[i] >= Gmax2) Gmax2 = G[i];
      } else {
        if (!isUpper(i) && -G[i] >= Gmax2) Gmax2 = -G[i];
        if (!isLower(i) && G[i] >= Gmax1) Gmax1 = G[i];
      }
    }
    if (!unshrink && Gmax1 + Gmax2 <= eps * 10) {
      unshrink = true;
      reconstructGradient();
      activeSize = l;
    }
    for (let i = 0; i < activeSize; i++) {
      if (beShrunk(i, Gmax1, Gmax2)) {
        activeSize--;
        while (activeSize > i) {
          if (!beShrunk(activeSize, Gmax1, Gmax2)) {
            swapIndex(i, activeSize);
            break;
          }
          activeSize--;
        }
      }
    }
  };

  const calculateRho = (): number => {
    let nrFree = 0;
    let ub = INF;
    let lb = -INF;
    let sumFree = 0;
    for (let i = 0; i < activeSize; i++) {
      const yG = y[i] * G[i];
      if (isUpper(i)) {
        if (y[i] === -1) ub = Math.min(ub, yG);
        else lb = Math.max(lb, yG);
      } else if (isLower(i)) {
        if (y[i] === 1) ub = Math.min(ub, yG);
        else lb = Math.max(lb, yG);
      } else {
        ++nrFree;
        sumFree += yG;
      }
    }
    return nrFree > 0 ? sumFree / nrFree : (ub + lb) / 2;
  };

  // initialisation
  for (let i = 0; i < l; i++) updateStatus(i);
  for (let i = 0; i < l; i++) activeSet[i] = i;
  for (let i = 0; i < l; i++) {
    G[i] = p[i];
    Gbar[i] = 0;
  }
  for (let i = 0; i < l; i++) {
    if (!isLower(i)) {
      const Qi = getRow(i);
      const ai = alpha[i];
      for (let j = 0; j < l; j++) G[j] += ai * Qi[j];
      if (isUpper(i)) for (let j = 0; j < l; j++) Gbar[j] += C[i] * Qi[j];
    }
  }

  let iter = 0;
  let timedOut = false;
  let counter = Math.min(l, 1000) + 1;
  for (;;) {
    if (maxIter !== -1 && iter >= maxIter) {
      timedOut = true;
      break;
    }
    if (--counter === 0) {
      counter = Math.min(l, 1000);
      if (shrinking) doShrinking();
    }
    let ws = selectWorkingSet();
    if (ws === null) {
      reconstructGradient();
      activeSize = l;
      ws = selectWorkingSet();
      if (ws === null) break;
      counter = 1;
    }
    const [i, j] = ws;
    ++iter;

    const Qi = row(i);
    const Qj = row(j);
    const Ci = C[i];
    const Cj = C[j];
    const oldAi = alpha[i];
    const oldAj = alpha[j];
    const Qij = Qi[activeSet[j]];

    if (y[i] !== y[j]) {
      let quad = QD[i] + QD[j] + 2 * Qij;
      if (quad <= 0) quad = TAU;
      const delta = (-G[i] - G[j]) / quad;
      const diff = alpha[i] - alpha[j];
      alpha[i] += delta;
      alpha[j] += delta;
      if (diff > 0) {
        if (alpha[j] < 0) {
          alpha[j] = 0;
          alpha[i] = diff;
        }
      } else if (alpha[i] < 0) {
        alpha[i] = 0;
        alpha[j] = -diff;
      }
      if (diff > Ci - Cj) {
        if (alpha[i] > Ci) {
          alpha[i] = Ci;
          alpha[j] = Ci - diff;
        }
      } else if (alpha[j] > Cj) {
        alpha[j] = Cj;
        alpha[i] = Cj + diff;
      }
    } else {
      let quad = QD[i] + QD[j] - 2 * Qij;
      if (quad <= 0) quad = TAU;
      const delta = (G[i] - G[j]) / quad;
      const sum = alpha[i] + alpha[j];
      alpha[i] -= delta;
      alpha[j] += delta;
      if (sum > Ci) {
        if (alpha[i] > Ci) {
          alpha[i] = Ci;
          alpha[j] = sum - Ci;
        }
      } else if (alpha[j] < 0) {
        alpha[j] = 0;
        alpha[i] = sum;
      }
      if (sum > Cj) {
        if (alpha[j] > Cj) {
          alpha[j] = Cj;
          alpha[i] = sum - Cj;
        }
      } else if (alpha[i] < 0) {
        alpha[i] = 0;
        alpha[j] = sum;
      }
    }

    const dAi = alpha[i] - oldAi;
    const dAj = alpha[j] - oldAj;
    for (let k = 0; k < activeSize; k++) {
      const s = activeSet[k];
      G[k] += Qi[s] * dAi + Qj[s] * dAj;
    }

    const ui = isUpper(i);
    const uj = isUpper(j);
    updateStatus(i);
    updateStatus(j);
    if (ui !== isUpper(i)) {
      if (ui) for (let k = 0; k < l; k++) Gbar[k] -= Ci * Qi[activeSet[k]];
      else for (let k = 0; k < l; k++) Gbar[k] += Ci * Qi[activeSet[k]];
    }
    if (uj !== isUpper(j)) {
      if (uj) for (let k = 0; k < l; k++) Gbar[k] -= Cj * Qj[activeSet[k]];
      else for (let k = 0; k < l; k++) Gbar[k] += Cj * Qj[activeSet[k]];
    }
  }

  const rho = calculateRho();
  const out = new Float64Array(l);
  for (let i = 0; i < l; i++) out[activeSet[i]] = alpha[i];
  return { alpha: out, rho, nIter: iter, timedOut };
}

/** Decision values `sum_i coef_i K(sv_i, x) - rho` for each row of `X`. */
export function svmDecisionFunction(
  X: MatrixLike,
  supportVectors: MatrixLike,
  dualCoef: VectorLike,
  rho: number,
  params: SVMKernelParams,
): Vector {
  const k = kernelFunction(params);
  return Array.from(X, (x) => {
    let s = 0;
    for (let i = 0; i < supportVectors.length; i++) s += dualCoef[i] * k(x, supportVectors[i]);
    return s - rho;
  });
}
