import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { eigh } from '../utils/linalg';
import { checkRandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';

/** Kernels supported by {@link KPCA}. */
export type KPCAKernel = 'linear' | 'poly' | 'rbf' | 'sigmoid' | 'cosine';

export interface KPCAOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of kernel principal components. Defaults to all components with a
   * positive eigenvalue.
   * @defaultValue null
   */
  nComponents?: number | null;
  /**
   * Number of leading components used to compute the reconstruction error.
   * Defaults to `nComponents` (all of them).
   * @defaultValue null
   */
  nSelectedComponents?: number | null;
  /**
   * Kernel function.
   * @defaultValue 'rbf'
   */
  kernel?: KPCAKernel;
  /**
   * Kernel coefficient for `rbf`, `poly` and `sigmoid`; `null` means `1 / nFeatures`.
   * @defaultValue null
   */
  gamma?: number | null;
  /**
   * Degree of the `poly` kernel.
   * @defaultValue 3
   */
  degree?: number;
  /**
   * Independent term of the `poly` and `sigmoid` kernels.
   * @defaultValue 1
   */
  coef0?: number;
  /**
   * Eigen solver. Always solved exactly (dense) here; kept for API compatibility.
   * @defaultValue 'auto'
   */
  eigenSolver?: 'auto' | 'dense' | 'arpack' | 'randomized';
  /**
   * Drop components with a zero eigenvalue even when `nComponents` is set.
   * @defaultValue false
   */
  removeZeroEig?: boolean;
  /**
   * Fit the kernel PCA on a random subset of the training data (scores are
   * still computed for every training sample).
   * @defaultValue false
   */
  sampling?: boolean;
  /**
   * Size of the random subset when `sampling` is on: an integer count in
   * `[1, nSamples]`, or a non-integer fraction in `(0, 1)`.
   * @defaultValue 20
   */
  subsetSize?: number;
}

/**
 * Kernel Principal Component Analysis (KPCA) outlier detector.
 *
 * Samples are mapped to a kernel feature space; the outlier score is the
 * reconstruction error of a sample in that space, i.e. its squared distance to
 * the centred training data minus its squared projection on the leading kernel
 * principal components.
 *
 * Port of `pyod.models.kpca.KPCA` (scikit-learn `KernelPCA` with the dense
 * eigen solver). With `sampling: true` the subset is drawn with outlierjs's
 * own random generator, so it differs from NumPy's.
 *
 * Reference: Hoffmann, H. (2007), "Kernel PCA for novelty detection",
 * Pattern Recognition 40(3).
 *
 * @example
 * ```ts
 * const det = new KPCA({ kernel: 'rbf', nComponents: 10 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class KPCA extends BaseDetector {
  readonly nComponents: number | null;
  readonly nSelectedComponents: number | null;
  readonly kernel: KPCAKernel;
  readonly gamma: number | null;
  readonly degree: number;
  readonly coef0: number;
  readonly eigenSolver: 'auto' | 'dense' | 'arpack' | 'randomized';
  readonly removeZeroEig: boolean;
  readonly sampling: boolean;
  readonly subsetSize: number;
  readonly randomState?: number;

  /** Kernel coefficient actually used. */
  gammaFit = NaN;
  /** Number of leading components used for scoring. */
  nSelectedComponentsFit = 0;
  /** Training samples the kernel PCA was fitted on. */
  xFit: Matrix = [];
  /** Eigenvalues of the centred kernel matrix, descending. */
  eigenvalues: Vector = [];
  /** Eigenvectors of the centred kernel matrix; `eigenvectors[k]` pairs with `eigenvalues[k]`. */
  eigenvectors: Matrix = [];
  /** Column means of the training kernel matrix. */
  kFitRows: Vector = [];
  /** Grand mean of the training kernel matrix. */
  kFitAll = NaN;

  constructor({
    nComponents = null,
    nSelectedComponents = null,
    kernel = 'rbf',
    gamma = null,
    degree = 3,
    coef0 = 1,
    eigenSolver = 'auto',
    removeZeroEig = false,
    sampling = false,
    subsetSize = 20,
    randomState,
    ...rest
  }: KPCAOptions = {}) {
    super(rest);
    if (!['linear', 'poly', 'rbf', 'sigmoid', 'cosine'].includes(kernel)) {
      throw new RangeError(`Unknown kernel '${String(kernel)}'.`);
    }
    if (!['auto', 'dense', 'arpack', 'randomized'].includes(eigenSolver)) {
      throw new RangeError(`Unknown eigenSolver '${String(eigenSolver)}'.`);
    }
    if (nComponents !== null && (!Number.isInteger(nComponents) || nComponents < 1)) {
      throw new RangeError(`nComponents should be an integer >= 1, got ${nComponents}.`);
    }
    if (
      nSelectedComponents !== null &&
      (!Number.isInteger(nSelectedComponents) || nSelectedComponents < 1)
    ) {
      throw new RangeError(
        `nSelectedComponents should be an integer >= 1, got ${nSelectedComponents}.`,
      );
    }
    if (gamma !== null) checkParameter(gamma, 'gamma', 0, Infinity, { includeLo: false });
    if (!Number.isInteger(degree) || degree < 0) {
      throw new RangeError(`degree must be a non-negative integer, got ${degree}.`);
    }
    if (!(subsetSize > 0) || (!Number.isInteger(subsetSize) && subsetSize >= 1)) {
      throw new RangeError(
        `subsetSize must be a positive integer or a fraction in (0, 1), got ${subsetSize}.`,
      );
    }
    this.nComponents = nComponents;
    this.nSelectedComponents = nSelectedComponents;
    this.kernel = kernel;
    this.gamma = gamma;
    this.degree = degree;
    this.coef0 = coef0;
    this.eigenSolver = eigenSolver;
    this.removeZeroEig = removeZeroEig;
    this.sampling = sampling;
    this.subsetSize = subsetSize;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    let Xfit = X;
    if (this.sampling) {
      let size: number;
      if (Number.isInteger(this.subsetSize)) {
        if (this.subsetSize > n) {
          throw new RangeError(
            `subsetSize=${this.subsetSize} must be between 0 and nSamples=${n}.`,
          );
        }
        size = this.subsetSize;
      } else {
        size = Math.floor(this.subsetSize * n);
      }
      const rng = checkRandomState(this.randomState);
      Xfit = rng.choice(n, size, false).map((i) => X[i]);
    }
    const m = Xfit.length;
    const nComp = this.nComponents === null ? m : Math.min(m, this.nComponents);
    this.nSelectedComponentsFit = this.nSelectedComponents ?? nComp;
    checkParameter(this.nSelectedComponentsFit, 'nSelectedComponents', 1, nComp);

    this.gammaFit = this.gamma ?? 1 / X[0].length;
    this.xFit = Xfit;
    const K = this.kernelMatrix(Xfit, Xfit, true);
    // KernelCenterer
    const rows = new Array<number>(m).fill(0);
    for (let i = 0; i < m; i++) for (let j = 0; j < m; j++) rows[j] += K[i][j];
    for (let j = 0; j < m; j++) rows[j] /= m;
    let all = 0;
    for (const r of rows) all += r;
    all /= m;
    this.kFitRows = rows;
    this.kFitAll = all;
    const Kc: Matrix = K.map((r) => {
      let rm = 0;
      for (const v of r) rm += v;
      rm /= m;
      return r.map((v, j) => v - rows[j] - rm + all);
    });

    const { values, vectors } = eigh(Kc);
    // top nComp eigenpairs, then _check_psd_eigenvalues
    let lambdas = values.slice(m - nComp);
    let vecs: Matrix = [];
    for (let k = m - nComp; k < m; k++) vecs.push(vectors.map((row) => row[k]));
    lambdas = checkPsdEigenvalues(lambdas);
    const order = lambdas.map((_, i) => i).sort((a, b) => lambdas[b] - lambdas[a] || b - a);
    lambdas = order.map((i) => lambdas[i]);
    vecs = order.map((i) => vecs[i]);
    if (this.removeZeroEig || this.nComponents === null) {
      vecs = vecs.filter((_, k) => lambdas[k] > 0);
      lambdas = lambdas.filter((l) => l > 0);
    }
    this.eigenvalues = lambdas;
    this.eigenvectors = vecs;

    let proj: Matrix;
    let gramRows: Vector;
    if (this.sampling) {
      proj = this.transform(X);
      gramRows = this.kernelMatrix(X, Xfit, false).map((r) => r.reduce((a, b) => a + b, 0) / m);
    } else {
      // fit_transform shortcut: eigenvectors * sqrt(eigenvalues)
      proj = Array.from({ length: m }, (_, i) => vecs.map((v, k) => v[i] * Math.sqrt(lambdas[k])));
      gramRows = rows;
    }
    return X.map((x, i) => {
      let s = this.selfKernel(x) - 2 * gramRows[i] + all;
      const p = proj[i];
      const q = Math.min(this.nSelectedComponentsFit, p.length);
      for (let k = 0; k < q; k++) s -= p[k] * p[k];
      return s;
    });
  }

  protected _decisionFunction(X: Matrix): Vector {
    const m = this.xFit.length;
    const K = this.kernelMatrix(X, this.xFit, false);
    const proj = this.transformKernel(K);
    return X.map((x, i) => {
      let rm = 0;
      for (const v of K[i]) rm += v;
      let s = this.selfKernel(x) - 2 * (rm / m) + this.kFitAll;
      const p = proj[i];
      const q = Math.min(this.nSelectedComponentsFit, p.length);
      for (let k = 0; k < q; k++) s -= p[k] * p[k];
      return s;
    });
  }

  /** Projection of `X` on the kernel principal components (`KernelPCA.transform`). */
  transform(X: Matrix): Matrix {
    return this.transformKernel(this.kernelMatrix(X, this.xFit, false));
  }

  private transformKernel(K: Matrix): Matrix {
    const m = this.xFit.length;
    const rows = this.kFitRows;
    const all = this.kFitAll;
    const lambdas = this.eigenvalues;
    const vecs = this.eigenvectors;
    return K.map((r) => {
      let rm = 0;
      for (const v of r) rm += v;
      rm /= m;
      const kc = r.map((v, j) => v - rows[j] - rm + all);
      return vecs.map((v, k) => {
        if (lambdas[k] === 0) return 0;
        let s = 0;
        for (let j = 0; j < m; j++) s += kc[j] * v[j];
        return s / Math.sqrt(lambdas[k]);
      });
    });
  }

  private selfKernel(x: Vector): number {
    return this.kernelMatrix([x], [x], true)[0][0];
  }

  /** `sklearn.metrics.pairwise_kernels(A, B, metric=kernel)`. */
  private kernelMatrix(A: Matrix, B: Matrix, same: boolean): Matrix {
    const d = A[0].length;
    const g = this.gammaFit;
    const dotAB = (a: Vector, b: Vector): number => {
      let s = 0;
      for (let j = 0; j < d; j++) s += a[j] * b[j];
      return s;
    };
    switch (this.kernel) {
      case 'linear':
        return A.map((a) => B.map((b) => dotAB(a, b)));
      case 'poly':
        return A.map((a) => B.map((b) => (g * dotAB(a, b) + this.coef0) ** this.degree));
      case 'sigmoid':
        return A.map((a) => B.map((b) => Math.tanh(g * dotAB(a, b) + this.coef0)));
      case 'cosine': {
        const norm = (r: Vector): Vector => {
          const s = Math.sqrt(dotAB(r, r));
          return s === 0 ? r : r.map((v) => v / s);
        };
        const An = A.map(norm);
        const Bn = same ? An : B.map(norm);
        return An.map((a) => Bn.map((b) => dotAB(a, b)));
      }
      case 'rbf':
      default: {
        const aa = A.map((a) => dotAB(a, a));
        const bb = same ? aa : B.map((b) => dotAB(b, b));
        return A.map((a, i) =>
          B.map((b, j) => {
            if (same && i === j) return 1;
            const d2 = Math.max(-2 * dotAB(a, b) + aa[i] + bb[j], 0);
            return Math.exp(-g * d2);
          }),
        );
      }
    }
  }
}

/** `sklearn.utils.validation._check_psd_eigenvalues` (float64). */
function checkPsdEigenvalues(lambdas: Vector): Vector {
  const out = lambdas.slice();
  const maxEig = Math.max(...out);
  if (maxEig < 0) {
    throw new RangeError(
      `All eigenvalues are negative (maximum is ${maxEig}); the kernel matrix is not PSD.`,
    );
  }
  const minEig = Math.min(...out);
  if (minEig < -1e-5 * maxEig && minEig < -1e-10) {
    throw new RangeError(
      `There are significant negative eigenvalues (${-minEig / maxEig} of the maximum positive); the kernel matrix is not PSD.`,
    );
  }
  for (let i = 0; i < out.length; i++) {
    if (out[i] < 0) out[i] = 0;
    if (out[i] > 0 && out[i] < 1e-12 * maxEig) out[i] = 0;
  }
  return out;
}
