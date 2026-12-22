import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import {
  solveOneClass,
  svmDecisionFunction,
  type SVMKernel,
  type SVMKernelParams,
} from '../utils/svm';
import { checkParameter } from '../utils/validation';

export interface OCSVMOptions extends DetectorOptions {
  /**
   * Kernel: `'linear'`, `'poly'`, `'rbf'` or `'sigmoid'`.
   * @defaultValue 'rbf'
   */
  kernel?: SVMKernel;
  /**
   * Degree of the `poly` kernel.
   * @defaultValue 3
   */
  degree?: number;
  /**
   * Kernel coefficient for `rbf`, `poly` and `sigmoid`: `'auto'` (`1 / nFeatures`),
   * `'scale'` (`1 / (nFeatures * X.var())`) or a non-negative number.
   * @defaultValue 'auto'
   */
  gamma?: 'auto' | 'scale' | number;
  /**
   * Independent term of the `poly` and `sigmoid` kernels.
   * @defaultValue 0
   */
  coef0?: number;
  /**
   * Tolerance of the stopping criterion.
   * @defaultValue 1e-3
   */
  tol?: number;
  /**
   * Upper bound on the fraction of training errors and lower bound on the
   * fraction of support vectors, in `(0, 1]`.
   * @defaultValue 0.5
   */
  nu?: number;
  /**
   * Use the shrinking heuristic.
   * @defaultValue true
   */
  shrinking?: boolean;
  /**
   * Kernel cache size in MB.
   * @defaultValue 200
   */
  cacheSize?: number;
  /**
   * Hard limit on solver iterations, `-1` for none.
   * @defaultValue -1
   */
  maxIter?: number;
}

/**
 * One-Class Support Vector Machine (OCSVM) outlier detector.
 *
 * Learns a decision function `f(x) = sum_i alpha_i K(x_i, x) - rho` that
 * encloses most of the training data in kernel feature space; the outlier
 * score is `-f(x)`.
 *
 * Port of `pyod.models.ocsvm.OCSVM` (scikit-learn `OneClassSVM`), with a
 * faithful port of LIBSVM's SMO solver (WSS3 working-set selection,
 * shrinking, single-precision kernel cache) in `utils/svm`. Sample weights are
 * not exposed.
 *
 * Reference: Schölkopf, B., Platt, J.C., Shawe-Taylor, J., Smola, A.J. and
 * Williamson, R.C. (2001), "Estimating the support of a high-dimensional
 * distribution", Neural Computation 13(7).
 *
 * @example
 * ```ts
 * const det = new OCSVM({ nu: 0.1, gamma: 'scale' }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class OCSVM extends BaseDetector {
  readonly kernel: SVMKernel;
  readonly degree: number;
  readonly gamma: 'auto' | 'scale' | number;
  readonly coef0: number;
  readonly tol: number;
  readonly nu: number;
  readonly shrinking: boolean;
  readonly cacheSize: number;
  readonly maxIter: number;

  /** Kernel coefficient actually used. */
  gammaFit = NaN;
  /** Indices of the support vectors in the training data. */
  support: Vector = [];
  /** Support vectors. */
  supportVectors: Matrix = [];
  /** Dual coefficients of the support vectors. */
  dualCoef: Vector = [];
  /** Intercept of the decision function (`-rho`). */
  intercept = NaN;
  /** Weights in feature space (only for the linear kernel). */
  coef: Vector | null = null;
  /** Number of solver iterations. */
  nIter = 0;

  constructor({
    kernel = 'rbf',
    degree = 3,
    gamma = 'auto',
    coef0 = 0,
    tol = 1e-3,
    nu = 0.5,
    shrinking = true,
    cacheSize = 200,
    maxIter = -1,
    ...rest
  }: OCSVMOptions = {}) {
    super(rest);
    if (!['linear', 'poly', 'rbf', 'sigmoid'].includes(kernel)) {
      throw new RangeError(`Unknown kernel '${String(kernel)}'.`);
    }
    if (!Number.isInteger(degree) || degree < 0) {
      throw new RangeError(`degree must be a non-negative integer, got ${degree}.`);
    }
    if (gamma !== 'auto' && gamma !== 'scale') {
      if (typeof gamma !== 'number')
        throw new TypeError(`gamma must be 'auto', 'scale' or a number.`);
      checkParameter(gamma, 'gamma', 0, Infinity);
    }
    checkParameter(tol, 'tol', 0, Infinity, { includeLo: false });
    checkParameter(nu, 'nu', 0, 1, { includeLo: false });
    checkParameter(cacheSize, 'cacheSize', 0, Infinity, { includeLo: false });
    if (!Number.isInteger(maxIter) || (maxIter < 1 && maxIter !== -1)) {
      throw new RangeError(`maxIter must be a positive integer or -1, got ${maxIter}.`);
    }
    this.kernel = kernel;
    this.degree = degree;
    this.gamma = gamma;
    this.coef0 = coef0;
    this.tol = tol;
    this.nu = nu;
    this.shrinking = shrinking;
    this.cacheSize = cacheSize;
    this.maxIter = maxIter;
  }

  private get params(): SVMKernelParams {
    return { kernel: this.kernel, degree: this.degree, gamma: this.gammaFit, coef0: this.coef0 };
  }

  protected _fit(X: Matrix): Vector {
    const d = X[0].length;
    if (this.gamma === 'scale') {
      let m = 0;
      let cnt = 0;
      for (const r of X) {
        for (const v of r) {
          m += v;
          cnt++;
        }
      }
      m /= cnt;
      let v2 = 0;
      for (const r of X) for (const v of r) v2 += (v - m) ** 2;
      const xVar = v2 / cnt;
      this.gammaFit = xVar !== 0 ? 1 / (d * xVar) : 1;
    } else if (this.gamma === 'auto') {
      this.gammaFit = 1 / d;
    } else {
      this.gammaFit = this.gamma;
    }
    const sol = solveOneClass(X, this.params, {
      nu: this.nu,
      tol: this.tol,
      shrinking: this.shrinking,
      maxIter: this.maxIter,
      cacheSize: this.cacheSize,
    });
    this.support = [];
    this.supportVectors = [];
    this.dualCoef = [];
    for (let i = 0; i < X.length; i++) {
      if (Math.abs(sol.alpha[i]) > 0) {
        this.support.push(i);
        this.supportVectors.push(X[i].slice());
        this.dualCoef.push(sol.alpha[i]);
      }
    }
    this.intercept = -sol.rho;
    this.nIter = sol.nIter;
    if (this.kernel === 'linear') {
      this.coef = new Array<number>(d).fill(0);
      this.supportVectors.forEach((sv, k) => {
        for (let j = 0; j < d; j++) this.coef![j] += this.dualCoef[k] * sv[j];
      });
    } else {
      this.coef = null;
    }
    return this._decisionFunction(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return svmDecisionFunction(
      X,
      this.supportVectors,
      this.dualCoef,
      -this.intercept,
      this.params,
    ).map((v) => -v);
  }
}
