import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, MatrixLike, RandomOptions, Vector } from '../core/types';
import { checkRandomState, type RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';

/** Covariance parametrisation of {@link GMM}. */
export type GMMCovarianceType = 'full' | 'tied' | 'diag' | 'spherical';

/** How {@link GMM} initialises the responsibilities. */
export type GMMInitParams = 'kmeans' | 'k-means++' | 'random' | 'random_from_data';

/**
 * Per-component covariance-like parameters. Shape depends on the covariance type:
 * `full` `[k][d][d]`, `tied` `[d][d]`, `diag` `[k][d]`, `spherical` `[k]`.
 */
export type GMMCovariances = number[][][] | number[][] | number[];

export interface GMMOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of mixture components.
   * @defaultValue 1
   */
  nComponents?: number;
  /**
   * Covariance parametrisation: one full matrix per component (`full`), one
   * shared full matrix (`tied`), diagonal matrices (`diag`) or a single
   * variance per component (`spherical`).
   * @defaultValue 'full'
   */
  covarianceType?: GMMCovarianceType;
  /**
   * EM stops when the change of the lower bound (mean log-likelihood) is below this.
   * @defaultValue 1e-3
   */
  tol?: number;
  /**
   * Non-negative regularisation added to the diagonal of covariances.
   * @defaultValue 1e-6
   */
  regCovar?: number;
  /**
   * Maximum number of EM iterations per initialisation.
   * @defaultValue 100
   */
  maxIter?: number;
  /**
   * Number of initialisations; the best (highest lower bound) is kept.
   * @defaultValue 1
   */
  nInit?: number;
  /**
   * Initialisation of the responsibilities. `kmeans` runs a local k-means
   * (k-means++ seeding, Lloyd iterations); `k-means++` uses the seeds only;
   * `random` draws random responsibilities; `random_from_data` picks random samples.
   * @defaultValue 'kmeans'
   */
  initParams?: GMMInitParams;
  /** Initial mixture weights, length `nComponents`. @defaultValue undefined */
  weightsInit?: ArrayLike<number>;
  /** Initial means, shape `[nComponents, nFeatures]`. @defaultValue undefined */
  meansInit?: MatrixLike;
  /**
   * Initial precisions (inverse covariances), shaped like {@link GMMCovariances}.
   * @defaultValue undefined
   */
  precisionsInit?: GMMCovariances;
  /**
   * Reuse the previous solution as initialisation when `fit` is called again
   * (`nInit` is then ignored).
   * @defaultValue false
   */
  warmStart?: boolean;
}

/**
 * Gaussian Mixture Model (GMM) outlier detector.
 *
 * A Gaussian mixture is fitted with the EM algorithm; the outlier score is the
 * negative log-likelihood of a sample under the mixture.
 *
 * Port of `pyod.models.gmm.GMM`, including scikit-learn's `GaussianMixture`
 * EM (all four covariance types, `regCovar`, `nInit`, user-supplied
 * initial parameters, warm start). Random initialisations use outlierjs's own
 * generator, and the `kmeans` initialisation is a compact local k-means
 * (greedy k-means++ seeding + Lloyd iterations, `maxIter` 300, `tol` 1e-4 like
 * scikit-learn's `KMeans`), so with `nComponents > 1` results match PyOD only
 * statistically. With `nComponents = 1`, or with all of `weightsInit`,
 * `meansInit` and `precisionsInit` given, fitting is deterministic and matches PyOD.
 *
 * Reference: Aggarwal, C.C. (2015), "Outlier analysis", Chapter 2, Springer.
 *
 * @example
 * ```ts
 * const det = new GMM({ nComponents: 3, randomState: 42 }).fit(Xtrain);
 * det.decisionFunction(Xtest); // negative log-likelihood
 * ```
 */
export class GMM extends BaseDetector {
  readonly nComponents: number;
  readonly covarianceType: GMMCovarianceType;
  readonly tol: number;
  readonly regCovar: number;
  readonly maxIter: number;
  readonly nInit: number;
  readonly initParams: GMMInitParams;
  readonly weightsInit?: Vector;
  readonly meansInit?: Matrix;
  readonly precisionsInit?: GMMCovariances;
  readonly warmStart: boolean;
  readonly randomState?: number;

  /** Mixture weights. */
  weights: Vector = [];
  /** Component means, `[nComponents, nFeatures]`. */
  means: Matrix = [];
  /** Component covariances (see {@link GMMCovariances}). */
  covariances: GMMCovariances = [];
  /** Component precisions (inverse covariances). */
  precisions: GMMCovariances = [];
  /** Cholesky factors of the precisions. */
  precisionsCholesky: GMMCovariances = [];
  /** Whether the best initialisation converged. */
  converged = false;
  /** EM iterations of the best initialisation. */
  nIter = 0;
  /** Lower bound (mean log-likelihood) of the best fit. */
  lowerBound = -Infinity;
  /** Lower bound after each EM iteration of the best fit. */
  lowerBounds: Vector = [];

  private hasFit = false;

  constructor({
    nComponents = 1,
    covarianceType = 'full',
    tol = 1e-3,
    regCovar = 1e-6,
    maxIter = 100,
    nInit = 1,
    initParams = 'kmeans',
    weightsInit,
    meansInit,
    precisionsInit,
    warmStart = false,
    randomState,
    ...rest
  }: GMMOptions = {}) {
    super(rest);
    if (!Number.isInteger(nComponents) || nComponents < 1) {
      throw new RangeError(`nComponents must be an integer >= 1, got ${nComponents}.`);
    }
    if (!['full', 'tied', 'diag', 'spherical'].includes(covarianceType)) {
      throw new RangeError(`Unknown covarianceType '${String(covarianceType)}'.`);
    }
    checkParameter(tol, 'tol', 0, Infinity);
    checkParameter(regCovar, 'regCovar', 0, Infinity);
    if (!Number.isInteger(maxIter) || maxIter < 0) {
      throw new RangeError(`maxIter must be an integer >= 0, got ${maxIter}.`);
    }
    if (!Number.isInteger(nInit) || nInit < 1) {
      throw new RangeError(`nInit must be an integer >= 1, got ${nInit}.`);
    }
    if (!['kmeans', 'k-means++', 'random', 'random_from_data'].includes(initParams)) {
      throw new RangeError(`Unknown initParams '${String(initParams)}'.`);
    }
    if (weightsInit !== undefined) {
      const w = Array.from(weightsInit);
      if (w.length !== nComponents) {
        throw new RangeError(`weightsInit must have length ${nComponents}, got ${w.length}.`);
      }
      if (w.some((v) => v < 0 || v > 1)) {
        throw new RangeError('weightsInit values must be in [0, 1].');
      }
      if (Math.abs(1 - w.reduce((a, b) => a + b, 0)) > 1e-8) {
        throw new RangeError('weightsInit must sum to 1.');
      }
      this.weightsInit = w;
    }
    if (meansInit !== undefined) {
      if (meansInit.length !== nComponents) {
        throw new RangeError(`meansInit must have ${nComponents} rows, got ${meansInit.length}.`);
      }
      this.meansInit = Array.from(meansInit, (r) => Array.from(r));
    }
    if (precisionsInit !== undefined) this.precisionsInit = deepCopy(precisionsInit);
    this.nComponents = nComponents;
    this.covarianceType = covarianceType;
    this.tol = tol;
    this.regCovar = regCovar;
    this.maxIter = maxIter;
    this.nInit = nInit;
    this.initParams = initParams;
    this.warmStart = warmStart;
    this.randomState = randomState;
  }

  /** Log-likelihood of each sample under the fitted mixture (`GaussianMixture.score_samples`). */
  scoreSamples(X: MatrixLike): Vector {
    this.checkFitted();
    const Xc = Array.from(X, (r) => Array.from(r));
    return this.estimateWeightedLogProb(Xc).map(logsumexp);
  }

  /** Index of the most likely component for each sample. */
  predictComponent(X: MatrixLike): Vector {
    this.checkFitted();
    const Xc = Array.from(X, (r) => Array.from(r));
    return this.estimateWeightedLogProb(Xc).map((r) => r.indexOf(Math.max(...r)));
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    if (n < 2) throw new RangeError(`GMM needs at least 2 samples, got ${n}.`);
    if (n < this.nComponents) {
      throw new RangeError(
        `Expected nSamples >= nComponents but got nComponents = ${this.nComponents}, nSamples = ${n}.`,
      );
    }
    this.checkInitShapes(d);
    const doInit = !(this.warmStart && this.hasFit);
    const nInit = doInit ? this.nInit : 1;
    let maxLowerBound = -Infinity;
    let best: Params | null = null;
    let bestNIter = 0;
    let bestLowerBounds: Vector = [];
    this.converged = false;
    const rng = checkRandomState(this.randomState);

    for (let init = 0; init < nInit; init++) {
      if (doInit) this.initializeParameters(X, rng);
      let lowerBound = doInit ? -Infinity : this.lowerBound;
      const current: Vector = [];
      if (this.maxIter === 0) {
        best = this.getParameters();
        bestNIter = 0;
      } else {
        let converged = false;
        let nIter: number;
        for (nIter = 1; nIter <= this.maxIter; nIter++) {
          const prev = lowerBound;
          const [logProbNorm, logResp] = this.eStep(X);
          this.mStep(X, logResp);
          lowerBound = logProbNorm;
          current.push(lowerBound);
          if (Math.abs(lowerBound - prev) < this.tol) {
            converged = true;
            break;
          }
        }
        if (nIter > this.maxIter) nIter = this.maxIter;
        if (lowerBound > maxLowerBound || maxLowerBound === -Infinity) {
          maxLowerBound = lowerBound;
          best = this.getParameters();
          bestNIter = nIter;
          bestLowerBounds = current;
          this.converged = converged;
        }
      }
    }
    this.setParameters(best ?? this.getParameters());
    this.nIter = bestNIter;
    this.lowerBound = maxLowerBound;
    this.lowerBounds = bestLowerBounds;
    this.hasFit = true;
    return this.estimateWeightedLogProb(X).map((r) => -logsumexp(r));
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.estimateWeightedLogProb(X).map((r) => -logsumexp(r));
  }

  // ---------------------------------------------------------------- internals

  private checkInitShapes(d: number): void {
    if (this.meansInit && this.meansInit.some((r) => r.length !== d)) {
      throw new RangeError(`meansInit rows must have ${d} features.`);
    }
    if (this.precisionsInit) {
      const k = this.nComponents;
      const P = this.precisionsInit;
      const t = this.covarianceType;
      const ok =
        t === 'full'
          ? P.length === k &&
            (P as number[][][]).every((m) => m.length === d && m.every((r) => r.length === d))
          : t === 'tied'
            ? P.length === d && (P as number[][]).every((r) => r.length === d)
            : t === 'diag'
              ? P.length === k && (P as number[][]).every((r) => r.length === d)
              : P.length === k && (P as number[]).every((v) => typeof v === 'number');
      if (!ok)
        throw new RangeError(`precisionsInit has the wrong shape for covarianceType '${t}'.`);
      if (t === 'diag' || t === 'spherical') {
        if ((P as (number | number[])[]).flat().some((v) => v <= 0)) {
          throw new RangeError(`'${t} precision' should be positive.`);
        }
      }
    }
  }

  private initializeParameters(X: Matrix, rng: RandomState): void {
    const n = X.length;
    const k = this.nComponents;
    if (this.weightsInit && this.meansInit && this.precisionsInit) {
      this.initialize(X, null);
      return;
    }
    let resp: Matrix;
    if (this.initParams === 'kmeans') {
      const labels = kmeansLabels(X, k, rng);
      resp = labels.map((l) => {
        const r = new Array<number>(k).fill(0);
        r[l] = 1;
        return r;
      });
    } else if (this.initParams === 'random') {
      resp = Array.from({ length: n }, () => {
        const r = Array.from({ length: k }, () => rng.random());
        const s = r.reduce((a, b) => a + b, 0);
        return r.map((v) => v / s);
      });
    } else {
      resp = Array.from({ length: n }, () => new Array<number>(k).fill(0));
      const idx =
        this.initParams === 'random_from_data'
          ? rng.choice(n, k, false)
          : kmeansPlusPlus(X, k, rng);
      idx.forEach((i, col) => (resp[i][col] = 1));
    }
    this.initialize(X, resp);
  }

  private initialize(X: Matrix, resp: Matrix | null): void {
    const n = X.length;
    if (resp) {
      const { nk, means, covariances } = this.estimateGaussianParameters(X, resp);
      this.weights = this.weightsInit ? this.weightsInit.slice() : nk.map((v) => v / n);
      this.means = this.meansInit ? this.meansInit.map((r) => r.slice()) : means;
      if (!this.precisionsInit) {
        this.covariances = covariances;
        this.precisionsCholesky = this.computePrecisionCholesky(covariances);
        return;
      }
    } else {
      this.weights = this.weightsInit!.slice();
      this.means = this.meansInit!.map((r) => r.slice());
    }
    this.precisionsCholesky = this.precisionCholeskyFromPrecisions(this.precisionsInit!);
  }

  private eStep(X: Matrix): [number, Matrix] {
    const wlp = this.estimateWeightedLogProb(X);
    let total = 0;
    const logResp = wlp.map((r) => {
      const norm = logsumexp(r);
      total += norm;
      return r.map((v) => v - norm);
    });
    return [total / X.length, logResp];
  }

  private mStep(X: Matrix, logResp: Matrix): void {
    const resp = logResp.map((r) => r.map(Math.exp));
    const { nk, means, covariances } = this.estimateGaussianParameters(X, resp);
    const s = nk.reduce((a, b) => a + b, 0);
    this.weights = nk.map((v) => v / s);
    this.means = means;
    this.covariances = covariances;
    this.precisionsCholesky = this.computePrecisionCholesky(covariances);
  }

  /** `_estimate_gaussian_parameters`. */
  private estimateGaussianParameters(
    X: Matrix,
    resp: Matrix,
  ): { nk: Vector; means: Matrix; covariances: GMMCovariances } {
    const n = X.length;
    const d = X[0].length;
    const K = this.nComponents;
    const reg = this.regCovar;
    const nk = new Array<number>(K).fill(0);
    for (let i = 0; i < n; i++) for (let k = 0; k < K; k++) nk[k] += resp[i][k];
    for (let k = 0; k < K; k++) nk[k] += 10 * Number.EPSILON;
    const means: Matrix = Array.from({ length: K }, () => new Array<number>(d).fill(0));
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < K; k++) {
        const r = resp[i][k];
        if (r === 0) continue;
        for (let j = 0; j < d; j++) means[k][j] += r * X[i][j];
      }
    }
    for (let k = 0; k < K; k++) for (let j = 0; j < d; j++) means[k][j] /= nk[k];

    let covariances: GMMCovariances;
    switch (this.covarianceType) {
      case 'full': {
        const covs: number[][][] = [];
        for (let k = 0; k < K; k++) {
          const C: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
          const mu = means[k];
          const diff = new Array<number>(d);
          for (let i = 0; i < n; i++) {
            const r = resp[i][k];
            for (let j = 0; j < d; j++) diff[j] = X[i][j] - mu[j];
            for (let a = 0; a < d; a++) {
              const ra = r * diff[a];
              for (let b = 0; b < d; b++) C[a][b] += ra * diff[b];
            }
          }
          for (let a = 0; a < d; a++) {
            for (let b = 0; b < d; b++) C[a][b] /= nk[k];
            C[a][a] += reg;
          }
          covs.push(C);
        }
        covariances = covs;
        break;
      }
      case 'tied': {
        const C: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
        for (let i = 0; i < n; i++) {
          for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) C[a][b] += X[i][a] * X[i][b];
        }
        let total = 0;
        for (let k = 0; k < K; k++) total += nk[k];
        for (let a = 0; a < d; a++) {
          for (let b = 0; b < d; b++) {
            let m2 = 0;
            for (let k = 0; k < K; k++) m2 += nk[k] * means[k][a] * means[k][b];
            C[a][b] = (C[a][b] - m2) / total;
          }
          C[a][a] += reg;
        }
        covariances = C;
        break;
      }
      case 'diag':
      case 'spherical': {
        const D: Matrix = Array.from({ length: K }, () => new Array<number>(d).fill(0));
        for (let i = 0; i < n; i++) {
          for (let k = 0; k < K; k++) {
            const r = resp[i][k];
            for (let j = 0; j < d; j++) D[k][j] += r * X[i][j] * X[i][j];
          }
        }
        for (let k = 0; k < K; k++) {
          for (let j = 0; j < d; j++) D[k][j] = D[k][j] / nk[k] - means[k][j] ** 2 + reg;
        }
        covariances =
          this.covarianceType === 'diag' ? D : D.map((r) => r.reduce((a, b) => a + b, 0) / d);
        break;
      }
    }
    return { nk, means, covariances };
  }

  /** `_compute_precision_cholesky`: inverse of the lower Cholesky factor, transposed. */
  private computePrecisionCholesky(cov: GMMCovariances): GMMCovariances {
    const msg =
      'Fitting the mixture model failed because some components have ill-defined empirical ' +
      'covariance (for instance caused by singleton or collapsed samples). Try to decrease the ' +
      'number of components, increase regCovar, or scale the input data.';
    const fromCov = (C: Matrix): Matrix => {
      const L = cholesky(C);
      if (!L) throw new RangeError(msg);
      return transpose(invLower(L));
    };
    switch (this.covarianceType) {
      case 'full':
        return (cov as number[][][]).map(fromCov);
      case 'tied':
        return fromCov(cov as Matrix);
      case 'diag':
        return (cov as Matrix).map((r) =>
          r.map((v) => {
            if (v <= 0) throw new RangeError(msg);
            return 1 / Math.sqrt(v);
          }),
        );
      default:
        return (cov as Vector).map((v) => {
          if (v <= 0) throw new RangeError(msg);
          return 1 / Math.sqrt(v);
        });
    }
  }

  /** `_compute_precision_cholesky_from_precisions`. */
  private precisionCholeskyFromPrecisions(P: GMMCovariances): GMMCovariances {
    const fromPrec = (M: Matrix): Matrix => {
      const L = cholesky(flipudlr(M));
      if (!L) throw new RangeError("'precisions' should be symmetric, positive-definite.");
      return flipudlr(L);
    };
    switch (this.covarianceType) {
      case 'full':
        return (P as number[][][]).map(fromPrec);
      case 'tied':
        return fromPrec(P as Matrix);
      case 'diag':
        return (P as Matrix).map((r) => r.map(Math.sqrt));
      default:
        return (P as Vector).map(Math.sqrt);
    }
  }

  /** `_estimate_log_gaussian_prob` + `log(weights)`, shape `[n, K]`. */
  private estimateWeightedLogProb(X: Matrix): Matrix {
    const n = X.length;
    const d = X[0].length;
    const K = this.nComponents;
    const means = this.means;
    const pc = this.precisionsCholesky;
    const out: Matrix = Array.from({ length: n }, () => new Array<number>(K));
    const logW = this.weights.map(Math.log);
    const c = d * Math.log(2 * Math.PI);
    const y = new Array<number>(d);
    switch (this.covarianceType) {
      case 'full':
      case 'tied': {
        for (let k = 0; k < K; k++) {
          const P = this.covarianceType === 'full' ? (pc as number[][][])[k] : (pc as Matrix);
          let logDet = 0;
          for (let j = 0; j < d; j++) logDet += Math.log(P[j][j]);
          const mu = means[k];
          // mu @ P
          const muP = new Array<number>(d).fill(0);
          for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) muP[b] += mu[a] * P[a][b];
          for (let i = 0; i < n; i++) {
            const x = X[i];
            let s = 0;
            for (let b = 0; b < d; b++) {
              let t = 0;
              for (let a = 0; a < d; a++) t += x[a] * P[a][b];
              y[b] = t - muP[b];
              s += y[b] * y[b];
            }
            out[i][k] = -0.5 * (c + s) + logDet + logW[k];
          }
        }
        break;
      }
      case 'diag': {
        for (let k = 0; k < K; k++) {
          const pk = (pc as Matrix)[k];
          let logDet = 0;
          for (let j = 0; j < d; j++) logDet += Math.log(pk[j]);
          const prec = pk.map((v) => v * v);
          const mu = means[k];
          let m2 = 0;
          for (let j = 0; j < d; j++) m2 += mu[j] * mu[j] * prec[j];
          for (let i = 0; i < n; i++) {
            const x = X[i];
            let xm = 0;
            let x2 = 0;
            for (let j = 0; j < d; j++) {
              xm += x[j] * mu[j] * prec[j];
              x2 += x[j] * x[j] * prec[j];
            }
            out[i][k] = -0.5 * (c + (m2 - 2 * xm + x2)) + logDet + logW[k];
          }
        }
        break;
      }
      case 'spherical': {
        for (let k = 0; k < K; k++) {
          const pk = (pc as Vector)[k];
          const logDet = d * Math.log(pk);
          const prec = pk * pk;
          const mu = means[k];
          let m2 = 0;
          for (let j = 0; j < d; j++) m2 += mu[j] * mu[j];
          for (let i = 0; i < n; i++) {
            const x = X[i];
            let xm = 0;
            let x2 = 0;
            for (let j = 0; j < d; j++) {
              xm += x[j] * mu[j];
              x2 += x[j] * x[j];
            }
            out[i][k] = -0.5 * (c + (m2 * prec - 2 * (xm * prec) + x2 * prec)) + logDet + logW[k];
          }
        }
        break;
      }
    }
    return out;
  }

  private getParameters(): Params {
    return {
      weights: this.weights.slice(),
      means: this.means.map((r) => r.slice()),
      covariances: deepCopy(this.covariances),
      precisionsCholesky: deepCopy(this.precisionsCholesky),
    };
  }

  private setParameters(p: Params): void {
    this.weights = p.weights;
    this.means = p.means;
    this.covariances = p.covariances;
    this.precisionsCholesky = p.precisionsCholesky;
    const t = this.covarianceType;
    if (t === 'full') {
      this.precisions = (p.precisionsCholesky as number[][][]).map((P) => mulAAt(P));
    } else if (t === 'tied') {
      this.precisions = mulAAt(p.precisionsCholesky as Matrix);
    } else if (t === 'diag') {
      this.precisions = (p.precisionsCholesky as Matrix).map((r) => r.map((v) => v * v));
    } else {
      this.precisions = (p.precisionsCholesky as Vector).map((v) => v * v);
    }
  }
}

interface Params {
  weights: Vector;
  means: Matrix;
  covariances: GMMCovariances;
  precisionsCholesky: GMMCovariances;
}

function deepCopy<T>(v: T): T {
  return (Array.isArray(v) ? v.map((x: unknown) => deepCopy(x)) : v) as T;
}

function logsumexp(r: Vector): number {
  let m = -Infinity;
  for (const v of r) if (v > m) m = v;
  if (!Number.isFinite(m)) m = 0;
  let s = 0;
  for (const v of r) s += Math.exp(v - m);
  return Math.log(s) + m;
}

/**
 * Lower Cholesky factor reading only the lower triangle (LAPACK `potrf`
 * semantics), or `null` if the matrix is not positive definite.
 */
function cholesky(A: Matrix): Matrix | null {
  const d = A.length;
  const L: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  for (let j = 0; j < d; j++) {
    let s = A[j][j];
    for (let k = 0; k < j; k++) s -= L[j][k] * L[j][k];
    if (!(s > 0)) return null;
    const ljj = Math.sqrt(s);
    L[j][j] = ljj;
    for (let i = j + 1; i < d; i++) {
      let t = A[i][j];
      for (let k = 0; k < j; k++) t -= L[i][k] * L[j][k];
      L[i][j] = t / ljj;
    }
  }
  return L;
}

function transpose(A: Matrix): Matrix {
  return A[0].map((_, j) => A.map((r) => r[j]));
}

function mulAAt(A: Matrix): Matrix {
  const d = A.length;
  return Array.from({ length: d }, (_, i) =>
    Array.from({ length: d }, (_, j) => {
      let s = 0;
      for (let k = 0; k < A[0].length; k++) s += A[i][k] * A[j][k];
      return s;
    }),
  );
}

/** Inverse of a lower-triangular matrix (forward substitution on the identity). */
function invLower(L: Matrix): Matrix {
  const d = L.length;
  const inv: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  for (let c = 0; c < d; c++) {
    for (let i = c; i < d; i++) {
      let s = i === c ? 1 : 0;
      for (let k = c; k < i; k++) s -= L[i][k] * inv[k][c];
      inv[i][c] = s / L[i][i];
    }
  }
  return inv;
}

function flipudlr(A: Matrix): Matrix {
  return A.slice()
    .reverse()
    .map((r) => r.slice().reverse());
}

function sqDist(a: Vector, b: Vector): number {
  let s = 0;
  for (let j = 0; j < a.length; j++) {
    const t = a[j] - b[j];
    s += t * t;
  }
  return s;
}

/**
 * Greedy k-means++ seeding (as `sklearn.cluster.kmeans_plusplus`, with
 * `2 + floor(log(k))` local trials). Returns the indices of the chosen samples.
 */
function kmeansPlusPlus(X: Matrix, k: number, rng: RandomState): number[] {
  const n = X.length;
  const nTrials = 2 + Math.floor(Math.log(k));
  const first = rng.randint(n);
  const idx = [first];
  let closest = X.map((x) => sqDist(x, X[first]));
  let pot = closest.reduce((a, b) => a + b, 0);
  for (let c = 1; c < k; c++) {
    let bestPot = Infinity;
    let bestIdx = -1;
    let bestClosest: Vector = closest;
    for (let t = 0; t < nTrials; t++) {
      // sample proportionally to the current squared distances
      const r = rng.random() * pot;
      let acc = 0;
      let cand = n - 1;
      for (let i = 0; i < n; i++) {
        acc += closest[i];
        if (acc > r) {
          cand = i;
          break;
        }
      }
      const cl = closest.map((v, i) => Math.min(v, sqDist(X[i], X[cand])));
      const p = cl.reduce((a, b) => a + b, 0);
      if (p < bestPot) {
        bestPot = p;
        bestIdx = cand;
        bestClosest = cl;
      }
    }
    idx.push(bestIdx);
    closest = bestClosest;
    pot = bestPot;
  }
  return idx;
}

/** Minimal Lloyd k-means (single run, k-means++ seeding) returning sample labels. */
function kmeansLabels(X: Matrix, k: number, rng: RandomState, maxIter = 300, tol = 1e-4): number[] {
  const n = X.length;
  const d = X[0].length;
  if (k === 1) return new Array<number>(n).fill(0);
  // tolerance relative to the mean feature variance, like sklearn's KMeans
  let varSum = 0;
  for (let j = 0; j < d; j++) {
    let m = 0;
    for (let i = 0; i < n; i++) m += X[i][j];
    m /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (X[i][j] - m) ** 2;
    varSum += v / n;
  }
  const absTol = (varSum / d) * tol;
  let centers = kmeansPlusPlus(X, k, rng).map((i) => X[i].slice());
  let labels = new Array<number>(n).fill(-1);
  const assign = (): number[] =>
    X.map((x) => {
      let best = 0;
      let bd = Infinity;
      for (let c = 0; c < k; c++) {
        const dd = sqDist(x, centers[c]);
        if (dd < bd) {
          bd = dd;
          best = c;
        }
      }
      return best;
    });
  for (let it = 0; it < maxIter; it++) {
    const newLabels = assign();
    const sums: Matrix = Array.from({ length: k }, () => new Array<number>(d).fill(0));
    const counts = new Array<number>(k).fill(0);
    for (let i = 0; i < n; i++) {
      counts[newLabels[i]]++;
      for (let j = 0; j < d; j++) sums[newLabels[i]][j] += X[i][j];
    }
    const newCenters = sums.map((s, c) => (counts[c] ? s.map((v) => v / counts[c]) : centers[c]));
    let shift = 0;
    for (let c = 0; c < k; c++) shift += sqDist(newCenters[c], centers[c]);
    const same = newLabels.every((l, i) => l === labels[i]);
    centers = newCenters;
    labels = newLabels;
    if (same || shift <= absTol) break;
  }
  return assign();
}
