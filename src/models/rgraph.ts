import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { solve } from '../utils/linalg';
import { LinearRegression, sparseEncode, type SparseEncodeAlgorithm } from '../utils/linear-model';
import { StandardScaler } from '../utils/scaler';
import { checkParameter } from '../utils/validation';

export interface RGraphOptions extends DetectorOptions {
  /**
   * Number of random-walk transition steps averaged into the score.
   * @defaultValue 10
   */
  transitionSteps?: number;
  /**
   * Maximum number of non-zero coefficients kept per sample in the representation graph.
   * @defaultValue 10
   */
  nNonzero?: number;
  /**
   * Regularisation: `alpha = alpha0 / gamma` when `gammaNz`, else `1 / gamma`.
   * `gamma >= 1e4` switches to unregularised least squares.
   * @defaultValue 50
   */
  gamma?: number;
  /**
   * Scale the regularisation by the smallest `alpha0` giving an all-zero solution.
   * @defaultValue true
   */
  gammaNz?: boolean;
  /**
   * Lasso solver: LARS (`'lasso_lars'`) or coordinate descent (`'lasso_cd'`).
   * @defaultValue 'lasso_lars'
   */
  algorithm?: SparseEncodeAlgorithm;
  /**
   * Elastic-net mixing (1 = Lasso). The Lasso solvers only support `tau = 1`;
   * smaller values fall back to 1, as in PyOD.
   * @defaultValue 1
   */
  tau?: number;
  /**
   * Maximum iterations of the Lasso solver (used when `activeSupport` is off).
   * @defaultValue 1000
   */
  maxiterLasso?: number;
  /**
   * Standardise the features (statistics of the training data).
   * @defaultValue true
   */
  preprocessing?: boolean;
  /**
   * Test samples are scored in blocks of this size, each block appended to
   * the training data.
   * @defaultValue 10
   */
  blocksizeTestData?: number;
  /**
   * Initial support of the active-support solver: `'L2'` (ridge solution) or
   * `'knn'` (largest inner products).
   * @defaultValue 'L2'
   */
  supportInit?: 'L2' | 'knn';
  /**
   * Maximum iterations of the active-support solver.
   * @defaultValue 40
   */
  maxiter?: number;
  /**
   * Initial support size of the active-support solver.
   * @defaultValue 100
   */
  supportSize?: number;
  /**
   * Use the active-support elastic-net solver (You et al., 2016).
   * @defaultValue true
   */
  activeSupport?: boolean;
  /**
   * Fit an intercept in the least-squares fallback (`gamma >= 1e4`).
   * @defaultValue false
   */
  fitInterceptLR?: boolean;
}

/**
 * R-graph outlier detector.
 *
 * Every sample is expressed as a sparse (elastic-net / Lasso) combination of
 * the other samples, giving a directed representation graph. Inliers are
 * well represented and receive a lot of random-walk probability mass; the
 * outlier score is the negative average stationary mass over
 * `transitionSteps` steps of the walk.
 *
 * Port of `pyod.models.rgraph.RGraph`, including scikit-learn's
 * `sparse_encode` with LARS-Lasso (`lars_path`) or coordinate descent, and
 * the active-support elastic-net solver. Deviation: when the active-support
 * loop exhausts `maxiter` right after growing the support, the last solution
 * is mapped back to the support it was computed on (PyOD would mis-assign or fail).
 *
 * Reference: You, C., Robinson, D.P. and Vidal, R. (2017), "Provable
 * self-representation based outlier detection in a union of subspaces", CVPR.
 *
 * @example
 * ```ts
 * const det = new RGraph({ gamma: 50 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class RGraph extends BaseDetector {
  readonly transitionSteps: number;
  readonly nNonzero: number;
  readonly gamma: number;
  readonly gammaNz: boolean;
  readonly algorithm: SparseEncodeAlgorithm;
  readonly tau: number;
  readonly maxiterLasso: number;
  readonly preprocessing: boolean;
  readonly blocksizeTestData: number;
  readonly supportInit: 'L2' | 'knn';
  readonly maxiter: number;
  readonly supportSize: number;
  readonly activeSupport: boolean;
  readonly fitInterceptLR: boolean;

  /** Fitted scaler when `preprocessing` is on. */
  scaler: StandardScaler | null = null;
  /** Training data (raw). */
  xTrain: Matrix = [];
  /** Row-normalised transition matrix of the last scored graph. */
  transitionMatrix: Matrix = [];

  constructor({
    transitionSteps = 10,
    nNonzero = 10,
    gamma = 50,
    gammaNz = true,
    algorithm = 'lasso_lars',
    tau = 1,
    maxiterLasso = 1000,
    preprocessing = true,
    blocksizeTestData = 10,
    supportInit = 'L2',
    maxiter = 40,
    supportSize = 100,
    activeSupport = true,
    fitInterceptLR = false,
    ...rest
  }: RGraphOptions = {}) {
    super(rest);
    const posInt = (v: number, name: string): void => {
      if (!Number.isInteger(v) || v < 1) {
        throw new RangeError(`${name} must be a positive integer, got ${v}.`);
      }
    };
    posInt(transitionSteps, 'transitionSteps');
    posInt(nNonzero, 'nNonzero');
    posInt(maxiterLasso, 'maxiterLasso');
    posInt(blocksizeTestData, 'blocksizeTestData');
    posInt(maxiter, 'maxiter');
    posInt(supportSize, 'supportSize');
    checkParameter(gamma, 'gamma', 0, Infinity, { includeLo: false, includeHi: false });
    checkParameter(tau, 'tau', 0, 1);
    if (algorithm !== 'lasso_lars' && algorithm !== 'lasso_cd') {
      throw new RangeError(
        `algorithm must be 'lasso_lars' or 'lasso_cd', got '${String(algorithm)}'.`,
      );
    }
    if (supportInit !== 'L2' && supportInit !== 'knn') {
      throw new RangeError(`supportInit must be 'L2' or 'knn', got '${String(supportInit)}'.`);
    }
    this.transitionSteps = transitionSteps;
    this.nNonzero = nNonzero;
    this.gamma = gamma;
    this.gammaNz = gammaNz;
    this.algorithm = algorithm;
    this.tau = tau;
    this.maxiterLasso = maxiterLasso;
    this.preprocessing = preprocessing;
    this.blocksizeTestData = blocksizeTestData;
    this.supportInit = supportInit;
    this.maxiter = maxiter;
    this.supportSize = supportSize;
    this.activeSupport = activeSupport;
    this.fitInterceptLR = fitInterceptLR;
  }

  protected _fit(X: Matrix): Vector {
    this.scaler = this.preprocessing ? new StandardScaler().fit(X) : null;
    const Xn = this.scaler ? this.scaler.transform(X) : X.map((r) => r.slice());
    const scores = this.scoreGraph(Xn);
    this.xTrain = X.map((r) => r.slice());
    return scores;
  }

  protected _decisionFunction(X: Matrix): Vector {
    const bs = this.blocksizeTestData;
    const nBlocks = Math.floor(X.length / bs) + 1;
    const out: Vector = [];
    for (let b = 0; b < nBlocks; b++) {
      const block = X.slice(b * bs, (b + 1) * bs);
      if (block.length < 1) continue;
      const Xi = this.xTrain.concat(block);
      const Xn = this.scaler ? this.scaler.transform(Xi) : Xi.map((r) => r.slice());
      const s = this.scoreGraph(Xn);
      out.push(...s.slice(s.length - block.length));
    }
    return out;
  }

  /** `RGraph._decision_function`: graph, transition matrix, averaged random walk. */
  private scoreGraph(Xn: Matrix): Vector {
    const n = Xn.length;
    const A = this.subspaceClustering(Xn);
    const T: Matrix = A.map((row) => {
      let s = 0;
      for (const [, v] of row) s += Math.abs(v);
      const dense = new Array<number>(n).fill(0);
      if (s > 0) for (const [j, v] of row) dense[j] = Math.abs(v) / s;
      return dense;
    });
    this.transitionMatrix = T;
    let pi = new Array<number>(n).fill(1 / n);
    const piBar = new Array<number>(n).fill(0);
    for (let step = 0; step < this.transitionSteps; step++) {
      const next = new Array<number>(n).fill(0);
      for (let i = 0; i < n; i++) {
        const pii = pi[i];
        if (pii === 0) continue;
        for (const [j] of A[i]) next[j] += pii * T[i][j];
      }
      pi = next;
      for (let j = 0; j < n; j++) piBar[j] += pi[j];
    }
    return piBar.map((v) => -(v / this.transitionSteps));
  }

  /**
   * `elastic_net_subspace_clustering`: sparse self-representation of every
   * row. Returns, for each row, its kept `[column, coefficient]` pairs.
   */
  private subspaceClustering(X: Matrix): [number, number][][] {
    const n = X.length;
    const d = X[0].length;
    const tau = this.tau < 1 - 1e-10 ? 1 : this.tau;
    const rows: [number, number][][] = [];
    for (let i = 0; i < n; i++) {
      const y = X[i].slice();
      X[i] = new Array<number>(d).fill(0);
      let alpha: number;
      if (this.gammaNz) {
        let mx = -Infinity;
        for (let k = 0; k < n; k++) {
          if (k === i) continue;
          let s = 0;
          for (let j = 0; j < d; j++) s += X[k][j] * y[j];
          if (Math.abs(s) > mx) mx = Math.abs(s);
        }
        alpha = mx / tau / this.gamma;
      } else {
        alpha = 1 / this.gamma;
      }
      if (this.gamma >= 1e4) alpha = 0;
      let c: Vector;
      if (alpha === 0) {
        const Xt = Array.from({ length: d }, (_, j) => X.map((r) => r[j]));
        c = new LinearRegression(this.fitInterceptLR).fit(Xt, y).coef;
      } else if (this.activeSupport) {
        c = this.activeSupportElasticNet(X, y, alpha, tau);
      } else {
        c = sparseEncode(y, X, this.algorithm, alpha, this.maxiterLasso);
      }
      let index: number[] = [];
      for (let k = 0; k < n; k++) if (c[k] !== 0) index.push(k);
      if (index.length > this.nNonzero) {
        index = index
          .map((k) => k)
          .sort((a, b) => Math.abs(c[b]) - Math.abs(c[a]) || a - b)
          .slice(0, this.nNonzero);
      }
      rows.push(index.map((k) => [k, c[k]]));
      X[i] = y;
    }
    return rows;
  }

  /** `active_support_elastic_net` (You et al., 2016), with `maxiter_lasso` left at 1000 as in PyOD. */
  private activeSupportElasticNet(X: Matrix, y: Vector, alpha: number, tau: number): Vector {
    const n = X.length;
    const d = y.length;
    let supportSize = this.supportSize;
    let supp: number[];
    if (n <= supportSize) {
      supp = Array.from({ length: n }, (_, k) => k);
    } else {
      let score: Vector;
      if (this.supportInit === 'L2') {
        const M: Matrix = Array.from({ length: d }, (_, a) =>
          Array.from({ length: d }, (_, b) => {
            let s = a === b ? alpha : 0;
            for (let k = 0; k < n; k++) s += X[k][a] * X[k][b];
            return s;
          }),
        );
        const sol = solve(M, y) as Vector;
        score = X.map((r) => Math.abs(r.reduce((s, v, j) => s + v * sol[j], 0)));
      } else {
        score = X.map((r) => Math.abs(r.reduce((s, v, j) => s + v * y[j], 0)));
      }
      supp = largest(
        score,
        Array.from({ length: n }, (_, k) => k),
        supportSize,
      );
    }

    let currObj = Infinity;
    let cs: Vector = [];
    let csSupp: number[] = supp;
    for (let it = 0; it < this.maxiter; it++) {
      const Xs = supp.map((k) => X[k]);
      cs = sparseEncode(y, Xs, this.algorithm, alpha, 1000);
      csSupp = supp;
      const delta = y.slice();
      for (let k = 0; k < supp.length; k++) {
        if (cs[k] === 0) continue;
        for (let j = 0; j < d; j++) delta[j] -= cs[k] * Xs[k][j];
      }
      for (let j = 0; j < d; j++) delta[j] /= alpha;
      let l1 = 0;
      let l2 = 0;
      for (const v of cs) {
        l1 += Math.abs(v);
        l2 += v * v;
      }
      let dd = 0;
      for (const v of delta) dd += v * v;
      const obj = tau * l1 + ((1 - tau) / 2) * l2 + (alpha / 2) * dd;
      if (currObj - obj < 1e-10 * currObj) break;
      currObj = obj;
      const coherence = X.map((r) => Math.abs(r.reduce((s, v, j) => s + v * delta[j], 0)));
      for (const k of supp) coherence[k] = 0;
      let added: number[] = [];
      for (let k = 0; k < n; k++) if (coherence[k] > tau + 1e-10) added.push(k);
      if (added.length === 0) break;
      const active = supp.filter((_, k) => Math.abs(cs[k]) > 1e-10);
      if (active.length > 0.8 * supportSize) {
        supportSize = Math.min(roundHalfEven(Math.max(active.length, supportSize) * 1.1), n);
      }
      if (added.length + active.length > supportSize) {
        added = largest(coherence, added, supportSize - active.length);
      }
      supp = active.concat(added);
    }
    const c = new Array<number>(n).fill(0);
    csSupp.forEach((k, j) => (c[k] = cs[j]));
    return c;
  }
}

/** The `k` entries of `candidates` with the largest `score` (ties by index). */
function largest(score: Vector, candidates: number[], k: number): number[] {
  return candidates
    .slice()
    .sort((a, b) => score[b] - score[a] || a - b)
    .slice(0, k);
}

/** Python's `round()` (half to even). */
function roundHalfEven(x: number): number {
  const r = Math.round(x);
  return Math.abs(x - Math.trunc(x)) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}
