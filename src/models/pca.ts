import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { eigh, svd } from '../utils/linalg';
import { columnMeans, logGamma } from '../utils/stats';
import { StandardScaler } from '../utils/scaler';
import { checkParameter } from '../utils/validation';

/** SVD solver choice, kept for API compatibility with PyOD / scikit-learn. */
export type PCASvdSolver = 'auto' | 'full' | 'covariance_eigh' | 'arpack' | 'randomized';

export interface PCAOptions extends DetectorOptions {
  /**
   * Number of principal components to keep:
   * an integer `>= 1`; a float in `(0, 1)` to keep enough components to explain
   * that fraction of the variance; `'mle'` for Minka's MLE; or `null` / omitted
   * to keep `min(nSamples, nFeatures)` components (`min - 1` with `svdSolver: 'arpack'`).
   * @defaultValue null
   */
  nComponents?: number | 'mle' | null;
  /**
   * Number of selected principal components (the ones with the smallest
   * variance) used to compute the outlier scores. Defaults to all kept components.
   * @defaultValue null
   */
  nSelectedComponents?: number | null;
  /**
   * Whiten the components. Kept for parity with PyOD; it does not change the
   * scores because PyOD scores against the unit-norm `components_`.
   * @defaultValue false
   */
  whiten?: boolean;
  /**
   * SVD solver. Every solver computes the exact decomposition here
   * (`'arpack'` / `'randomized'` are approximations of it in scikit-learn);
   * the choice only affects the `nComponents = null` default and validation.
   * @defaultValue 'auto'
   */
  svdSolver?: PCASvdSolver;
  /**
   * Weight each component's distance by `1 / explainedVarianceRatio`,
   * so components with small eigenvalues matter more. Components with
   * numerically zero variance are left out.
   * @defaultValue true
   */
  weighted?: boolean;
  /**
   * Standardise features to zero mean and unit variance before fitting.
   * @defaultValue true
   */
  standardization?: boolean;
}

/**
 * Principal Component Analysis (PCA) outlier detector.
 *
 * The (standardised) data is decomposed into principal components; the
 * outlier score of a sample is the sum over the selected components of its
 * Euclidean distance to each component vector, divided by the component's
 * explained-variance ratio when `weighted`. Components with small eigenvalues
 * (where outliers stand out) carry the largest weights.
 *
 * Port of `pyod.models.pca.PCA` (scikit-learn `PCA` with the `svd_flip` sign
 * convention, so scores match PyOD exactly).
 *
 * Reference: Shyu, M.L., Chen, S.C., Sarinnapakorn, K. and Chang, L. (2003),
 * "A novel anomaly detection scheme based on principal component classifier".
 *
 * @example
 * ```ts
 * const det = new PCA({ contamination: 0.1 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class PCA extends BaseDetector {
  readonly nComponents: number | 'mle' | null;
  readonly nSelectedComponents: number | null;
  readonly whiten: boolean;
  readonly svdSolver: PCASvdSolver;
  readonly weighted: boolean;
  readonly standardization: boolean;

  /** Fitted scaler when `standardization` is on. */
  scaler: StandardScaler | null = null;
  /** Number of kept components. */
  nComponentsFit = 0;
  /** Principal axes, shape `[nComponentsFit, nFeatures]`, sorted by explained variance. */
  components: Matrix = [];
  /** Variance explained by each kept component. */
  explainedVariance: Vector = [];
  /** Fraction of variance explained by each kept component. */
  explainedVarianceRatio: Vector = [];
  /** Singular values of the kept components. */
  singularValues: Vector = [];
  /** Per-feature mean of the (standardised) training data. */
  mean: Vector = [];
  /** Probabilistic-PCA noise variance (Tipping & Bishop, 1999). */
  noiseVariance = 0;
  /** Weight of each component (explained-variance ratios when `weighted`, else ones). */
  wComponents: Vector = [];
  /** Number of components actually used for scoring. */
  nSelectedComponentsFit = 0;
  /** Components used for scoring. */
  selectedComponents: Matrix = [];
  /** Weights of the components used for scoring. */
  selectedWComponents: Vector = [];

  constructor({
    nComponents = null,
    nSelectedComponents = null,
    whiten = false,
    svdSolver = 'auto',
    weighted = true,
    standardization = true,
    ...rest
  }: PCAOptions = {}) {
    super(rest);
    if (nComponents !== null && nComponents !== 'mle') {
      if (typeof nComponents !== 'number' || !Number.isFinite(nComponents)) {
        throw new TypeError(`nComponents must be a number, 'mle' or null, got ${nComponents}.`);
      }
      if (
        !(nComponents > 0 && nComponents < 1) &&
        !(Number.isInteger(nComponents) && nComponents >= 1)
      ) {
        throw new RangeError(
          `nComponents must be an integer >= 1 or a float in (0, 1), got ${nComponents}.`,
        );
      }
    }
    if (nSelectedComponents !== null) {
      if (!Number.isInteger(nSelectedComponents) || nSelectedComponents < 1) {
        throw new RangeError(
          `nSelectedComponents must be a positive integer, got ${nSelectedComponents}.`,
        );
      }
    }
    if (!['auto', 'full', 'covariance_eigh', 'arpack', 'randomized'].includes(svdSolver)) {
      throw new RangeError(`Unknown svdSolver '${String(svdSolver)}'.`);
    }
    this.nComponents = nComponents;
    this.nSelectedComponents = nSelectedComponents;
    this.whiten = whiten;
    this.svdSolver = svdSolver;
    this.weighted = weighted;
    this.standardization = standardization;
  }

  protected _fit(X: Matrix): Vector {
    if (this.standardization) {
      this.scaler = new StandardScaler().fit(X);
      X = this.scaler.transform(X);
    }
    this.fitPCA(X);

    this.nSelectedComponentsFit = this.nSelectedComponents ?? this.nComponentsFit;
    checkParameter(this.nSelectedComponentsFit, 'nSelectedComponents', 1, this.nComponentsFit);

    this.wComponents = this.weighted
      ? this.explainedVarianceRatio.slice()
      : new Array<number>(this.nComponentsFit).fill(1);
    let components = this.components;
    let weights = this.wComponents;
    if (this.weighted) {
      const variance = this.explainedVariance;
      let vmax = 0;
      for (const v of variance) if (Number.isFinite(v) && v > vmax) vmax = v;
      const floor = 16 * X[0].length * Number.EPSILON * vmax;
      const usable = variance.map(
        (v, k) => Number.isFinite(v) && v > floor && Number.isFinite(weights[k]) && weights[k] > 0,
      );
      if (!usable.every(Boolean)) {
        components = components.filter((_, k) => usable[k]);
        weights = weights.filter((_, k) => usable[k]);
        this.nSelectedComponentsFit = Math.min(this.nSelectedComponentsFit, weights.length);
      }
    }
    const start = weights.length - this.nSelectedComponentsFit;
    this.selectedComponents = components.slice(start);
    this.selectedWComponents = weights.slice(start);
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    if (this.scaler) X = this.scaler.transform(X);
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    const comps = this.selectedComponents;
    const w = this.selectedWComponents;
    const d = X[0].length;
    return X.map((row) => {
      let s = 0;
      for (let k = 0; k < comps.length; k++) {
        const c = comps[k];
        let dist = 0;
        for (let j = 0; j < d; j++) {
          const t = row[j] - c[j];
          dist += t * t;
        }
        s += Math.sqrt(dist) / w[k];
      }
      return s;
    });
  }

  /** scikit-learn `PCA._fit_full` (exact decomposition, `svd_flip` with `u_based_decision=False`). */
  private fitPCA(X: Matrix): void {
    const n = X.length;
    const d = X[0].length;
    const minDim = Math.min(n, d);
    let solver = this.svdSolver;
    let nc: number | 'mle' = this.nComponents ?? (solver === 'arpack' ? minDim - 1 : minDim);
    if (solver === 'auto') {
      if (d <= 1000 && n >= 10 * d) solver = 'covariance_eigh';
      else solver = 'full';
    }
    if (nc === 'mle') {
      if (solver === 'arpack' || solver === 'randomized') {
        throw new RangeError(`nComponents='mle' cannot be used with svdSolver='${solver}'.`);
      }
      if (n < d) {
        throw new RangeError("nComponents='mle' is only supported if nSamples >= nFeatures.");
      }
    } else if (nc > minDim) {
      throw new RangeError(
        `nComponents=${nc} must be between 0 and min(nSamples, nFeatures)=${minDim}.`,
      );
    } else if (solver === 'arpack' && nc === minDim) {
      throw new RangeError(
        `nComponents=${nc} must be strictly less than min(nSamples, nFeatures)=${minDim} with svdSolver='arpack'.`,
      );
    } else if (nc < 1) {
      if (solver === 'arpack' || solver === 'randomized') {
        throw new RangeError(
          `A fractional nComponents needs svdSolver 'auto', 'full' or 'covariance_eigh'.`,
        );
      }
    }

    const mean = columnMeans(X);
    const Xc = X.map((r) => r.map((v, j) => v - mean[j]));
    let S: Vector;
    let Vt: Matrix;
    let ev: Vector;
    if (solver === 'covariance_eigh') {
      const C: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
      for (const r of Xc) {
        for (let a = 0; a < d; a++) {
          const ra = r[a];
          for (let b = a; b < d; b++) C[a][b] += ra * r[b];
        }
      }
      for (let a = 0; a < d; a++) {
        for (let b = a; b < d; b++) {
          C[a][b] /= n - 1;
          C[b][a] = C[a][b];
        }
      }
      const { values, vectors } = eigh(C);
      ev = values
        .slice()
        .reverse()
        .map((v) => (v < 0 ? 0 : v));
      Vt = [];
      for (let k = d - 1; k >= 0; k--) Vt.push(vectors.map((row) => row[k]));
      S = ev.map((v) => Math.sqrt(v * (n - 1)));
    } else {
      const res = svd(Xc);
      S = res.s.slice(0, minDim);
      Vt = [];
      for (let k = 0; k < minDim; k++) Vt.push(res.V.map((row) => row[k]));
      ev = S.map((s) => (s * s) / (n - 1));
    }
    // svd_flip(u_based_decision=False): largest |entry| of each row positive
    for (const row of Vt) {
      let best = -1;
      let bi = 0;
      for (let j = 0; j < row.length; j++) {
        if (Math.abs(row[j]) > best) {
          best = Math.abs(row[j]);
          bi = j;
        }
      }
      if (row[bi] < 0) for (let j = 0; j < row.length; j++) row[j] = -row[j];
    }
    let total = 0;
    for (const v of ev) total += v;
    const ratio = ev.map((v) => v / total);

    if (nc === 'mle') {
      nc = inferDimension(ev, n);
    } else if (nc > 0 && nc < 1) {
      let cum = 0;
      let k = 0;
      for (; k < ratio.length; k++) {
        cum += ratio[k];
        if (cum > nc) break;
      }
      nc = Math.min(k + 1, ratio.length);
    }
    if (nc < minDim) {
      let s = 0;
      for (let k = nc; k < ev.length; k++) s += ev[k];
      this.noiseVariance = s / (ev.length - nc);
    } else {
      this.noiseVariance = 0;
    }
    this.mean = mean;
    this.nComponentsFit = nc;
    this.components = Vt.slice(0, nc);
    this.explainedVariance = ev.slice(0, nc);
    this.explainedVarianceRatio = ratio.slice(0, nc);
    this.singularValues = S.slice(0, nc);
  }
}

/** Minka's MLE of the PCA dimension (scikit-learn `_infer_dimension`). */
function inferDimension(spectrum: Vector, nSamples: number): number {
  let best = 0;
  let bestLl = -Infinity;
  for (let rank = 1; rank < spectrum.length; rank++) {
    const ll = assessDimension(spectrum, rank, nSamples);
    if (ll > bestLl) {
      bestLl = ll;
      best = rank;
    }
  }
  return best;
}

function assessDimension(spectrum: Vector, rank: number, nSamples: number): number {
  const nf = spectrum.length;
  const eps = 1e-15;
  if (spectrum[rank - 1] < eps) return -Infinity;
  let pu = -rank * Math.log(2);
  for (let i = 1; i <= rank; i++) {
    pu += logGamma((nf - i + 1) / 2) - (Math.log(Math.PI) * (nf - i + 1)) / 2;
  }
  let pl = 0;
  for (let i = 0; i < rank; i++) pl += Math.log(spectrum[i]);
  pl = (-pl * nSamples) / 2;
  let tail = 0;
  for (let i = rank; i < nf; i++) tail += spectrum[i];
  const v = Math.max(eps, tail / (nf - rank));
  const pv = (-Math.log(v) * nSamples * (nf - rank)) / 2;
  const m = nf * rank - (rank * (rank + 1)) / 2;
  const pp = (Math.log(2 * Math.PI) * (m + rank)) / 2;
  let pa = 0;
  const sp = spectrum.map((s, i) => (i >= rank ? v : s));
  for (let i = 0; i < rank; i++) {
    for (let j = i + 1; j < nf; j++) {
      pa += Math.log((spectrum[i] - spectrum[j]) * (1 / sp[j] - 1 / sp[i])) + Math.log(nSamples);
    }
  }
  return pu + pl + pv + pp - pa / 2 - (rank * Math.log(nSamples)) / 2;
}
