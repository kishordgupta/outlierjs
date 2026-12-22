import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { pinv, svd } from '../utils/linalg';
import { LinearRegression } from '../utils/linear-model';

/** Options for {@link CD}. */
export type CDOptions = DetectorOptions;

/**
 * Cook's distance (CD) outlier detector.
 *
 * Each feature in turn is regressed on all the other features with ordinary
 * least squares; Cook's distance of every sample in each regression is
 * min-max normalised and the outlier score is the mean over features
 * (ignoring NaN). Higher distance means more influential, hence more abnormal.
 * Needs at least two features.
 *
 * Port of `pyod.models.cd.CD` with its default `LinearRegression` model. As in
 * PyOD, the leverages are computed from the explanatory variables without an
 * intercept column, and `decisionFunction` reuses the regressions fitted on the
 * training data while computing leverages and residuals on the new data.
 *
 * Reference: Cook, R.D. (1977), "Detection of influential observation in
 * linear regression", Technometrics 19(1).
 *
 * @example
 * ```ts
 * const det = new CD().fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class CD extends BaseDetector {
  /** One fitted regression per feature (feature `i` regressed on the others). */
  models: LinearRegression[] = [];

  constructor(options: CDOptions = {}) {
    super(options);
  }

  protected _fit(X: Matrix): Vector {
    if (X[0].length < 2) {
      throw new RangeError(`CD needs at least 2 features; got ${X[0].length}.`);
    }
    this.models = [];
    const d = X[0].length;
    for (let i = 0; i < d; i++) {
      const [exp, resp] = split(X, i);
      this.models.push(new LinearRegression(true).fit(exp, resp));
    }
    return this.distances(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.distances(X);
  }

  private distances(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    const sums = new Array<number>(n).fill(0);
    const counts = new Array<number>(n).fill(0);
    for (let i = 0; i < d; i++) {
      const [exp, resp] = split(X, i);
      const dist = cooksDistance(exp, resp, this.models[i]);
      for (let k = 0; k < n; k++) {
        if (!Number.isNaN(dist[k])) {
          sums[k] += dist[k];
          counts[k]++;
        }
      }
    }
    return sums.map((s, k) => (counts[k] ? s / counts[k] : NaN));
  }
}

function split(X: Matrix, i: number): [Matrix, Vector] {
  return [X.map((r) => r.filter((_, j) => j !== i)), X.map((r) => r[i])];
}

/** `pyod.models.cd._Cooks_dist`. */
function cooksDistance(X: Matrix, y: Vector, model: LinearRegression): Vector {
  const n = X.length;
  const p = X[0].length;
  // leverage = diag(X pinv(X)), numpy pinv rcond = 1e-15 (relative to the largest singular value)
  const P = pinv(X, 1e-15 / Math.max(n, p));
  const leverage = new Array<number>(n);
  for (let k = 0; k < n; k++) {
    let s = 0;
    for (let j = 0; j < p; j++) s += X[k][j] * P[j][k];
    leverage[k] = s;
  }
  // numpy.linalg.matrix_rank: S > S.max() * max(M, N) * eps
  const s = svd(X).s;
  const smax = Math.max(...s);
  const tol = smax * Math.max(n, p) * Number.EPSILON;
  const rank = s.filter((v) => v > tol).length;
  const df = n - rank;
  const pred = model.predict(X);
  const res = y.map((v, k) => v - pred[k]);
  let rr = 0;
  for (const r of res) rr += r * r;
  const mse = rr / df;
  if (mse === 0 || Number.isNaN(mse)) return new Array<number>(n).fill(NaN);
  const dist = res.map((r, k) => {
    const h = leverage[k];
    const stud = r / Math.sqrt(mse) / Math.sqrt(1 - h);
    return ((stud * stud) / p) * (h / (1 - h));
  });
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of dist) {
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return dist.map((v) => (v - lo) / (hi - lo));
}
