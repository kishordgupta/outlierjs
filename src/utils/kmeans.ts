import type { Matrix, MatrixLike, Vector } from '../core/types';
import { sqeuclidean } from './distance';
import { RandomState } from './random';
import { checkArray, NotFittedError } from './validation';

export interface KMeansOptions {
  /** Number of clusters. @defaultValue 8 */
  nClusters?: number;
  /**
   * Initialisation: `'k-means++'` (greedy k-means++), `'random'` (distinct
   * random samples) or an explicit `nClusters x nFeatures` matrix of centres.
   * @defaultValue 'k-means++'
   */
  init?: 'k-means++' | 'random' | MatrixLike;
  /**
   * Number of initialisations; the run with the lowest inertia is kept.
   * `'auto'` is 1 for `'k-means++'` and explicit centres, 10 for `'random'`.
   * @defaultValue 'auto'
   */
  nInit?: 'auto' | number;
  /** Maximum number of Lloyd iterations per run. @defaultValue 300 */
  maxIter?: number;
  /**
   * Relative tolerance on the squared centre shift to declare convergence; it
   * is multiplied by the mean per-feature variance of the data.
   * @defaultValue 1e-4
   */
  tol?: number;
  /** Seed of the random generator. @defaultValue undefined (random seed) */
  randomState?: number;
}

/**
 * k-means clustering (Lloyd's algorithm), a port of scikit-learn's `KMeans`
 * with `algorithm='lloyd'`:
 *
 * - greedy k-means++ initialisation with `2 + floor(ln k)` local trials per
 *   centre (the candidate that most reduces the potential is kept);
 * - data centred on its mean before clustering, tolerance
 *   `tol * mean(feature variances)`;
 * - stops on unchanged labels ("strict convergence") or when the total
 *   squared centre shift is within tolerance, then re-assigns the labels to
 *   the final centres;
 * - empty clusters are relocated to the points farthest from their centres;
 * - with `nInit > 1`, keeps the run with the lowest inertia.
 *
 * Squared distances are computed directly rather than with scikit-learn's
 * `|c|^2 - 2 x.c` expansion, and the random stream differs from NumPy's, so
 * k-means++ seeds differ; with explicit initial centres the result matches
 * scikit-learn.
 *
 * @example
 * ```ts
 * const km = new KMeans({ nClusters: 3, randomState: 0 }).fit(X);
 * km.labels; km.clusterCenters; km.predict(Xnew);
 * ```
 */
export class KMeans {
  readonly nClusters: number;
  readonly init: 'k-means++' | 'random' | MatrixLike;
  readonly nInit: 'auto' | number;
  readonly maxIter: number;
  readonly tol: number;
  readonly randomState?: number;

  /** Cluster centres, `nClusters x nFeatures`. */
  clusterCenters: Matrix = [];
  /** Cluster index of each training sample. */
  labels: number[] = [];
  /** Sum of squared distances of the samples to their centre. */
  inertia = NaN;
  /** Number of Lloyd iterations of the kept run. */
  nIter = 0;

  constructor({
    nClusters = 8,
    init = 'k-means++',
    nInit = 'auto',
    maxIter = 300,
    tol = 1e-4,
    randomState,
  }: KMeansOptions = {}) {
    if (!Number.isInteger(nClusters) || nClusters < 1) {
      throw new RangeError(`nClusters must be a positive integer, got ${nClusters}.`);
    }
    if (nInit !== 'auto' && (!Number.isInteger(nInit) || nInit < 1)) {
      throw new RangeError(`nInit must be 'auto' or a positive integer, got ${String(nInit)}.`);
    }
    if (!Number.isInteger(maxIter) || maxIter < 1) {
      throw new RangeError(`maxIter must be a positive integer, got ${maxIter}.`);
    }
    if (!(tol >= 0)) throw new RangeError(`tol must be >= 0, got ${tol}.`);
    if (typeof init === 'string' && init !== 'k-means++' && init !== 'random') {
      throw new RangeError(`init must be 'k-means++', 'random' or a matrix, got '${init}'.`);
    }
    this.nClusters = nClusters;
    this.init = init;
    this.nInit = nInit;
    this.maxIter = maxIter;
    this.tol = tol;
    this.randomState = randomState;
  }

  /** Cluster `X`. */
  fit(X: MatrixLike): this {
    const Xc = checkArray(X);
    const n = Xc.length;
    const d = Xc[0].length;
    const k = this.nClusters;
    if (n < k) throw new RangeError(`nSamples=${n} should be >= nClusters=${k}.`);
    let initCenters: Matrix | null = null;
    if (typeof this.init !== 'string') {
      initCenters = checkArray(this.init);
      if (initCenters.length !== k || initCenters[0].length !== d) {
        throw new RangeError(
          `init has shape ${initCenters.length}x${initCenters[0].length}; expected ${k}x${d}.`,
        );
      }
    }
    const nInit =
      this.nInit === 'auto' ? (this.init === 'random' ? 10 : 1) : initCenters ? 1 : this.nInit;

    // Centre the data (as scikit-learn does, for numerical accuracy).
    const mean = new Array<number>(d).fill(0);
    for (const r of Xc) for (let j = 0; j < d; j++) mean[j] += r[j];
    for (let j = 0; j < d; j++) mean[j] /= n;
    const Z = Xc.map((r) => r.map((v, j) => v - mean[j]));
    let sqNormMean = 0;
    for (const r of Z) for (const v of r) sqNormMean += v * v;
    sqNormMean /= n;
    const tol = this.tol === 0 ? 0 : (this.tol * sqNormMean) / d;

    const rnd = new RandomState(this.randomState);
    let best: LloydResult | null = null;
    for (let run = 0; run < nInit; run++) {
      let centers: Matrix;
      if (initCenters) centers = initCenters.map((c) => c.map((v, j) => v - mean[j]));
      else if (this.init === 'random') centers = rnd.choice(n, k, false).map((i) => Z[i].slice());
      else centers = kmeansPlusPlus(Z, k, rnd).centers;
      const res = lloyd(Z, centers, this.maxIter, tol);
      if (
        best === null ||
        (res.inertia < best.inertia && !isSameClustering(res.labels, best.labels, k))
      ) {
        best = res;
      }
    }
    this.clusterCenters = best!.centers.map((c) => c.map((v, j) => v + mean[j]));
    this.labels = best!.labels;
    this.inertia = best!.inertia;
    this.nIter = best!.nIter;
    return this;
  }

  /** Index of the closest centre for each row of `X`. */
  predict(X: MatrixLike): number[] {
    if (this.clusterCenters.length === 0) throw new NotFittedError('KMeans');
    return assign(checkArray(X), this.clusterCenters);
  }

  /** Fit and return the training labels. */
  fitPredict(X: MatrixLike): number[] {
    return this.fit(X).labels;
  }
}

/**
 * Greedy k-means++ seeding (Arthur & Vassilvitskii, 2007) as in scikit-learn:
 * the first centre is uniform; each next centre is the best (lowest
 * potential) of `nLocalTrials` candidates drawn with probability proportional
 * to the squared distance to the closest chosen centre.
 */
export function kmeansPlusPlus(
  X: Matrix,
  nClusters: number,
  random: RandomState,
  nLocalTrials = 2 + Math.floor(Math.log(nClusters)),
): { centers: Matrix; indices: number[] } {
  const n = X.length;
  const indices = [random.randint(n)];
  let closest = X.map((x) => sqeuclidean(x, X[indices[0]]));
  let potential = sum(closest);
  const cum = new Float64Array(n);
  for (let c = 1; c < nClusters; c++) {
    let acc = 0;
    for (let i = 0; i < n; i++) cum[i] = acc += closest[i];
    let bestPot = Infinity;
    let bestIdx = -1;
    let bestDist: number[] = closest;
    for (let t = 0; t < nLocalTrials; t++) {
      const target = random.random() * potential;
      let cand = searchSorted(cum, target);
      if (cand > n - 1) cand = n - 1;
      const dist = new Array<number>(n);
      let pot = 0;
      for (let i = 0; i < n; i++) {
        const dd = Math.min(closest[i], sqeuclidean(X[i], X[cand]));
        dist[i] = dd;
        pot += dd;
      }
      if (pot < bestPot) {
        bestPot = pot;
        bestIdx = cand;
        bestDist = dist;
      }
    }
    indices.push(bestIdx);
    closest = bestDist;
    potential = bestPot;
  }
  return { centers: indices.map((i) => X[i].slice()), indices };
}

interface LloydResult {
  labels: number[];
  centers: Matrix;
  inertia: number;
  nIter: number;
}

function lloyd(X: Matrix, centersInit: Matrix, maxIter: number, tol: number): LloydResult {
  const n = X.length;
  const k = centersInit.length;
  const d = X[0].length;
  let centers = centersInit.map((c) => c.slice());
  let labels = new Array<number>(n).fill(-1);
  let labelsOld = labels.slice();
  let strict = false;
  let it = 0;
  for (; it < maxIter; it++) {
    labels = assign(X, centers);
    const weight = new Array<number>(k).fill(0);
    const next = Array.from({ length: k }, () => new Array<number>(d).fill(0));
    for (let i = 0; i < n; i++) {
      const l = labels[i];
      weight[l] += 1;
      for (let j = 0; j < d; j++) next[l][j] += X[i][j];
    }
    relocateEmptyClusters(X, centers, next, weight, labels);
    let argmaxW = 0;
    for (let j = 1; j < k; j++) if (weight[j] > weight[argmaxW]) argmaxW = j;
    for (let c = 0; c < k; c++) {
      if (weight[c] > 0) {
        const a = 1 / weight[c];
        for (let j = 0; j < d; j++) next[c][j] *= a;
      }
    }
    for (let c = 0; c < k; c++) if (!(weight[c] > 0)) next[c] = next[argmaxW].slice();
    let shift = 0;
    for (let c = 0; c < k; c++) shift += sqeuclidean(next[c], centers[c]);
    centers = next;
    if (labels.every((l, i) => l === labelsOld[i])) {
      strict = true;
      break;
    }
    if (shift <= tol) break;
    labelsOld = labels.slice();
  }
  if (!strict) labels = assign(X, centers);
  let inertia = 0;
  for (let i = 0; i < n; i++) inertia += sqeuclidean(X[i], centers[labels[i]]);
  return { labels, centers, inertia, nIter: Math.min(it, maxIter - 1) + 1 };
}

/** scikit-learn's `_relocate_empty_clusters_dense`. */
function relocateEmptyClusters(
  X: Matrix,
  centersOld: Matrix,
  centersNew: Matrix,
  weight: number[],
  labels: number[],
): void {
  const empty: number[] = [];
  weight.forEach((w, c) => {
    if (w === 0) empty.push(c);
  });
  if (empty.length === 0) return;
  const dist = X.map((x, i) => sqeuclidean(x, centersOld[labels[i]]));
  let maxDist = 0;
  for (const v of dist) if (v > maxDist) maxDist = v;
  if (maxDist === 0) return;
  const far = Array.from(dist.keys())
    .sort((a, b) => dist[b] - dist[a] || a - b)
    .slice(0, empty.length);
  const d = X[0].length;
  empty.forEach((newC, idx) => {
    const f = far[idx];
    const oldC = labels[f];
    for (let j = 0; j < d; j++) {
      centersNew[oldC][j] -= X[f][j];
      centersNew[newC][j] = X[f][j];
    }
    weight[newC] = 1;
    weight[oldC] -= 1;
  });
}

/** Index of the nearest centre (first one on ties). */
function assign(X: Matrix, centers: Matrix): number[] {
  return X.map((x) => {
    let best = 0;
    let bestD = sqeuclidean(x, centers[0]);
    for (let c = 1; c < centers.length; c++) {
      const dd = sqeuclidean(x, centers[c]);
      if (dd < bestD) {
        bestD = dd;
        best = c;
      }
    }
    return best;
  });
}

/** True if the two labelings are equal up to a permutation of the labels. */
function isSameClustering(a: number[], b: number[], k: number): boolean {
  const map = new Array<number>(k).fill(-1);
  for (let i = 0; i < a.length; i++) {
    if (map[a[i]] === -1) map[a[i]] = b[i];
    else if (map[a[i]] !== b[i]) return false;
  }
  return true;
}

/** First index `i` with `cum[i] >= target` (`np.searchsorted`, side='left'). */
function searchSorted(cum: Float64Array, target: number): number {
  let lo = 0;
  let hi = cum.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cum[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function sum(v: Vector): number {
  let s = 0;
  for (const x of v) s += x;
  return s;
}
