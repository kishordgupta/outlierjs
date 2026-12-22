import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { euclidean } from '../utils/distance';
import { KMeans } from '../utils/kmeans';
import { argsortNumpy } from '../utils/tree';
import { checkParameter } from '../utils/validation';

/** Result of fitting a {@link ClusteringEstimator}. */
export interface ClusteringResult {
  /** Cluster index (`0 .. nClusters - 1`) of each training sample. */
  labels: number[];
  /**
   * Cluster centres, one row per cluster index. When omitted, CBLOF uses the
   * mean of the samples of each cluster (as PyOD does for estimators without
   * `cluster_centers_`).
   */
  centers?: number[][];
}

/**
 * A custom clustering algorithm for {@link CBLOF}, the counterpart of PyOD's
 * `clustering_estimator`.
 */
export interface ClusteringEstimator {
  /** Cluster the training data. */
  fit(X: Matrix): ClusteringResult;
  /**
   * Cluster index of new samples. When omitted, new samples are assigned to
   * the nearest cluster centre.
   */
  predict?(X: Matrix): number[];
}

export interface CBLOFOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of clusters for the default k-means clustering.
   * @defaultValue 8
   */
  nClusters?: number;
  /**
   * Custom clustering algorithm. When omitted, k-means
   * (`new KMeans({ nClusters, randomState })`) is used.
   * @defaultValue undefined
   */
  clusteringEstimator?: ClusteringEstimator;
  /**
   * Minimum fraction of samples, in `(0, 1)`, that the large clusters must
   * hold together.
   * @defaultValue 0.9
   */
  alpha?: number;
  /**
   * Minimum size ratio (`> 1`) between consecutive clusters (sorted by size)
   * at the boundary between large and small clusters.
   * @defaultValue 5
   */
  beta?: number;
  /**
   * Multiply each score by the size of the sample's cluster (the original
   * CBLOF definition). Off by default, as in PyOD, because the weighting
   * makes the scores less robust.
   * @defaultValue false
   */
  useWeights?: boolean;
}

/**
 * Clustering-Based Local Outlier Factor (CBLOF).
 *
 * The data is clustered (k-means by default); clusters are sorted by size and
 * split into "large" and "small" ones using `alpha` and `beta`. A sample in a
 * large cluster scores its distance to that cluster's centre; a sample in a
 * small cluster scores its distance to the closest large-cluster centre.
 * Optionally the score is multiplied by the cluster size.
 *
 * Port of `pyod.models.cblof.CBLOF`. The default k-means is a port of
 * scikit-learn's `KMeans` (see {@link KMeans}) but with outlierjs's random
 * generator, so default scores match PyOD statistically; with the same
 * clustering (e.g. through `clusteringEstimator`) the scores match exactly.
 * Clusters are ranked by size with NumPy's (unstable) argsort, as in PyOD.
 *
 * Reference: He, Xu & Deng (2003), "Discovering cluster-based local
 * outliers", Pattern Recognition Letters 24(9-10).
 *
 * @example
 * ```ts
 * const det = new CBLOF({ nClusters: 8, randomState: 0 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 *
 * // custom clustering
 * const custom = new CBLOF({
 *   clusteringEstimator: { fit: (X) => ({ labels: myLabels(X) }) },
 * });
 * ```
 */
export class CBLOF extends BaseDetector {
  readonly nClusters: number;
  readonly clusteringEstimator?: ClusteringEstimator;
  readonly alpha: number;
  readonly beta: number;
  readonly useWeights: boolean;
  readonly randomState?: number;

  /** The clustering used (the default {@link KMeans} or the custom estimator). */
  clusteringEstimatorFitted: ClusteringEstimator | null = null;
  /** Cluster of each training sample. */
  clusterLabels: number[] = [];
  /** Number of training samples in each cluster. */
  clusterSizes: number[] = [];
  /** Actual number of clusters (`max label + 1`). */
  nClustersFitted = 0;
  /** Centre of each cluster. */
  clusterCenters: Matrix = [];
  /** Labels of the small clusters (smallest last). */
  smallClusterLabels: number[] = [];
  /** Labels of the large clusters (largest first). */
  largeClusterLabels: number[] = [];

  private largeCenters: Matrix = [];

  constructor({
    nClusters = 8,
    clusteringEstimator,
    alpha = 0.9,
    beta = 5,
    useWeights = false,
    randomState,
    ...rest
  }: CBLOFOptions = {}) {
    super(rest);
    if (!Number.isInteger(nClusters) || nClusters < 2) {
      throw new RangeError(`nClusters must be an integer >= 2, got ${nClusters}.`);
    }
    checkParameter(alpha, 'alpha', 0, 1, { includeLo: false, includeHi: false });
    checkParameter(beta, 'beta', 1, Infinity, { includeLo: false });
    if (clusteringEstimator !== undefined && typeof clusteringEstimator.fit !== 'function') {
      throw new TypeError('clusteringEstimator must have a fit(X) method.');
    }
    this.nClusters = nClusters;
    this.clusteringEstimator = clusteringEstimator;
    this.alpha = alpha;
    this.beta = beta;
    this.useWeights = useWeights;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    const est: ClusteringEstimator = this.clusteringEstimator ?? kmeansEstimator(this);
    this.clusteringEstimatorFitted = est;
    const res = est.fit(X);
    const labels = Array.from(res.labels);
    if (labels.length !== n || labels.some((l) => !Number.isInteger(l) || l < 0)) {
      throw new RangeError('The clustering must return one non-negative integer label per sample.');
    }
    this.clusterLabels = labels;
    const k = labels.reduce((m, l) => Math.max(m, l), -1) + 1;
    this.nClustersFitted = k;
    this.clusterSizes = new Array<number>(k).fill(0);
    for (const l of labels) this.clusterSizes[l]++;

    if (res.centers) {
      this.clusterCenters = res.centers.map((c) => Array.from(c));
    } else {
      this.clusterCenters = Array.from({ length: k }, () => new Array<number>(d).fill(0));
      for (let i = 0; i < n; i++) {
        const c = this.clusterCenters[labels[i]];
        for (let j = 0; j < d; j++) c[j] += X[i][j];
      }
      this.clusterCenters.forEach((c, l) => {
        for (let j = 0; j < d; j++) c[j] /= this.clusterSizes[l];
      });
    }
    this.setSmallLargeClusters(n);
    return this.score(X, labels);
  }

  protected _decisionFunction(X: Matrix): Vector {
    const est = this.clusteringEstimatorFitted!;
    const labels = est.predict
      ? Array.from(est.predict(X))
      : X.map((x) => nearest(x, this.clusterCenters));
    return this.score(X, labels);
  }

  private setSmallLargeClusters(n: number): void {
    const size = this.clusterSizes;
    const order = argsortNumpy(size.map((s) => -s));
    const alphaList: number[] = [];
    const betaList: number[] = [];
    let tempSum = 0;
    for (let i = 1; i < this.nClustersFitted; i++) {
      tempSum += size[order[i - 1]];
      if (tempSum >= n * this.alpha) alphaList.push(i);
      if (size[order[i - 1]] / size[order[i]] >= this.beta) betaList.push(i);
    }
    const both = alphaList.filter((i) => betaList.includes(i));
    let threshold: number;
    if (both.length > 0) threshold = both[0];
    else if (alphaList.length > 0) threshold = alphaList[0];
    else if (betaList.length > 0) threshold = betaList[0];
    else {
      throw new Error(
        'Could not form valid cluster separation. Please change nClusters or change clustering method.',
      );
    }
    this.smallClusterLabels = order.slice(threshold);
    this.largeClusterLabels = order.slice(0, threshold);
    this.largeCenters = this.largeClusterLabels.map((l) => this.clusterCenters[l]);
  }

  private score(X: Matrix, labels: number[]): Vector {
    const large = new Set(this.largeClusterLabels);
    const small = new Set(this.smallClusterLabels);
    return X.map((x, i) => {
      const l = labels[i];
      let s = 0;
      if (small.has(l)) {
        s = Infinity;
        for (const c of this.largeCenters) s = Math.min(s, euclidean(x, c));
      } else if (large.has(l)) {
        s = euclidean(x, this.clusterCenters[l]);
      }
      return this.useWeights ? s * (this.clusterSizes[l] ?? NaN) : s;
    });
  }
}

function kmeansEstimator(det: CBLOF): ClusteringEstimator {
  const km = new KMeans({ nClusters: det.nClusters, randomState: det.randomState });
  return {
    fit(X) {
      km.fit(X);
      return { labels: km.labels, centers: km.clusterCenters };
    },
    predict: (X) => km.predict(X),
  };
}

function nearest(x: number[], centers: Matrix): number {
  let best = 0;
  let bestD = Infinity;
  centers.forEach((c, k) => {
    const dd = euclidean(x, c);
    if (dd < bestD) {
      bestD = dd;
      best = k;
    }
  });
  return best;
}
