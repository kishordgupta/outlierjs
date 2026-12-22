import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, Vector } from '../core/types';
import type { DistanceFn, Metric } from '../utils/distance';
import { getDistance } from '../utils/distance';
import { NearestNeighbors } from '../utils/neighbors';
import { argsortNumpy } from '../utils/tree';
import { checkParameter } from '../utils/validation';

export interface HDBSCANOptions extends DetectorOptions {
  /**
   * Smallest size a group of samples must have to be a cluster; also the
   * number of training neighbours used to score new samples.
   * @defaultValue 5
   */
  minClusterSize?: number;
  /**
   * Number of samples (the point itself included) in a neighbourhood for a
   * point to be a core point; defaults to `minClusterSize`.
   * @defaultValue undefined (= `minClusterSize`)
   */
  minSamples?: number;
  /**
   * Distance metric: a metric name or a custom `(a, b) => number` function.
   * @defaultValue 'euclidean'
   */
  metric?: Metric | DistanceFn;
  /**
   * Distance scaling parameter of the robust single linkage (pairwise
   * distances are divided by `alpha`).
   * @defaultValue 1.0
   */
  alpha?: number;
}

/** One merge of the single-linkage tree (scikit-learn's `HIERARCHY_dtype`). */
interface LinkageRow {
  left: number;
  right: number;
  value: number;
  size: number;
}

/** One row of the condensed tree (scikit-learn's `CONDENSED_dtype`). */
export interface CondensedRow {
  parent: number;
  child: number;
  /** Lambda (`1 / distance`) at which the child leaves the parent. */
  value: number;
  /** Number of samples in the child. */
  clusterSize: number;
}

/** Metrics for which scikit-learn's HDBSCAN uses the Prim / tree path. */
const FAST_METRICS = new Set([
  'euclidean',
  'l2',
  'minkowski',
  'manhattan',
  'cityblock',
  'l1',
  'chebyshev',
]);

/**
 * HDBSCAN-based outlier detector.
 *
 * Clusters the training data with HDBSCAN (hierarchical density-based
 * clustering) and scores each training sample with `1 - p`, where `p` is its
 * cluster-membership probability (noise points score 1). New samples score
 * the inverse-distance-weighted mean of the training scores of their
 * `min(minClusterSize, nSamples)` nearest training samples.
 *
 * Port of `pyod.models.hdbscan.HDBSCAN`, which wraps scikit-learn's
 * `HDBSCAN` (excess-of-mass cluster selection). The core distances,
 * mutual-reachability minimum spanning tree, single-linkage tree, condensed
 * tree, stability-based selection and membership probabilities are ported
 * from scikit-learn, including NumPy's (unstable) ordering of tied MST edges,
 * so scores match PyOD. As in scikit-learn, the tree-based path (used for
 * Euclidean, Manhattan, Chebyshev and Minkowski metrics) divides only the
 * pairwise distances by `alpha`, while the brute-force path (other metrics)
 * also divides the core distances. PyOD's `algorithm`, `leaf_size` and
 * `n_jobs` only affect speed and are omitted.
 *
 * Reference: Campello, Moulavi & Sander (2013), "Density-based clustering
 * based on hierarchical density estimates", PAKDD; McInnes, Healy & Astels
 * (2017), "hdbscan: Hierarchical density based clustering", JOSS.
 *
 * @example
 * ```ts
 * const det = new HDBSCAN({ minClusterSize: 10 }).fit(Xtrain);
 * det.clusterLabels;          // -1 = noise
 * det.decisionFunction(Xtest);
 * ```
 */
export class HDBSCAN extends BaseDetector {
  readonly minClusterSize: number;
  readonly minSamples?: number;
  readonly metric: Metric | DistanceFn;
  readonly alpha: number;

  /** Cluster label of each training sample (`-1` = noise). */
  clusterLabels: number[] = [];
  /** Cluster-membership probability (strength) of each training sample. */
  probabilities: number[] = [];
  /** The condensed cluster tree. */
  condensedTree: CondensedRow[] = [];
  /** Nearest-neighbour index over the training data, used to score new samples. */
  tree: NearestNeighbors | null = null;

  private readonly dist: DistanceFn;

  constructor({
    minClusterSize = 5,
    minSamples,
    metric = 'euclidean',
    alpha = 1.0,
    ...rest
  }: HDBSCANOptions = {}) {
    super(rest);
    if (!Number.isInteger(minClusterSize) || minClusterSize < 2) {
      throw new RangeError(`minClusterSize must be an integer >= 2, got ${minClusterSize}.`);
    }
    if (minSamples !== undefined && (!Number.isInteger(minSamples) || minSamples < 1)) {
      throw new RangeError(`minSamples must be a positive integer, got ${minSamples}.`);
    }
    checkParameter(alpha, 'alpha', 0, Infinity, { includeLo: false });
    this.dist = getDistance(metric);
    this.minClusterSize = minClusterSize;
    this.minSamples = minSamples;
    this.metric = metric;
    this.alpha = alpha;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    if (n < 2) throw new RangeError('HDBSCAN requires more than one sample.');
    const minSamples = this.minSamples ?? this.minClusterSize;
    if (minSamples > n) {
      throw new RangeError(
        `minSamples (${minSamples}) must be at most the number of samples (${n}).`,
      );
    }
    const fast = typeof this.metric === 'string' && FAST_METRICS.has(this.metric);
    const mst = fast
      ? primsMst(X, this.dist, minSamples, this.alpha)
      : bruteMst(X, this.dist, minSamples, this.alpha);
    const order = argsortNumpy(mst.distance);
    const linkage = makeSingleLinkage(
      order.map((i) => mst.from[i]),
      order.map((i) => mst.to[i]),
      order.map((i) => mst.distance[i]),
    );
    const condensed = condenseTree(linkage, this.minClusterSize);
    const { labels, probabilities } = getClusters(condensed, computeStability(condensed));
    this.condensedTree = condensed;
    this.clusterLabels = labels;
    this.probabilities = probabilities;
    this.tree = new NearestNeighbors({
      nNeighbors: Math.min(this.minClusterSize, n),
      metric: this.metric,
    }).fit(X);
    return probabilities.map((p) => 1 - p);
  }

  protected _decisionFunction(X: Matrix): Vector {
    const { distances, indices } = this.tree!.kneighbors(X);
    const train = this.decisionScores;
    return distances.map((row, i) => {
      const w = row.map((d) => 1 / (d + 1e-10));
      let wSum = 0;
      for (const v of w) wSum += v;
      let s = 0;
      for (let k = 0; k < w.length; k++) s += (w[k] / wSum) * train[indices[i][k]];
      return s;
    });
  }
}

interface Mst {
  from: number[];
  to: number[];
  distance: number[];
}

/** Distance of each sample to its `minSamples`-th nearest sample (itself included). */
function coreDistances(D: Float64Array[], minSamples: number): number[] {
  return D.map((row) => Float64Array.from(row).sort()[minSamples - 1]);
}

function distanceMatrix(X: Matrix, dist: DistanceFn): Float64Array[] {
  const n = X.length;
  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = dist(X[i], X[j]);
      D[i][j] = d;
      D[j][i] = d;
    }
  }
  return D;
}

/** scikit-learn's `mst_from_data_matrix` (Prim's algorithm on mutual reachability). */
function primsMst(X: Matrix, dist: DistanceFn, minSamples: number, alpha: number): Mst {
  const n = X.length;
  // Core distances row by row (O(n) memory), like a k-nearest-neighbour query.
  const row = new Float64Array(n);
  const core = X.map((x) => {
    for (let j = 0; j < n; j++) row[j] = dist(x, X[j]);
    return Float64Array.from(row).sort()[minSamples - 1];
  });
  const inTree = new Uint8Array(n);
  const minReach = new Float64Array(n).fill(Infinity);
  const sources = new Int32Array(n).fill(1);
  const mst: Mst = { from: [], to: [], distance: [] };
  let current = 0;
  for (let i = 0; i < n - 1; i++) {
    inTree[current] = 1;
    const coreCur = core[current];
    let newReach = Number.MAX_VALUE;
    let source = 0;
    let newNode = 0;
    for (let j = 0; j < n; j++) {
      if (inTree[j]) continue;
      const nextMin = minReach[j];
      const nextSource = sources[j];
      const pair = dist(X[current], X[j]) / alpha;
      const mr = Math.max(coreCur, core[j], pair);
      if (mr < nextMin) {
        minReach[j] = mr;
        sources[j] = current;
        if (mr < newReach) {
          newReach = mr;
          source = current;
          newNode = j;
        }
      } else if (nextMin < newReach) {
        newReach = nextMin;
        source = nextSource;
        newNode = j;
      }
    }
    mst.from.push(source);
    mst.to.push(newNode);
    mst.distance.push(newReach);
    current = newNode;
  }
  return mst;
}

/** scikit-learn's brute path: dense mutual reachability + `mst_from_mutual_reachability`. */
function bruteMst(X: Matrix, dist: DistanceFn, minSamples: number, alpha: number): Mst {
  const n = X.length;
  const D = distanceMatrix(X, dist).map((row) => row.map((v) => v / alpha));
  const core = coreDistances(D, minSamples);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) D[i][j] = Math.max(core[i], core[j], D[i][j]);
  const mst: Mst = { from: [], to: [], distance: [] };
  let labels = Array.from({ length: n }, (_, i) => i);
  let minReach = new Array<number>(n).fill(Infinity);
  let current = 0;
  for (let i = 0; i < n - 1; i++) {
    const keepLabels: number[] = [];
    const keepReach: number[] = [];
    labels.forEach((l, k) => {
      if (l !== current) {
        keepLabels.push(l);
        keepReach.push(minReach[k]);
      }
    });
    labels = keepLabels;
    minReach = keepReach.map((left, k) => Math.min(left, D[current][labels[k]]));
    let idx = 0;
    for (let k = 1; k < minReach.length; k++) if (minReach[k] < minReach[idx]) idx = k;
    mst.from.push(current);
    mst.to.push(labels[idx]);
    mst.distance.push(minReach[idx]);
    current = labels[idx];
  }
  return mst;
}

/** scikit-learn's `make_single_linkage` (with its path-compressing `UnionFind`). */
function makeSingleLinkage(from: number[], to: number[], distance: number[]): LinkageRow[] {
  const n = from.length + 1;
  const parent = new Int32Array(2 * n - 1).fill(-1);
  const size = new Int32Array(2 * n - 1);
  size.fill(1, 0, n);
  let nextLabel = n;
  const find = (x: number): number => {
    let root = x;
    while (parent[root] !== -1) root = parent[root];
    while (x !== root && parent[x] !== root) {
      const next = parent[x];
      parent[x] = root;
      x = next;
    }
    return root;
  };
  const out: LinkageRow[] = [];
  for (let i = 0; i < n - 1; i++) {
    const a = find(from[i]);
    const b = find(to[i]);
    out.push({ left: a, right: b, value: distance[i], size: size[a] + size[b] });
    parent[a] = nextLabel;
    parent[b] = nextLabel;
    size[nextLabel] = size[a] + size[b];
    nextLabel++;
  }
  return out;
}

function bfsFromHierarchy(h: LinkageRow[], root: number): number[] {
  const n = h.length + 1;
  const result: number[] = [];
  let queue = [root];
  while (queue.length > 0) {
    result.push(...queue);
    const next: number[] = [];
    for (const x of queue) {
      if (x >= n) next.push(h[x - n].left, h[x - n].right);
    }
    queue = next;
  }
  return result;
}

/** scikit-learn's `_condense_tree`. */
function condenseTree(h: LinkageRow[], minClusterSize: number): CondensedRow[] {
  const root = 2 * h.length;
  const n = h.length + 1;
  let nextLabel = n + 1;
  const nodeList = bfsFromHierarchy(h, root);
  const relabel = new Int32Array(root + 1);
  relabel[root] = n;
  const ignore = new Uint8Array(root + 1);
  const out: CondensedRow[] = [];
  const countOf = (x: number): number => (x >= n ? h[x - n].size : 1);
  const dropSubtree = (parentLabel: number, sub: number, lambda: number): void => {
    for (const s of bfsFromHierarchy(h, sub)) {
      if (s < n) out.push({ parent: parentLabel, child: s, value: lambda, clusterSize: 1 });
      ignore[s] = 1;
    }
  };
  for (const node of nodeList) {
    if (ignore[node] || node < n) continue;
    const { left, right, value } = h[node - n];
    const lambda = value > 0 ? 1 / value : Infinity;
    const lc = countOf(left);
    const rc = countOf(right);
    const p = relabel[node];
    if (lc >= minClusterSize && rc >= minClusterSize) {
      relabel[left] = nextLabel++;
      out.push({ parent: p, child: relabel[left], value: lambda, clusterSize: lc });
      relabel[right] = nextLabel++;
      out.push({ parent: p, child: relabel[right], value: lambda, clusterSize: rc });
    } else if (lc < minClusterSize && rc < minClusterSize) {
      dropSubtree(p, left, lambda);
      dropSubtree(p, right, lambda);
    } else if (lc < minClusterSize) {
      relabel[right] = p;
      dropSubtree(p, left, lambda);
    } else {
      relabel[left] = p;
      dropSubtree(p, right, lambda);
    }
  }
  return out;
}

/** scikit-learn's `_compute_stability`: cluster id -> stability. */
function computeStability(tree: CondensedRow[]): Map<number, number> {
  let largestChild = -Infinity;
  let smallest = Infinity;
  let largestParent = -Infinity;
  for (const r of tree) {
    largestChild = Math.max(largestChild, r.child);
    smallest = Math.min(smallest, r.parent);
    largestParent = Math.max(largestParent, r.parent);
  }
  largestChild = Math.max(largestChild, smallest);
  const births = new Float64Array(largestChild + 1).fill(NaN);
  for (const r of tree) births[r.child] = r.value;
  births[smallest] = 0;
  const result = new Float64Array(largestParent - smallest + 1);
  for (const r of tree) result[r.parent - smallest] += (r.value - births[r.parent]) * r.clusterSize;
  const out = new Map<number, number>();
  result.forEach((v, i) => out.set(i + smallest, v));
  return out;
}

function bfsFromClusterTree(tree: CondensedRow[], root: number): number[] {
  const result: number[] = [];
  let queue = [root];
  while (queue.length > 0) {
    result.push(...queue);
    const set = new Set(queue);
    queue = tree.filter((r) => set.has(r.parent)).map((r) => r.child);
  }
  return result;
}

/** scikit-learn's `max_lambdas` (per-parent maximum over consecutive rows). */
function maxLambdas(tree: CondensedRow[]): Float64Array {
  let largestParent = 0;
  for (const r of tree) largestParent = Math.max(largestParent, r.parent);
  const deaths = new Float64Array(largestParent + 1);
  let currentParent = tree[0].parent;
  let maxLambda = tree[0].value;
  for (let i = 1; i < tree.length; i++) {
    const { parent, value } = tree[i];
    if (parent === currentParent) maxLambda = Math.max(maxLambda, value);
    else {
      deaths[currentParent] = maxLambda;
      currentParent = parent;
      maxLambda = value;
    }
  }
  deaths[currentParent] = maxLambda;
  return deaths;
}

/**
 * scikit-learn's `_get_clusters` with `cluster_selection_method='eom'`,
 * `allow_single_cluster=False`, `cluster_selection_epsilon=0` and no
 * `max_cluster_size` (PyOD's settings), followed by `_do_labelling` and
 * `get_probabilities`.
 */
function getClusters(
  tree: CondensedRow[],
  stability: Map<number, number>,
): { labels: number[]; probabilities: number[] } {
  const nodeList = Array.from(stability.keys())
    .sort((a, b) => b - a)
    .slice(0, -1);
  const clusterTree = tree.filter((r) => r.clusterSize > 1);
  const isCluster = new Map<number, boolean>(nodeList.map((c) => [c, true]));
  for (const node of nodeList) {
    let subtree = 0;
    for (const r of clusterTree) if (r.parent === node) subtree += stability.get(r.child)!;
    if (subtree > stability.get(node)!) {
      isCluster.set(node, false);
      stability.set(node, subtree);
    } else {
      for (const sub of bfsFromClusterTree(clusterTree, node)) {
        if (sub !== node) isCluster.set(sub, false);
      }
    }
  }
  const clusters = new Set<number>();
  for (const [c, v] of isCluster) if (v) clusters.add(c);
  const sortedClusters = Array.from(clusters).sort((a, b) => a - b);
  const clusterMap = new Map<number, number>(sortedClusters.map((c, i) => [c, i]));

  // _do_labelling
  let rootCluster = Infinity;
  let maxParent = -Infinity;
  for (const r of tree) {
    rootCluster = Math.min(rootCluster, r.parent);
    maxParent = Math.max(maxParent, r.parent);
  }
  const uf = new TreeUnionFind(maxParent + 1);
  for (const r of tree) if (!clusters.has(r.child)) uf.union(r.parent, r.child);
  const labels = new Array<number>(rootCluster);
  for (let i = 0; i < rootCluster; i++) {
    const c = uf.find(i);
    labels[i] = c !== rootCluster ? clusterMap.get(c)! : -1;
  }

  // get_probabilities
  const probabilities = new Array<number>(rootCluster).fill(0);
  const deaths = maxLambdas(tree);
  for (const r of tree) {
    const point = r.child;
    if (point >= rootCluster) continue;
    const num = labels[point];
    if (num === -1) continue;
    const maxLambda = deaths[sortedClusters[num]];
    if (maxLambda === 0 || !Number.isFinite(r.value)) probabilities[point] = 1;
    else probabilities[point] = Math.min(r.value, maxLambda) / maxLambda;
  }
  return { labels, probabilities };
}

/** scikit-learn's `TreeUnionFind` (union by rank, recursive path compression). */
class TreeUnionFind {
  private parent: Int32Array;
  private rank: Int32Array;

  constructor(size: number) {
    this.parent = Int32Array.from({ length: size }, (_, i) => i);
    this.rank = new Int32Array(size);
  }

  union(x: number, y: number): void {
    const xr = this.find(x);
    const yr = this.find(y);
    if (this.rank[xr] < this.rank[yr]) this.parent[xr] = yr;
    else if (this.rank[xr] > this.rank[yr]) this.parent[yr] = xr;
    else {
      this.parent[yr] = xr;
      this.rank[xr] += 1;
    }
  }

  find(x: number): number {
    let root = x;
    while (this.parent[root] !== root) root = this.parent[root];
    while (this.parent[x] !== root) {
      const next = this.parent[x];
      this.parent[x] = root;
      x = next;
    }
    return root;
  }
}
