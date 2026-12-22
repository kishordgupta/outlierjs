import type { Matrix, VectorLike } from '../core/types';
import type { RandomState } from './random';

/** Euler-Mascheroni constant (`numpy.euler_gamma`). */
const EULER_GAMMA = 0.5772156649015329;
/** scikit-learn's `FEATURE_THRESHOLD`: features with a smaller range are constant. */
const FEATURE_THRESHOLD = 1e-7;
/** scikit-learn's `EPSILON` (`np.finfo('double').eps`) used for the impurity stop rule. */
const EPSILON = 2.220446049250313e-16;

/**
 * Average path length of an unsuccessful search in a binary search tree of
 * `n` nodes, `c(n)` in Liu et al. (2008). Port of scikit-learn's
 * `sklearn.ensemble._iforest._average_path_length` for one value.
 */
export function averagePathLength(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + EULER_GAMMA) - (2 * (n - 1)) / n;
}

/** Options for {@link IsolationTree.fit}. */
export interface IsolationTreeFitOptions {
  /** Columns of `X` the tree may split on (indices into the full feature set). */
  features: VectorLike;
  /** Training rows (indices into `X`); duplicates are allowed (bootstrap). */
  sampleIndices: VectorLike;
  /** Maximum depth of the tree (the root is at depth 0). */
  maxDepth: number;
  /**
   * Regression targets (one per row of `X`). scikit-learn fits the isolation
   * trees on uniform random targets; they only drive the impurity stop rule
   * and the (impurity-based) feature importances.
   */
  y: VectorLike;
  /** Random generator used for the feature and threshold draws. */
  random: RandomState;
}

/**
 * A single isolation tree: a port of scikit-learn's `ExtraTreeRegressor` with
 * `splitter='random'`, `max_features=1` (the configuration used by
 * `IsolationForest`), stored as flat arrays.
 *
 * At each node a feature is drawn uniformly among the features that are not
 * constant within the node (range `<= 1e-7`), and the threshold is drawn
 * uniformly in `[min, max)` of that feature; samples with `x <= threshold` go
 * left. A node becomes a leaf when it reaches `maxDepth`, holds fewer than two
 * distinct samples, has (numerically) zero target impurity, or all its
 * features are constant. Sample multiplicities (bootstrap) act as weights, as
 * in scikit-learn, so `nNodeSamples` counts distinct samples.
 */
export class IsolationTree {
  /** Split feature of each node (index into the full feature set), `-1` for leaves. */
  feature: number[] = [];
  /** Split threshold of each node (`NaN` for leaves). */
  threshold: number[] = [];
  /** Left child of each node, `-1` for leaves. */
  left: number[] = [];
  /** Right child of each node, `-1` for leaves. */
  right: number[] = [];
  /** Depth of each node (root = 0). */
  depth: number[] = [];
  /** Number of distinct training samples reaching each node. */
  nNodeSamples: number[] = [];
  /** Total sample weight (multiplicity) reaching each node. */
  weightedNNodeSamples: number[] = [];
  /** Weighted variance of the targets at each node. */
  impurity: number[] = [];

  /** Number of nodes. */
  get nodeCount(): number {
    return this.feature.length;
  }

  /** Grow the tree on rows `sampleIndices` of `X` (values already rounded as wanted). */
  fit(X: Matrix, { features, sampleIndices, maxDepth, y, random }: IsolationTreeFitOptions): this {
    // Collapse duplicates into weights, keeping the order of first appearance.
    const weightOf = new Map<number, number>();
    for (let i = 0; i < sampleIndices.length; i++) {
      const s = sampleIndices[i];
      weightOf.set(s, (weightOf.get(s) ?? 0) + 1);
    }
    const samples = Array.from(weightOf.keys()).sort((a, b) => a - b);
    const weights = new Float64Array(X.length);
    for (const [s, w] of weightOf) weights[s] = w;

    const feats = Array.from(features);
    const nFeat = feats.length;
    const candidates = new Array<number>(nFeat);
    // Depth-first construction, like scikit-learn's DepthFirstTreeBuilder.
    const stack: Array<{
      start: number;
      end: number;
      depth: number;
      parent: number;
      isLeft: boolean;
    }> = [{ start: 0, end: samples.length, depth: 0, parent: -1, isLeft: false }];
    while (stack.length > 0) {
      const { start, end, depth, parent, isLeft } = stack.pop()!;
      const node = this.addNode(parent, isLeft, depth);
      let wSum = 0;
      let wy = 0;
      let wy2 = 0;
      for (let i = start; i < end; i++) {
        const s = samples[i];
        const w = weights[s];
        wSum += w;
        wy += w * y[s];
        wy2 += w * y[s] * y[s];
      }
      const mean = wy / wSum;
      const imp = wy2 / wSum - mean * mean;
      const n = end - start;
      this.nNodeSamples[node] = n;
      this.weightedNNodeSamples[node] = wSum;
      this.impurity[node] = imp;

      if (depth >= maxDepth || n < 2 || imp <= EPSILON) continue;

      // Draw features uniformly (without replacement) until a non-constant one is found.
      for (let k = 0; k < nFeat; k++) candidates[k] = feats[k];
      let remaining = nFeat;
      let f = -1;
      let lo = 0;
      let hi = 0;
      while (remaining > 0) {
        const j = random.randint(remaining);
        const cand = candidates[j];
        candidates[j] = candidates[remaining - 1];
        remaining--;
        let mn = Infinity;
        let mx = -Infinity;
        for (let i = start; i < end; i++) {
          const v = X[samples[i]][cand];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        if (mx <= mn + FEATURE_THRESHOLD) continue;
        f = cand;
        lo = mn;
        hi = mx;
        break;
      }
      if (f < 0) continue; // every feature is constant in this node

      let thr = lo + (hi - lo) * random.random();
      if (thr === hi) thr = lo;
      // Partition samples[start:end] so that x <= thr comes first.
      let p = start;
      let q = end;
      while (p < q) {
        if (X[samples[p]][f] <= thr) p++;
        else {
          q--;
          const t = samples[p];
          samples[p] = samples[q];
          samples[q] = t;
        }
      }
      this.feature[node] = f;
      this.threshold[node] = thr;
      // Push right first so the left subtree is built first (node ids as in sklearn).
      stack.push({ start: p, end, depth: depth + 1, parent: node, isLeft: false });
      stack.push({ start, end: p, depth: depth + 1, parent: node, isLeft: true });
    }
    return this;
  }

  /** Index of the leaf reached by `x`. */
  apply(x: ArrayLike<number>): number {
    let node = 0;
    while (this.left[node] !== -1) {
      node = x[this.feature[node]] <= this.threshold[node] ? this.left[node] : this.right[node];
    }
    return node;
  }

  /**
   * Unnormalised impurity-based feature importances (scikit-learn's
   * `Tree.compute_feature_importances(normalize=True)`), over `nFeatures` columns.
   */
  featureImportances(nFeatures: number): number[] {
    const imp = new Array<number>(nFeatures).fill(0);
    for (let node = 0; node < this.nodeCount; node++) {
      const l = this.left[node];
      if (l === -1) continue;
      const r = this.right[node];
      imp[this.feature[node]] +=
        this.weightedNNodeSamples[node] * this.impurity[node] -
        this.weightedNNodeSamples[l] * this.impurity[l] -
        this.weightedNNodeSamples[r] * this.impurity[r];
    }
    const root = this.weightedNNodeSamples[0];
    let total = 0;
    for (let j = 0; j < nFeatures; j++) {
      imp[j] /= root;
      total += imp[j];
    }
    if (total > 0) for (let j = 0; j < nFeatures; j++) imp[j] /= total;
    return imp;
  }

  private addNode(parent: number, isLeft: boolean, depth: number): number {
    const id = this.feature.length;
    this.feature.push(-1);
    this.threshold.push(NaN);
    this.left.push(-1);
    this.right.push(-1);
    this.depth.push(depth);
    this.nNodeSamples.push(0);
    this.weightedNNodeSamples.push(0);
    this.impurity.push(0);
    if (parent >= 0) {
      if (isLeft) this.left[parent] = id;
      else this.right[parent] = id;
    }
    return id;
  }
}

/**
 * Indices that sort `v` ascending, reproducing NumPy's default
 * `np.argsort(v)` (`kind='quicksort'`, an introsort that is **not** stable)
 * including its order among ties. Algorithms such as HDBSCAN depend on that
 * order, so use this where matching NumPy exactly matters.
 */
export function argsortNumpy(v: VectorLike): number[] {
  const num = v.length;
  const t = Array.from({ length: num }, (_, i) => i);
  if (num < 2) return t;
  const swap = (i: number, j: number): void => {
    const x = t[i];
    t[i] = t[j];
    t[j] = x;
  };
  let pl = 0;
  let pr = num - 1;
  const stack: number[] = [];
  const depthStack: number[] = [];
  let msb = 0;
  for (let u = num; u > 1; u >>>= 1) msb++;
  let cdepth = 2 * msb;
  for (;;) {
    if (cdepth < 0) {
      heapArgsort(v, t, pl, pr - pl + 1);
    } else {
      while (pr - pl > 15) {
        const pm = pl + ((pr - pl) >> 1);
        if (v[t[pm]] < v[t[pl]]) swap(pm, pl);
        if (v[t[pr]] < v[t[pm]]) swap(pr, pm);
        if (v[t[pm]] < v[t[pl]]) swap(pm, pl);
        const vp = v[t[pm]];
        let pi = pl;
        let pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do pi++;
          while (v[t[pi]] < vp);
          do pj--;
          while (vp < v[t[pj]]);
          if (pi >= pj) break;
          swap(pi, pj);
        }
        swap(pi, pr - 1);
        if (pi - pl < pr - pi) {
          stack.push(pi + 1, pr);
          pr = pi - 1;
        } else {
          stack.push(pl, pi - 1);
          pl = pi + 1;
        }
        depthStack.push(--cdepth);
      }
      for (let pi = pl + 1; pi <= pr; pi++) {
        const vi = t[pi];
        const vp = v[vi];
        let pj = pi;
        while (pj > pl && vp < v[t[pj - 1]]) {
          t[pj] = t[pj - 1];
          pj--;
        }
        t[pj] = vi;
      }
    }
    if (stack.length === 0) break;
    pr = stack.pop()!;
    pl = stack.pop()!;
    cdepth = depthStack.pop()!;
  }
  return t;
}

/** NumPy's `aheapsort` on `t[off : off + n]` (fallback of the introsort). */
function heapArgsort(v: VectorLike, t: number[], off: number, n: number): void {
  const a = (k: number): number => off + k - 1; // 1-based heap indexing
  for (let l = n >> 1; l > 0; l--) {
    const tmp = t[a(l)];
    let i = l;
    let j = l << 1;
    while (j <= n) {
      if (j < n && v[t[a(j)]] < v[t[a(j + 1)]]) j++;
      if (v[tmp] < v[t[a(j)]]) {
        t[a(i)] = t[a(j)];
        i = j;
        j += j;
      } else break;
    }
    t[a(i)] = tmp;
  }
  while (n > 1) {
    const tmp = t[a(n)];
    t[a(n)] = t[a(1)];
    n--;
    let i = 1;
    let j = 2;
    while (j <= n) {
      if (j < n && v[t[a(j)]] < v[t[a(j + 1)]]) j++;
      if (v[tmp] < v[t[a(j)]]) {
        t[a(i)] = t[a(j)];
        i = j;
        j += j;
      } else break;
    }
    t[a(i)] = tmp;
  }
}
