import type { DetectorOptions, Vector } from '../core/types';
import { checkParameter } from '../utils/validation';
import { BaseGraphDetector } from './base-graph';
import { toSparseAdj, type GraphData } from './graph-utils';

/** Options for {@link SCAN}. */
export interface SCANOptions extends DetectorOptions {
  /**
   * Structural similarity threshold in `[0, 1]`: edge `(u, v)` is an
   * epsilon-edge if `sigma(u, v) >= epsilon`.
   * @defaultValue 0.5
   */
  epsilon?: number;
  /**
   * Minimum number of epsilon-neighbours for a node to be a core (integer >= 1).
   * @defaultValue 2
   */
  mu?: number;
}

/**
 * SCAN: Structural Clustering Algorithm for Networks, used as a node outlier
 * detector. **Structure only**: node features are ignored, so the graph may
 * omit `x` (give `numNodes` instead).
 *
 * Computes the structural similarity
 * `sigma(u, v) = |N[u] ∩ N[v]| / sqrt(|N[u]| |N[v]|)` (closed neighbourhoods)
 * on every edge, marks nodes with at least `mu` epsilon-neighbours as cores,
 * clusters cores through epsilon-edges, then scores:
 * cores `max(0, 1 - nEps / max(2 mu, 1))`; hubs (non-cores adjacent to two or
 * more clusters) `0.5 + 0.5 (1 - meanSim)`; other nodes (outliers)
 * `1 + (1 - meanSim)`, where `meanSim` is the mean similarity over the node's
 * edges. A graph without edges scores every node 1.
 *
 * **Transductive**: it scores the nodes of the fitted graph only
 * ({@link decisionScores}, {@link labels}); `decisionFunction` / `predict` throw,
 * as in PyOD.
 *
 * Port of `pyod.models.pyg_scan.SCAN`.
 *
 * Reference: Xu, X., Yuruk, N., Feng, Z. and Schweiger, T.A.J., 2007.
 * SCAN: A Structural Clustering Algorithm for Networks. KDD, pp. 824-833.
 *
 * @example
 * ```ts
 * import { SCAN, fromEdges } from 'outlierjs';
 * const graph = fromEdges([[0, 1], [1, 2], [2, 0], [2, 3]], { undirected: true });
 * const det = new SCAN({ epsilon: 0.5, mu: 2 }).fit(graph);
 * det.decisionScores; // node 3 (pendant) scores highest
 * ```
 */
export class SCAN extends BaseGraphDetector {
  /** Structural similarity threshold. */
  readonly epsilon: number;
  /** Minimum number of epsilon-neighbours of a core. */
  readonly mu: number;

  constructor({ epsilon = 0.5, mu = 2, ...rest }: SCANOptions = {}) {
    super(rest);
    checkParameter(epsilon, 'epsilon', 0, 1);
    if (!Number.isInteger(mu) || mu < 1) {
      throw new RangeError(`mu must be an integer >= 1, got ${mu}.`);
    }
    this.epsilon = epsilon;
    this.mu = mu;
  }

  protected _fit(g: GraphData): Vector {
    const n = g.numNodes;
    if (g.src.length === 0) return new Array<number>(n).fill(1);

    const { indptr, indices, data } = toSparseAdj(g);

    // Closed out-neighbourhoods N[u] = out-neighbours ∪ {u}, sorted.
    const closed: Int32Array[] = new Array(n);
    const invSqrt = new Float64Array(n);
    for (let u = 0; u < n; u++) {
      const row = indices.subarray(indptr[u], indptr[u + 1]);
      let nb: Int32Array;
      if (row.includes(u)) nb = row;
      else {
        nb = new Int32Array(row.length + 1);
        let pos = 0;
        while (pos < row.length && row[pos] < u) pos++;
        nb.set(row.subarray(0, pos));
        nb[pos] = u;
        nb.set(row.subarray(pos), pos + 1);
      }
      closed[u] = nb;
      invSqrt[u] = 1.0 / Math.sqrt(nb.length);
    }

    // sim on each stored edge (scaled by its multiplicity, as PyOD's
    // `sim_matrix.multiply(adj)`), epsilon-neighbour counts and mean similarity.
    const nnz = indices.length;
    const sim = new Float64Array(nnz);
    const nEps = new Int32Array(n);
    const meanSim = new Float64Array(n);
    for (let u = 0; u < n; u++) {
      let simSum = 0;
      let deg = 0;
      for (let p = indptr[u]; p < indptr[u + 1]; p++) {
        const v = indices[p];
        const inter = intersectionSize(closed[u], closed[v]);
        const s = invSqrt[u] * inter * invSqrt[v] * data[p];
        sim[p] = s;
        simSum += s;
        deg += data[p];
        if (s >= this.epsilon && s > 0) nEps[u]++;
      }
      meanSim[u] = deg > 0 ? simSum / deg : 0;
    }

    // Cores and their clusters (connected components over core-core epsilon-edges).
    const isCore = new Uint8Array(n);
    for (let u = 0; u < n; u++) if (nEps[u] >= this.mu) isCore[u] = 1;
    const parent = new Int32Array(n);
    for (let u = 0; u < n; u++) parent[u] = u;
    const find = (a: number): number => {
      while (parent[a] !== a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
      }
      return a;
    };
    for (let u = 0; u < n; u++) {
      if (!isCore[u]) continue;
      for (let p = indptr[u]; p < indptr[u + 1]; p++) {
        const v = indices[p];
        if (isCore[v] && sim[p] >= this.epsilon && sim[p] > 0) {
          const ru = find(u);
          const rv = find(v);
          if (ru !== rv) parent[ru] = rv;
        }
      }
    }

    const denom = Math.max(this.mu * 2, 1);
    const scores = new Array<number>(n);
    const seen = new Set<number>();
    for (let u = 0; u < n; u++) {
      if (isCore[u]) {
        scores[u] = Math.max(0.0, 1.0 - nEps[u] / denom);
        continue;
      }
      seen.clear();
      for (let p = indptr[u]; p < indptr[u + 1]; p++) {
        const v = indices[p];
        if (isCore[v]) seen.add(find(v));
      }
      scores[u] = seen.size >= 2 ? 0.5 + 0.5 * (1.0 - meanSim[u]) : 1.0 + (1.0 - meanSim[u]);
    }
    return scores;
  }
}

/** Size of the intersection of two ascending-sorted index arrays. */
function intersectionSize(a: Int32Array, b: Int32Array): number {
  let i = 0;
  let j = 0;
  let c = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      c++;
      i++;
      j++;
    } else if (a[i] < b[j]) i++;
    else j++;
  }
  return c;
}
