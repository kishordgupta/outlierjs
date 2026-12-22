import type { Matrix, MatrixLike } from '../core/types';
import { checkArray } from '../utils/validation';
import { inv } from '../utils/linalg';

/**
 * A graph given to the graph detectors (`SCAN`, `ANOMALOUS`, `Radar`).
 *
 * This is the JS counterpart of a PyTorch Geometric `Data` object
 * (`x`, `edge_index`, `num_nodes`), which is what PyOD's graph models accept.
 *
 * - `edgeIndex` is a COO edge list: edge `k` goes from node `edgeIndex[0][k]`
 *   to node `edgeIndex[1][k]` (0-based). Like PyG, an **undirected** graph must
 *   list each edge in both directions (use {@link fromEdges} with
 *   `undirected: true` to do that for you). Duplicate edges count twice and
 *   self-loops are kept, exactly as in PyOD.
 * - `x` holds the node features, shape `[numNodes, nFeatures]`. It is optional
 *   for structure-only detectors (`SCAN`).
 * - `numNodes` defaults to `x.length`, else to the largest node index + 1.
 *
 * @example
 * ```ts
 * // path 0 - 1 - 2 with 2-d node features
 * const graph: Graph = {
 *   x: [[0, 1], [1, 0], [5, 5]],
 *   edgeIndex: [
 *     [0, 1, 1, 2],
 *     [1, 0, 2, 1],
 *   ],
 * };
 * ```
 */
export interface Graph {
  /** Node features, shape `[numNodes, nFeatures]`. */
  x?: MatrixLike;
  /** COO edge list `[sources, targets]`, both of length `nEdges`. */
  edgeIndex: readonly [ArrayLike<number>, ArrayLike<number>];
  /** Number of nodes. Defaults to `x.length`, else to `max(edgeIndex) + 1`. */
  numNodes?: number;
}

/** A validated graph, as used internally by the graph detectors. */
export interface GraphData {
  /** Node features rounded to float32 like PyOD (`null` if not given). */
  x: Matrix | null;
  /** Edge sources. */
  src: Int32Array;
  /** Edge targets. */
  dst: Int32Array;
  /** Number of nodes. */
  numNodes: number;
  /** Number of node features (0 when `x` is `null`). */
  nFeatures: number;
}

/** Compressed sparse row adjacency matrix (indices sorted within each row). */
export interface CsrAdjacency {
  /** Row pointers, length `numNodes + 1`. */
  indptr: Int32Array;
  /** Column indices. */
  indices: Int32Array;
  /** Edge weights (number of times an edge appears in `edgeIndex`). */
  data: Float64Array;
  /** Number of nodes. */
  n: number;
}

/**
 * Validate a {@link Graph} and return it in the internal form, mirroring
 * `pyod.models._pyg_utils.validate_graph_input`.
 *
 * As in PyOD (which builds a `torch.FloatTensor`), node features are rounded
 * to 32-bit floats, so results match PyOD bit-for-bit on the input side.
 *
 * @throws TypeError / RangeError for malformed input (ragged or non-finite
 *   features, non-integer or out-of-range node indices, mismatched lengths).
 */
export function validateGraphInput(graph: Graph): GraphData {
  if (!graph || typeof graph !== 'object') {
    throw new TypeError('Expected a graph object { x?, edgeIndex, numNodes? }.');
  }
  const ei = graph.edgeIndex;
  if (!ei || typeof ei.length !== 'number' || ei.length !== 2 || !ei[0] || !ei[1]) {
    throw new TypeError('edgeIndex must be a pair [sources, targets] of node-index arrays.');
  }
  const [s, t] = ei;
  if (s.length !== t.length) {
    throw new RangeError(
      `edgeIndex sources and targets differ in length (${s.length} vs ${t.length}).`,
    );
  }

  let x: Matrix | null = null;
  if (graph.x !== undefined && graph.x !== null) {
    x = checkArray(graph.x);
    for (const row of x) for (let j = 0; j < row.length; j++) row[j] = Math.fround(row[j]);
  }

  const nEdges = s.length;
  const src = new Int32Array(nEdges);
  const dst = new Int32Array(nEdges);
  let maxIdx = -1;
  for (let k = 0; k < nEdges; k++) {
    const u = Number(s[k]);
    const v = Number(t[k]);
    if (!Number.isInteger(u) || !Number.isInteger(v) || u < 0 || v < 0) {
      throw new RangeError(
        `edgeIndex[:, ${k}] = (${s[k]}, ${t[k]}) is not a pair of non-negative integers.`,
      );
    }
    src[k] = u;
    dst[k] = v;
    if (u > maxIdx) maxIdx = u;
    if (v > maxIdx) maxIdx = v;
  }

  let numNodes: number;
  if (graph.numNodes !== undefined) {
    numNodes = graph.numNodes;
    if (!Number.isInteger(numNodes) || numNodes < 1) {
      throw new RangeError(`numNodes must be a positive integer, got ${numNodes}.`);
    }
    if (x && x.length !== numNodes) {
      throw new RangeError(`x has ${x.length} rows but numNodes is ${numNodes}.`);
    }
  } else if (x) {
    numNodes = x.length;
  } else {
    if (maxIdx < 0) {
      throw new RangeError('Cannot infer the number of nodes: give numNodes or x.');
    }
    numNodes = maxIdx + 1;
  }
  if (maxIdx >= numNodes) {
    throw new RangeError(
      `edgeIndex refers to node ${maxIdx}, but the graph has ${numNodes} nodes.`,
    );
  }
  return { x, src, dst, numNodes, nFeatures: x ? x[0].length : 0 };
}

/**
 * Sparse adjacency in CSR form, like `pyod.models._pyg_utils.to_sparse_adj`
 * (`scipy.sparse.csr_matrix` built from COO): duplicate edges are summed and
 * column indices are sorted within each row.
 */
export function toSparseAdj(g: GraphData): CsrAdjacency {
  const n = g.numNodes;
  const m = g.src.length;
  const counts = new Int32Array(n + 1);
  for (let k = 0; k < m; k++) counts[g.src[k] + 1]++;
  for (let i = 0; i < n; i++) counts[i + 1] += counts[i];
  const cols = new Int32Array(m);
  const fill = counts.slice(0, n);
  for (let k = 0; k < m; k++) cols[fill[g.src[k]]++] = g.dst[k];

  const indptr = new Int32Array(n + 1);
  const indices: number[] = [];
  const data: number[] = [];
  for (let i = 0; i < n; i++) {
    const row = cols.subarray(counts[i], counts[i + 1]).sort();
    for (let k = 0; k < row.length; k++) {
      if (k > 0 && row[k] === row[k - 1]) data[data.length - 1] += 1;
      else {
        indices.push(row[k]);
        data.push(1);
      }
    }
    indptr[i + 1] = indices.length;
  }
  return { indptr, indices: Int32Array.from(indices), data: Float64Array.from(data), n };
}

/**
 * Dense adjacency, like `pyod.models._pyg_utils.to_dense_adj_numpy`:
 * `adj[u][v] = 1` for every edge (duplicates are not summed).
 */
export function toDenseAdj(g: GraphData): Matrix {
  const n = g.numNodes;
  const A: Matrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let k = 0; k < g.src.length; k++) A[g.src[k]][g.dst[k]] = 1;
  return A;
}

/**
 * Dense weighted adjacency `A` (duplicates summed, as in `to_sparse_adj(...).toarray()`)
 * and the graph Laplacian `L = D - A` with `D = diag(rowSums(A))`.
 */
export function laplacian(g: GraphData): Matrix {
  const adj = toSparseAdj(g);
  const n = adj.n;
  const L: Matrix = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++) {
    let deg = 0;
    for (let p = adj.indptr[i]; p < adj.indptr[i + 1]; p++) deg += adj.data[p];
    for (let p = adj.indptr[i]; p < adj.indptr[i + 1]; p++) L[i][adj.indices[p]] -= adj.data[p];
    L[i][i] += deg;
  }
  return L;
}

/** Options for {@link fromEdges}. */
export interface FromEdgesOptions {
  /** Node features, shape `[numNodes, nFeatures]`. */
  x?: MatrixLike;
  /** Number of nodes (defaults as in {@link Graph}). */
  numNodes?: number;
  /**
   * Add the reverse of every edge (PyG's convention for undirected graphs).
   * @defaultValue false
   */
  undirected?: boolean;
}

/**
 * Build a {@link Graph} from a list of `[source, target]` pairs.
 *
 * @example
 * ```ts
 * const g = fromEdges([[0, 1], [1, 2]], { undirected: true, x: [[0], [1], [2]] });
 * // g.edgeIndex = [[0, 1, 1, 2], [1, 2, 0, 1]]
 * ```
 */
export function fromEdges(
  edges: ReadonlyArray<readonly [number, number]>,
  { x, numNodes, undirected = false }: FromEdgesOptions = {},
): Graph {
  const s: number[] = [];
  const t: number[] = [];
  for (const [u, v] of edges) {
    s.push(u);
    t.push(v);
  }
  if (undirected) {
    for (const [u, v] of edges) {
      s.push(v);
      t.push(u);
    }
  }
  const g: Graph = { edgeIndex: [s, t] };
  if (x !== undefined) g.x = x;
  if (numNodes !== undefined) g.numNodes = numNodes;
  return g;
}

/**
 * Build a {@link Graph} from an adjacency list: `neighbors[u]` lists the
 * targets of the edges leaving `u`. For an undirected graph list every edge
 * at both ends. The number of nodes is `neighbors.length`.
 *
 * @example
 * ```ts
 * const g = fromAdjacencyList([[1], [0, 2], [1]], [[0], [1], [2]]);
 * ```
 */
export function fromAdjacencyList(
  neighbors: ReadonlyArray<ArrayLike<number>>,
  x?: MatrixLike,
): Graph {
  const s: number[] = [];
  const t: number[] = [];
  neighbors.forEach((nb, u) => {
    for (let k = 0; k < nb.length; k++) {
      s.push(u);
      t.push(nb[k]);
    }
  });
  const g: Graph = { edgeIndex: [s, t], numNodes: neighbors.length };
  if (x !== undefined) g.x = x;
  return g;
}

/** `(I + gamma L)^{-1}`, the graph-aware smoothing operator of ANOMALOUS and Radar. */
export function smoothingInverse(L: Matrix, gamma: number): Matrix {
  return inv(L.map((row, i) => row.map((v, j) => (i === j ? 1 : 0) + gamma * v)));
}

/** Row-wise L2,1 proximal step: `R_i = max(0, 1 - lambda / (2 max(||P_i||, 1e-10))) P_i`. */
export function l21Shrink(P: Matrix, lambda: number): Matrix {
  return P.map((row) => {
    const nrm = Math.max(rowNorm(row), 1e-10);
    const shrink = Math.max(0.0, 1.0 - lambda / (2.0 * nrm));
    return row.map((v) => shrink * v);
  });
}

/** Euclidean norm of a row. */
export function rowNorm(row: ArrayLike<number>): number {
  let s = 0;
  for (let j = 0; j < row.length; j++) s += row[j] * row[j];
  return Math.sqrt(s);
}

/** Validate a `maxIter` option (integer >= 1). */
export function checkMaxIter(maxIter: number): void {
  if (!Number.isInteger(maxIter) || maxIter < 1) {
    throw new RangeError(`maxIter must be an integer >= 1, got ${maxIter}.`);
  }
}
