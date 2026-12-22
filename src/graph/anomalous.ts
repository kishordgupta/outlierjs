import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { checkParameter } from '../utils/validation';
import { matmul } from '../utils/array';
import { BaseGraphDetector } from './base-graph';
import {
  checkMaxIter,
  l21Shrink,
  laplacian,
  rowNorm,
  smoothingInverse,
  type GraphData,
} from './graph-utils';

/** Options for {@link ANOMALOUS}. */
export interface ANOMALOUSOptions extends DetectorOptions {
  /**
   * Frobenius-norm penalty on `W` (regularization), `>= 0`.
   * @defaultValue 1.0
   */
  alpha?: number;
  /**
   * Graph-Laplacian smoothing strength on the residual `R`, `>= 0`.
   * @defaultValue 1.0
   */
  gamma?: number;
  /**
   * L2,1-norm penalty on the residual `R` (row sparsity), `>= 0`.
   * Scale-sensitive; typical range 0.001-0.1.
   * @defaultValue 0.01
   */
  lambdaR?: number;
  /**
   * Number of alternating optimization iterations (integer >= 1).
   * @defaultValue 100
   */
  maxIter?: number;
}

/**
 * ANOMALOUS: joint modeling of attributes and structure for anomaly detection
 * on attributed networks.
 *
 * CUR-style decomposition of the (column-normalized) node features
 * `X ≈ X W X + R`, with `W` (`d x n`) selecting representative attributes and
 * nodes:
 * `min ||X - XWX - R||_F^2 + alpha ||W||_F^2 + lambdaR ||R||_{2,1} + gamma tr(R^T L R)`,
 * `L` the graph Laplacian. Each iteration takes a clipped gradient step on `W`
 * (learning rate 0.001), smooths the residual with `(I + gamma L)^{-1}` and
 * applies L2,1 shrinkage. A node's score is the L2 norm of its residual row.
 * Requires node features (`graph.x`).
 *
 * **Transductive**: it scores the nodes of the fitted graph only
 * ({@link decisionScores}, {@link labels}); `decisionFunction` / `predict` throw,
 * as in PyOD.
 *
 * Port of `pyod.models.pyg_anomalous.ANOMALOUS`. `(I + gamma L)` is inverted
 * once instead of solved at every iteration, and products are associated as
 * `X (W X)` (`O(n d^2)` per iteration); both are mathematically identical to
 * PyOD and differ only by floating-point rounding.
 *
 * Reference: Peng, Z., Luo, M., Li, J., Liu, H. and Zheng, Q., 2018.
 * ANOMALOUS: A Joint Modeling Approach for Anomaly Detection on Attributed
 * Networks. IJCAI, pp. 3529-3535.
 *
 * @example
 * ```ts
 * import { ANOMALOUS } from 'outlierjs';
 * const graph = { x: features, edgeIndex: [sources, targets] as [number[], number[]] };
 * const det = new ANOMALOUS({ contamination: 0.05 }).fit(graph);
 * det.labels; // 1 = anomalous node
 * ```
 */
export class ANOMALOUS extends BaseGraphDetector {
  /** Frobenius-norm penalty on `W`. */
  readonly alpha: number;
  /** Laplacian smoothing strength. */
  readonly gamma: number;
  /** L2,1 penalty on the residual. */
  readonly lambdaR: number;
  /** Number of iterations. */
  readonly maxIter: number;

  constructor({
    alpha = 1.0,
    gamma = 1.0,
    lambdaR = 0.01,
    maxIter = 100,
    ...rest
  }: ANOMALOUSOptions = {}) {
    super(rest);
    checkParameter(alpha, 'alpha', 0, Infinity);
    checkParameter(gamma, 'gamma', 0, Infinity);
    checkParameter(lambdaR, 'lambdaR', 0, Infinity);
    checkMaxIter(maxIter);
    this.alpha = alpha;
    this.gamma = gamma;
    this.lambdaR = lambdaR;
    this.maxIter = maxIter;
  }

  protected _fit(g: GraphData): Vector {
    if (!g.x) throw new TypeError('ANOMALOUS requires node features (graph.x).');
    const n = g.numNodes;
    const d = g.nFeatures;
    const X = g.x;

    // Column-normalize the features.
    const norms = new Float64Array(d);
    for (const row of X) for (let j = 0; j < d; j++) norms[j] += row[j] * row[j];
    for (let j = 0; j < d; j++) norms[j] = Math.max(Math.sqrt(norms[j]), 1e-10);
    const Xn: Matrix = X.map((row) => row.map((v, j) => v / norms[j]));

    const Sinv = smoothingInverse(laplacian(g), this.gamma);
    const W: Matrix = Array.from({ length: d }, () => new Array<number>(n).fill(0));
    let R: Matrix = Array.from({ length: n }, () => new Array<number>(d).fill(0));
    const lr = 0.001;
    const res: Matrix = Array.from({ length: n }, () => new Array<number>(d));
    const G = new Float64Array(d * d);

    for (let it = 0; it < this.maxIter; it++) {
      // residual = Xn - Xn W Xn - R
      const XWX = matmul(Xn, matmul(W, Xn));
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < d; j++) res[i][j] = Xn[i][j] - XWX[i][j] - R[i][j];
      }
      // grad_W = -2 Xn^T res Xn^T + 2 alpha W, clipped to unit Frobenius norm
      G.fill(0);
      for (let i = 0; i < n; i++) {
        const xi = Xn[i];
        const ri = res[i];
        for (let a = 0; a < d; a++) {
          const xa = -2.0 * xi[a];
          for (let b = 0; b < d; b++) G[a * d + b] += xa * ri[b];
        }
      }
      const grad: Matrix = Array.from({ length: d }, () => new Array<number>(n));
      let gn = 0;
      for (let a = 0; a < d; a++) {
        for (let c = 0; c < n; c++) {
          const xc = Xn[c];
          let s = 0;
          for (let b = 0; b < d; b++) s += G[a * d + b] * xc[b];
          const v = s + 2.0 * this.alpha * W[a][c];
          grad[a][c] = v;
          gn += v * v;
        }
      }
      gn = Math.sqrt(gn);
      for (let a = 0; a < d; a++) {
        for (let c = 0; c < n; c++) W[a][c] -= lr * (gn > 1.0 ? grad[a][c] / gn : grad[a][c]);
      }

      // R = L21-shrink((I + gamma L)^{-1} (Xn - Xn W Xn))
      const XWX2 = matmul(Xn, matmul(W, Xn));
      const P = Xn.map((row, i) => row.map((v, j) => v - XWX2[i][j]));
      R = l21Shrink(matmul(Sinv, P), this.lambdaR);
    }
    return R.map(rowNorm);
  }
}
