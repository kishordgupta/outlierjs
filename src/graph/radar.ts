import type { DetectorOptions, Matrix, Vector } from '../core/types';
import { checkParameter } from '../utils/validation';
import { inv } from '../utils/linalg';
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

/** Options for {@link Radar}. */
export interface RadarOptions extends DetectorOptions {
  /**
   * Frobenius-norm penalty on `W` (regularization), `> 0`.
   * @defaultValue 1.0
   */
  alpha?: number;
  /**
   * Residual regularization strength, `>= 0`: controls both the L2,1 row
   * sparsity and the graph-Laplacian smoothing of `R`.
   * Scale-sensitive; typical range 0.001-0.1.
   * @defaultValue 0.01
   */
  gamma?: number;
  /**
   * Number of alternating optimization iterations (integer >= 1).
   * @defaultValue 100
   */
  maxIter?: number;
}

/**
 * Radar: residual analysis for anomaly detection in attributed networks.
 *
 * Models the node features as `X ≈ W X + R`, with `W` a learned `n x n`
 * matrix predicting each node's attributes from the other nodes':
 * `min ||X - WX - R||_F^2 + alpha ||W||_F^2 + gamma (||R||_{2,1} + tr(R^T L R))`,
 * `L` the graph Laplacian. Alternates the closed-form ridge update
 * `W = (X - R) X^T (X X^T + alpha I)^{-1}` with Laplacian smoothing
 * `(I + gamma L)^{-1} (X - W X)` and L2,1 shrinkage of `R`.
 * A node's score is the L2 norm of its residual row. Requires node features
 * (`graph.x`).
 *
 * **Transductive**: it scores the nodes of the fitted graph only
 * ({@link decisionScores}, {@link labels}); `decisionFunction` / `predict` throw,
 * as in PyOD.
 *
 * Port of `pyod.models.pyg_radar.Radar`. Instead of forming the `n x n`
 * matrix `W` and inverting `X X^T + alpha I` at every iteration (`O(n^3)`),
 * this port uses the identity
 * `X - W X = alpha X (X^T X + alpha I)^{-1} + R (I - alpha (X^T X + alpha I)^{-1})`,
 * which only needs one `d x d` inverse, and inverts `(I + gamma L)` once.
 * The result is mathematically identical to PyOD (and avoids the cancellation
 * in `X - W X`); scores agree to floating-point rounding. `alpha` must
 * therefore be positive (PyOD's `inv` fails for `alpha = 0` whenever
 * `X X^T` is singular, i.e. `n > d`).
 *
 * Reference: Li, J., Dani, H., Hu, X. and Liu, H., 2017. Radar: Residual
 * Analysis for Anomaly Detection in Attributed Networks. IJCAI, pp. 2152-2158.
 *
 * @example
 * ```ts
 * import { Radar } from 'outlierjs';
 * const graph = { x: features, edgeIndex: [sources, targets] as [number[], number[]] };
 * const det = new Radar({ gamma: 0.01 }).fit(graph);
 * det.decisionScores; // residual norm of each node
 * ```
 */
export class Radar extends BaseGraphDetector {
  /** Frobenius-norm penalty on `W`. */
  readonly alpha: number;
  /** Residual regularization strength. */
  readonly gamma: number;
  /** Number of iterations. */
  readonly maxIter: number;

  constructor({ alpha = 1.0, gamma = 0.01, maxIter = 100, ...rest }: RadarOptions = {}) {
    super(rest);
    checkParameter(alpha, 'alpha', 0, Infinity, { includeLo: false });
    checkParameter(gamma, 'gamma', 0, Infinity);
    checkMaxIter(maxIter);
    this.alpha = alpha;
    this.gamma = gamma;
    this.maxIter = maxIter;
  }

  protected _fit(g: GraphData): Vector {
    if (!g.x) throw new TypeError('Radar requires node features (graph.x).');
    const X = g.x;
    const n = g.numNodes;
    const d = g.nFeatures;

    // N = alpha (X^T X + alpha I)^{-1};  X - W X = X N + R (I - N)
    const Gm: Matrix = Array.from({ length: d }, (_, a) => {
      const r = new Array<number>(d).fill(0);
      r[a] = this.alpha;
      return r;
    });
    for (const row of X) {
      for (let a = 0; a < d; a++) {
        const xa = row[a];
        for (let b = 0; b < d; b++) Gm[a][b] += xa * row[b];
      }
    }
    const N = inv(Gm).map((row) => row.map((v) => this.alpha * v));
    const M = N.map((row, a) => row.map((v, b) => (a === b ? 1 : 0) - v));
    const XN = matmul(X, N);
    const Sinv = smoothingInverse(laplacian(g), this.gamma);

    let R: Matrix = Array.from({ length: n }, () => new Array<number>(d).fill(0));
    for (let it = 0; it < this.maxIter; it++) {
      const RM = matmul(R, M);
      const P = XN.map((row, i) => row.map((v, j) => v + RM[i][j]));
      R = l21Shrink(matmul(Sinv, P), this.gamma);
    }
    return R.map(rowNorm);
  }
}
