import type { DetectorOptions, Matrix, ProbaMethod, Vector } from '../core/types';
import { checkParameter, NotFittedError } from '../utils/validation';
import { erf, mean, percentile, std } from '../utils/stats';
import { validateGraphInput, type Graph, type GraphData } from './graph-utils';

/**
 * Thrown when a transductive graph detector is asked to score a graph:
 * such detectors only score the nodes of the graph they were fitted on
 * (read {@link BaseGraphDetector.decisionScores} / {@link BaseGraphDetector.labels}).
 * PyOD raises `NotImplementedError` in the same situation.
 */
export class TransductiveError extends Error {
  constructor(name: string) {
    super(
      `${name} is a transductive detector: it cannot score new graphs. ` +
        'Use decisionScores / labels after fit().',
    );
    this.name = 'TransductiveError';
  }
}

/**
 * Base class for node-level graph outlier detectors, mirroring PyOD's
 * `BaseDetector` API for graph input ({@link Graph} instead of a feature matrix).
 *
 * Convention: **higher scores mean more abnormal**; one score per node.
 *
 * Subclasses implement {@link _fit}, which returns the node scores of the
 * fitted graph. Inductive detectors also override {@link _decisionFunction}
 * and set {@link transductive} to `false`. For transductive detectors (all of
 * PyOD's classical graph detectors) {@link decisionFunction},
 * {@link predict}, {@link predictProba} and {@link predictConfidence} throw a
 * {@link TransductiveError}, as PyOD does; use {@link decisionScores} and
 * {@link labels} instead.
 *
 * @example
 * ```ts
 * const det = new SCAN({ contamination: 0.1 }).fit(graph);
 * det.decisionScores; // one score per node
 * det.labels;         // 0 = inlier, 1 = outlier
 * ```
 */
export abstract class BaseGraphDetector {
  /** Expected proportion of outlier nodes. */
  readonly contamination: number;

  /** Outlier scores of the nodes of the fitted graph. Set by {@link fit}. */
  decisionScores: Vector = [];
  /** Score above which a node is labelled an outlier. Set by {@link fit}. */
  threshold = NaN;
  /** Binary labels of the nodes of the fitted graph (0 inlier, 1 outlier). Set by {@link fit}. */
  labels: Vector = [];

  /** Number of nodes of the fitted graph. */
  nNodes = 0;
  /** Number of node features of the fitted graph (0 if it had none). */
  nFeatures = 0;

  private fitted = false;
  private scoreMean = 0;
  private scoreStd = 1;

  constructor({ contamination = 0.1 }: DetectorOptions = {}) {
    checkParameter(contamination, 'contamination', 0, 0.5, { includeLo: false });
    this.contamination = contamination;
  }

  /** Human-readable detector name (defaults to the class name). */
  get name(): string {
    return this.constructor.name;
  }

  /** `true` if the detector can only score the graph it was fitted on. */
  get transductive(): boolean {
    return true;
  }

  /**
   * Fit the detector on a graph and score its nodes.
   * @param graph - The graph, see {@link Graph}.
   * @param y - Ignored; kept for API compatibility.
   */
  fit(graph: Graph, y?: ArrayLike<number>): this {
    const g = validateGraphInput(graph);
    this.nNodes = g.numNodes;
    this.nFeatures = g.nFeatures;
    this.processDecisionScores(this._fit(g, y));
    return this;
  }

  /**
   * Raw outlier scores of the nodes of `graph`.
   * @throws {@link TransductiveError} for transductive detectors.
   */
  decisionFunction(graph: Graph): Vector {
    if (this.transductive) throw new TransductiveError(this.name);
    this.checkFitted();
    return this._decisionFunction(validateGraphInput(graph));
  }

  /** Binary labels of the nodes of `graph` (1 if the score exceeds {@link threshold}). */
  predict(graph: Graph): Vector {
    return this.decisionFunction(graph).map((s) => (s > this.threshold ? 1 : 0));
  }

  /** Fit on `graph` and return the node labels. */
  fitPredict(graph: Graph, y?: ArrayLike<number>): Vector {
    return this.fit(graph, y).labels;
  }

  /**
   * Probability of each node being an inlier / outlier: `[[pInlier, pOutlier], ...]`.
   * Same scaling as `BaseDetector.predictProba`.
   */
  predictProba(graph: Graph, method: ProbaMethod = 'linear'): Matrix {
    const test = this.decisionFunction(graph);
    let p: Vector;
    if (method === 'linear') {
      let lo = Infinity;
      let hi = -Infinity;
      for (const s of this.decisionScores) {
        if (s < lo) lo = s;
        if (s > hi) hi = s;
      }
      const r = hi - lo === 0 ? 1 : hi - lo;
      p = test.map((s) => Math.min(1, Math.max(0, (s - lo) / r)));
    } else if (method === 'unify') {
      p = test.map((s) => {
        const c = s - this.scoreMean;
        const z =
          this.scoreStd > 0
            ? c / (this.scoreStd * Math.SQRT2)
            : c > 0
              ? Infinity
              : c < 0
                ? -Infinity
                : 0;
        return Math.min(1, Math.max(0, erf(z)));
      });
    } else {
      throw new RangeError(`Unknown method '${String(method)}'; use 'linear' or 'unify'.`);
    }
    return p.map((q) => [1 - q, q]);
  }

  /**
   * Confidence of each node prediction in `[0, 1]` (Perini et al., 2020),
   * same as `BaseDetector.predictConfidence`.
   */
  predictConfidence(graph: Graph): Vector {
    const test = this.decisionFunction(graph);
    const train = this.decisionScores;
    const n = train.length;
    const sortedTrain = [...train].sort((a, b) => a - b);
    const k = n - Math.floor(n * this.contamination);
    return test.map((s) => {
      let lo = 0;
      let hi = n;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (sortedTrain[mid] <= s) lo = mid + 1;
        else hi = mid;
      }
      const conf = 1 - binomCdf(k, n, (lo + 1) / (n + 2));
      return s > this.threshold ? conf : 1 - conf;
    });
  }

  /** Throws {@link NotFittedError} unless {@link fit} has been called. */
  protected checkFitted(): void {
    if (!this.fitted) throw new NotFittedError(this.name);
  }

  /** Set {@link decisionScores}, {@link threshold} and {@link labels} from node scores. */
  protected processDecisionScores(scores: Vector): void {
    this.decisionScores = scores;
    this.threshold = percentile(scores, 100 * (1 - this.contamination));
    this.labels = scores.map((s) => (s > this.threshold ? 1 : 0));
    this.scoreMean = mean(scores);
    this.scoreStd = std(scores);
    this.fitted = true;
  }

  /** Fit on a validated graph and return the outlier score of every node. */
  protected abstract _fit(graph: GraphData, y?: ArrayLike<number>): Vector;

  /** Score the nodes of a validated graph (inductive detectors only). */
  protected _decisionFunction(graph: GraphData): Vector {
    void graph;
    throw new TransductiveError(this.name);
  }
}

/** Binomial CDF `P(K <= k)` for `K ~ Bin(n, p)`, computed in log space. */
function binomCdf(k: number, n: number, p: number): number {
  if (k < 0) return 0;
  if (k >= n) return 1;
  if (p <= 0) return 1;
  if (p >= 1) return 0;
  const lp = Math.log(p);
  const lq = Math.log1p(-p);
  let logC = 0;
  let total = 0;
  for (let i = 0; i <= k; i++) {
    if (i > 0) logC += Math.log((n - i + 1) / i);
    total += Math.exp(logC + i * lp + (n - i) * lq);
  }
  return Math.min(1, total);
}
