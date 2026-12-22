import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { takeColumns } from '../utils/array';
import { NearestNeighbors } from '../utils/neighbors';
import { RandomState } from '../utils/random';
import { standardizer } from '../utils/scaler';
import { pearson } from '../utils/stats';
import { checkParameter } from '../utils/validation';

export interface LSCPOptions extends DetectorOptions, RandomOptions {
  /**
   * Unfitted base detectors (at least two). LSCP fits them on the training
   * data. Prefer detectors with comparable score scales; scores are
   * standardised before combination.
   */
  detectorList: BaseDetector[];
  /**
   * Number of training samples defining the local region of a sample
   * (recommended range `[30, 200]`); reduced to `nSamples` when larger.
   * @defaultValue 30
   */
  localRegionSize?: number;
  /**
   * Largest fraction of features used for each random local-region projection,
   * in `(0, 1]` (larger values are reduced to 1).
   * @defaultValue 1
   */
  localMaxFeatures?: number;
  /**
   * Number of histogram bins used to select the competent detectors;
   * reduced to the number of detectors when larger.
   * @defaultValue 10
   */
  nBins?: number;
}

/**
 * Locally Selective Combination of Parallel Outlier Ensembles (LSCP).
 *
 * For each sample, a local region of training samples is found by
 * neighbour search in random feature subspaces. Base detectors are ranked by
 * the Pearson correlation between their (standardised) training scores and a
 * pseudo ground truth (the maximum over detectors) inside that region, and
 * the scores of the most competent detectors (the most populated histogram
 * bin of correlations) are averaged.
 *
 * Port of `pyod.models.lscp.LSCP`. The random number generator differs from
 * NumPy's, so the random feature subspaces (and the scores) differ from
 * PyOD's for the same seed. As in PyOD, the generator is kept after
 * {@link fit} and advanced by every {@link decisionFunction} call.
 *
 * Reference: Zhao, Nasrullah, Hryniewicki & Li (2019), "LSCP: Locally
 * selective combination in parallel outlier ensembles", SDM.
 *
 * @example
 * ```ts
 * const lscp = new LSCP({
 *   detectorList: [new LOF({ nNeighbors: 15 }), new LOF({ nNeighbors: 25 })],
 *   randomState: 42,
 * }).fit(Xtrain);
 * lscp.decisionFunction(Xtest);
 * ```
 */
export class LSCP extends BaseDetector {
  readonly detectorList: BaseDetector[];
  readonly localRegionSize: number;
  readonly localMaxFeatures: number;
  readonly nBins: number;
  readonly randomState: number | undefined;
  /** Minimum of the recommended local region size. */
  readonly localRegionMin = 30;
  /** Maximum of the recommended local region size. */
  readonly localRegionMax = 200;
  /** Smallest fraction of features per local-region projection. */
  readonly localMinFeatures = 0.5;
  /** Number of random projections used to build each local region. */
  readonly localRegionIterations = 20;
  /** A training sample joins the local region if it is a neighbour in more than this many projections. */
  readonly localRegionThreshold = 10;
  /** Number of most populated histogram bins whose detectors are selected. */
  readonly nSelected = 1;
  /** Number of histogram bins actually used. */
  nBinsFit = 0;
  /** Training data. */
  XTrainNorm: Matrix = [];
  /** Training scores of the base detectors, `[nSamples][nDetectors]`. */
  trainScores: Matrix = [];
  /** Pseudo ground truth: max standardised training score per sample. */
  trainingPseudoLabel: Vector = [];
  private rng: RandomState | null = null;

  constructor({
    detectorList,
    localRegionSize = 30,
    localMaxFeatures = 1.0,
    nBins = 10,
    randomState,
    ...rest
  }: LSCPOptions) {
    super(rest);
    if (!Array.isArray(detectorList) || detectorList.length < 2) {
      throw new RangeError('detectorList must contain at least 2 detectors.');
    }
    for (const d of detectorList) {
      if (!(d instanceof BaseDetector)) {
        throw new TypeError('Every entry of detectorList must be a BaseDetector instance.');
      }
    }
    if (!Number.isInteger(localRegionSize) || localRegionSize < 1) {
      throw new RangeError(`localRegionSize must be a positive integer, got ${localRegionSize}.`);
    }
    checkParameter(localMaxFeatures, 'localMaxFeatures', 0, Infinity, { includeLo: false });
    if (!Number.isInteger(nBins) || nBins < 1) {
      throw new RangeError(`nBins must be a positive integer, got ${nBins}.`);
    }
    this.detectorList = detectorList;
    this.localRegionSize = localRegionSize;
    this.localMaxFeatures = localMaxFeatures;
    this.nBins = nBins;
    this.randomState = randomState;
  }

  /** Number of base detectors. */
  get nClf(): number {
    return this.detectorList.length;
  }

  protected _fit(X: Matrix): Vector {
    if (X.length < 2) throw new RangeError('LSCP needs at least 2 training samples.');
    this.nBinsFit = Math.min(this.nBins, this.nClf);
    this.rng = new RandomState(this.randomState);
    this.XTrainNorm = X;
    const n = X.length;
    this.trainScores = Array.from({ length: n }, () => new Array<number>(this.nClf));
    this.detectorList.forEach((det, k) => {
      det.fit(X);
      det.decisionScores.forEach((s, i) => (this.trainScores[i][k] = s));
    });
    const { minF, maxF, useAll } = this.localRegionParams();
    if (!useAll && minF >= maxF) {
      throw new RangeError(
        `localMaxFeatures (${this.localMaxFeatures}) leaves no room to draw a feature subset of ${X[0].length} features.`,
      );
    }
    return this.scores(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.scores(X);
  }

  private localRegionParams(): { minF: number; maxF: number; size: number; useAll: boolean } {
    const n = this.XTrainNorm.length;
    const d = this.XTrainNorm[0].length;
    const maxFrac = Math.min(this.localMaxFeatures, 1.0);
    const minFrac = d * this.localMinFeatures < 1 ? 1.0 : this.localMinFeatures;
    return {
      minF: Math.trunc(d * minFrac),
      maxF: Math.trunc(d * maxFrac),
      size: Math.min(this.localRegionSize, n),
      useAll: maxFrac === minFrac,
    };
  }

  private scores(X: Matrix): Vector {
    const regions = this.localRegions(X);
    const nClf = this.nClf;
    const testScores: Matrix = Array.from({ length: X.length }, () => new Array<number>(nClf));
    this.detectorList.forEach((det, k) => {
      det.decisionFunction(X).forEach((s, i) => (testScores[i][k] = s));
    });
    const [trainNorm, testNormMaybe] = standardizer(this.trainScores, testScores);
    const testNorm = testNormMaybe as Matrix;
    this.trainingPseudoLabel = trainNorm.map((r) => Math.max(...r));

    const out = new Array<number>(X.length);
    const corr = new Array<number>(nClf);
    regions.forEach((region, i) => {
      const truth = region.map((j) => this.trainingPseudoLabel[j]);
      for (let d = 0; d < nClf; d++) {
        corr[d] = pearsonClipped(
          truth,
          region.map((j) => trainNorm[j][d]),
        );
      }
      const competent = this.competentDetectors(corr);
      let s = 0;
      for (const d of competent) s += testNorm[i][d];
      out[i] = s / competent.length;
    });
    return out;
  }

  /** Training-sample indices of the local region of each row of `X`. */
  private localRegions(X: Matrix): number[][] {
    const rng = this.rng as RandomState;
    const train = this.XTrainNorm;
    const d = train[0].length;
    const { minF, maxF, size, useAll } = this.localRegionParams();
    const lists: number[][] = X.map(() => []);
    for (let it = 0; it < this.localRegionIterations; it++) {
      let features: number[] | null = null;
      if (!useAll) {
        const nf = rng.randint(minF, maxF);
        features = rng.choice(d, nf);
      }
      const nn = new NearestNeighbors({ nNeighbors: size, metric: 'euclidean' }).fit(
        features ? takeColumns(train, features) : train,
      );
      const { indices } = nn.kneighbors(features ? takeColumns(X, features) : X, size);
      indices.forEach((ind, j) => lists[j].push(...ind));
    }
    return lists.map((list) => {
      const counts = new Map<number, number>();
      for (const item of list) counts.set(item, (counts.get(item) ?? 0) + 1);
      let decrease = 0;
      let tmp = select(counts, this.localRegionThreshold);
      while (tmp.length < 2) {
        decrease++;
        if (decrease >= this.localRegionThreshold) {
          throw new Error('LSCP could not build a local region with at least 2 samples.');
        }
        tmp = select(counts, this.localRegionThreshold - decrease);
      }
      return tmp;
    });
  }

  /** Detectors in the most populated bin(s) of the correlation histogram. */
  private competentDetectors(scores: Vector): number[] {
    const s = scores.map((v) => (Number.isNaN(v) ? 0 : v));
    const { hist, edges } = histogram(s, this.nBinsFit);
    let mx = -Infinity;
    for (const h of hist) if (h > mx) mx = h;
    const out: number[] = [];
    hist.forEach((h, b) => {
      if (h >= mx) {
        s.forEach((v, k) => {
          if (v >= edges[b] && v <= edges[b + 1]) out.push(k);
        });
      }
    });
    return out;
  }
}

function select(counts: Map<number, number>, threshold: number): number[] {
  const out: number[] = [];
  for (const [item, c] of counts) if (c > threshold) out.push(item);
  return out;
}

/** `scipy.stats.pearsonr(a, b)[0]`: NaN for constant input, clipped to [-1, 1]. */
function pearsonClipped(a: Vector, b: Vector): number {
  const r = pearson(a, b);
  return Number.isNaN(r) ? r : Math.max(-1, Math.min(1, r));
}

/** `numpy.histogram(v, bins)` with equal-width bins over `[min, max]`. */
function histogram(v: Vector, bins: number): { hist: number[]; edges: number[] } {
  let first = Infinity;
  let last = -Infinity;
  for (const x of v) {
    if (x < first) first = x;
    if (x > last) last = x;
  }
  if (first === last) {
    first -= 0.5;
    last += 0.5;
  }
  // numpy.linspace(first, last, bins + 1)
  const step = (last - first) / bins;
  const edges = Array.from({ length: bins + 1 }, (_, i) => i * step + first);
  edges[bins] = last;
  const hist = new Array<number>(bins).fill(0);
  const denom = last - first;
  for (const x of v) {
    let idx = Math.trunc(((x - first) / denom) * bins);
    if (idx === bins) idx--;
    if (x < edges[idx]) idx--;
    if (x >= edges[idx + 1] && idx !== bins - 1) idx++;
    hist[idx]++;
  }
  return { hist, edges };
}
