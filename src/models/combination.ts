/**
 * Score combination functions for detector ensembles: pure functions over a
 * score matrix `scores[nSamples][nDetectors]` (one column per detector,
 * ideally standardised first, e.g. with `standardizer`).
 *
 * Port of `pyod.models.combination`, which wraps `combo.models.score_comb`
 * (Zhao, Nasrullah, Hryniewicki & Li (2019), "LSCP: Locally selective
 * combination in parallel outlier ensembles", SDM; Aggarwal & Sathe (2015),
 * "Theoretical foundations and algorithms for outlier ensembles", SIGKDD
 * Explorations).
 * @module
 */
import type { MatrixLike, Vector, VectorLike } from '../core/types';
import { RandomState } from '../utils/random';
import { checkArray, checkVector } from '../utils/validation';

/**
 * Mean score of each sample over the detectors, optionally weighted.
 * @param scores - Score matrix `[nSamples][nDetectors]`.
 * @param estimatorWeights - One non-negative weight per detector.
 * @example
 * ```ts
 * average([[1, 3], [2, 4]]);         // [2, 3]
 * average([[1, 3], [2, 4]], [1, 3]); // [2.5, 3.5]
 * ```
 */
export function average(scores: MatrixLike, estimatorWeights?: VectorLike): Vector {
  const S = checkArray(scores);
  const k = S[0].length;
  if (estimatorWeights === undefined) {
    return S.map((row) => rowSum(row) / k);
  }
  const w = checkVector(estimatorWeights);
  if (w.length !== k) {
    throw new RangeError(
      `estimatorWeights has ${w.length} entries; expected ${k} (one per detector).`,
    );
  }
  const wSum = rowSum(w);
  return S.map((row) => {
    let s = 0;
    for (let j = 0; j < k; j++) s += row[j] * w[j];
    return s / wSum;
  });
}

/**
 * Maximum score of each sample over the detectors.
 * @example
 * ```ts
 * maximization([[1, 3], [5, 4]]); // [3, 5]
 * ```
 */
export function maximization(scores: MatrixLike): Vector {
  return checkArray(scores).map((row) => Math.max(...row));
}

/**
 * Median score of each sample over the detectors (mean of the two middle
 * values for an even number of detectors, as `numpy.median`).
 * @example
 * ```ts
 * median([[1, 3, 2], [5, 4, 9]]); // [2, 5]
 * ```
 */
export function median(scores: MatrixLike): Vector {
  return checkArray(scores).map((row) => {
    const s = Float64Array.from(row).sort();
    const h = s.length >> 1;
    return s.length % 2 === 1 ? s[h] : (s[h - 1] + s[h]) / 2;
  });
}

/**
 * Weighted majority vote over binary (or integer) labels from several
 * detectors. Ties go to the smallest label (scikit-learn's `weighted_mode`).
 * @param scores - Label matrix `[nSamples][nDetectors]` of integers.
 * @param weights - One weight per detector; defaults to all ones.
 * @example
 * ```ts
 * majorityVote([[0, 1, 1], [0, 0, 1]]); // [1, 0]
 * ```
 */
export function majorityVote(scores: MatrixLike, weights?: VectorLike): Vector {
  const S = checkArray(scores);
  const k = S[0].length;
  for (const row of S) {
    for (const v of row) {
      if (!Number.isInteger(v)) {
        throw new TypeError(`majorityVote expects integer labels, got ${v}.`);
      }
    }
  }
  const w = weights === undefined ? new Array<number>(k).fill(1) : checkVector(weights);
  if (w.length !== k) {
    throw new RangeError(`weights has ${w.length} entries; expected ${k} (one per detector).`);
  }
  return S.map((row) => {
    const tally = new Map<number, number>();
    row.forEach((v, j) => tally.set(v, (tally.get(v) ?? 0) + w[j]));
    let best = NaN;
    let bestCount = 0;
    for (const v of Array.from(tally.keys()).sort((a, b) => a - b)) {
      const c = tally.get(v)!;
      if (Number.isNaN(best) || c > bestCount) {
        best = v;
        bestCount = c;
      }
    }
    return best;
  });
}

/** Options of {@link aom} and {@link moa}. */
export interface BucketCombinationOptions {
  /**
   * Number of buckets (subgroups of detectors), in `[2, nDetectors]`.
   * @defaultValue 5
   */
  nBuckets?: number;
  /**
   * `'static'`: `nDetectors / nBuckets` detectors per bucket (must divide
   * evenly); `'dynamic'`: each bucket draws a random size in
   * `[2, floor(nDetectors / 2))` (needs at least 6 detectors).
   * @defaultValue 'static'
   */
  method?: 'static' | 'dynamic';
  /**
   * In `'static'` mode, draw each bucket independently (detectors may appear
   * in several buckets) instead of partitioning a random permutation.
   * @defaultValue false
   */
  bootstrapEstimators?: boolean;
  /** Seed of the random generator. @defaultValue undefined (random seed) */
  randomState?: number;
}

/**
 * Average of Maximum (AOM): detectors are split at random into `nBuckets`
 * buckets; the result is the mean over buckets of each bucket's maximum score.
 *
 * Port of `combo.models.score_comb.aom`. Buckets are drawn with outlierjs's
 * random generator, from a single stream (combo reseeds every bucket with
 * the same integer `random_state`, so its bootstrap/dynamic buckets are all
 * identical; here they differ).
 * @example
 * ```ts
 * aom(scores, { nBuckets: 5, randomState: 0 });
 * ```
 */
export function aom(scores: MatrixLike, options: BucketCombinationOptions = {}): Vector {
  return bucketCombine('aom', scores, options);
}

/**
 * Maximum of Average (MOA): detectors are split at random into `nBuckets`
 * buckets; the result is the maximum over buckets of each bucket's mean score.
 *
 * Port of `combo.models.score_comb.moa` (see {@link aom} for the randomness).
 * @example
 * ```ts
 * moa(scores, { nBuckets: 5, randomState: 0 });
 * ```
 */
export function moa(scores: MatrixLike, options: BucketCombinationOptions = {}): Vector {
  return bucketCombine('moa', scores, options);
}

function bucketCombine(
  mode: 'aom' | 'moa',
  scores: MatrixLike,
  {
    nBuckets = 5,
    method = 'static',
    bootstrapEstimators = false,
    randomState,
  }: BucketCombinationOptions,
): Vector {
  const S = checkArray(scores);
  const k = S[0].length;
  if (!Number.isInteger(nBuckets) || nBuckets < 2 || nBuckets > k) {
    throw new RangeError(`nBuckets must be an integer in [2, ${k}] (nDetectors), got ${nBuckets}.`);
  }
  const rnd = new RandomState(randomState);
  const buckets: number[][] = [];
  if (method === 'static') {
    if (k % nBuckets !== 0) {
      throw new RangeError(
        `nDetectors (${k}) / nBuckets (${nBuckets}) has a remainder; not allowed in static mode.`,
      );
    }
    const per = k / nBuckets;
    if (!bootstrapEstimators) {
      const perm = rnd.permutation(k);
      for (let b = 0; b < nBuckets; b++) buckets.push(perm.slice(b * per, (b + 1) * per));
    } else {
      for (let b = 0; b < nBuckets; b++) buckets.push(rnd.choice(k, per, false));
    }
  } else if (method === 'dynamic') {
    const hi = Math.floor(k / 2);
    if (hi <= 2) {
      throw new RangeError(`method 'dynamic' needs at least 6 detectors, got ${k}.`);
    }
    for (let b = 0; b < nBuckets; b++) buckets.push(rnd.choice(k, rnd.randint(2, hi), false));
  } else {
    throw new RangeError(`method must be 'static' or 'dynamic', got '${String(method)}'.`);
  }
  return S.map((row) => {
    const per = buckets.map((idx) => {
      if (mode === 'aom') {
        let m = -Infinity;
        for (const j of idx) if (row[j] > m) m = row[j];
        return m;
      }
      let s = 0;
      for (const j of idx) s += row[j];
      return s / idx.length;
    });
    return mode === 'aom' ? rowSum(per) / per.length : Math.max(...per);
  });
}

function rowSum(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i];
  return s;
}
