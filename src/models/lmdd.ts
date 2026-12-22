import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { pairwiseSum } from '../utils/ecdf';
import { checkParameter } from '../utils/validation';

/** Dissimilarity measure of a set of values used by {@link LMDD}. */
export type LMDDMeasure = 'aad' | 'var' | 'iqr';

export interface LMDDOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of random orderings of the data to try (integer `>= 2`, as in PyOD).
   * @defaultValue 50
   */
  nIter?: number;
  /**
   * Dissimilarity of a set of points, computed over all their feature values:
   * `'aad'` (average absolute deviation), `'var'` (variance) or `'iqr'`
   * (interquartile range).
   * @defaultValue 'aad'
   */
  disMeasure?: LMDDMeasure;
}

/**
 * Linear Method for Deviation-based outlier Detection (LMDD).
 *
 * Processes the samples sequentially and finds the sample whose addition
 * increases the dissimilarity of the set the most (the "exception set"),
 * repeated over `nIter` random orderings. Scores are smoothing factors
 * (dissimilarity reduction times cardinality), PyOD's variant of the method
 * that outputs one score per sample.
 *
 * Port of `pyod.models.lmdd.LMDD`. The random orderings use the same
 * Mersenne-Twister stream and shuffle algorithm as NumPy's legacy
 * `RandomState`, and the dissimilarity measures reproduce NumPy / SciPy's
 * summation order, so for an integer `randomState` in `[0, 2^32)` the scores
 * match PyOD's exactly. As in PyOD, `decisionFunction(X)` scores `X` on its
 * own (the training data is not used).
 *
 * Reference: Arning, A., Agrawal, R. & Raghavan, P. (1996). A Linear Method
 * for Deviation Detection in Large Databases. KDD, 164-169.
 *
 * @example
 * ```ts
 * const det = new LMDD({ disMeasure: 'var', randomState: 42 }).fit(Xtrain);
 * det.decisionScores; // higher = more abnormal
 * ```
 */
export class LMDD extends BaseDetector {
  /** Number of random orderings. */
  readonly nIter: number;
  /** Dissimilarity measure. */
  readonly disMeasure: LMDDMeasure;
  /** Seed in `[0, 2^32)`; drawn at random when not given. */
  readonly randomState: number;
  private readonly measure: (v: Float64Array) => number;

  constructor({ nIter = 50, disMeasure = 'aad', randomState, ...rest }: LMDDOptions = {}) {
    super(rest);
    if (typeof nIter !== 'number' || !Number.isInteger(nIter)) {
      throw new TypeError(`nIter should be an integer, got ${String(nIter)}.`);
    }
    // PyOD's check_parameter(n_iter, low=1) is exclusive: n_iter >= 2.
    checkParameter(nIter, 'nIter', 1, Infinity, { includeLo: false });
    if (typeof disMeasure !== 'string') {
      throw new TypeError(`disMeasure should be a string, got ${String(disMeasure)}.`);
    }
    if (disMeasure !== 'aad' && disMeasure !== 'var' && disMeasure !== 'iqr') {
      throw new RangeError(
        `Unknown dissimilarity measure '${disMeasure}'; use 'aad', 'var' or 'iqr'.`,
      );
    }
    if (randomState !== undefined) {
      if (!Number.isInteger(randomState) || randomState < 0 || randomState > 0xffffffff) {
        throw new RangeError(`randomState must be an integer in [0, 2^32), got ${randomState}.`);
      }
    }
    this.nIter = nIter;
    this.disMeasure = disMeasure;
    this.randomState = randomState ?? Math.floor(Math.random() * 2 ** 32);
    this.measure = disMeasure === 'aad' ? aad : disMeasure === 'var' ? variance : iqr;
  }

  protected _fit(X: Matrix): Vector {
    return this.smoothingFactors(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.smoothingFactors(X);
  }

  /** PyOD's `__sf`: maximal dissimilarity over random orderings times cardinality. */
  private smoothingFactors(X: Matrix): Vector {
    const n = X.length;
    const dis = new Array<number>(n).fill(0);
    const card = new Array<number>(n).fill(0);
    // PyOD first runs one pass in the original order, but its result only
    // touches `card_` entries whose `dis_` stays 0, so it cannot change the scores.
    let rng = new MT19937(this.randomState);
    const indices = Array.from({ length: n }, (_, i) => i);
    const ordered: Matrix = new Array(n);
    const res = new Array<number>(n);
    for (let it = 0; it < this.nIter; it++) {
      rng.shuffle(indices);
      for (let p = 0; p < n; p++) ordered[p] = X[indices[p]];
      const r = this.dissimilarity(ordered);
      let positives = 0;
      for (let p = 0; p < n; p++) {
        res[indices[p]] = r[p];
        if (r[p] > 0) positives++;
      }
      const currentCard = n - positives;
      for (let i = 0; i < n; i++) {
        if (res[i] > dis[i]) {
          dis[i] = res[i];
          card[i] = currentCard;
        }
      }
      rng = new MT19937((rng.firstKey() + 1) >>> 0);
    }
    return dis.map((v, i) => v * card[i]);
  }

  /** PyOD's `__dis`: dissimilarity in the sequence of growing prefix sets. */
  private dissimilarity(X: Matrix): Vector {
    const n = X.length;
    const d = X[0].length;
    const flat = new Float64Array(n * d);
    for (let i = 0; i < n; i++) flat.set(X[i], i * d);
    const m = this.measure;
    const res = new Array<number>(n).fill(0);
    let varMax = -Infinity;
    let j = 0;
    let prev = m(flat.subarray(0, d));
    for (let i = 1; i < n; i++) {
      const cur = m(flat.subarray(0, (i + 1) * d));
      const v = cur - prev;
      prev = cur;
      if (v > varMax) {
        varMax = v;
        j = i;
      }
    }
    if (varMax > res[j]) {
      res[j] = varMax;
      const a = new Float64Array((j + 1) * d);
      const b = new Float64Array((j + 2) * d);
      a.set(flat.subarray(0, j * d));
      b.set(flat.subarray(0, (j + 1) * d));
      for (let k = j + 1; k < n; k++) {
        const row = flat.subarray(k * d, (k + 1) * d);
        a.set(row, j * d);
        b.set(row, (j + 1) * d);
        const diff = m(a) - m(b);
        if (diff >= 0) res[k] = diff + varMax;
      }
    }
    return res;
  }
}

/** Average absolute deviation, as PyOD's numba `_aad` (sequential sums). */
function aad(v: Float64Array): number {
  const n = v.length;
  let s = 0;
  for (let i = 0; i < n; i++) s += v[i];
  const mean = s / n;
  let t = 0;
  for (let i = 0; i < n; i++) t += Math.abs(v[i] - mean);
  return t / n;
}

/** `numpy.var` of all values (pairwise summation). */
function variance(v: Float64Array): number {
  const n = v.length;
  const mean = pairwiseSum(v) / n;
  const sq = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = v[i] - mean;
    sq[i] = t * t;
  }
  return pairwiseSum(sq) / n;
}

/** `scipy.stats.iqr` of all values (`'linear'` quantiles, Hyndman-Fan type 7). */
function iqr(v: Float64Array): number {
  const y = Float64Array.from(v).sort();
  return quantile7(y, 0.75) - quantile7(y, 0.25);
}

function quantile7(y: Float64Array, p: number): number {
  const n = y.length;
  const jg = p * n + (1 - p);
  const jp1 = Math.floor(jg);
  let j = jp1 - 1;
  let g = jg % 1;
  if (j < 0) g = 0;
  j = Math.min(Math.max(j, 0), n - 1);
  const k = Math.min(Math.max(jp1, 0), n - 1);
  return (1 - g) * y[j] + g * y[k];
}

/**
 * Mersenne Twister (MT19937) with NumPy's legacy `RandomState` integer
 * seeding and `shuffle`, so that LMDD's random orderings match PyOD's.
 */
class MT19937 {
  private readonly mt = new Uint32Array(624);
  private idx = 624;

  constructor(seed: number) {
    const mt = this.mt;
    mt[0] = seed >>> 0;
    for (let i = 1; i < 624; i++) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      // 1812433253 * prev + i, modulo 2^32, without losing precision
      mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
  }

  /** First word of the state vector (`get_state()[1][0]` in NumPy). */
  firstKey(): number {
    return this.mt[0];
  }

  private twist(): void {
    const mt = this.mt;
    for (let i = 0; i < 624; i++) {
      const y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff);
      mt[i] = mt[(i + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
    this.idx = 0;
  }

  nextUint32(): number {
    if (this.idx >= 624) this.twist();
    let y = this.mt[this.idx++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  /** Uniform integer in `[0, max]` by masked rejection (NumPy's `random_interval`). */
  interval(max: number): number {
    if (max === 0) return 0;
    let mask = max;
    mask |= mask >>> 1;
    mask |= mask >>> 2;
    mask |= mask >>> 4;
    mask |= mask >>> 8;
    mask |= mask >>> 16;
    mask >>>= 0;
    let v: number;
    do v = (this.nextUint32() & mask) >>> 0;
    while (v > max);
    return v;
  }

  /** In-place Fisher-Yates shuffle, identical to `RandomState.shuffle` on a 1-D array. */
  shuffle(a: number[]): void {
    for (let i = a.length - 1; i > 0; i--) {
      const j = this.interval(i);
      const t = a[i];
      a[i] = a[j];
      a[j] = t;
    }
  }
}
