import { BaseDetector } from '../core/base';
import type { DetectorOptions, Matrix, RandomOptions, Vector } from '../core/types';
import { sqeuclidean } from '../utils/distance';
import { RandomState } from '../utils/random';
import { checkParameter } from '../utils/validation';

/** `np.finfo(float).eps`, PyOD's `MIN_FLOAT` guard in the isolation ratio. */
const MIN_FLOAT = 2.220446049250313e-16;

export interface INNEOptions extends DetectorOptions, RandomOptions {
  /**
   * Number of sets of hyperspheres (ensemble members).
   * @defaultValue 200
   */
  nEstimators?: number;
  /**
   * Number of samples (hypersphere centres) drawn for each ensemble member:
   * - `'auto'`: `min(8, nSamples)`;
   * - a number in `(0, 1]`: that fraction of the training samples
   *   (`floor(maxSamples * nSamples)`);
   * - an integer `> 1`: that many samples (capped at `nSamples`).
   * At least 2 centres are needed.
   * @defaultValue 'auto'
   */
  maxSamples?: 'auto' | number;
}

/**
 * Isolation-based anomaly detection using Nearest-Neighbor Ensembles (iNNE).
 *
 * Each ensemble member draws `maxSamples` training points as centres; each
 * centre gets a hypersphere whose radius is the distance to its nearest other
 * centre. A point covered by at least one hypersphere takes the isolation
 * score `1 - r(nn(c)) / r(c)` of the smallest covering hypersphere `c`
 * (`nn(c)` being the nearest centre of `c`); uncovered points score 1. The
 * outlier score is the mean isolation score over the ensemble. Radii are
 * squared Euclidean distances, as in PyOD.
 *
 * Port of `pyod.models.inne.INNE`. Sampling uses outlierjs's own random
 * generator, so scores match PyOD statistically rather than exactly. Unlike
 * PyOD (which then returns NaN scores), fitting with fewer than two centres
 * per member throws.
 *
 * Reference: Bandaragoda, Ting, Albrecht, Liu, Zhu & Wells (2018),
 * "Isolation-based anomaly detection using nearest-neighbor ensembles",
 * Computational Intelligence 34(4).
 *
 * @example
 * ```ts
 * const det = new INNE({ nEstimators: 100, randomState: 0 }).fit(Xtrain);
 * det.decisionFunction(Xtest);
 * ```
 */
export class INNE extends BaseDetector {
  readonly nEstimators: number;
  readonly maxSamples: 'auto' | number;
  readonly randomState?: number;

  /** Actual number of centres per ensemble member. */
  maxSamplesFitted = 0;
  /** Hypersphere centres: `centroids[estimator][centre]` is a training row. */
  centroids: Matrix[] = [];
  /** Squared radius of each hypersphere, `[estimator][centre]`. */
  centroidsRadius: Matrix = [];
  /** Isolation score of each hypersphere, `[estimator][centre]`. */
  ratio: Matrix = [];

  constructor({ nEstimators = 200, maxSamples = 'auto', randomState, ...rest }: INNEOptions = {}) {
    super(rest);
    if (!Number.isInteger(nEstimators) || nEstimators < 1) {
      throw new RangeError(`nEstimators must be a positive integer, got ${nEstimators}.`);
    }
    if (maxSamples !== 'auto') {
      if (typeof maxSamples !== 'number' || Number.isNaN(maxSamples)) {
        throw new TypeError(`maxSamples must be 'auto' or a number, got ${String(maxSamples)}.`);
      }
      if (maxSamples <= 1) checkParameter(maxSamples, 'maxSamples', 0, 1, { includeLo: false });
      else if (!Number.isInteger(maxSamples)) {
        throw new RangeError(
          `maxSamples must be a fraction in (0, 1] or an integer > 1, got ${maxSamples}.`,
        );
      }
    }
    this.nEstimators = nEstimators;
    this.maxSamples = maxSamples;
    this.randomState = randomState;
  }

  protected _fit(X: Matrix): Vector {
    const n = X.length;
    let m: number;
    if (this.maxSamples === 'auto') m = Math.min(8, n);
    else if (this.maxSamples <= 1) m = Math.floor(this.maxSamples * n);
    else m = Math.min(this.maxSamples, n);
    if (m < 2) {
      throw new RangeError(
        `INNE needs at least 2 centres per estimator; maxSamples=${String(this.maxSamples)} ` +
          `gives ${m} for ${n} samples.`,
      );
    }
    this.maxSamplesFitted = m;
    const rnd = new RandomState(this.randomState);
    this.centroids = [];
    this.centroidsRadius = [];
    this.ratio = [];
    for (let e = 0; e < this.nEstimators; e++) {
      const idx = rnd.choice(n, m, false);
      const C = idx.map((i) => X[i].slice());
      const radius = new Array<number>(m).fill(Infinity);
      const nn = new Array<number>(m).fill(0);
      for (let i = 0; i < m; i++) {
        for (let j = 0; j < m; j++) {
          if (i === j) continue;
          const dij = sqeuclidean(C[i], C[j]);
          if (dij < radius[i]) {
            radius[i] = dij;
            nn[i] = j;
          }
        }
      }
      this.centroids.push(C);
      this.centroidsRadius.push(radius);
      this.ratio.push(radius.map((r, i) => 1 - (radius[nn[i]] + MIN_FLOAT) / (r + MIN_FLOAT)));
    }
    return this.score(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.score(X);
  }

  private score(X: Matrix): Vector {
    const out = new Array<number>(X.length).fill(0);
    for (let e = 0; e < this.nEstimators; e++) {
      const C = this.centroids[e];
      const radius = this.centroidsRadius[e];
      const ratio = this.ratio[e];
      for (let i = 0; i < X.length; i++) {
        let best = -1;
        for (let c = 0; c < C.length; c++) {
          if (sqeuclidean(X[i], C[c]) <= radius[c] && (best < 0 || radius[c] < radius[best])) {
            best = c;
          }
        }
        out[i] += best < 0 ? 1 : ratio[best];
      }
    }
    return out.map((s) => s / this.nEstimators);
  }
}
