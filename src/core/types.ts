/** A dense 2-D numeric matrix: `rows = samples`, `columns = features`. */
export type Matrix = number[][];

/** Read-only view of a matrix, accepted by every public API. */
export type MatrixLike = ReadonlyArray<ArrayLike<number>>;

/** A 1-D numeric vector. */
export type Vector = number[];

/** Read-only view of a vector, accepted by every public API. */
export type VectorLike = ArrayLike<number>;

/** Options shared by every detector. */
export interface DetectorOptions {
  /**
   * Expected proportion of outliers in the training data, in `(0, 0.5]`.
   * Used to set {@link BaseDetector.threshold} and therefore {@link BaseDetector.labels}.
   * @defaultValue 0.1
   */
  contamination?: number;
}

/** Options for detectors that use randomness. */
export interface RandomOptions {
  /**
   * Seed for the internal pseudo-random generator. Use a fixed value for
   * reproducible results. When omitted a random seed is drawn.
   */
  randomState?: number;
}

/** How {@link BaseDetector.predictProba} turns raw scores into probabilities. */
export type ProbaMethod = 'linear' | 'unify';
