/**
 * outlierjs: outlier and anomaly detection for JavaScript and TypeScript.
 *
 * A port of the classical (non-deep-learning) detectors in PyOD.
 * @packageDocumentation
 */

// Core
export { BaseDetector } from './core/base';
export type {
  Matrix,
  MatrixLike,
  Vector,
  VectorLike,
  DetectorOptions,
  RandomOptions,
  ProbaMethod,
} from './core/types';

// Utilities
export { NotFittedError, checkArray } from './utils/validation';
export { RandomState } from './utils/random';
export { NearestNeighbors } from './utils/neighbors';
export type { NearestNeighborsOptions, KNeighborsResult } from './utils/neighbors';
export { pairwiseDistances, getDistance } from './utils/distance';
export type { Metric, DistanceFn } from './utils/distance';
export { StandardScaler, MinMaxScaler, RobustScaler, standardizer } from './utils/scaler';
export { rocAuc, precisionAtN } from './utils/metrics';

// Detectors
export { MAD } from './models/mad';
export type { MADOptions } from './models/mad';
