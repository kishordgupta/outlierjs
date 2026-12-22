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

// Graph detectors (transductive)
export { BaseGraphDetector, TransductiveError } from './graph/base-graph';
export { fromEdges, fromAdjacencyList, validateGraphInput } from './graph/graph-utils';
export type { Graph, GraphData, FromEdgesOptions } from './graph/graph-utils';
export { SCAN } from './graph/scan';
export type { SCANOptions } from './graph/scan';
export { ANOMALOUS } from './graph/anomalous';
export type { ANOMALOUSOptions } from './graph/anomalous';
export { Radar } from './graph/radar';
export type { RadarOptions } from './graph/radar';

// Neighbour-based detectors
export { KNN } from './models/knn';
export type { KNNOptions, KNNMethod } from './models/knn';
export { LOF } from './models/lof';
export type { LOFOptions } from './models/lof';
export { COF } from './models/cof';
export type { COFOptions, COFMethod } from './models/cof';
export { SOD } from './models/sod';
export type { SODOptions } from './models/sod';
export { ABOD } from './models/abod';
export type { ABODOptions, ABODMethod } from './models/abod';
export { LOCI } from './models/loci';
export type { LOCIOptions } from './models/loci';
export { SOS } from './models/sos';
export type { SOSOptions } from './models/sos';
export { FeatureBagging } from './models/feature-bagging';
export type {
  FeatureBaggingOptions,
  FeatureBaggingCombination,
  DetectorFactory,
} from './models/feature-bagging';
export { LSCP } from './models/lscp';
export type { LSCPOptions } from './models/lscp';

// Time-series detectors
export {
  BaseTimeSeriesDetector,
  slidingWindows,
  mapScoresToTimestamps,
  aggregateChannelScores,
} from './timeseries/ts-utils';
export type { ScoreAggregation, SeriesLike, TimestampScores } from './timeseries/ts-utils';
export { fft, ifft, rfft, irfft, fftReal } from './timeseries/fft';
export type { ComplexArray } from './timeseries/fft';
export { SpectralResidual } from './timeseries/spectral-residual';
export type { SpectralResidualOptions } from './timeseries/spectral-residual';
export { MatrixProfile, computeMatrixProfile } from './timeseries/matrix-profile';
export type { MatrixProfileOptions } from './timeseries/matrix-profile';
export { KShape } from './timeseries/kshape';
export type { KShapeOptions, ShapeRandom } from './timeseries/kshape';
export { SAND } from './timeseries/sand';
export type { SANDOptions } from './timeseries/sand';
export { TimeSeriesOD } from './timeseries/ts-od';
export type { TimeSeriesODOptions } from './timeseries/ts-od';

// Density, histogram and statistical detectors
export { HBOS } from './models/hbos';
export type { HBOSOptions } from './models/hbos';
export { ECOD } from './models/ecod';
export type { ECODOptions } from './models/ecod';
export { COPOD } from './models/copod';
export type { COPODOptions } from './models/copod';
export { KDE } from './models/kde';
export type { KDEOptions, KDEKernel, KDEMetric, KDEMetricParams } from './models/kde';
export { LODA } from './models/loda';
export type { LODAOptions } from './models/loda';
export { QMCD } from './models/qmcd';
export type { QMCDOptions } from './models/qmcd';
export { LMDD } from './models/lmdd';
export type { LMDDOptions, LMDDMeasure } from './models/lmdd';

// Tree, sampling and clustering detectors
export { IForest } from './models/iforest';
export type { IForestOptions } from './models/iforest';
export { INNE } from './models/inne';
export type { INNEOptions } from './models/inne';
export { Sampling } from './models/sampling';
export type { SamplingOptions } from './models/sampling';
export { ROD } from './models/rod';
export type { RODOptions, RODSubspace, AngleScaler } from './models/rod';
export { CBLOF } from './models/cblof';
export type { CBLOFOptions, ClusteringEstimator, ClusteringResult } from './models/cblof';
export { HDBSCAN } from './models/hdbscan';
export type { HDBSCANOptions, CondensedRow } from './models/hdbscan';
export { KMeans } from './utils/kmeans';
export type { KMeansOptions } from './utils/kmeans';

// Score combination (like pyod.models.combination): combination.average(scores), ...
export * as combination from './models/combination';
export type { BucketCombinationOptions } from './models/combination';

// Linear-algebra and model-based detectors
export { PCA } from './models/pca';
export type { PCAOptions, PCASvdSolver } from './models/pca';
export { KPCA } from './models/kpca';
export type { KPCAOptions, KPCAKernel } from './models/kpca';
export { GMM } from './models/gmm';
export type { GMMOptions, GMMCovarianceType, GMMInitParams, GMMCovariances } from './models/gmm';
export { CD } from './models/cd';
export type { CDOptions } from './models/cd';
export { MCD } from './models/mcd';
export type { MCDOptions } from './models/mcd';
export { OCSVM } from './models/ocsvm';
export type { OCSVMOptions } from './models/ocsvm';
export { RGraph } from './models/rgraph';
export type { RGraphOptions } from './models/rgraph';

// Types of public properties on the detectors above
export type { SVMKernel } from './utils/svm';
export type { SparseEncodeAlgorithm, LinearRegression } from './utils/linear-model';
export type { IsolationTree, IsolationTreeFitOptions } from './utils/tree';
