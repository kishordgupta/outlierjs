import {
  ABOD,
  CBLOF,
  CD,
  COF,
  COPOD,
  ECOD,
  FeatureBagging,
  GMM,
  HBOS,
  HDBSCAN,
  IForest,
  INNE,
  KDE,
  KNN,
  KPCA,
  KShape,
  LMDD,
  LOCI,
  LODA,
  LOF,
  LSCP,
  MCD,
  MatrixProfile,
  OCSVM,
  PCA,
  QMCD,
  RGraph,
  ROD,
  SAND,
  SOD,
  SOS,
  Sampling,
  SpectralResidual,
  TimeSeriesOD,
  type BaseDetector,
} from '../src/index';

export type ParamValue = number | string;
export type Params = Record<string, ParamValue>;

export interface ParamSpec {
  key: string;
  label: string;
  kind: 'int' | 'float' | 'select';
  default: ParamValue;
  min?: number;
  max?: number;
  step?: number;
  options?: string[];
}

export interface DetectorSpec {
  id: string;
  /** Class name exported by outlierjs. */
  name: string;
  title: string;
  group: string;
  params: ParamSpec[];
  /** Uses a random number generator (gets `randomState`). */
  random?: boolean;
  /** Slow to score: run last in the comparison grid. */
  slow?: boolean;
  /**
   * `decisionFunction(X)` scores the batch `X` on its own, as in PyOD, so a
   * score map over the plane would be meaningless: only the data is scored.
   */
  batch?: boolean;
  /** Coarser score map for detectors that are slow per point. */
  gridRes?: number;
  create(p: Params, contamination: number): BaseDetector;
  /** Extra source lines needed before the constructor call in the code sample. */
  codeOptions?(p: Params): string[];
}

const SEED = 42;
const k = (def = 10, max = 50): ParamSpec => ({
  key: 'nNeighbors',
  label: 'Neighbours (k)',
  kind: 'int',
  default: def,
  min: 2,
  max,
  step: 1,
});
const n = (p: Params, key: string) => Number(p[key]);
const s = (p: Params, key: string) => String(p[key]);

export const TABULAR: DetectorSpec[] = [
  // Proximity
  {
    id: 'knn',
    name: 'KNN',
    title: 'k nearest neighbours',
    group: 'Proximity',
    params: [
      k(),
      {
        key: 'method',
        label: 'Method',
        kind: 'select',
        default: 'largest',
        options: ['largest', 'mean', 'median'],
      },
    ],
    create: (p, c) =>
      new KNN({
        contamination: c,
        nNeighbors: n(p, 'nNeighbors'),
        method: s(p, 'method') as 'largest',
      }),
  },
  {
    id: 'lof',
    name: 'LOF',
    title: 'Local outlier factor',
    group: 'Proximity',
    params: [k(20)],
    create: (p, c) => new LOF({ contamination: c, nNeighbors: n(p, 'nNeighbors') }),
  },
  {
    id: 'cof',
    name: 'COF',
    title: 'Connectivity-based outlier factor',
    group: 'Proximity',
    params: [k(20)],
    batch: true,
    create: (p, c) => new COF({ contamination: c, nNeighbors: n(p, 'nNeighbors') }),
  },
  {
    id: 'sod',
    name: 'SOD',
    title: 'Subspace outlier detection',
    group: 'Proximity',
    params: [
      k(20),
      { key: 'refSet', label: 'Reference set', kind: 'int', default: 10, min: 2, max: 40, step: 1 },
    ],
    batch: true,
    create: (p, c) =>
      new SOD({
        contamination: c,
        nNeighbors: n(p, 'nNeighbors'),
        refSet: Math.min(n(p, 'refSet'), n(p, 'nNeighbors') - 1),
      }),
  },
  {
    id: 'abod',
    name: 'ABOD',
    title: 'Angle-based outlier detection',
    group: 'Proximity',
    params: [k(10, 40)],
    create: (p, c) => new ABOD({ contamination: c, nNeighbors: n(p, 'nNeighbors') }),
  },
  {
    id: 'loci',
    name: 'LOCI',
    title: 'Local correlation integral',
    group: 'Proximity',
    params: [
      { key: 'k', label: 'k (σ multiplier)', kind: 'float', default: 3, min: 1, max: 5, step: 0.5 },
    ],
    batch: true,
    create: (p, c) => new LOCI({ contamination: c, k: n(p, 'k') }),
  },
  {
    id: 'sos',
    name: 'SOS',
    title: 'Stochastic outlier selection',
    group: 'Proximity',
    params: [
      {
        key: 'perplexity',
        label: 'Perplexity',
        kind: 'float',
        default: 4.5,
        min: 1,
        max: 40,
        step: 0.5,
      },
    ],
    batch: true,
    create: (p, c) => new SOS({ contamination: c, perplexity: n(p, 'perplexity') }),
  },
  {
    id: 'hdbscan',
    name: 'HDBSCAN',
    title: 'HDBSCAN / GLOSH',
    group: 'Proximity',
    params: [
      {
        key: 'minClusterSize',
        label: 'Min cluster size',
        kind: 'int',
        default: 5,
        min: 2,
        max: 40,
        step: 1,
      },
    ],
    create: (p, c) => new HDBSCAN({ contamination: c, minClusterSize: n(p, 'minClusterSize') }),
  },
  {
    id: 'cblof',
    name: 'CBLOF',
    title: 'Cluster-based local outlier factor',
    group: 'Proximity',
    params: [
      { key: 'nClusters', label: 'Clusters', kind: 'int', default: 8, min: 2, max: 16, step: 1 },
    ],
    random: true,
    create: (p, c) =>
      new CBLOF({ contamination: c, nClusters: n(p, 'nClusters'), randomState: SEED }),
  },
  {
    id: 'inne',
    name: 'INNE',
    title: 'Isolation with nearest-neighbour ensembles',
    group: 'Proximity',
    params: [
      {
        key: 'nEstimators',
        label: 'Estimators',
        kind: 'int',
        default: 200,
        min: 10,
        max: 400,
        step: 10,
      },
    ],
    random: true,
    create: (p, c) =>
      new INNE({ contamination: c, nEstimators: n(p, 'nEstimators'), randomState: SEED }),
  },
  {
    id: 'sampling',
    name: 'Sampling',
    title: 'Distance to a random sample',
    group: 'Proximity',
    params: [
      {
        key: 'subsetSize',
        label: 'Subset size',
        kind: 'int',
        default: 20,
        min: 2,
        max: 100,
        step: 1,
      },
    ],
    random: true,
    create: (p, c) =>
      new Sampling({ contamination: c, subsetSize: n(p, 'subsetSize'), randomState: SEED }),
  },
  // Probabilistic
  {
    id: 'ecod',
    name: 'ECOD',
    title: 'Empirical-CDF outlier detection',
    group: 'Probabilistic',
    params: [],
    create: (_p, c) => new ECOD({ contamination: c }),
  },
  {
    id: 'copod',
    name: 'COPOD',
    title: 'Copula-based outlier detection',
    group: 'Probabilistic',
    params: [],
    create: (_p, c) => new COPOD({ contamination: c }),
  },
  {
    id: 'hbos',
    name: 'HBOS',
    title: 'Histogram-based outlier score',
    group: 'Probabilistic',
    params: [{ key: 'nBins', label: 'Bins', kind: 'int', default: 10, min: 2, max: 50, step: 1 }],
    create: (p, c) => new HBOS({ contamination: c, nBins: n(p, 'nBins') }),
  },
  {
    id: 'kde',
    name: 'KDE',
    title: 'Kernel density estimation',
    group: 'Probabilistic',
    params: [
      {
        key: 'bandwidth',
        label: 'Bandwidth',
        kind: 'float',
        default: 1,
        min: 0.1,
        max: 3,
        step: 0.1,
      },
    ],
    create: (p, c) => new KDE({ contamination: c, bandwidth: n(p, 'bandwidth') }),
  },
  {
    id: 'gmm',
    name: 'GMM',
    title: 'Gaussian mixture model',
    group: 'Probabilistic',
    params: [
      { key: 'nComponents', label: 'Components', kind: 'int', default: 2, min: 1, max: 8, step: 1 },
    ],
    random: true,
    create: (p, c) =>
      new GMM({ contamination: c, nComponents: n(p, 'nComponents'), randomState: SEED }),
  },
  {
    id: 'mcd',
    name: 'MCD',
    title: 'Minimum covariance determinant',
    group: 'Probabilistic',
    params: [],
    random: true,
    create: (_p, c) => new MCD({ contamination: c, randomState: SEED }),
  },
  {
    id: 'loda',
    name: 'LODA',
    title: 'Lightweight on-line detector',
    group: 'Probabilistic',
    params: [
      {
        key: 'nRandomCuts',
        label: 'Random cuts',
        kind: 'int',
        default: 100,
        min: 5,
        max: 300,
        step: 5,
      },
    ],
    random: true,
    create: (p, c) =>
      new LODA({ contamination: c, nRandomCuts: n(p, 'nRandomCuts'), randomState: SEED }),
  },
  {
    id: 'qmcd',
    name: 'QMCD',
    title: 'Quasi-Monte Carlo discrepancy',
    group: 'Probabilistic',
    params: [],
    create: (_p, c) => new QMCD({ contamination: c }),
  },
  {
    id: 'rod',
    name: 'ROD',
    title: 'Rotation-based outlier detection',
    group: 'Probabilistic',
    params: [],
    create: (_p, c) => new ROD({ contamination: c }),
  },
  {
    id: 'lmdd',
    name: 'LMDD',
    title: 'Linear model deviation',
    group: 'Probabilistic',
    params: [
      { key: 'nIter', label: 'Iterations', kind: 'int', default: 50, min: 5, max: 200, step: 5 },
    ],
    random: true,
    batch: true,
    create: (p, c) => new LMDD({ contamination: c, nIter: n(p, 'nIter'), randomState: SEED }),
  },
  // Linear models
  {
    id: 'pca',
    name: 'PCA',
    title: 'Principal component analysis',
    group: 'Linear model',
    params: [],
    create: (_p, c) => new PCA({ contamination: c }),
  },
  {
    id: 'kpca',
    name: 'KPCA',
    title: 'Kernel PCA',
    group: 'Linear model',
    params: [
      {
        key: 'nComponents',
        label: 'Components',
        kind: 'int',
        default: 10,
        min: 1,
        max: 40,
        step: 1,
      },
      {
        key: 'gamma',
        label: 'RBF gamma',
        kind: 'float',
        default: 0.5,
        min: 0.05,
        max: 5,
        step: 0.05,
      },
    ],
    slow: true,
    create: (p, c) =>
      new KPCA({ contamination: c, nComponents: n(p, 'nComponents'), gamma: n(p, 'gamma') }),
  },
  {
    id: 'ocsvm',
    name: 'OCSVM',
    title: 'One-class SVM',
    group: 'Linear model',
    params: [
      { key: 'nu', label: 'nu', kind: 'float', default: 0.5, min: 0.01, max: 1, step: 0.01 },
      {
        key: 'gamma',
        label: 'RBF gamma',
        kind: 'float',
        default: 0.5,
        min: 0.05,
        max: 5,
        step: 0.05,
      },
    ],
    create: (p, c) => new OCSVM({ contamination: c, nu: n(p, 'nu'), gamma: n(p, 'gamma') }),
  },
  {
    id: 'cd',
    name: 'CD',
    title: "Cook's distance",
    group: 'Linear model',
    params: [],
    create: (_p, c) => new CD({ contamination: c }),
  },
  {
    id: 'rgraph',
    name: 'RGraph',
    title: 'R-graph',
    group: 'Linear model',
    params: [],
    slow: true,
    gridRes: 16,
    create: (_p, c) => new RGraph({ contamination: c }),
  },
  // Ensembles
  {
    id: 'iforest',
    name: 'IForest',
    title: 'Isolation forest',
    group: 'Ensemble',
    params: [
      {
        key: 'nEstimators',
        label: 'Trees',
        kind: 'int',
        default: 100,
        min: 10,
        max: 400,
        step: 10,
      },
    ],
    random: true,
    create: (p, c) =>
      new IForest({ contamination: c, nEstimators: n(p, 'nEstimators'), randomState: SEED }),
  },
  {
    id: 'featurebagging',
    name: 'FeatureBagging',
    title: 'Feature bagging (LOF)',
    group: 'Ensemble',
    params: [
      {
        key: 'nEstimators',
        label: 'Estimators',
        kind: 'int',
        default: 10,
        min: 2,
        max: 40,
        step: 1,
      },
    ],
    random: true,
    create: (p, c) =>
      new FeatureBagging({ contamination: c, nEstimators: n(p, 'nEstimators'), randomState: SEED }),
  },
  {
    id: 'lscp',
    name: 'LSCP',
    title: 'Locally selective combination (LOFs)',
    group: 'Ensemble',
    params: [],
    random: true,
    create: (_p, c) =>
      new LSCP({
        contamination: c,
        detectorList: [5, 10, 15, 20, 30, 40].map((nn) => new LOF({ nNeighbors: nn })),
        randomState: SEED,
      }),
    codeOptions: () => [
      'detectorList: [5, 10, 15, 20, 30, 40].map((k) => new LOF({ nNeighbors: k }))',
    ],
  },
];

export const SERIES: DetectorSpec[] = [
  {
    id: 'mp',
    name: 'MatrixProfile',
    title: 'Matrix profile (STOMP)',
    group: 'Time series',
    params: [
      { key: 'windowSize', label: 'Window', kind: 'int', default: 30, min: 4, max: 120, step: 1 },
    ],
    create: (p, c) => new MatrixProfile({ contamination: c, windowSize: n(p, 'windowSize') }),
  },
  {
    id: 'sr',
    name: 'SpectralResidual',
    title: 'Spectral residual',
    group: 'Time series',
    params: [
      {
        key: 'scoreWindow',
        label: 'Score window',
        kind: 'int',
        default: 3,
        min: 1,
        max: 40,
        step: 1,
      },
    ],
    create: (p, c) => new SpectralResidual({ contamination: c, scoreWindow: n(p, 'scoreWindow') }),
  },
  {
    id: 'kshape',
    name: 'KShape',
    title: 'k-Shape subsequence clustering',
    group: 'Time series',
    params: [
      { key: 'windowSize', label: 'Window', kind: 'int', default: 30, min: 4, max: 120, step: 1 },
      { key: 'nClusters', label: 'Clusters', kind: 'int', default: 3, min: 1, max: 8, step: 1 },
    ],
    random: true,
    create: (p, c) =>
      new KShape({
        contamination: c,
        windowSize: n(p, 'windowSize'),
        nClusters: n(p, 'nClusters'),
        randomState: SEED,
      }),
  },
  {
    id: 'sand',
    name: 'SAND',
    title: 'SAND streaming clustering',
    group: 'Time series',
    params: [
      { key: 'windowSize', label: 'Window', kind: 'int', default: 30, min: 4, max: 120, step: 1 },
      { key: 'nClusters', label: 'Clusters', kind: 'int', default: 3, min: 1, max: 8, step: 1 },
    ],
    random: true,
    create: (p, c) =>
      new SAND({
        contamination: c,
        windowSize: n(p, 'windowSize'),
        nClusters: n(p, 'nClusters'),
        randomState: SEED,
      }),
  },
  {
    id: 'tsod',
    name: 'TimeSeriesOD',
    title: 'Sliding windows + KNN',
    group: 'Time series',
    params: [
      { key: 'windowSize', label: 'Window', kind: 'int', default: 20, min: 2, max: 120, step: 1 },
    ],
    create: (p, c) =>
      new TimeSeriesOD({
        contamination: c,
        windowSize: n(p, 'windowSize'),
        detector: () => new KNN(),
      }),
    codeOptions: () => ['detector: () => new KNN()'],
  },
];

export const ALL = [...TABULAR, ...SERIES];

export function findDetector(id: string): DetectorSpec {
  const d = ALL.find((x) => x.id === id);
  if (!d) throw new Error(`Unknown detector ${id}`);
  return d;
}

export function defaults(spec: DetectorSpec): Params {
  return Object.fromEntries(spec.params.map((p) => [p.key, p.default]));
}

/** The TypeScript a user would write to get the same result. */
export function codeSample(
  spec: DetectorSpec,
  p: Params,
  contamination: number,
  series = false,
): string {
  const opts: string[] = [`contamination: ${contamination}`];
  for (const ps of spec.params) {
    const v = p[ps.key];
    opts.push(`${ps.key}: ${typeof v === 'string' ? `'${v}'` : v}`);
  }
  opts.push(...(spec.codeOptions?.(p) ?? []));
  if (spec.random) opts.push(`randomState: ${SEED}`);
  const extra = spec.id === 'lscp' ? ', LOF' : spec.id === 'tsod' ? ', KNN' : '';
  const oneLine = `const det = new ${spec.name}({ ${opts.join(', ')} })`;
  const ctor =
    oneLine.length <= 44 ? oneLine : `const det = new ${spec.name}({\n  ${opts.join(',\n  ')},\n})`;
  const tail = series
    ? `det.decisionScores; // per timestamp\ndet.labels; // 1 = anomalous`
    : `det.labels; // 1 = outlier\ndet.decisionFunction(newRows);`;
  return `import { ${spec.name}${extra} } from 'outlierjs';\n\n${ctor}.fit(${series ? 'series' : 'X'});\n\n${tail}`;
}
