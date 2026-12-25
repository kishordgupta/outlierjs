# outlierjs

[![CI](https://github.com/kishordgupta/outlierjs/actions/workflows/ci.yml/badge.svg)](https://github.com/kishordgupta/outlierjs/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/outlierjs.svg)](https://www.npmjs.com/package/outlierjs)
[![license](https://img.shields.io/badge/license-BSD--2--Clause-blue.svg)](LICENSE)
[![demo](https://img.shields.io/badge/demo-live-b40a0a.svg)](https://kishordgupta.github.io/outlierjs/)

**Outlier and anomaly detection for JavaScript and TypeScript.**

outlierjs ports the classical (non-deep-learning) detectors of
[PyOD](https://github.com/yzhao062/pyod) to plain TypeScript. It runs in Node.js,
browsers, Deno, Bun and edge runtimes, with no Python, WebAssembly or native
code. The only runtime dependency is [`ml-matrix`](https://github.com/mljs/matrix).

- **PyOD-compatible API:** `fit`, `decisionFunction`, `predict`, `predictProba`,
  `predictConfidence`, plus `decisionScores`, `threshold` and `labels`, with
  PyOD's parameters in camelCase.
- **Checked against PyOD:** each deterministic detector is tested against PyOD
  3.6.10's output on shared datasets. Randomised detectors are tested for
  matching accuracy (ROC AUC) and rank agreement.
- **Typed and tree-shakeable:** ESM and CommonJS builds with full `.d.ts`
  declarations.

**[Try the live demo →](https://kishordgupta.github.io/outlierjs/)** Every
tabular and time-series detector runs in your browser, with score maps, a
side-by-side comparison and ready-to-copy code. API reference:
[kishordgupta.github.io/outlierjs/api](https://kishordgupta.github.io/outlierjs/api/).

> outlierjs is an independent port and is not affiliated with the PyOD project.

## Install

```bash
npm install outlierjs
```

## Quick start

```ts
import { ECOD, IForest, LOF, rocAuc } from 'outlierjs';

const Xtrain = [
  [0.1, 0.2],
  [0.2, 0.1],
  /* ... */
  [8.0, 9.0],
];
const Xtest = [
  [0.15, 0.18],
  [7.5, 8.2],
];

const det = new ECOD({ contamination: 0.05 }).fit(Xtrain);

det.decisionScores; // outlier scores of the training data (higher = more abnormal)
det.labels; // 0 = inlier, 1 = outlier, for the training data
det.threshold; // score cut-off derived from `contamination`

det.decisionFunction(Xtest); // raw scores for new data
det.predict(Xtest); // [0, 1]
det.predictProba(Xtest); // [[pInlier, pOutlier], ...]
det.predictConfidence(Xtest); // confidence of each prediction, in [0, 1]

// Randomised detectors take a seed for reproducible results
const forest = new IForest({ nEstimators: 200, randomState: 42 }).fit(Xtrain);

// Evaluate against known labels (1 = outlier)
const yTest = [0, 1];
rocAuc(yTest, new LOF({ nNeighbors: 20 }).fit(Xtrain).decisionFunction(Xtest));
```

CommonJS works too: `const { ECOD } = require('outlierjs');`

## Documentation

- **Live demo:** [kishordgupta.github.io/outlierjs](https://kishordgupta.github.io/outlierjs/).
  Try every detector in your browser on 2-D datasets and a time series, compare
  them side by side, and copy the matching code.
- **API reference:** [kishordgupta.github.io/outlierjs/api](https://kishordgupta.github.io/outlierjs/api/).
- **Coming from PyOD:** see [below](#coming-from-pyod).

## Detectors

<!-- DETECTORS:START -->

Legend: ✅ = scores match PyOD (deterministic; tested at about 1e-7 relative unless noted)
· 🎲 = randomised; tested for matching ROC AUC and rank correlation with PyOD.

### Tabular data

| Detector                                       | Class            | Parity                            | Reference                          |
| ---------------------------------------------- | ---------------- | --------------------------------- | ---------------------------------- |
| Median Absolute Deviation (univariate)         | `MAD`            | ✅                                | Iglewicz & Hoaglin, 1993           |
| Histogram-based Outlier Score                  | `HBOS`           | ✅                                | Goldstein & Dengel, 2012           |
| Empirical-CDF Outlier Detection                | `ECOD`           | ✅                                | Li et al., TKDE 2022               |
| Copula-based Outlier Detection                 | `COPOD`          | ✅                                | Li et al., ICDM 2020               |
| Kernel Density Estimation                      | `KDE`            | ✅ (exact; see note)              | Latecki et al., 2007               |
| Lightweight On-line Detector of Anomalies      | `LODA`           | 🎲                                | Pevný, 2016                        |
| Quasi-Monte Carlo Discrepancy                  | `QMCD`           | ✅ (1e-9)                         | Fang & Ma, 2001                    |
| Linear Model Deviation                         | `LMDD`           | ✅ (replays NumPy's RNG)          | Arning et al., KDD 1996            |
| k Nearest Neighbours (largest / mean / median) | `KNN`            | ✅                                | Ramaswamy et al., 2000             |
| Local Outlier Factor                           | `LOF`            | ✅                                | Breunig et al., 2000               |
| Connectivity-based Outlier Factor              | `COF`            | ✅                                | Tang et al., 2002                  |
| Subspace Outlier Detection                     | `SOD`            | ✅                                | Kriegel et al., 2009               |
| Angle-based Outlier Detection (fast / default) | `ABOD`           | ✅                                | Kriegel et al., KDD 2008           |
| Local Correlation Integral                     | `LOCI`           | ✅                                | Papadimitriou et al., ICDE 2003    |
| Stochastic Outlier Selection                   | `SOS`            | ✅                                | Janssens et al., 2012              |
| Isolation Forest                               | `IForest`        | 🎲                                | Liu et al., ICDM 2008              |
| Isolation using Nearest-Neighbour Ensembles    | `INNE`           | 🎲                                | Bandaragoda et al., 2018           |
| Rapid distance-based detection via Sampling    | `Sampling`       | 🎲                                | Sugiyama & Borgwardt, NeurIPS 2013 |
| Rotation-based Outlier Detection               | `ROD`            | ✅                                | Almardeny et al., TKDE 2020        |
| Clustering-Based Local Outlier Factor          | `CBLOF`          | 🎲 (✅ for a given clustering)    | He et al., 2003                    |
| HDBSCAN / GLOSH                                | `HDBSCAN`        | ✅                                | Campello et al., 2015              |
| Principal Component Analysis                   | `PCA`            | ✅                                | Shyu et al., 2003                  |
| Kernel PCA                                     | `KPCA`           | ✅ (🎲 with sampling)             | Hoffmann, 2007                     |
| Gaussian Mixture Model                         | `GMM`            | 🎲 (✅ for given parameters)      | Aggarwal, 2015                     |
| Cook's Distance                                | `CD`             | ✅                                | Cook, 1977                         |
| Minimum Covariance Determinant                 | `MCD`            | 🎲                                | Rousseeuw & Driessen, 1999         |
| One-Class SVM (LIBSVM solver port)             | `OCSVM`          | ✅ (1e-6)                         | Schölkopf et al., 2001             |
| R-Graph                                        | `RGraph`         | ✅ (LARS; 🎲-like for `lasso_cd`) | You et al., CVPR 2017              |
| Feature Bagging                                | `FeatureBagging` | 🎲                                | Lazarevic & Kumar, KDD 2005        |
| Locally Selective Combination                  | `LSCP`           | 🎲                                | Zhao et al., SDM 2019              |

### Time series

Input is `number[]` (univariate) or `number[][]` with rows = timestamps and columns = channels. Scores are one per timestamp.

| Detector                                        | Class              | Parity                          |
| ----------------------------------------------- | ------------------ | ------------------------------- |
| Spectral Residual                               | `SpectralResidual` | ✅ (1e-9)                       |
| Matrix Profile (STOMP)                          | `MatrixProfile`    | ✅                              |
| k-Shape clustering                              | `KShape`           | 🎲 (✅ when given PyOD's draws) |
| SAND (streaming subsequence clustering)         | `SAND`             | 🎲 (✅ when given PyOD's draws) |
| Sliding-window wrapper for any tabular detector | `TimeSeriesOD`     | ✅                              |

### Graphs

Input is `{ x?: number[][], edgeIndex: [sources, targets] }`; build one with
`fromEdges()` or `fromAdjacencyList()`. These detectors are transductive: they
score the nodes of the graph they were fitted on.

| Detector                     | Class       | Parity     |
| ---------------------------- | ----------- | ---------- |
| Structural Clustering (SCAN) | `SCAN`      | ✅         |
| ANOMALOUS                    | `ANOMALOUS` | ✅ (1e-10) |
| Radar                        | `Radar`     | ✅ (1e-8)  |

### Utilities

- Score combination, like `pyod.models.combination`: `combination.average`, `maximization`, `median`, `majorityVote`, `aom`, `moa`
- `NearestNeighbors`, `KMeans`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `standardizer`, `pairwiseDistances`
- Metrics: `rocAuc`, `precisionAtN`
- `RandomState`: a seedable pseudo-random generator
- `fft`, `ifft`, `rfft`, `irfft` (any length; match `numpy.fft`)

**Note on KDE.** scikit-learn's tree-based KDE (which PyOD uses) is approximate
for low-density points. outlierjs evaluates the density exactly, so results can
differ from PyOD's in the far tails, where outlierjs is the more accurate.

<!-- DETECTORS:END -->

## Coming from PyOD

| PyOD (Python)                            | outlierjs (TypeScript)                            |
| ---------------------------------------- | ------------------------------------------------- |
| `LOF(n_neighbors=20, contamination=0.1)` | `new LOF({ nNeighbors: 20, contamination: 0.1 })` |
| `clf.fit(X)`                             | `det.fit(X)`                                      |
| `clf.decision_scores_`                   | `det.decisionScores`                              |
| `clf.threshold_` / `clf.labels_`         | `det.threshold` / `det.labels`                    |
| `clf.decision_function(X)`               | `det.decisionFunction(X)`                         |
| `clf.predict(X)`                         | `det.predict(X)`                                  |
| `clf.predict_proba(X, method='unify')`   | `det.predictProba(X, 'unify')`                    |
| `clf.predict_confidence(X)`              | `det.predictConfidence(X)`                        |
| `random_state=42`                        | `randomState: 42`                                 |

Inputs are `number[][]` (rows = samples), or arrays of typed arrays. Outputs are
`number[]`.

**Randomness.** outlierjs has its own seeded generator, so a given `randomState`
won't reproduce NumPy's exact random draws. Randomised detectors (IForest, LODA,
INNE, ...) give results of the same quality as PyOD's, but not identical scores.

## Not included

The deep-learning detectors (AutoEncoder, VAE, DeepSVDD, GAN-based models,
LUNAR, DIF, graph neural networks, LSTM and Transformer time-series models)
need PyTorch, so they're out of scope. XGBOD (xgboost), SUOD (an acceleration
framework) and the embedding/encoder models are also left out.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). In short: `npm install`, `npm test`,
`npm run build`.

## License

[BSD 2-Clause](LICENSE), like PyOD. This project includes code derived from
PyOD, scikit-learn and LIBSVM; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

If you use outlierjs in research, please also cite PyOD:

> Zhao, Y., Nasrullah, Z. and Li, Z. (2019). PyOD: A Python Toolbox for Scalable
> Outlier Detection. _Journal of Machine Learning Research_, 20(96), 1–7.
