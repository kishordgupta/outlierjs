import { describe, expect, it } from 'vitest';
import { KDE, type KDEKernel, type KDEOptions } from '../src/models/kde';
import { rocAuc, type Matrix, type Vector } from '../src';
import { expectAllClose, loadDataset, loadFixture, type ScoreFixture } from './helpers';

interface Case {
  sklearn_train: Vector;
  sklearn_test: Vector;
  exact_train: Vector;
  exact_test: Vector;
}
const fx = loadFixture<{
  pyod: Record<string, ScoreFixture>;
  kernels: Record<string, Case>;
  metrics: Record<string, Case>;
  params: { V: Vector; C: Matrix; VI: Matrix; w: Vector };
  haversine_X_train: Matrix;
  haversine_X_test: Matrix;
}>('kde');
const data = loadDataset('data');
// The fixture stores +/-Infinity as strings (JSON has no Infinity).
for (const group of [fx.kernels, fx.metrics]) {
  for (const c of Object.values(group)) {
    for (const k of ['sklearn_train', 'sklearn_test', 'exact_train', 'exact_test'] as const) {
      c[k] = c[k].map(Number);
    }
  }
}

/** Element-wise check against scikit-learn on the samples where its tree is accurate. */
function expectCloseWhereFinite(actual: Vector, sk: Vector, exact: Vector, rtol: number): void {
  const a: number[] = [];
  const b: number[] = [];
  for (let i = 0; i < sk.length; i++) {
    // scikit-learn's bound arithmetic returns ~37 (instead of +Infinity) when the
    // exact density is 0, and loses precision for very low densities.
    if (Number.isFinite(exact[i]) && exact[i] < 30) {
      a.push(actual[i]);
      b.push(sk[i]);
    }
  }
  expect(a.length).toBeGreaterThan(0);
  expectAllClose(a, b, rtol);
}

describe('KDE', () => {
  const pyodCases: [string, 'data' | 'data_small' | 'data_1d', KDEOptions][] = [
    ['default', 'data', {}],
    ['bw0.5', 'data', { bandwidth: 0.5, contamination: 0.2 }],
    ['manhattan', 'data', { metric: 'manhattan' }],
    ['minkowski_p3', 'data', { metric: 'minkowski', metricParams: { p: 3 } }],
    ['small_scott', 'data_small', { bandwidth: 'scott' }],
    ['small_silverman', 'data_small', { bandwidth: 'silverman' }],
    ['1d', 'data_1d', { bandwidth: 0.3 }],
  ];

  it.each(pyodCases)('matches PyOD (%s)', (key, ds, opts) => {
    const d = loadDataset(ds);
    const det = new KDE(opts).fit(d.X_train);
    // scikit-learn sums the kernel through tree bounds; agreement is ~1e-10 here.
    expectAllClose(det.decisionScores, fx.pyod[key].train_scores, 1e-7);
    expectAllClose(det.decisionFunction(d.X_test), fx.pyod[key].test_scores, 1e-7);
    expect(det.threshold).toBeCloseTo(fx.pyod[key].threshold, 8);
    expect(det.labels).toEqual(fx.pyod[key].train_labels);
  });

  const kernels: KDEKernel[] = [
    'gaussian',
    'tophat',
    'epanechnikov',
    'exponential',
    'linear',
    'cosine',
  ];
  for (const kernel of kernels) {
    for (const bw of [1.0, 2.5]) {
      it(`evaluates the ${kernel} kernel exactly (bandwidth ${bw})`, () => {
        const c = fx.kernels[`${kernel}_${bw.toFixed(1)}`];
        const det = new KDE({ kernel, bandwidth: bw }).fit(data.X_train);
        const test = det.decisionFunction(data.X_test);
        expectAllClose(det.decisionScores, c.exact_train, 1e-10);
        expectAllClose(test, c.exact_test, 1e-10);
        expectCloseWhereFinite(det.decisionScores, c.sklearn_train, c.exact_train, 1e-7);
        expectCloseWhereFinite(test, c.sklearn_test, c.exact_test, 1e-7);
      });
    }
  }

  const { V, VI, C, w } = fx.params;
  const metricCases: [string, KDEOptions][] = [
    ['chebyshev', { metric: 'chebyshev' }],
    ['seuclidean', { metric: 'seuclidean', metricParams: { V } }],
    ['mahalanobis_VI', { metric: 'mahalanobis', metricParams: { VI } }],
    ['canberra', { metric: 'canberra', bandwidth: 0.5 }],
    ['braycurtis', { metric: 'braycurtis', bandwidth: 0.2 }],
    ['minkowski_p1.5_w', { metric: 'minkowski', metricParams: { p: 1.5, w } }],
    ['hamming', { metric: 'hamming', bandwidth: 0.5 }],
  ];
  it.each(metricCases)('supports the %s metric', (key, opts) => {
    const c = fx.metrics[key];
    const det = new KDE(opts).fit(data.X_train);
    const test = det.decisionFunction(data.X_test);
    expectAllClose(det.decisionScores, c.exact_train, 1e-10);
    expectAllClose(test, c.exact_test, 1e-10);
    expectCloseWhereFinite(det.decisionScores, c.sklearn_train, c.exact_train, 1e-7);
    expectCloseWhereFinite(test, c.sklearn_test, c.exact_test, 1e-7);
  });

  it('accepts a covariance matrix for mahalanobis', () => {
    const c = fx.metrics.mahalanobis_VI;
    const det = new KDE({ metric: 'mahalanobis', metricParams: { V: C } }).fit(data.X_train);
    expectAllClose(det.decisionScores, c.exact_train, 1e-9);
  });

  it('supports haversine with a compact kernel', () => {
    const c = fx.metrics.haversine;
    const det = new KDE({ metric: 'haversine', kernel: 'epanechnikov', bandwidth: 0.3 }).fit(
      fx.haversine_X_train,
    );
    expectAllClose(det.decisionScores, c.exact_train, 1e-10);
    expectAllClose(det.decisionFunction(fx.haversine_X_test), c.exact_test, 1e-10);
  });

  it('accepts a custom metric function', () => {
    const det = new KDE({
      metric: (a, b) => Math.hypot(...Array.from(a, (v, j) => v - b[j])),
    }).fit(data.X_train);
    expectAllClose(det.decisionScores, fx.pyod.default.train_scores, 1e-7);
  });

  it('exposes scoreSamples (log-density) and predicts 0/1 labels', () => {
    const det = new KDE().fit(data.X_train);
    const ll = det.scoreSamples(data.X_test);
    expectAllClose(
      ll.map((v) => -v),
      fx.pyod.default.test_scores,
      1e-7,
    );
    const pred = det.predict(data.X_test);
    expect(pred).toHaveLength(data.X_test.length);
    expect(pred.every((p) => p === 0 || p === 1)).toBe(true);
    expect(rocAuc(data.y_test, det.decisionFunction(data.X_test))).toBeGreaterThan(0.9);
    expect(det.bandwidthValue).toBe(1);
  });

  it('validates options', () => {
    expect(() => new KDE({ bandwidth: 0 })).toThrow(RangeError);
    expect(() => new KDE({ bandwidth: 'foo' as 'scott' })).toThrow(RangeError);
    expect(() => new KDE({ kernel: 'box' as KDEKernel })).toThrow(RangeError);
    expect(() => new KDE({ metric: 'cosine' as 'l1' })).toThrow(RangeError);
    expect(() => new KDE({ metric: 'minkowski', metricParams: { p: 0 } })).toThrow(RangeError);
    expect(() => new KDE({ metric: 'seuclidean' })).toThrow(TypeError);
    expect(() => new KDE({ metric: 'mahalanobis' })).toThrow(TypeError);
    expect(() =>
      new KDE({ metric: 'seuclidean', metricParams: { V: [1, 2] } }).fit(data.X_train),
    ).toThrow(RangeError);
    expect(() => new KDE({ metric: 'haversine' }).fit(data.X_train)).toThrow(/2 features/);
    expect(() => new KDE().decisionFunction([[1]])).toThrow(/not fitted/);
  });
});
