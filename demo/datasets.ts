import { RandomState } from '../src/index';

/** A 2-D dataset with ground truth: `y[i] = 1` marks an injected outlier. */
export interface Dataset {
  X: number[][];
  y: number[];
}

export const DATASETS = {
  blobs: 'Two blobs',
  density: 'Mixed density',
  moons: 'Two moons',
  ring: 'Ring',
  line: 'Correlated',
} as const;

export type DatasetName = keyof typeof DATASETS;

/** Coordinates of every dataset lie inside [-EXTENT, EXTENT]². */
export const EXTENT = 6;

export function makeDataset(name: DatasetName, n = 240, outlierFraction = 0.08, seed = 7): Dataset {
  const rng = new RandomState(seed);
  const nOut = Math.round(n * outlierFraction);
  const nIn = n - nOut;
  const X: number[][] = [];
  const g = (m: number, s: number) => rng.normal(m, s);

  for (let i = 0; i < nIn; i++) {
    switch (name) {
      case 'blobs': {
        const c = i % 2 === 0 ? [-2, -1.5] : [2.2, 1.8];
        X.push([g(c[0], 0.75), g(c[1], 0.75)]);
        break;
      }
      case 'density': {
        // One tight cluster and one loose one: hard for global-distance methods.
        if (i % 3 === 0) X.push([g(-2.5, 0.35), g(2, 0.35)]);
        else X.push([g(1.5, 1.15), g(-1, 1.15)]);
        break;
      }
      case 'moons': {
        const t = rng.uniform(0, Math.PI);
        if (i % 2 === 0)
          X.push([2.2 * Math.cos(t) - 1.1 + g(0, 0.22), 2.2 * Math.sin(t) - 0.6 + g(0, 0.22)]);
        else
          X.push([
            2.2 * Math.cos(t + Math.PI) + 1.1 + g(0, 0.22),
            2.2 * Math.sin(t + Math.PI) + 0.6 + g(0, 0.22),
          ]);
        break;
      }
      case 'ring': {
        const t = rng.uniform(0, 2 * Math.PI);
        const r = 3 + g(0, 0.3);
        X.push([r * Math.cos(t), r * Math.sin(t)]);
        break;
      }
      case 'line': {
        const t = g(0, 2);
        X.push([t + g(0, 0.35), 0.8 * t + g(0, 0.35)]);
        break;
      }
    }
  }
  // Outliers: uniform over the plane, kept a little inside the border.
  for (let i = 0; i < nOut; i++) {
    X.push([rng.uniform(-EXTENT + 0.5, EXTENT - 0.5), rng.uniform(-EXTENT + 0.5, EXTENT - 0.5)]);
  }
  for (const p of X) {
    p[0] = Math.max(-EXTENT + 0.2, Math.min(EXTENT - 0.2, p[0]));
    p[1] = Math.max(-EXTENT + 0.2, Math.min(EXTENT - 0.2, p[1]));
  }
  const y = [...Array<number>(nIn).fill(0), ...Array<number>(nOut).fill(1)];
  return { X, y };
}

/** A univariate series with three kinds of injected anomaly. `y[t] = 1` inside an anomaly. */
export function makeSeries(length = 600, seed = 3): { series: number[]; y: number[] } {
  const rng = new RandomState(seed);
  const series: number[] = [];
  const y: number[] = new Array<number>(length).fill(0);
  for (let t = 0; t < length; t++) {
    series.push(
      Math.sin((2 * Math.PI * t) / 40) +
        0.5 * Math.sin((2 * Math.PI * t) / 13) +
        rng.normal(0, 0.12),
    );
  }
  const mark = (a: number, b: number) => {
    for (let t = a; t < b; t++) y[t] = 1;
  };
  // A spike.
  const s = Math.floor(length * 0.22);
  series[s] += 3.2;
  mark(s, s + 1);
  // A flattened stretch (the sensor sticks).
  const f = Math.floor(length * 0.5);
  for (let t = f; t < f + 30; t++) series[t] = series[f] + rng.normal(0, 0.03);
  mark(f, f + 30);
  // A burst at a different frequency.
  const q = Math.floor(length * 0.78);
  for (let t = q; t < q + 25; t++)
    series[t] = 1.3 * Math.sin((2 * Math.PI * t) / 6) + rng.normal(0, 0.12);
  mark(q, q + 25);
  return { series, y };
}
