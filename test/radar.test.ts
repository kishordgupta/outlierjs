import { describe, expect, it } from 'vitest';
import { Radar } from '../src/graph/radar';
import { TransductiveError } from '../src/graph/base-graph';
import { rocAuc } from '../src/utils/metrics';
import { expectAllClose, loadFixture } from './helpers';

interface GraphFx {
  x: number[][];
  edge_index: [number[], number[]];
  y?: number[];
}
interface Run {
  train_scores: number[];
  threshold: number;
  train_labels: number[];
}
const fx = loadFixture('radar') as Record<string, Run> & {
  graphs: Record<'sbm' | 'edge', GraphFx>;
  sbm_auc: number;
};

const PARAMS = {
  default: {},
  custom: { alpha: 0.5, gamma: 0.002, maxIter: 50, contamination: 0.05 },
  strong: { alpha: 5, gamma: 0.001, maxIter: 150 },
};

// Iterative solver, and PyOD forms X - W X with heavy cancellation (W X ~ X) while
// this port uses the equivalent closed form alpha X (X^T X + alpha I)^-1 + ...:
// worst observed relative difference is ~6e-10, so compare at 1e-8.
const RTOL = 1e-8;

describe('Radar', () => {
  it('matches PyOD scores, threshold and labels', () => {
    for (const gname of ['sbm', 'edge'] as const) {
      const g = fx.graphs[gname];
      for (const [pname, opts] of Object.entries(PARAMS)) {
        const det = new Radar(opts).fit({ x: g.x, edgeIndex: g.edge_index });
        const run = fx[`${gname}_${pname}`];
        expectAllClose(det.decisionScores, run.train_scores, RTOL);
        expectAllClose([det.threshold], [run.threshold], RTOL);
        expect(det.labels).toEqual(run.train_labels);
        expect(det.nFeatures).toBe(g.x[0].length);
      }
    }
  });

  it('matches the numpy-input path and PyOD ROC AUC', () => {
    const g = fx.graphs.sbm;
    const det = new Radar().fit({ x: g.x, edgeIndex: g.edge_index });
    expectAllClose(det.decisionScores, fx.sbm_numpy.train_scores, RTOL);
    expect(rocAuc(g.y!, det.decisionScores)).toBeCloseTo(fx.sbm_auc, 8);
  });

  it('flags an attribute outlier', () => {
    const det = new Radar().fit({ x: fx.graphs.edge.x, edgeIndex: fx.graphs.edge.edge_index });
    const s = det.decisionScores;
    expect(s.indexOf(Math.max(...s))).toBe(13);
    expect(det.labels[13]).toBe(1);
  });

  it('requires node features and is transductive', () => {
    expect(() => new Radar().fit({ edgeIndex: [[0], [1]], numNodes: 2 })).toThrow(/node features/);
    const g = { x: fx.graphs.edge.x, edgeIndex: fx.graphs.edge.edge_index };
    const det = new Radar().fit(g);
    expect(() => det.decisionFunction(g)).toThrow(TransductiveError);
    expect(() => det.predict(g)).toThrow(TransductiveError);
    expect(det.fitPredict(g)).toEqual(det.labels);
    expect(det.labels.every((l) => l === 0 || l === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new Radar({ alpha: -1 })).toThrow(/alpha/);
    expect(() => new Radar({ gamma: -1 })).toThrow(/gamma/);
    expect(() => new Radar({ alpha: 0 })).toThrow(/alpha/);
    expect(() => new Radar({ maxIter: 0 })).toThrow(/maxIter/);
    expect(() => new Radar({ maxIter: 2.5 })).toThrow(/maxIter/);
    expect(() => new Radar({ contamination: 0 })).toThrow(RangeError);
  });
});
