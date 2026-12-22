import { describe, expect, it } from 'vitest';
import { SCAN } from '../src/graph/scan';
import { TransductiveError } from '../src/graph/base-graph';
import { fromAdjacencyList, type Graph } from '../src/graph/graph-utils';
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
const fx = loadFixture('scan') as Record<string, Run> & {
  graphs: Record<'sbm' | 'edge', GraphFx>;
  sbm_auc: number;
};
const graph = (g: GraphFx): Graph => ({ x: g.x, edgeIndex: g.edge_index });

const PARAMS = {
  default: {},
  eps03_mu3: { epsilon: 0.3, mu: 3, contamination: 0.05 },
  eps07_mu1: { epsilon: 0.7, mu: 1, contamination: 0.2 },
};

function expectRun(det: SCAN, run: Run): void {
  expectAllClose(det.decisionScores, run.train_scores);
  expectAllClose([det.threshold], [run.threshold]);
  expect(det.labels).toEqual(run.train_labels);
}

describe('SCAN', () => {
  it('matches PyOD scores, threshold and labels', () => {
    for (const gname of ['sbm', 'edge'] as const) {
      for (const [pname, opts] of Object.entries(PARAMS)) {
        expectRun(new SCAN(opts).fit(graph(fx.graphs[gname])), fx[`${gname}_${pname}`]);
      }
    }
  });

  it('works on structure-only graphs (no x)', () => {
    for (const gname of ['sbm', 'edge'] as const) {
      const g = fx.graphs[gname];
      const det = new SCAN().fit({ edgeIndex: g.edge_index, numNodes: g.x.length });
      expectRun(det, fx[`${gname}_noX`]);
      expect(det.nFeatures).toBe(0);
      expect(det.nNodes).toBe(g.x.length);
    }
  });

  it('scores every node 1 on a graph without edges', () => {
    expectRun(new SCAN().fit({ edgeIndex: [[], []], numNodes: 5 }), fx.empty);
  });

  it('gives the same result for an adjacency list', () => {
    const g = fx.graphs.sbm;
    const nb: number[][] = g.x.map(() => []);
    g.edge_index[0].forEach((u, k) => nb[u].push(g.edge_index[1][k]));
    const det = new SCAN().fit(fromAdjacencyList(nb));
    expectAllClose(det.decisionScores, fx.sbm_default.train_scores);
  });

  it('reproduces PyOD ROC AUC on the SBM graph', () => {
    const det = new SCAN().fit(graph(fx.graphs.sbm));
    expect(rocAuc(fx.graphs.sbm.y!, det.decisionScores)).toBeCloseTo(fx.sbm_auc, 12);
  });

  it('flags pendant / isolated nodes over clique members', () => {
    const det = new SCAN({ contamination: 0.25 }).fit({
      edgeIndex: [
        [0, 1, 0, 2, 1, 2, 2, 3],
        [1, 0, 2, 0, 2, 1, 3, 2],
      ],
      numNodes: 5,
    });
    expect(det.decisionScores[3]).toBeGreaterThan(det.decisionScores[0]);
    expect(det.decisionScores[4]).toBe(2); // isolated: 1 + (1 - 0)
    expect(det.fitPredict({ edgeIndex: [[0], [1]], numNodes: 3 })).toHaveLength(3);
  });

  it('is transductive like PyOD', () => {
    const g = graph(fx.graphs.edge);
    const det = new SCAN().fit(g);
    expect(det.transductive).toBe(true);
    expect(() => det.decisionFunction(g)).toThrow(TransductiveError);
    expect(() => det.predict(g)).toThrow(/transductive/);
    expect(() => det.predictProba(g)).toThrow(TransductiveError);
    expect(() => det.predictConfidence(g)).toThrow(TransductiveError);
    expect(det.labels.every((l) => l === 0 || l === 1)).toBe(true);
  });

  it('validates options', () => {
    expect(() => new SCAN({ epsilon: -0.1 })).toThrow(RangeError);
    expect(() => new SCAN({ epsilon: 1.5 })).toThrow(RangeError);
    expect(() => new SCAN({ mu: 0 })).toThrow(/mu/);
    expect(() => new SCAN({ mu: 1.5 })).toThrow(/mu/);
    expect(() => new SCAN({ contamination: 0.6 })).toThrow(RangeError);
    expect(new SCAN({ epsilon: 0.2, mu: 4 })).toMatchObject({ epsilon: 0.2, mu: 4 });
  });
});
