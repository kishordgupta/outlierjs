import { describe, expect, it } from 'vitest';
import { BaseGraphDetector } from '../src/graph/base-graph';
import {
  fromAdjacencyList,
  fromEdges,
  laplacian,
  toDenseAdj,
  toSparseAdj,
  validateGraphInput,
  type GraphData,
} from '../src/graph/graph-utils';
import { NotFittedError } from '../src/utils/validation';
import type { Vector } from '../src/core/types';

/** Minimal inductive detector (score = out-degree) to exercise the base class. */
class Degree extends BaseGraphDetector {
  override get transductive(): boolean {
    return false;
  }
  protected _fit(g: GraphData): Vector {
    return this._decisionFunction(g);
  }
  protected override _decisionFunction(g: GraphData): Vector {
    const deg = new Array<number>(g.numNodes).fill(0);
    for (const u of g.src) deg[u]++;
    return deg;
  }
}

describe('graph input', () => {
  it('validates and rounds features to float32 like PyOD', () => {
    const g = validateGraphInput({ x: [[0.1], [0.2]], edgeIndex: [[0], [1]] });
    expect(g.numNodes).toBe(2);
    expect(g.nFeatures).toBe(1);
    expect(g.x![0][0]).toBe(Math.fround(0.1));
    expect(
      validateGraphInput({
        edgeIndex: [
          [0, 3],
          [1, 2],
        ],
      }).numNodes,
    ).toBe(4);
  });

  it('rejects malformed graphs', () => {
    expect(() => validateGraphInput(null as never)).toThrow(TypeError);
    expect(() => validateGraphInput({ edgeIndex: [[0]] as never })).toThrow(TypeError);
    expect(() => validateGraphInput({ edgeIndex: [[0, 1], [1]] })).toThrow(/length/);
    expect(() => validateGraphInput({ edgeIndex: [[-1], [0]] })).toThrow(RangeError);
    expect(() => validateGraphInput({ edgeIndex: [[0.5], [0]] })).toThrow(RangeError);
    expect(() => validateGraphInput({ edgeIndex: [[0], [5]], numNodes: 3 })).toThrow(/node 5/);
    expect(() => validateGraphInput({ edgeIndex: [[], []] })).toThrow(/numNodes/);
    expect(() => validateGraphInput({ edgeIndex: [[], []], numNodes: 0 })).toThrow(RangeError);
    expect(() => validateGraphInput({ x: [[1], [2]], edgeIndex: [[], []], numNodes: 3 })).toThrow(
      /rows/,
    );
    expect(() => validateGraphInput({ x: [[NaN]], edgeIndex: [[], []] })).toThrow(RangeError);
  });

  it('builds sparse / dense adjacency and the Laplacian like PyOD', () => {
    // duplicate 0->1, self-loop 2->2, directed 1->2
    const g = validateGraphInput({
      edgeIndex: [
        [0, 0, 1, 1, 2],
        [1, 1, 0, 2, 2],
      ],
    });
    const A = toSparseAdj(g);
    expect(Array.from(A.indptr)).toEqual([0, 1, 3, 4]);
    expect(Array.from(A.indices)).toEqual([1, 0, 2, 2]);
    expect(Array.from(A.data)).toEqual([2, 1, 1, 1]);
    expect(toDenseAdj(g)).toEqual([
      [0, 1, 0],
      [1, 0, 1],
      [0, 0, 1],
    ]);
    expect(laplacian(g)).toEqual([
      [2, -2, 0],
      [-1, 2, -1],
      [0, 0, 0],
    ]);
  });

  it('converts edge and adjacency lists', () => {
    expect(
      fromEdges(
        [
          [0, 1],
          [1, 2],
        ],
        { undirected: true, numNodes: 4, x: [[0], [1], [2], [3]] },
      ),
    ).toEqual({
      edgeIndex: [
        [0, 1, 1, 2],
        [1, 2, 0, 1],
      ],
      numNodes: 4,
      x: [[0], [1], [2], [3]],
    });
    expect(fromEdges([[0, 1]]).edgeIndex).toEqual([[0], [1]]);
    expect(fromAdjacencyList([[1], [0, 2], [1]], [[0], [1], [2]])).toEqual({
      edgeIndex: [
        [0, 1, 1, 2],
        [1, 0, 2, 1],
      ],
      numNodes: 3,
      x: [[0], [1], [2]],
    });
  });
});

describe('BaseGraphDetector', () => {
  const star = fromEdges(
    [
      [0, 1],
      [0, 2],
      [0, 3],
      [0, 4],
      [1, 2],
    ],
    { undirected: true },
  );

  it('derives threshold / labels and scores new graphs when inductive', () => {
    const det = new Degree({ contamination: 0.2 });
    expect(() => det.decisionFunction(star)).toThrow(NotFittedError);
    det.fit(star);
    expect(det.decisionScores).toEqual([4, 2, 2, 1, 1]);
    expect(det.threshold).toBeCloseTo(2.4, 12);
    expect(det.labels).toEqual([1, 0, 0, 0, 0]);
    expect(det.fitPredict(star)).toEqual([1, 0, 0, 0, 0]);
    const other = fromEdges([[0, 1]], { undirected: true, numNodes: 3 });
    expect(det.predict(other)).toEqual([0, 0, 0]);
    const p = det.predictProba(star);
    expect(p[0]).toEqual([0, 1]);
    expect(p[3]).toEqual([1, 0]);
    for (const row of det.predictProba(star, 'unify')) {
      expect(row[0] + row[1]).toBeCloseTo(1, 12);
      expect(row[1]).toBeGreaterThanOrEqual(0);
    }
    expect(() => det.predictProba(star, 'x' as never)).toThrow(RangeError);
    const conf = det.predictConfidence(star);
    expect(conf).toHaveLength(5);
    for (const c of conf) expect(c >= 0 && c <= 1).toBe(true);
    expect(det.name).toBe('Degree');
  });

  it('validates contamination', () => {
    expect(() => new Degree({ contamination: 0 })).toThrow(RangeError);
    expect(() => new Degree({ contamination: 0.51 })).toThrow(RangeError);
  });
});
