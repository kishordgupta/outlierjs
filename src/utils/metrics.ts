import type { VectorLike } from '../core/types';
import { rankdata } from './stats';

/**
 * Area under the ROC curve for binary labels (1 = outlier) and scores
 * (higher = more abnormal). Ties are handled with average ranks.
 */
export function rocAuc(yTrue: VectorLike, scores: VectorLike): number {
  const ranks = rankdata(scores);
  let nPos = 0;
  let sumPos = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 1) {
      nPos++;
      sumPos += ranks[i];
    }
  }
  const nNeg = yTrue.length - nPos;
  if (nPos === 0 || nNeg === 0) return NaN;
  return (sumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/**
 * Precision among the top-`n` scored samples, where `n` defaults to the number
 * of true outliers (PyOD's `precision_n_scores`).
 */
export function precisionAtN(yTrue: VectorLike, scores: VectorLike, n?: number): number {
  let nPos = 0;
  for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === 1) nPos++;
  const k = n ?? nPos;
  const order = Array.from({ length: scores.length }, (_, i) => i).sort(
    (a, b) => scores[b] - scores[a],
  );
  let hit = 0;
  for (let i = 0; i < k; i++) if (yTrue[order[i]] === 1) hit++;
  return k === 0 ? NaN : hit / k;
}
