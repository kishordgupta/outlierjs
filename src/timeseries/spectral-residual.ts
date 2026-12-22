import type { DetectorOptions, Matrix, Vector, VectorLike } from '../core/types';
import { column } from '../utils/array';
import { fftReal, ifft } from './fft';
import {
  BaseTimeSeriesDetector,
  aggregateChannelScores,
  checkAggregation,
  checkInteger,
  type ScoreAggregation,
} from './ts-utils';

/** Options for {@link SpectralResidual}. */
export interface SpectralResidualOptions extends DetectorOptions {
  /**
   * Width of the uniform averaging filter applied to the log-amplitude spectrum.
   * Must be an integer `>= 1`.
   * @defaultValue 3
   */
  scoreWindow?: number;
  /**
   * How per-channel saliency scores are combined for multivariate input
   * (each channel is z-normalised first).
   * @defaultValue 'max'
   */
  channelAggregation?: ScoreAggregation;
}

/**
 * Spectral Residual (SR) time-series anomaly detector.
 *
 * Computes a saliency map from the spectral residual of the log-amplitude
 * spectrum: `A = log|FFT(x)|`, `R = A - smooth(A)`, and the saliency is
 * `|IFFT(exp(R + i * phase))|`. It is a **dense** method: one score per
 * timestamp, no warm-up gap. Each series is scored on its own, so `fit` only
 * sets the threshold; multivariate series are scored per channel and aggregated.
 *
 * Only the SR saliency step of the paper is implemented (no CNN post-processing),
 * as in PyOD. Unlike PyOD, `decisionFunction` also enforces the minimum length
 * `max(scoreWindow, 2)` (PyOD fails or returns a mis-sized result for shorter
 * series).
 *
 * Port of `pyod.models.ts_spectral_residual.SpectralResidual`.
 *
 * Reference: Ren, H., Xu, B., Wang, Y., et al., 2019. Time-series anomaly
 * detection service at Microsoft. KDD, pp. 3009-3017.
 *
 * @example
 * ```ts
 * const series = Array.from({ length: 500 }, (_, t) => Math.sin(t / 10));
 * series[250] += 4;
 * const sr = new SpectralResidual({ contamination: 0.01 }).fit(series);
 * sr.decisionScores; // one score per timestamp
 * sr.predict(otherSeries);
 * ```
 */
export class SpectralResidual extends BaseTimeSeriesDetector {
  /** Width of the averaging filter on the log-amplitude spectrum. */
  readonly scoreWindow: number;
  /** Channel aggregation for multivariate input. */
  readonly channelAggregation: ScoreAggregation;

  constructor({
    scoreWindow = 3,
    channelAggregation = 'max',
    ...rest
  }: SpectralResidualOptions = {}) {
    super(rest);
    checkInteger(scoreWindow, 'scoreWindow', 1);
    checkAggregation(channelAggregation, 'channelAggregation');
    this.scoreWindow = scoreWindow;
    this.channelAggregation = channelAggregation;
  }

  /**
   * Spectral-residual saliency of a univariate signal (PyOD's
   * `SpectralResidual._spectral_residual`).
   */
  static saliency(x: VectorLike, scoreWindow = 3): Vector {
    const n = x.length;
    if (n < scoreWindow) {
      throw new RangeError(`Series length ${n} is shorter than scoreWindow ${scoreWindow}.`);
    }
    const F = fftReal(x);
    const A = new Float64Array(n);
    const P = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      A[k] = Math.log(Math.hypot(F.re[k], F.im[k]) + 1e-10);
      P[k] = Math.atan2(F.im[k], F.re[k]);
    }
    // np.convolve(A, ones(q) / q, mode='same') for n >= q: the centred slice of
    // the full convolution starting at (q - 1) // 2.
    const q = scoreWindow;
    const w = 1 / q;
    const offset = (q - 1) >> 1;
    const Sre = new Float64Array(n);
    const Sim = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const c = k + offset; // index into the full convolution
      let s = 0;
      for (let j = Math.max(0, c - n + 1); j <= Math.min(c, q - 1); j++) s += A[c - j] * w;
      const e = Math.exp(A[k] - s);
      Sre[k] = e * Math.cos(P[k]);
      Sim[k] = e * Math.sin(P[k]);
    }
    const inv = ifft(Sre, Sim);
    const out = new Array<number>(n);
    for (let k = 0; k < n; k++) out[k] = Math.hypot(inv.re[k], inv.im[k]);
    return out;
  }

  /** Minimum series length: `max(scoreWindow, 2)`. */
  get minLength(): number {
    return Math.max(this.scoreWindow, 2);
  }

  protected _fit(X: Matrix): Vector {
    return this.computeScores(X);
  }

  protected _decisionFunction(X: Matrix): Vector {
    return this.computeScores(X);
  }

  private computeScores(X: Matrix): Vector {
    if (X.length < this.minLength) {
      throw new RangeError(
        `Time series length ${X.length} is shorter than minimum required length ${this.minLength}.`,
      );
    }
    const d = X[0].length;
    if (d === 1) return SpectralResidual.saliency(column(X, 0), this.scoreWindow);
    const perChannel: Vector[] = [];
    for (let c = 0; c < d; c++) {
      perChannel.push(SpectralResidual.saliency(column(X, c), this.scoreWindow));
    }
    return aggregateChannelScores(perChannel, this.channelAggregation);
  }
}
