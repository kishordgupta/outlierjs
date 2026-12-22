import { describe, expect, it } from 'vitest';
import { fft, fftReal, ifft, irfft, nextPowerOfTwo, rfft } from '../src/timeseries/fft';
import { expectAllClose, loadFixture } from './helpers';

interface FftCase {
  n: number;
  re: number[];
  im: number[];
  fft_re: number[];
  fft_im: number[];
  ifft_re: number[];
  ifft_im: number[];
  fftreal_re: number[];
  fftreal_im: number[];
  rfft_re: number[];
  rfft_im: number[];
  pad: number;
  rfft_pad_re: number[];
  rfft_pad_im: number[];
  trunc: number;
  rfft_trunc_re: number[];
  rfft_trunc_im: number[];
  irfft_back: number[];
  rand_re: number[];
  rand_im: number[];
  irfft_odd: number[];
}

const fx = loadFixture<{ cases: FftCase[] }>('fft');

// Compare against numpy with an absolute tolerance scaled by the signal size:
// FFT round-off is relative to the overall magnitude, not to each bin.
function close(actual: ArrayLike<number>, expected: number[]): void {
  let scale = 1;
  for (const v of expected) scale = Math.max(scale, Math.abs(v));
  expectAllClose(actual, expected, 1e-10, 1e-12 * scale * Math.log2(expected.length + 2));
}

describe('fft (vs numpy.fft)', () => {
  for (const c of fx.cases) {
    it(`n = ${c.n}`, () => {
      const F = fft(c.re, c.im);
      close(F.re, c.fft_re);
      close(F.im, c.fft_im);
      const Fi = ifft(c.re, c.im);
      close(Fi.re, c.ifft_re);
      close(Fi.im, c.ifft_im);
      const Fr = fftReal(c.re);
      close(Fr.re, c.fftreal_re);
      close(Fr.im, c.fftreal_im);
      const R = rfft(c.re);
      close(R.re, c.rfft_re);
      close(R.im, c.rfft_im);
      const Rp = rfft(c.re, c.pad);
      close(Rp.re, c.rfft_pad_re);
      close(Rp.im, c.rfft_pad_im);
      const Rt = rfft(c.re, c.trunc);
      close(Rt.re, c.rfft_trunc_re);
      close(Rt.im, c.rfft_trunc_im);
      close(irfft(R.re, R.im, c.n), c.irfft_back);
      close(irfft(c.rand_re, c.rand_im, 2 * c.n + 1), c.irfft_odd);
    });
  }

  it('round-trips and has Hermitian real-input spectra', () => {
    const x = Array.from({ length: 37 }, (_, i) => Math.sin(i) + i / 10);
    const F = fftReal(x);
    expect(F.im[0]).toBe(0);
    for (let k = 1; k < 37; k++) {
      expect(F.re[37 - k]).toBe(F.re[k]);
      expect(F.im[37 - k]).toBe(-F.im[k]);
    }
    const back = ifft(F.re, F.im);
    expectAllClose(back.re, x, 1e-12, 1e-12);
    expectAllClose(irfft(rfft(x).re, rfft(x).im, 37), x, 1e-12, 1e-12);
  });

  it('validates lengths and helpers', () => {
    expect(() => fft([1, 2], undefined, 0)).toThrow(RangeError);
    expect(() => rfft([1, 2], 2.5)).toThrow(RangeError);
    expect(nextPowerOfTwo(1)).toBe(1);
    expect(nextPowerOfTwo(5)).toBe(8);
    expect(nextPowerOfTwo(64)).toBe(64);
  });
});
