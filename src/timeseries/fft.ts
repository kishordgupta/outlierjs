/**
 * Discrete Fourier transforms for any length, following `numpy.fft` conventions:
 *
 * - forward transform `X[k] = sum_t x[t] * exp(-2 pi i k t / n)` (no scaling);
 * - inverse transform scaled by `1 / n`.
 *
 * Power-of-two lengths use an iterative radix-2 Cooley-Tukey transform; every
 * other length uses Bluestein's chirp-z algorithm on top of it, so every length
 * runs in `O(n log n)`. Twiddle factors are computed directly with `Math.cos` /
 * `Math.sin` (no recurrences), which keeps results within a few ulps of
 * NumPy's pocketfft.
 *
 * @module
 */

/** A complex vector stored as separate real and imaginary parts. */
export interface ComplexArray {
  re: Float64Array;
  im: Float64Array;
}

/** `true` if `n` is a power of two (`n >= 1`). */
export function isPowerOfTwo(n: number): boolean {
  return n >= 1 && (n & (n - 1)) === 0;
}

/** Smallest power of two `>= n` (`n >= 1`). */
export function nextPowerOfTwo(n: number): number {
  let p = 1;
  while (p < n) p *= 2;
  return p;
}

interface Radix2Plan {
  rev: Uint32Array;
  cos: Float64Array;
  sin: Float64Array;
}

const radix2Plans = new Map<number, Radix2Plan>();

function radix2Plan(n: number): Radix2Plan {
  let plan = radix2Plans.get(n);
  if (plan) return plan;
  const bits = Math.round(Math.log2(n));
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    let v = i;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (v & 1);
      v >>= 1;
    }
    rev[i] = r;
  }
  const half = n >> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    const a = (2 * Math.PI * k) / n;
    cos[k] = Math.cos(a);
    sin[k] = Math.sin(a);
  }
  plan = { rev, cos, sin };
  if (radix2Plans.size > 64) radix2Plans.clear();
  radix2Plans.set(n, plan);
  return plan;
}

/** In-place unscaled radix-2 transform; `sign = -1` forward, `+1` inverse. */
function radix2InPlace(re: Float64Array, im: Float64Array, sign: 1 | -1): void {
  const n = re.length;
  if (n <= 1) return;
  const { rev, cos, sin } = radix2Plan(n);
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (j > i) {
      let t = re[i];
      re[i] = re[j];
      re[j] = t;
      t = im[i];
      im[i] = im[j];
      im[j] = t;
    }
  }
  for (let size = 2; size <= n; size *= 2) {
    const halfSize = size >> 1;
    const step = n / size;
    for (let start = 0; start < n; start += size) {
      for (let k = 0; k < halfSize; k++) {
        const wr = cos[k * step];
        const wi = sign * sin[k * step];
        const a = start + k;
        const b = a + halfSize;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

interface BluesteinPlan {
  m: number;
  /** chirp `exp(-i pi k^2 / n)` for k < n */
  wr: Float64Array;
  wi: Float64Array;
  /** FFT of the conjugate chirp filter (length m) */
  br: Float64Array;
  bi: Float64Array;
}

const bluesteinPlans = new Map<number, BluesteinPlan>();

function bluesteinPlan(n: number): BluesteinPlan {
  let plan = bluesteinPlans.get(n);
  if (plan) return plan;
  const m = nextPowerOfTwo(2 * n - 1);
  const wr = new Float64Array(n);
  const wi = new Float64Array(n);
  const twoN = 2 * n;
  for (let k = 0; k < n; k++) {
    // k^2 mod 2n keeps the angle small and exact
    const k2 = (k * k) % twoN;
    const a = (Math.PI * k2) / n;
    wr[k] = Math.cos(a);
    wi[k] = -Math.sin(a);
  }
  const br = new Float64Array(m);
  const bi = new Float64Array(m);
  br[0] = wr[0];
  bi[0] = -wi[0];
  for (let k = 1; k < n; k++) {
    br[k] = br[m - k] = wr[k];
    bi[k] = bi[m - k] = -wi[k];
  }
  radix2InPlace(br, bi, -1);
  plan = { m, wr, wi, br, bi };
  if (bluesteinPlans.size > 64) bluesteinPlans.clear();
  bluesteinPlans.set(n, plan);
  return plan;
}

/**
 * Unscaled transform of any length; returns new arrays.
 *
 * Bluestein: with the chirp `c[k] = exp(sign * i pi k^2 / n)` and
 * `kt = (k^2 + t^2 - (k - t)^2) / 2`, the DFT becomes
 * `X[k] = c[k] * sum_t (x[t] c[t]) conj(c[k - t])`, a circular convolution of
 * length `m >= 2n - 1` evaluated with radix-2 transforms.
 */
function transform(re: Float64Array, im: Float64Array, sign: 1 | -1): ComplexArray {
  const n = re.length;
  if (isPowerOfTwo(n) || n === 0) {
    const r = Float64Array.from(re);
    const i = Float64Array.from(im);
    radix2InPlace(r, i, sign);
    return { re: r, im: i };
  }
  const { m, wr, wi, br, bi } = bluesteinPlan(n);
  // forward chirp is (wr, wi); the inverse direction uses its conjugate
  const s = sign === -1 ? 1 : -1;
  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    const ci = s * wi[k];
    ar[k] = re[k] * wr[k] - im[k] * ci;
    ai[k] = re[k] * ci + im[k] * wr[k];
  }
  radix2InPlace(ar, ai, -1);
  // filter spectrum: B for the forward direction, conj(B) for the inverse
  // (the filter is symmetric, so FFT{conj(b)} = conj(B)).
  for (let k = 0; k < m; k++) {
    const fr = br[k];
    const fi = s * bi[k];
    const xr = ar[k] * fr - ai[k] * fi;
    const xi = ar[k] * fi + ai[k] * fr;
    ar[k] = xr;
    ai[k] = xi;
  }
  radix2InPlace(ar, ai, 1);
  const outR = new Float64Array(n);
  const outI = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const ci = s * wi[k];
    const xr = ar[k] / m;
    const xi = ai[k] / m;
    outR[k] = xr * wr[k] - xi * ci;
    outI[k] = xr * ci + xi * wr[k];
  }
  return { re: outR, im: outI };
}

function resize(x: ArrayLike<number> | undefined, n: number): Float64Array {
  const out = new Float64Array(n);
  if (!x) return out;
  const len = Math.min(n, x.length);
  for (let i = 0; i < len; i++) out[i] = x[i];
  return out;
}

function checkLength(n: number): void {
  if (!Number.isInteger(n) || n < 1) {
    throw new RangeError(`Invalid number of FFT data points (${n}); must be a positive integer.`);
  }
}

/**
 * Complex forward DFT, like `numpy.fft.fft(re + 1j * im, n)`.
 * The input is zero-padded or truncated to `n` (default: its length).
 */
export function fft(re: ArrayLike<number>, im?: ArrayLike<number>, n = re.length): ComplexArray {
  checkLength(n);
  return transform(resize(re, n), resize(im, n), -1);
}

/**
 * Complex inverse DFT (scaled by `1/n`), like `numpy.fft.ifft(re + 1j * im, n)`.
 */
export function ifft(re: ArrayLike<number>, im?: ArrayLike<number>, n = re.length): ComplexArray {
  checkLength(n);
  const out = transform(resize(re, n), resize(im, n), 1);
  for (let k = 0; k < n; k++) {
    out.re[k] /= n;
    out.im[k] /= n;
  }
  return out;
}

/**
 * Forward DFT of a real signal, like `numpy.fft.fft(x, n)` for real `x`.
 * The output is exactly Hermitian-symmetric (`X[n-k] = conj(X[k])`, with real
 * DC and Nyquist bins), as NumPy's real-input path produces.
 */
export function fftReal(x: ArrayLike<number>, n = x.length): ComplexArray {
  checkLength(n);
  const half = rfft(x, n);
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let k = 0; k < half.re.length; k++) {
    re[k] = half.re[k];
    im[k] = half.im[k];
  }
  for (let k = half.re.length; k < n; k++) {
    re[k] = half.re[n - k];
    im[k] = -half.im[n - k];
  }
  return { re, im };
}

/**
 * One-sided forward DFT of a real signal, like `numpy.fft.rfft(x, n)`:
 * returns the `floor(n / 2) + 1` non-negative-frequency bins.
 */
export function rfft(x: ArrayLike<number>, n = x.length): ComplexArray {
  checkLength(n);
  const full = transform(resize(x, n), new Float64Array(n), -1);
  const h = Math.floor(n / 2) + 1;
  const re = full.re.slice(0, h);
  const im = full.im.slice(0, h);
  im[0] = 0;
  if (n % 2 === 0) im[h - 1] = 0;
  return { re, im };
}

/**
 * Inverse of {@link rfft}, like `numpy.fft.irfft(X, n)`: returns a real signal of
 * length `n` (default `2 * (X.length - 1)`). Missing bins are zero; the imaginary
 * parts of the DC and (for even `n`) Nyquist bins are ignored, as in NumPy.
 */
export function irfft(
  re: ArrayLike<number>,
  im?: ArrayLike<number>,
  n = 2 * (re.length - 1),
): Float64Array {
  checkLength(n);
  const h = Math.floor(n / 2) + 1;
  const fr = new Float64Array(n);
  const fi = new Float64Array(n);
  const avail = Math.min(h, re.length);
  for (let k = 0; k < avail; k++) {
    fr[k] = re[k];
    fi[k] = im ? im[k] : 0;
  }
  fi[0] = 0;
  if (n % 2 === 0 && avail === h) fi[h - 1] = 0;
  for (let k = 1; k < h; k++) {
    const j = n - k;
    if (j >= h) {
      fr[j] = fr[k];
      fi[j] = -fi[k];
    }
  }
  const out = transform(fr, fi, 1);
  const res = new Float64Array(n);
  for (let k = 0; k < n; k++) res[k] = out.re[k] / n;
  return res;
}
