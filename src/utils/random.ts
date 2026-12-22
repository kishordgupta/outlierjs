import type { Vector } from '../core/types';

/**
 * Small, fast, seedable pseudo-random generator (sfc32 seeded with splitmix32).
 * Not cryptographically secure. Results are reproducible across platforms, but
 * do not match NumPy's random streams.
 */
export class RandomState {
  private a: number;
  private b: number;
  private c: number;
  private d: number;
  private spareNormal: number | null = null;

  constructor(seed?: number) {
    let s = (seed ?? Math.floor(Math.random() * 2 ** 32)) >>> 0;
    const next = (): number => {
      s = (s + 0x9e3779b9) >>> 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.a = next();
    this.b = next();
    this.c = next();
    this.d = next();
    for (let i = 0; i < 12; i++) this.nextUint32();
  }

  /** Uniform 32-bit unsigned integer. */
  nextUint32(): number {
    const t = (((this.a + this.b) >>> 0) + this.d) >>> 0;
    this.d = (this.d + 1) >>> 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) >>> 0;
    this.c = (this.c << 21) | (this.c >>> 11);
    this.c = (this.c + t) >>> 0;
    return t;
  }

  /** Uniform float in `[0, 1)` with 53 bits of randomness. */
  random(): number {
    const hi = this.nextUint32() >>> 5;
    const lo = this.nextUint32() >>> 6;
    return (hi * 67108864 + lo) / 9007199254740992;
  }

  /** Uniform float in `[low, high)`. */
  uniform(low = 0, high = 1): number {
    return low + (high - low) * this.random();
  }

  /** Uniform integer in `[low, high)`; with one argument, in `[0, low)`. */
  randint(low: number, high?: number): number {
    if (high === undefined) {
      high = low;
      low = 0;
    }
    return low + Math.floor(this.random() * (high - low));
  }

  /** Normally distributed sample (Box-Muller). */
  normal(loc = 0, scale = 1): number {
    if (this.spareNormal !== null) {
      const z = this.spareNormal;
      this.spareNormal = null;
      return loc + scale * z;
    }
    let u = 0;
    while (u === 0) u = this.random();
    const v = this.random();
    const r = Math.sqrt(-2 * Math.log(u));
    this.spareNormal = r * Math.sin(2 * Math.PI * v);
    return loc + scale * r * Math.cos(2 * Math.PI * v);
  }

  /** Vector of `n` normal samples. */
  normals(n: number, loc = 0, scale = 1): Vector {
    return Array.from({ length: n }, () => this.normal(loc, scale));
  }

  /** A random permutation of `[0, n)`. */
  permutation(n: number): Vector {
    const out = Array.from({ length: n }, (_, i) => i);
    this.shuffle(out);
    return out;
  }

  /** Shuffle `arr` in place (Fisher-Yates) and return it. */
  shuffle<T>(arr: T[]): T[] {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(this.random() * (i + 1));
      const t = arr[i];
      arr[i] = arr[j];
      arr[j] = t;
    }
    return arr;
  }

  /**
   * `size` integers drawn from `[0, n)`. Without replacement (the default)
   * `size` must not exceed `n`.
   */
  choice(n: number, size: number, replace = false): Vector {
    if (replace) return Array.from({ length: size }, () => this.randint(n));
    if (size > n)
      throw new RangeError(`Cannot take ${size} samples from ${n} without replacement.`);
    if (size > n / 4) return this.permutation(n).slice(0, size);
    const seen = new Set<number>();
    const out: Vector = [];
    while (out.length < size) {
      const k = this.randint(n);
      if (!seen.has(k)) {
        seen.add(k);
        out.push(k);
      }
    }
    return out;
  }
}

/** Normalise a `randomState` option into a {@link RandomState}. */
export function checkRandomState(seed?: number | RandomState): RandomState {
  return seed instanceof RandomState ? seed : new RandomState(seed);
}
