// Smoke test of the built ESM bundle on every supported Node version.
import * as od from '../dist/index.js';

const X = Array.from({ length: 50 }, (_, i) => [Math.sin(i), Math.cos(i)]);
X.push([8, 8]);
const names = Object.keys(od).filter((k) => typeof od[k] === 'function');
if (!names.includes('BaseDetector')) throw new Error('BaseDetector export missing');
const det = new od.MAD().fit(X.map((r) => [r[0] + r[1]]));
if (det.labels.at(-1) !== 1) throw new Error('MAD failed to flag the obvious outlier');
console.log(`ESM OK: ${names.length} exports`);
