// Smoke test of the installed package (CommonJS) on every supported Node version.
const od = require('outlierjs');

const X = Array.from({ length: 50 }, (_, i) => [Math.sin(i) + Math.cos(i)]);
X.push([8]);
const det = new od.MAD().fit(X);
if (det.labels[det.labels.length - 1] !== 1)
  throw new Error('MAD failed to flag the obvious outlier');
console.log(`CJS OK: ${Object.keys(od).length} exports`);
