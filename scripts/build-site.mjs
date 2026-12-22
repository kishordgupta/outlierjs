// Builds the demo page into site/, with the API docs (from `npm run docs`) under site/api/.
//   node scripts/build-site.mjs           build once
//   node scripts/build-site.mjs --watch   rebuild on change (for local development)
import { build, context } from 'esbuild';
import { cpSync, existsSync, mkdirSync, rmSync } from 'node:fs';

const out = 'site';
const watch = process.argv.includes('--watch');

rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
for (const f of ['index.html', 'style.css']) cpSync(`demo/${f}`, `${out}/${f}`);
if (existsSync('docs')) cpSync('docs', `${out}/api`, { recursive: true });
else console.warn('docs/ not found: run `npm run docs` first to include the API docs.');

const options = {
  entryPoints: { main: 'demo/main.ts', worker: 'demo/worker.ts' },
  outdir: out,
  bundle: true,
  format: 'iife',
  target: 'es2022',
  minify: !watch,
  sourcemap: watch,
  legalComments: 'none',
  logLevel: 'info',
};

if (watch) {
  const ctx = await context(options);
  await ctx.watch();
} else {
  await build(options);
}
