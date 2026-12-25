// Publishes the package from CI (the changesets publish step).
//
// npm only lets a token stage a version; a maintainer then publishes it with
// 2FA via `npm stage approve <id>`. Once npm trusted publishing is set up for
// this repo, set the repository variable NPM_PUBLISH_MODE=direct to publish
// straight away with `changeset publish`.
import { execFileSync, spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';

const { name, version } = JSON.parse(readFileSync('package.json', 'utf8'));
const dryRun = process.argv.includes('--dry-run');

const res = await fetch(`https://registry.npmjs.org/${name}/${version}`);
if (res.status === 200) {
  console.log(`${name}@${version} is already on npm; nothing to publish.`);
  process.exit(0);
}
if (res.status !== 404) {
  console.error(`Unexpected registry response for ${name}@${version}: ${res.status}`);
  process.exit(1);
}

execFileSync('npm', ['run', 'build'], { stdio: 'inherit' });

if (process.env.NPM_PUBLISH_MODE === 'direct') {
  execFileSync('npx', ['changeset', 'publish'], { stdio: 'inherit' });
  process.exit(0);
}

const args = ['stage', 'publish', '--access', 'public'];
if (process.env.GITHUB_ACTIONS) args.push('--provenance');
if (dryRun) args.push('--dry-run');
const out = spawnSync('npm', args, { encoding: 'utf8' });
process.stdout.write(out.stdout);
process.stderr.write(out.stderr);
if (out.status === 0) {
  console.log(`Staged ${name}@${version}. Approve it with: npm stage approve <stage id above>`);
  process.exit(0);
}
if (/already (been )?staged|already exists|E409/i.test(out.stdout + out.stderr)) {
  console.log(`${name}@${version} is already staged and waiting for approval.`);
  process.exit(0);
}
process.exit(out.status ?? 1);
