# Contributing to outlierjs

Thanks for helping! Bug reports, PyOD parity fixes, performance work and new
detectors are all welcome.

## Setup

```bash
git clone https://github.com/kishordgupta/outlierjs.git
cd outlierjs
npm install
npm test
```

Node 22 or newer is needed for development (the published package runs on Node 18+ and in browsers).

| Command                           | What it does                                               |
| --------------------------------- | ---------------------------------------------------------- |
| `npm test`                        | Run the test-suite (vitest)                                |
| `npm run test:coverage`           | Tests with a coverage report                               |
| `npm run lint` / `npm run format` | ESLint / Prettier                                          |
| `npm run typecheck`               | `tsc --noEmit`                                             |
| `npm run build`                   | Build ESM + CJS bundles and type declarations into `dist/` |
| `npm run check:package`           | `publint` and `are-the-types-wrong` on the built package   |
| `npm run docs`                    | API reference (TypeDoc) into `docs/`                       |
| `npm run site`                    | Demo page + API reference into `site/` (GitHub Pages)      |
| `npm run demo`                    | Rebuild the demo on change (serve `site/` to view it)      |

## How detectors are tested against PyOD

Every detector is checked against the Python reference implementation:

1. `scripts/fixtures/models/<name>.py` runs PyOD on a shared dataset and writes
   `test/fixtures/<name>.json` (scores, threshold, labels).
2. `test/<name>.test.ts` runs the same data through outlierjs and compares.

Deterministic detectors must match PyOD's scores to about 1e-7 relative
tolerance; iterative solvers may use a looser, documented tolerance. Randomised
detectors can't match NumPy's random streams, so their tests compare ROC AUC and
rank correlation with PyOD, and check reproducibility with a fixed `randomState`.

To regenerate fixtures you need Python 3.10+:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r scripts/fixtures/requirements.txt
python scripts/fixtures/generate_all.py            # all detectors
python scripts/fixtures/generate_all.py lof knn    # just some
```

## Adding a detector

1. Create `src/models/<name>.ts` extending `BaseDetector` (see `src/models/mad.ts`).
   Implement `_fit(X)` (return training scores) and `_decisionFunction(X)`.
   Higher scores mean more abnormal.
2. Use camelCase versions of PyOD's parameter names, with the same defaults.
3. Write TSDoc for the class and every option, citing the paper and the PyOD class.
4. Add a fixture script and a test as described above.
5. Export it from `src/index.ts` and add it to the table in `README.md`.
6. Run `npm run changeset` and describe the change.

## Pull requests

- Keep PRs focused; one detector or fix per PR is ideal.
- CI must pass: lint, format, types, tests on several Node versions and OSes, and package checks.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages (`feat:`, `fix:`, `docs:` ...).

## Releasing (maintainers)

Releases are automated with [changesets](https://github.com/changesets/changesets):

1. PRs include a changeset (`npm run changeset`).
2. On `main`, the Release workflow opens or updates a "chore: release" PR that bumps versions and updates `CHANGELOG.md`.
3. Merging that PR publishes to npm with provenance.

npm publishing uses either [trusted publishing](https://docs.npmjs.com/trusted-publishers)
(recommended: link this repository and the `release.yml` workflow on npmjs.com) or an
`NPM_TOKEN` repository secret.
