# Agent Instructions

Monorepo of independent Python (Poetry) modules, React/TypeScript frontends, and Pulumi IaC stacks. The human contributor guide is [CONTRIBUTING.md](CONTRIBUTING.md).

| Directory | What it is | Tooling |
| --- | --- | --- |
| `backend/shared/` | Shared utilities and language registry (`tabiya-shared`) | Python 3.11, Poetry |
| `backend/ner/` | Named Entity Recognition service (`tabiya-ner`) | Python 3.11, Poetry, FastAPI |
| `backend/nel/` | Named Entity Linking v1 service (`tabiya-nel`) | Python 3.11, Poetry, FastAPI |
| `backend/nel_v2/` | Named Entity Linking v2 service (`tabiya-nel-v2`) | Python 3.11, Poetry, FastAPI |
| `backend/classify/` | Classify v1 orchestrator service (`tabiya-classify`) | Python 3.11, Poetry, FastAPI |
| `backend/classify_v2/` | Classify v2 orchestrator service (`tabiya-classify-v2`) | Python 3.11, Poetry, FastAPI |
| `app/` | Job analysis & API key dashboard | React + TypeScript, Vite, Yarn (Node 20) |
| `docs/` | Documentation site | React + TypeScript, Vite, Yarn (Node 20) |
| `training/` | Model training scripts (`tabiya-training`) | Python 3.11, Poetry |
| `evaluation/` | Model evaluation scripts (`tabiya-evaluation`) | Python 3.11, Poetry |
| `iac/` | GCP + AWS Route 53 infrastructure (8 stacks) | Pulumi, Python 3.11 (`requirements.txt`) |

## Checks

Run these from the directory of each subproject you changed. They match CI.

Backend modules (`backend/shared`, `backend/ner`, `backend/nel`, `backend/classify`, `backend/nel_v2`, `backend/classify_v2`):

```bash
# Deactivate any active virtualenv first so Poetry uses each module's own environment.
# Install backend/shared first if running nel or nel_v2:
#   (cd backend/shared && poetry install --no-root)
# For backend/nel_v2, install with: poetry install --no-interaction --extras inference
poetry run pytest
```

Frontends (`app/` and `docs/`):

```bash
yarn install --frozen-lockfile
VITE_FIREBASE_API_KEY=ci-placeholder \
VITE_FIREBASE_AUTH_DOMAIN=ci-placeholder \
VITE_FIREBASE_PROJECT_ID=ci-placeholder \
VITE_API_BASE_URL=ci-placeholder \
VITE_DOCS_URL=ci-placeholder \
yarn build
```

Commit hook tests (from repo root):

```bash
python3 -m unittest discover -s .githooks -v
```

## Tests

- Add or update unit tests for code you change.
- `backend/nel_v2` deselects `integration` tests by default (`addopts = "-m 'not integration'"`). Don't run `-m integration` tests unless asked — they require live external services (taxonomy API / MongoDB Atlas).
- Each backend module pins different dependency versions and has its own virtualenv; never mix Poetry environments across modules.

## Boundaries

- Never commit secrets, `.env` files, `HF_TOKEN`, API keys, or Pulumi stack configs.
- Never run `pulumi up` directly without first running `iac/scripts/prepare.py` (deployments are triggered via GitHub Actions).
- Keep each pull request focused on one task, targeting `main`.
- If the `commit-msg` hook rejects a commit, fix the message instead of using `git commit --no-verify`.

## Commit messages and pull request titles

Commit subjects and PR titles both follow [Conventional Commits](https://www.conventionalcommits.org/): `<type>(<optional scope>): <description>`. PRs are squash-merged, so the PR title becomes the commit message on `main`. The `.githooks/commit-msg` hook checks commits, and `.github/workflows/pr-title.yml` runs the same script on PR titles. To check a title before opening a PR, run `python3 .githooks/commit-msg --title="<title>"`.

- Types: `feat`, `fix`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `style`, `revert`
- Scope: optional and lowercase, e.g. `ner`, `nel`, `nel_v2`, `classify`, `classify_v2`, `shared`, `app`, `docs`, `iac`, `training`, `evaluation`, `deps`
- Description: imperative, starts with a lowercase letter or digit, no trailing period. Aim for ≤72 characters in total (hard limit 100).
- Reference the Jira key at the end of the subject or title, e.g. `fix(nel_v2): embed alt labels (CORE-923)`, or `Closes #123` in the PR description.
- Breaking change: add `!` before `:` and explain the migration under `BREAKING CHANGE:` in the commit body and PR description.
