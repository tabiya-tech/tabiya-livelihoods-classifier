# Contributing to Tabiya Livelihoods Classifier

Thank you for your interest in contributing to **Tabiya Livelihoods Classifier**! Whether you're reporting a bug, improving documentation, adding language support, or writing code, your help is always welcome.

By participating in this project, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to Contribute

You don't need to write code to make a meaningful contribution:

- **Report bugs:** Let us know when something isn't working as expected.
- **Suggest improvements:** Share ideas for new features, API ergonomics, model evaluation, or better workflows.
- **Improve documentation:** Fix typos, clarify setup steps, or expand guides in [README.md](README.md), [ARCHITECTURE.md](ARCHITECTURE.md), or `docs/`.
- **Add language support:** Help bring job-ad entity extraction and linking to more languages (see [Adding a language](README.md#adding-a-language)).
- **Write tests or code:** Fix issues, improve test coverage, or build new features across the backend services, frontends, training/evaluation scripts, or IaC.

## Reporting Bugs & Suggesting Ideas

**Found a security vulnerability?** Please don't open a public issue. Report it privately as described in our [Security Policy](SECURITY.md).

Before opening a new issue, please do a quick search of [existing GitHub issues](https://github.com/tabiya-tech/tabiya-livelihoods-classifier/issues) to see if it has already been raised.

- **For bugs:** Include the affected component, what you did, what you expected to happen, what actually happened, and any relevant logs or screenshots.
- **For feature ideas:** Describe the problem you're trying to solve and how the idea would help users, integrators, or developers.

If you're planning a large change, opening an issue first is a great way to align on the approach before spending time writing code.

## Making a Code Contribution

1. **Fork and branch**
   Fork the repository, clone your fork locally (with [Git LFS](https://git-lfs.com/) installed), and create a new branch from `main`:

   ```bash
   git checkout -b my-short-branch-name
   ```

2. **Set up your local environment**
   - **Commit message hook:** every commit message must follow our [commit message convention](#commit-messages-and-pull-request-titles). The repository's `commit-msg` hook checks each commit and rejects messages that don't follow it. It needs only Python 3.9+, and you don't have to install anything:
     - `./run-before-merge.sh` (step 4) turns it on the first time you run it. To have your commits checked from the start, turn it on yourself now:

       ```bash
       git config core.hooksPath .githooks
       ```

     This setting replaces `.git/hooks`, so any hooks you keep there stop running.
   - **Python modules:** This repository is a monorepo of independent Poetry projects (`backend/shared`, `backend/ner`, `backend/nel`, `backend/nel_v2`, `backend/classify`, `backend/classify_v2`, `training`, `evaluation`). Follow the [Installation guide](README.md#installation) to set up each module's virtual environment. Remember to deactivate any active virtualenv before running Poetry in a different module.
   - **Frontends (`app/` and `docs/`):** Node.js 20 and Yarn. Run `yarn install --frozen-lockfile` inside `app/` or `docs/`.
   - **Infrastructure (`iac/`):** See [iac/README.md](iac/README.md). Never run `pulumi up` directly without first running `prepare.py`.

3. **Make your changes**
   Keep pull requests focused on one change at a time so they are easier to review.

4. **Run the checks**
   Before opening a pull request, run the pre-merge script from a bash-compatible terminal (Linux, macOS, or Cygwin; Windows cmd and PowerShell are not supported):

   ```bash
   ./run-before-merge.sh
   ```

   You can also run specific suites non-interactively (`./run-before-merge.sh --all`, `--backend`, `--frontend`, or `--hooks`). This runs the `.githooks` regression tests, `poetry run pytest` across the backend modules, and `yarn build` (`tsc && vite build`) for `app/` and `docs/`. It also turns on the commit message hook from step 2 if it isn't on yet.

5. **Open a Pull Request**
   Push your branch to your fork and open a pull request targeting `main`. Briefly explain what changed and why, and reference any related GitHub issue (for example, `Closes #123`) or Jira ticket (for example, `CORE-123`).

## Code Style & Testing

- **Python (backend, training, evaluation, IaC):** Follow [PEP 8](https://peps.python.org/pep-0008/) and add type annotations for new or modified functions.
- **TypeScript / React (`app/` and `docs/`):** Keep `yarn build` (`tsc && vite build`) free of TypeScript errors.
- **Backend tests:** Each backend module has its own `pytest` suite (`poetry run pytest`).
  - `backend/nel` and `backend/nel_v2` depend on `backend/shared` in editable mode.
  - `backend/nel_v2` requires `--extras inference` when installing dependencies for local model tests, and deselects `integration` tests by default (`-m 'not integration'`). Don't run live integration tests unless explicitly needed.
- **Hook tests:** Run `python3 -m unittest discover -s .githooks -v` whenever you change `.githooks/commit-msg`.

## Commit Messages and Pull Request Titles

Both your **commit messages** and your **pull request title** must follow [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/):

```text
<type>(<optional scope>): <description>
```

- **Commit messages:** the first line (the subject) of every commit follows this format. If the change needs more explanation, add a body after a blank line. The [`commit-msg` hook](#making-a-code-contribution) checks this as you commit. It accepts messages that git writes for you, such as merge commits, `Revert "…"` and `fixup!`.
- **Pull request titles:** we use **Squash and merge** on `main`, so **your pull request title becomes the commit message on `main`**. The **Validate PR title** check enforces the format on every pull request. You don't need to squash your commits yourself.

For breaking changes, add `!` before the colon (e.g., `feat(classify_v2)!: change taxonomy entity response schema`) and explain the migration under `BREAKING CHANGE:` in the commit body and the PR description.

### Allowed Types

| Type | When to use | Example |
| --- | --- | --- |
| `feat` | A new user-facing or API feature | `feat(ner): add Spanish tokenizer support` |
| `fix` | A bug fix | `fix(classify_v2): forward request language to NER and NEL` |
| `docs` | Documentation-only changes | `docs: clarify multi-module Poetry setup in README` |
| `refactor` | Code restructuring without behavior changes | `refactor(nel_v2): extract embedding batch helper` |
| `perf` | Performance improvements | `perf(nel): cache normalized taxonomy embeddings` |
| `test` | Adding or updating tests | `test(shared): cover locale normalization edge cases` |
| `build` | Build system, packaging, or dependency updates | `build(deps): bump fastapi` |
| `ci` | CI/CD workflow changes | `ci(backend): run unit tests on Python 3.11` |
| `chore` | Maintenance tasks outside app code and tests | `chore: update .env.example` |
| `style` | Formatting or whitespace-only changes | `style(app): normalize imports` |
| `revert` | Reverting a previous commit | `revert: feat(ner): add Spanish tokenizer support` |

### Quick Rules

- **Scope** (optional): lowercase only (e.g., `ner`, `nel`, `nel_v2`, `classify`, `classify_v2`, `shared`, `app`, `docs`, `iac`, `training`, `evaluation`, `docker`, `deps`).
- **Description:** start with a lowercase letter (or digit), use imperative mood (`add`, `fix`, not `added`/`fixes`), and do not end with a period (`.`).
- **Length:** aim for 72 characters or fewer (100 characters max).
- **Jira ticket (optional):** if your change corresponds to a Jira ticket, you can include the key in parentheses at the end of the commit subject or PR title (for example, `fix(nel_v2): embed alt labels (CORE-923)`).

If the **Validate PR title** check fails, simply click **Edit** next to your PR title on GitHub and save. The check re-runs automatically with no need to force-push.

To check a title before opening your PR, run the same validator the check uses ([.githooks/commit-msg](.githooks/commit-msg)):

```bash
python3 .githooks/commit-msg --title="feat(ner): add Spanish tokenizer support"
```

## License

By contributing to Tabiya Livelihoods Classifier, you agree that your code contributions will be licensed under the project's [MIT License](LICENSE) and any dataset contributions under [CC BY 4.0](DATA_LICENSE).
