# Ivon agent

Read the [ownership rules](CLAUDE.md) before editing.
Preserve the file-specific permission and plan requirements for human-owned files.

## Worktrees and pull requests

Use one branch, linked worktree and PR per change. From the primary checkout,
check `git status --short --branch` and `git worktree list`. Reuse the task's
worktree for follow-ups. For new work, choose a unique task name.

```sh
topic=example-fix
tree="../worktrees/ivon-agent/$topic"
git fetch origin main &&
  git worktree add --no-track -b "codex/$topic" "$tree" origin/main &&
  cd "$tree"
```

Leave the primary checkout and its services intact. Edit and test in the task
worktree, commit only your changes and review `git diff origin/main...HEAD`.
Push the task branch with `git push -u origin HEAD` and open a PR against `main`
(`gh pr create --base main`). Include check results and gaps, then return the PR URL.
Never push directly to `main`. Merge or deploy only with separate authorization.

## Local deployments

Pushes and merges do not deploy. Keep GitHub Actions and native Git deployment
integrations disabled. When a release is authorized, run the relevant script
from the repository root at the reviewed commit. Verify the live target and
report the commit, deployment URL or service version, and checks.

**Ivon CLI and native sandbox** ship together on PyPI. There is no hosted API
to restart here. Keep service credentials out of this public repository.

1. After installing the package in an isolated Python 3.12 environment, run
   `scripts/release.sh --check-native` on both Intel and Apple silicon macOS.
2. Run `scripts/release.sh` with `uv` available to build, install and test the
   distribution without publishing. Check the intended version in `pyproject.toml`.
3. For authorized publication only, use a clean, fetched `origin/main` with
   `LICENSE`. Inject a project-scoped `UV_PUBLISH_TOKEN` at runtime and run
   `scripts/release.sh --upload`. Confirm the version and both files on PyPI.
   Never replace an existing version. The voice gateway ships from Pet Moment.
