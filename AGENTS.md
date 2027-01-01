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
