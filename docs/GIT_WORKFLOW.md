# Git workflow

- `main` is the shared integration branch.
- Each member creates a separate feature branch: `feature/data-engineering`, `feature/supervised-ml`, `feature/anomaly-explainability`, or `feature/application`.
- Pull latest `main` before starting and before opening a PR.
- Push only to your own branch; use pull requests for integration.
- Do not force-push shared branches or commit directly to main.
- Keep PRs focused and describe tests, screenshots (for UI), and known limitations.
- Resolve merge conflicts with the owning member; never overwrite another member's work.
