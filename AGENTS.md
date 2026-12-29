# Aleph Print

## Git workflow

- Develop on `develop`. Keep it local, without a remote tracking branch. Never publish it.
- Only `main` goes to GitHub. Do not use `git push --all` or `git push --mirror`.
- Commit, integrate into local `main` and push only when explicitly requested. A local merge does not authorize a push.
- To publish an approved release, use `git push origin main`. Preserve uncommitted work and local files.
- Keep the historical `aleph-plugin` branch local. The remote is `colarelli/aleph-print`.

See `CLAUDE.md` for project architecture and checks.
