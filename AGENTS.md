# Repository Guidelines

## Remote and push policy

- `public` points to the public repository:
  `git@github.com:matchy-at-cmu/10-701_intro-to-ml.git`.
- `private` points to the private repository:
  `git@github.com:matchy-at-cmu/10-701_intro-to-ml-private.git`.
- `public/main` is the public base. The `private` branch may contain
  homework solutions and must remain based on `public/main`.
- Homework source, notebooks, generated PDFs, figures, and other private
  work may be committed and pushed only to `private`.
- Never push `private` to `public`, and never use `git push --all` or
  `git push --mirror` in this repository.
- Before pushing, inspect the target remote explicitly. Prefer commands such
  as `git push private private:main`; do not rely on an ambiguous default
  remote.
- Push to `public` only after explicitly reviewing that every commit and file
  is suitable for public release.
- If private history is rebased onto `public/main`, use
  `--force-with-lease` only for the private remote and verify the remote tip
  before rewriting it.
