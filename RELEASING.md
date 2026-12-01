# Releasing

This guide covers five packages: reducers, imcombiners, ndfiltrs, astroapers,
and astroimred. Each package keeps a short `RELEASING.md` with its own
differences. In this guide, `<package>` is the package name, `X.Y.Z` is the
version, and `<tag>` is `vX.Y.Z`.

| Package | PyPI name | crates.io | Tag form | Release workflow | Docs workflow |
| --- | --- | --- | --- | --- | --- |
| reducers | `reducers` | yes | `vX.Y.Z` | `release.yml` | `pages.yml` |
| imcombiners | `imcombiners` | yes | `vX.Y.Z` | `release.yml` | `docs.yml` |
| ndfiltrs | `ndfiltrs` | yes | `vX.Y.Z` | `release.yml` | `docs.yml` |
| astroapers | `astroapers` | yes | `vX.Y.Z` | `release.yml` | `docs.yml` |
| astroimred | `astroimred` | no | `vX.Y.Z` | `release.yml` | `docs.yml` |

## How publishing works

| Event | Build and test | Publish |
| --- | --- | --- |
| Branch push or pull request | CI | Never |
| Manual run of `release.yml`, also on a tag | Full release checks | Never |
| Push of a matching `<tag>` | Full release checks | PyPI and crates.io, then a GitHub release |

- Only a tag push publishes. A version change or a normal push does not.
- PyPI receives the exact wheel and sdist files that passed the tests.
- crates.io receives a new package that Cargo builds from the tagged commit.
- The GitHub release comes after all registry jobs succeed. It holds the
  Python files and the changelog entry for the version. Creating a GitHub
  release by hand does not publish.
- Documentation deployment is separate from releases.

## One-time setup

1. Create the GitHub environment `pypi`. For crates.io packages, also create
   `crates-io`. Restrict deployment to tags that match `v*`. Add required
   reviewers only if you want one more approval before publishing.
2. Add a trusted publisher in each registry:

   | Setting | PyPI | crates.io |
   | --- | --- | --- |
   | Project or crate | `<package>` | `<package>` |
   | Owner / repository | `ysBach` / `<package>` | `ysBach` / `<package>` |
   | Workflow file | `release.yml` | `release.yml` |
   | Environment | `pypi` | `crates-io` |

   See the [PyPI instructions](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)
   and the [crates.io instructions](https://crates.io/docs/trusted-publishing).
   Both use short-lived OIDC credentials. Do not store a publishing token in
   GitHub secrets.
3. New PyPI project: use a
   [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
   A pending publisher does not reserve the name.
4. New crate: crates.io accepts a trusted publisher only for a crate that
   exists. Publish the first version by hand from the rehearsed commit, before
   you push its tag. Use `cargo login` with a token that has the publish-new
   scope, then `cargo publish --locked`. Add the trusted publisher, then revoke
   the token.
5. Enable Actions. Require the CI checks on `main` with branch protection or a
   ruleset. Choose the check names after the first hosted run.

These settings live on GitHub and the registries. Committing files does not
set them.

## Each release

1. Set the new version in every place the package keeps it. This is
   `pyproject.toml` and, for Rust packages, `Cargo.toml`. It also includes the
   root package entry in each tracked lockfile (`uv.lock`, `Cargo.lock`).
   Refresh the lockfiles, for example with `cargo check --no-default-features`
   and `uv lock --no-sources`.
2. In `CHANGELOG.md` and `CHANGELOG_FULL.md`, move all pending notes into one
   nonempty section `## X.Y.Z - YYYY-MM-DD` with the real date. Leave
   `Unreleased` empty or remove it. `CHANGELOG.md` has one short line for
   each change that users notice. `CHANGELOG_FULL.md` has every detail. The
   GitHub release notes come from `CHANGELOG.md`.
3. Run the local check with a project `.venv` and Python 3.11 or later:

   ```sh
   uv run --no-sync python scripts/check_release.py --tag <tag>
   ```

   Do not run `uv sync` or `uv pip sync` against a shared environment.
4. Review and commit all intended files, including new files. The clean check
   also fails on untracked files. Then rehearse:

   ```sh
   uv run --no-sync python scripts/check_release.py --require-clean
   git push origin main
   gh workflow run release.yml --ref main
   gh run list --workflow release.yml --event workflow_dispatch
   gh run view RUN_ID
   ```

   All build and test jobs must pass. All publishing jobs must be skipped.
   Early rehearsals on a branch may keep an `Unreleased` section.
5. Get the commit of the passed run, then tag exactly that commit:

   ```sh
   gh run view RUN_ID --json conclusion,headSha
   git switch --detach <commit>
   uv run --no-sync python scripts/check_release.py --tag <tag> --require-clean
   git tag -a <tag> -m "Release X.Y.Z"
   git push origin <tag>
   git switch main
   ```

   **Pushing the tag publishes.** A plain `git push` does not push tags. Do
   not tag a later commit that did not pass the rehearsal.
6. Check the tag run, each registry version page, and the GitHub release.
   Optionally install the new version from PyPI into a new environment and
   import it.

## What the checks cover

- Versions match in all manifests and lockfiles. For a tag run, the tag is a
  stable `vX.Y.Z` that equals the version.
- The changelog has a dated, nonempty section for the version and no pending
  `Unreleased` notes. The workflow extracts the notes before any registry gets
  credentials.
- CI sets `UV_NO_SOURCES=true`. This turns off local `tool.uv.sources` paths,
  so tests use dependencies from the registries. A test that needs an
  unreleased change in another package fails until that package is released.
- Each wheel and the sdist install into a new environment. The installed
  version must equal the expected version, and the test suite runs.
- Rust packages: tests without Python features, a build of the extension
  feature, no NumPy or PyO3 in the Rust-only dependency graph, and
  `cargo publish --dry-run --locked`.
- The matrix covers Linux and macOS (x86-64 and ARM64) and Windows x86-64.
  These are targets. A passed hosted run is the proof of support.

## Failure recovery

- **Before publishing:** fix the problem, commit, and rehearse again. If the
  source must change after a tag push, use a new version and tag. Never move a
  published tag.
- **Registry, setup, or network failure:** fix the external problem. Rerun only
  the failed jobs of the original tag run (`gh run rerun RUN_ID --failed`).
  This keeps the original files. `uv publish --check-url` skips identical
  files and rejects changed files. See
  [uv retry behavior](https://docs.astral.sh/uv/guides/package/).
- **Crate uploaded, but its job failed later:** look at crates.io before a
  retry. `cargo publish` cannot upload the same version twice. Compare the
  uploaded crate with the tagged source, then finish the other jobs.
- **Only the GitHub release failed:** rerun that job. If a release exists,
  check its tag, notes, and files. Complete it from the original run's
  artifacts. Do not rebuild files.

PyPI, crates.io, and GitHub are separate. A partial release can happen. Local
checks cannot test registry permissions, environment rules, or hosted builds.
Confirm these during setup and the first rehearsal.

## reducers only

- Dependabot opens weekly update pull requests for Cargo, uv, and Actions.
  Review them by hand. They never merge or release on their own.
- Older tags may hold an older workflow. Run rehearsals on `main`.
