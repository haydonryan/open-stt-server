# CI coverage

## Required CI (`ci.yml`)

Runs on pushes to `main`/`master` and on pull requests. Required Linux coverage:

- `Check` (`ubuntu-latest`): `cargo check`
- `Test` (`ubuntu-latest`, Rust stable and beta): default features, `candle`
  features, and no-default features
- `Coverage (Tarpaulin)` (`ubuntu-latest`, pull requests only): advisory report
  posted to the PR; failures do not block merges
- `Lint (fmt + clippy)` (`ubuntu-latest`): `cargo fmt --all -- --check` and
  `cargo clippy --all-targets --features candle -- -D warnings`
- `Security Audit` (`ubuntu-latest`): `cargo audit` plus `cargo deny check all`
- `Detect Release Tag` / `Release`: release-tag handling on tagged pushes

## Concourse dependency-bump pipeline (`dep-bump-open-stt-server`)

The Apps-team pipeline (`https://ci.hnrglobal.com/teams/apps/pipelines/dep-bump-open-stt-server`)
runs its `cargo-upgrade` job in `registry.hnrglobal.com/haydonryan/rust-dev-image:cuda`,
not `rust-dev-image:latest`. The CUDA variant is required because baseline validation runs
`cargo clippy --all-targets --all-features`, which compiles the `cuda` feature and needs the
CUDA toolkit present in the image.

Pipeline configuration lives in `haydonryan/homelab` at `pipelines/set-all-rust-apps.sh`
(`OPEN_STT_BASE_DOCKER_IMAGE`) and is applied by `pipelines/set-upgrade-rust-app.sh`.

Registry cleanup that deletes non-`latest` tags (for example an offline
`registry garbage-collect --delete-untagged` run after explicit tag deletion) removes
`rust-dev-image:cuda` and breaks the job's `get: rust-dev-image` step with
`MANIFEST_UNKNOWN`. Recovery:

```bash
fly -t ci trigger-job -j build-rust-dev-image/build-cuda-image --team=main
fly -t ci check-resource -r dep-bump-open-stt-server/rust-dev-image --team=apps
fly -t ci trigger-job -j dep-bump-open-stt-server/cargo-upgrade --team=apps
fly -t ci jobs -p dep-bump-open-stt-server --team=apps
```

Do not switch the base image to `latest`; that image lacks the CUDA toolkit needed by
`--all-features` clippy. If registry cleanup keeps removing the local `cuda` tag, pin the
Docker Hub `haydonryan/rust-dev-image:cuda` tag instead; `build-cuda-image` publishes that
tag on every base-image build and Docker Hub retention is independent of local registry GC.

Recovery confirmed 2026-12-12: `build-rust-dev-image/build-cuda-image` build #70 restored
`rust-dev-image:cuda` (digest `sha256:0273d85f57cea4eb3099a196e0c1ce470fa223d879c544613a5be7d4ae5db07d`),
and `dep-bump-open-stt-server/cargo-upgrade` build #196 succeeded.

## macOS coverage (`macos.yml`)

macOS test and lint coverage is intentionally outside required CI. GitHub-hosted
macOS runners can fail to acquire within roughly 15 minutes, cancelling jobs with
zero steps and failing the required run even though Linux coverage passed.

The macOS workflow runs weekly on a schedule and can be dispatched manually:

- `Test` (`macos-latest`, Rust stable and beta): default features, `candle`
  + `metal` features, and no-default features
- `Lint` (`macos-latest`): clippy with `candle` + `metal` features

Trigger it manually:

```bash
gh workflow run macos.yml --repo haydonryan/open-stt-server
```

Or use **Actions → macOS CI → Run workflow** in GitHub.

macOS coverage is advisory: runner acquisition cancellations or test failures
in this workflow do not block required Linux CI or merges. Linux coverage is
unchanged.
