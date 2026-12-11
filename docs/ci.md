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
