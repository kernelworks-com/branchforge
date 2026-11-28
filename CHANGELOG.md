# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Branchforge is in an
experimental 0.x series: there is no ABI promise, and the installed CMake
package accepts only requests for the same major and minor version.

## [Unreleased]

## [0.1.0] - 2026-11-28

First release. CPU only: the backend is a deterministic toy model used to test
branch semantics, not a real model. No GPU, sampler, asynchronous operations or
cancellation.

### Added

- Synchronous CPU reference runtime: immutable `Snapshot` handles, move-only
  checked `Branch` handles with slot generations, exact supplied-token `advance`, KEEP/DISCARD finalization, `Busy`
  rejection, atomic failure behavior, a deterministic toy model with
  attention-history and recurrent state, a semantic test suite, and the
  `branchforge_demo` example. It is a semantic reference, not a real model
  backend.
- `find_package(branchforge CONFIG)` support: the install now includes
  `branchforgeConfig.cmake` and `branchforgeConfigVersion.cmake` next to the
  exported targets, a generated `branchforge/version.hpp`, the
  `branchforge_demo` executable in `bin/`, and the license, README, changelog
  and `docs/` under `share/doc/branchforge`.
- `scripts/check_install.py` installs into a temporary prefix, builds and runs
  an out-of-tree consumer against the installed package, and runs the
  installed demo. CI runs it on the Release jobs.
- A release workflow for `v*` tags: tag/version check, the CI test matrix,
  Linux x86_64, Linux arm64 and macOS arm64 binary bundles, a tested source
  archive, `SHA256SUMS`, and a draft GitHub release.
- Shared state storage, now the default (`StorageMode::Shared`): attention
  history is kept in reference-counted pages of `Config::attention_page_tokens`
  tokens with copy-on-write for a shared partially filled page, and recurrent
  state is shared at `fork` and copied on the branch's first non-empty
  `advance`. `StorageMode::EagerCopy` keeps the earlier copy-everything
  behavior as a correctness baseline. Results are identical in both modes.
- `Runtime::memory_stats()` and an optional `Config::max_live_state_bytes`
  budget that makes an operation fail with `ResourceExhausted` and leave state
  unchanged.
- A randomized lifecycle test that drives both storage modes with the same
  operations and compares every live branch and snapshot after each step.
- `docs/SEMANTICS.md`: legal branch and snapshot transitions of the
  synchronous runtime and the error code of every rejected operation.
- `docs/RELEASING.md` and an install section in `docs/BUILDING.md`.
- `branchforge_benchmark` (option `BRANCHFORGE_BUILD_BENCHMARKS`, default on,
  not installed): a single-threaded CPU benchmark of fork, advance, KEEP,
  DISCARD and release latency, peak live bytes and copied bytes in both
  storage modes on the toy backend, with a cross-mode equality check. CTest
  runs it with `--quick` as a smoke test. Method, one recorded run and its
  limits are in `docs/BENCHMARKS.md`.

[Unreleased]: https://github.com/kernelworks-com/branchforge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.1.0
