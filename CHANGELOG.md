# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Branchforge is in an
experimental 0.x series: there is no ABI promise, and the installed CMake
package accepts only requests for the same major and minor version.

## [Unreleased]

### Added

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
- `docs/SEMANTICS.md`: legal branch and snapshot transitions of the
  synchronous runtime and the error code of every rejected operation.
- `docs/RELEASING.md` and an install section in `docs/BUILDING.md`.

### Already on main

- Synchronous CPU reference runtime: immutable `Snapshot` handles, move-only
  checked `Branch` handles with slot generations, eager copies on `fork`,
  exact supplied-token `advance`, KEEP/DISCARD finalization, `Busy`
  rejection, atomic failure behavior, a deterministic toy model with
  attention-history and recurrent state, a semantic test suite, and the
  `branchforge_demo` example. It is a semantic reference, not a real model
  backend.
