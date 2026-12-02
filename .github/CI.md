# Continuous checks and delivery

The workflow runs on pull requests, pushes to `main`, and manual dispatch.
A new push to a pull request cancels that pull request's older run; runs on
`main` are never cancelled by a later push, so every commit there gets its
own source delivery. A failing or cancelled matrix job does not cancel the
other jobs.

| Runner | Compiler | Configuration |
|---|---|---|
| Ubuntu 24.04 | GCC 13 | Release, warnings as errors |
| Ubuntu 24.04 | Clang 18 | Debug, address and undefined-behavior sanitizers; any report fails the test |
| macOS 15 | Apple Clang | Release, warnings as errors |
| Ubuntu 24.04 arm64 | GCC 13 | Release, warnings as errors |

All jobs build the portable CPU implementation and run CTest. The three Release
jobs also run `scripts/check_install.py`: it installs into a temporary prefix,
builds and runs a separate CMake project against the installed
`branchforge::branchforge` package (it advances, keeps and inspects a branch,
and checks `sample_and_advance` against the one-token loop), and runs the
installed demo. The three
Release jobs then build a second tree with `BRANCHFORGE_BACKEND_LLAMA_CPP=ON`
and run CTest there, including `branchforge_llama_cpp_tests`; llama.cpp is
fetched shallowly at the commit pinned in `cmake/BranchforgeLlamaCpp.cmake`.
The sanitizer job does not build the llama.cpp backend. There is no
ThreadSanitizer job; it has been run only locally, on one Apple M2 Pro: on
the reference-model tests and a few times on the llama.cpp tests, with no
reports. No GPU or serving
engine is tested. Actions are pinned to immutable revisions; repository access is
read-only and checkout credentials are not persisted. Tests must exist to pass.
CTest includes `branchforge_benchmark --quick` only as a smoke test of the
benchmark and its cross-mode equality check; CI records no timings and checks
no performance thresholds.

After every test job succeeds on `main`, source delivery creates a Git archive,
checks with `scripts/check_source_archive.sh` that it contains no local
planning or tool files, extracts it into a clean directory, builds and tests
the extracted source, and uploads `source.tar.gz` with `SHA256SUMS`. Artifacts
expire after 14 days. This is continuous delivery of a tested source bundle,
not an installed service or a published package release. Pull requests do not
run the delivery job.

Releases use a separate workflow, `release.yml`, triggered by a `v*` tag or a
manual dispatch with a tag. It checks the tag against the CMake project version,
reruns the four CPU test jobs (without the llama.cpp backend build), builds
binary bundles for Linux x86_64, Linux arm64 and macOS arm64, builds and tests a source archive that must contain no local
planning or tool files (the same script), and creates a draft GitHub release
with `SHA256SUMS`. Its test and bundle matrices do not cancel their other jobs
when one fails or is cancelled, so a job that never got a runner can be
repeated, with the jobs that depend on it, by "Re-run failed jobs". Only that
final job has write access. See [releasing](../docs/RELEASING.md).

The workflow becomes active when pushed to a GitHub repository with Actions
enabled. Configure branch protection to require the four test jobs before
merging. That repository setting is separate from this workflow file.

To reproduce a job locally with the appropriate compiler installed:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++-13 \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Wpedantic -Werror" -DBUILD_TESTING=ON
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

For the sanitizer job, use `clang++-18`, `Debug`, and append
`-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer`
to the compiler flags. Without `-fno-sanitize-recover=undefined`, an
undefined-behavior report is printed but the test still passes.

To check a source archive the way source delivery does:

```sh
git archive --format=tar.gz --prefix=source/ -o "${TMPDIR:-/tmp}/source.tar.gz" HEAD
scripts/check_source_archive.sh "${TMPDIR:-/tmp}/source.tar.gz" source/
```

To reproduce the install check of a Release job:

```sh
python3 scripts/check_install.py --workdir build-install-check \
  --compiler g++-13 --cxx-flags="-Wall -Wextra -Wpedantic -Werror"
```
