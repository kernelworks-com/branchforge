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
| Ubuntu 24.04 | Clang 18 | RelWithDebInfo, ThreadSanitizer, warnings as errors; any report fails the test |

All jobs build the portable CPU implementation and run CTest. The three Release
jobs also run `scripts/check_install.py`: it installs into a temporary prefix,
builds and runs a separate CMake project against the installed
`branchforge::branchforge` package (it advances, keeps and inspects a branch,
and checks `sample_and_advance` against the one-token loop), and runs the
installed demo. The three
Release jobs then build a second tree with `BRANCHFORGE_BACKEND_LLAMA_CPP=ON`
and run CTest there, including `branchforge_llama_cpp_tests`; llama.cpp is
fetched shallowly at the commit pinned in `cmake/BranchforgeLlamaCpp.cmake`.
Finally they run `scripts/check_install.py --from-build build-llama`: it
installs that tree without rebuilding it, checks the installed `llama_cpp`
package component (adapter, header, llama.cpp archives and licence notices,
and no llama.cpp headers or CMake files), builds and runs a consumer that uses
`find_package(branchforge ... COMPONENTS llama_cpp)` on the generated test
model from a relocated copy of the prefix, and checks that the default install
from the earlier step rejects the component at configure time.
Neither sanitizer job builds the llama.cpp backend.

The ThreadSanitizer job is separate from the test matrix. It lowers the
runner's mmap randomization to 28 bits (`sudo sysctl -w vm.mmap_rnd_bits=28`)
because the ThreadSanitizer runtime aborts with "unexpected memory mapping"
under the higher setting of recent Ubuntu kernels. It builds the library and
the reference-model tests (not the benchmark, which is single-threaded) and
runs CTest with `TSAN_OPTIONS="halt_on_error=1 second_deadlock_stack=1"`, so
the first report ends the test with a failure. Races depend on timing, so
each test runs up to three times (`--repeat until-fail:3`), and a hung test
is stopped after 300 seconds (`--timeout 300`). CTest runs with `--verbose`
so that every test's own output is in the log.

The test allocation tracker (`tests/allocation_tracker.cpp`) replaces the
global allocation functions, which the ThreadSanitizer runtime defines
itself; in a ThreadSanitizer build it replaces nothing and can neither
observe nor fail allocations. Under ThreadSanitizer the allocation-failure
sweeps, the other injected-failure checks, the oversized configurations at
the size bound, and the largest-allocation check of the large `max_tokens`
generations are therefore skipped. Each affected test prints a line
"allocation tracking is not available in this build; skipped N checks" and
still runs its other checks. Those checks run in the four other jobs, where
the tests fail if the tracker does not work. The job finds only races that
these test runs happen to exercise; a clean run is not a proof that there are
none. The llama.cpp backend has had ThreadSanitizer only locally, a few times,
on one Apple M2 Pro, with no reports.

Local runs on macOS cover less than the Linux job. Apple's ThreadSanitizer
does not report a race whose accesses are made inside `memmove` or `memcpy`,
and the reference model's page and recurrent-state copies are such bulk
copies. A race that only the Linux
job can see is therefore possible, and a clean local run does not predict a
clean Linux run.

The job is not marked `continue-on-error`: a report or a failed step shows it
red. It is a required check on `main`, like the four test jobs, so a failure
blocks a merge. Source delivery depends only on the four test jobs. No GPU or serving
engine is tested. Actions are pinned to immutable revisions; repository access is
read-only and checkout credentials are not persisted. Tests must exist to pass.
CTest includes `branchforge_benchmark --quick` only as a smoke test of the
benchmark and its cross-mode equality check, and, in the llama.cpp builds,
`branchforge_llama_cpp_benchmark_smoke` as a smoke test of the fork versus
replay benchmark and its equality check on the generated test model; CI
records no timings and checks no performance thresholds.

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
enabled. Branch protection on `main` requires the four test jobs and the
ThreadSanitizer job (`ubuntu-24.04 / clang++-18 / ThreadSanitizer`) before
merging. That repository setting is separate from this workflow file; a
fork has to configure its own.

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

For the ThreadSanitizer job on Linux (with `clang++-18` installed):

```sh
sudo sysctl -w vm.mmap_rnd_bits=28
cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_CXX_FLAGS="-Wall -Wextra -Wpedantic -Werror -fsanitize=thread -fno-omit-frame-pointer" \
  -DBUILD_TESTING=ON -DBRANCHFORGE_BUILD_BENCHMARKS=OFF
cmake --build build-tsan --parallel 2
TSAN_OPTIONS="halt_on_error=1 second_deadlock_stack=1" \
  ctest --test-dir build-tsan --output-on-failure --no-tests=error \
  --repeat until-fail:3 --timeout 300 --verbose
```

The `sysctl` setting lasts until the next reboot. On macOS, drop the `sysctl`
line and the compiler option, and add the `-isystem` flag from
[build help](../docs/BUILDING.md) if the standard headers are not found;
such a run misses races inside `memmove` and `memcpy`, as described above.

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

and of the `llama_cpp` component, after building `build-llama` with
`-DBUILD_TESTING=ON` as in that job (without `--default-prefix`, the script
builds and installs its own default install for the rejection check):

```sh
python3 scripts/check_install.py --workdir build-install-check-llama \
  --from-build build-llama \
  --llama-model build-llama/llama_cpp_model/lfm2-dense.gguf \
  --default-prefix build-install-check/prefix \
  --compiler g++-13 --cxx-flags="-Wall -Wextra -Wpedantic -Werror"
```
