# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Branchforge is in an
experimental 0.x series: there is no ABI promise, and the installed CMake
package accepts only requests for the same major and minor version.

## [Unreleased]

## [0.7.1] - 2026-12-13

A benchmark of forking against replaying a prompt on the llama.cpp backend,
with results on two real models, and tests of the repetition penalties on
that backend. No API or behaviour change: code built against 0.7.0 works
unchanged, and `find_package` requests for `0.7` are still accepted.

### Added

- `branchforge_llama_cpp_benchmark`, built with the llama.cpp backend and
  `BRANCHFORGE_BUILD_BENCHMARKS`: on a GGUF model it times N continuations
  of T tokens from one P-token prompt four ways (Branchforge fork of a kept
  prompt, Branchforge replay of the prompt per continuation, and plain
  llama.cpp calls doing each of the two), checks that fork and replay give
  the same tokens and bit-identical final logits, and can write the results
  as Markdown. A smoke run on the generated test model is part of CTest.
- `docs/LLAMA_CPP.md` records one run of that benchmark per model on two
  real models on an Apple M2 Pro: forking a kept prompt was 1.2 to 4.8 times
  faster than replaying the prompt for every continuation (2 or 8
  continuations of 32 tokens from prompts of 128 to 2048 tokens), with
  bit-identical results, and took 1.00 to 1.13 times as long as plain
  llama.cpp calls doing the same engine work.
- Tests of the repetition penalties on the llama.cpp backend, on the
  generated test model in both cache modes: every penalized choice is
  checked against the sampling kernel's choice on logits penalized by the
  test itself over the history it keeps, including the history fed by
  `advance`, forks, windows shorter than the history, one call versus
  one-token calls, asynchronous generation and retries after a cancel.
  `branchforge_llama_cpp_validate` has a sixth contract check that does the
  same on a model file the user supplies and reports how often the
  penalties changed the choice. CI runs it only in the smoke test on the
  generated model; it has not been run on a real model.

### Changed

- The ThreadSanitizer CI job is now a required check on `main`, together
  with the four test jobs; a failure in any of them blocks a merge.

## [0.7.0] - 2026-12-07

Repetition penalties, a validation tool for real models and an installable
llama.cpp backend. `SamplingConfig` has four new members, so code built
against 0.6.0 must be rebuilt, code that names every member in a designated
initializer must add `.repeat_penalty`, `.frequency_penalty`,
`.presence_penalty` and `.penalty_last_n`, and `find_package` requests must
ask for `0.7`.

### Added

- Repetition penalties for `sample_and_advance` and
  `sample_and_advance_async`: `SamplingConfig::repeat_penalty` (1.0),
  `frequency_penalty` (0.0), `presence_penalty` (0.0) and `penalty_last_n`
  (64). They apply before temperature, top-k, top-p and min-p, and also
  under greedy decoding. Every token that occurs c > 0 times among the
  branch's last `penalty_last_n` tokens and has a finite logit gets the
  repeat penalty once (a positive logit is divided, a zero or negative one
  multiplied), then loses `c * frequency_penalty + presence_penalty`; the
  exact arithmetic, chosen so that every platform computes the same value,
  is in `docs/REFERENCE.md`. The window is the branch's history before the
  call (tokens fed by `advance` count, and forks inherit it) followed by the
  tokens the call has fed; a stop token is never counted. Non-finite logits
  are left unchanged. With the defaults, with `penalty_last_n` 0, or with
  repeat 1 and the other two below 2^-32, the penalties are off: no result
  changes and nothing is read or allocated. Out-of-range values are
  `InvalidArgument` (`repeat_penalty` in [2^-8, 2^8], the other two in
  [-256, 256], `penalty_last_n` at most 2^20), checked even when the
  penalties are off. The definition is that of llama.cpp's penalties
  sampler, but results are not bit-identical with llama.cpp. When on, each
  sampled token costs a copy of the logits and each call a read of the
  history; speed was not measured, and the penalties are not tested on the
  llama.cpp backend.
- `branchforge_llama_cpp_validate` (llama.cpp backend, built with
  `BUILD_TESTING`): checks the numerical contract on a GGUF file you supply,
  with per-sequence caches and a text prompt: sibling branches against fresh
  replays, generation schedules, asynchronous generation with cancel and
  retry, top-k, top-p and `min_p` choices against the sampling kernel, and
  `engine_state_bytes`, plus report-only chunking, thread-count, timing and
  memory figures. CTest runs it on the generated model;
  `BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL` adds a run on an existing file.
  Nothing is downloaded.
- `branchforge_llama_cpp_tests` takes `--cache=per-sequence|unified|both` and
  `--threads N`; the defaults are unchanged. It now checks `min_p`
  generations on the llama.cpp backend.
- The experimental llama.cpp backend can be installed. A build with
  `-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON` installs it as the optional
  `llama_cpp` component of the CMake package: request it with
  `find_package(branchforge ... COMPONENTS llama_cpp)` and link
  `branchforge::llama_cpp`. The install adds `branchforge/llama_cpp.hpp`, the
  adapter library, llama.cpp's four static libraries in a private
  `lib/branchforge/llama.cpp/` directory and llama.cpp's licence notices; it
  adds no llama.cpp headers or CMake files. Static and CPU only. On x86-64
  the libraries need AVX2, FMA, F16C and BMI2; they are not
  position-independent unless built with
  `CMAKE_POSITION_INDEPENDENT_CODE=ON`; build the program with the same
  compiler, and do not link a second copy of llama.cpp or ggml into it.
  Installs without the backend are unchanged and reject the component. The
  release bundles still ship without the backend.
  `scripts/check_install.py --from-build` checks such an install, and CI
  runs it on the jobs that build the backend.

### Changed

- `docs/LLAMA_CPP.md` records validation runs on two real models
  (SmolLM2-360M-Instruct Q8_0 and LFM2-350M Q8_0) on one Apple M2 Pro: every
  contract check, including sampling, asynchronous sampling, cancellation
  and `min_p`, was bit-identical with per-sequence caches at 1 and 4
  threads. It also records that splitting an advance into different calls
  changed logits by up to 0.66 on a real model, and corrects the statement
  of what the earlier real-model runs covered.

## [0.6.0] - 2026-12-06

A min-p sampling filter, sliding-window benchmark cases and more test
coverage. `SamplingConfig` has a new member, so code built against 0.5.0 must
be rebuilt, code that names every member in a designated initializer must add
`.min_p`, and `find_package` requests must ask for `0.6`.

### Added

- `SamplingConfig::min_p` (default 0, off): after temperature, top-k and
  top-p, keep only the tokens whose weight is at least `min_p` times the
  largest weight, as `floor(min_p * 2^32) * 2^8` against the kernel's
  integer weights (the largest is 2^40). It must be in [0, 1]; NaN or a value
  outside that range is `InvalidArgument` ("sampling min_p must be in
  [0, 1]"), checked after `top_p` and before the vocabulary size, also at
  temperature 0, where min-p is otherwise ignored. Values below 2^-32 act
  as 0. Top-p's cut is found before min-p removes anything, and each sampled
  token still uses exactly one draw. With `min_p` off every result is the
  same as before. Min-p is applied after temperature, as in Hugging Face
  transformers; llama.cpp's default sampler order applies it before
  temperature. Both run it after top-k and top-p, as here.
- Sliding-window cases in `branchforge_benchmark`: the same workload at
  P=4096 with `window_tokens` 0, 256, 4096 and 65536, reporting fork, first
  advance and steady advance cost, the steady advance ratio against the
  window-off case, and live window bytes after the forks and after the first
  advances. Each run checks the window byte accounting. New options
  `--window-only` and `--markdown FILE`, a second CTest smoke test, and
  `scripts/update_window_results.py` to put a new run into
  `docs/BENCHMARKS.md`. The CSV output gains three trailing columns. One
  run on the toy backend is recorded in `docs/BENCHMARKS.md`.

### Changed

- `SamplingConfig` has a new last member, `min_p`, so its layout changed and
  code built against 0.5.0 must be rebuilt. Code that names every member in
  a designated initializer must add `.min_p` (after `.stop_tokens`), or
  GCC and Clang warn under `-Wmissing-field-initializers`.
- CI: `actions/checkout` 4.2.2 to 7.0.1, `actions/upload-artifact` 4.6.2 to
  7.0.2 and `actions/download-artifact` 4.3.0 to 8.0.2, all of which run on
  Node.js 24. They stay pinned to commit hashes.
- Tests now cover 14 rows of `docs/SEMANTICS.md` that were marked *code
  only*: KEEP, DISCARD and `inspect` with empty or foreign handles,
  `SampleOperation::wait` when its result cannot be copied, a model backend
  that throws from `root_snapshot`, `fork`, `inspect`, `advance` and
  generations (synchronous and asynchronous), and a backend runtime created
  with a window. Four rows that no test can reach without changing the
  library stay *code only*.

## [0.5.0] - 2026-12-03

Asynchronous sampling and a faster sampling kernel. Source written for 0.4.x
compiles unchanged, but the private state type behind `Operation` changed, so
code built against 0.4.x must be rebuilt, and `find_package` requests must
ask for `0.5`.

### Added

- `Runtime::sample_and_advance_async(branch, SamplingConfig)` and the
  move-only `SampleOperation` handle (`status()`, `cancel()`, `wait()`
  returning `Result<SampleResult>`). The generation runs on the runtime's
  worker threads and, on success, gives exactly the result, state, sampling
  stream and storage accounting of the synchronous call. The configuration
  is copied at submission, and every check up to `PositionLimit` is returned
  by the call itself. Cancellation is checked before the generation starts
  and after each sampled token is fed, on the reference model and on the
  llama.cpp backend; a cancelled or failed generation leaves the branch, its
  sampling stream and the live `memory_stats()` figures unchanged, so a
  retry samples the same tokens. There is no way to stop a generation and
  keep the tokens fed so far. Dropping the handle does not cancel the
  generation.
- `TestHooks` pause points also stop asynchronous generations.

### Changed

- Top-p no longer sorts every candidate: the cut is found with a histogram
  of the ranking, and top-k up to 4096 uses a bounded heap. The kept set and
  the chosen token are the same as in 0.4.x for every input the tests
  compare; the 0.4.0 kernel is kept in the tests as the reference. In one
  run on an Apple M2 Pro the time per sampled token at a 131k vocabulary
  fell from 12.2 ms to 1.68 ms for top-p 0.9 and from 1.16 ms to 0.33 ms
  for top-k 40; sampling without filters is only slightly faster. See
  `docs/BENCHMARKS.md` for the table and its limits. One call reuses its
  working memory for every token: at most 12 bytes per vocabulary entry
  plus 96 KiB.
- `Operation`'s private state type is now shared with `SampleOperation`.
  The nested `Operation::State` name, which no caller could use, is gone.
- Tests: `branchforge_async_sampling_tests` (matching the synchronous call,
  cancellation at every check, failures while generating, queueing with
  advances, runtime destruction and moves, and a compile check that 0.4.0
  handle code still builds), `branchforge_sampler_differential_tests`
  against the frozen 0.4.0 kernel, asynchronous generation on the llama.cpp
  backend with the generated model, and allocation-failure sweeps of the new
  call. The asynchronous sampling tests also run in the ThreadSanitizer job.
  Tests that use pause points now have a timeout, so a missing cancellation
  check fails instead of hanging.
- `docs/LLAMA_CPP.md` states that a generation, synchronous or asynchronous,
  holds the runtime's engine lock from start to end, and which calls wait
  for it.

## [0.4.1] - 2026-12-02

Bug fixes. No new public names and no struct layout change, so code built
against 0.4.0 needs only a rebuild, and `find_package(branchforge 0.4)` keeps
matching.

### Fixed

- A `Snapshot` that outlived its `Runtime` used freed memory when it was
  reset or assigned over, also through `Result` or `std::optional`, and could
  terminate the process. The handle now always releases its state before its
  runtime context.
- `Runtime::config()` on a moved-from runtime dereferenced a null pointer; it
  now returns a default-constructed `Config`.
- Calls that return a `Result` no longer throw. `Runtime::create` accepted
  `recurrent_width` and `attention_page_tokens` values that made
  `root_snapshot()` throw `std::length_error`; values above
  `PTRDIFF_MAX / 8` and `PTRDIFF_MAX / 4` are now rejected with
  `InvalidArgument`. `inspect()` could throw `std::bad_alloc`, and under
  memory exhaustion a call could throw while building its error. Allocation
  failure is reported as `ResourceExhausted` and any other exception as
  `InternalFailure`, with an empty message if even that cannot be allocated.
- A data race, by the C++ memory model, between a thread that read a
  snapshot and dropped it and an advance on another thread that then wrote
  the shared recurrent buffer or window ring in place.
- llama.cpp backend: `create_llama_cpp_runtime` aborted the process when
  `max_states` was not less than `context_tokens`; it now returns
  `InvalidArgument`. It also rejects `threads` above 512, which could abort
  the process at the first advance.
- A failed `fork` consumed the
  `TestHooks::force_next_branch_generation_for_testing` override, and a fork
  that failed after claiming a registry slot advanced that slot's
  generation.

### Changed

- CI: the sanitizer job now fails on undefined behaviour
  (`-fno-sanitize-recover=undefined`); a new ThreadSanitizer job (Ubuntu
  24.04, Clang 18) runs the reference-model tests up to three times each and
  is not yet a required check; pushes to `main` are no longer cancelled by
  later pushes; the release workflow's test and bundle jobs no longer cancel
  each other; the private-file check of source archives is shared by both
  workflows in `scripts/check_source_archive.sh`.
- Tests: `branchforge_allocation_failure_tests` fails every allocation
  inside each public call in turn; new tests cover handles that outlive
  their runtime and the llama.cpp configuration limits. Under
  ThreadSanitizer the allocation checks are skipped with a message.
- `docs/LLAMA_CPP.md` documents the state and thread limits and that every
  advance and generation copies the branch's token history.

## [0.4.0] - 2026-12-01

### Added

- `Runtime::sample_and_advance(branch, SamplingConfig)`: a synchronous
  sampler (temperature, 0 for greedy; top-k; top-p; `max_tokens`; stop
  tokens) returning `SampleResult` (position, fed tokens, optional stop
  token, logits). Each sampled token, including a greedy choice and a stop
  token, uses one draw of the branch's sampling stream; a stop token is
  reported, not fed. The result equals the loop of one-token `advance` calls
  with the same choices, so it does not depend on how a generation is split
  into calls, and the call is all or nothing. Token selection is an integer
  approximation of softmax sampling that gave the same tokens for the same
  logits on the four CI configurations it is tested on. Works on the reference model and the llama.cpp
  backend; on llama.cpp a generation copies the branch's sequence once and
  decodes one token per call, a branch at position 0 has no logits
  (`InvalidArgument` for `max_tokens` >= 1), and results equal the one-token
  loop bit for bit with per-sequence caches, not one multi-token advance.
  See docs/REFERENCE.md.
- Sampling streams: `SamplingStream` (seed, stream id, draws) as
  `StateView::sampling`, and `Runtime::fork(snapshot, ForkOptions)` with
  `StreamMode::Split` (the default, also used by `fork(snapshot)`: the k-th
  Split fork of a snapshot gets its own child stream), `Clone` (the
  snapshot's stream) and `Seed` (a new stream from `ForkOptions::seed`). A
  root snapshot has the stream (0, 0, 0) and KEEP preserves a branch's
  stream; `advance` never draws.
- A sliding-window component in the reference model, off by default:
  `Config::window_tokens` (W; 0 disables it, at most 1 << 20),
  `StateView::window_state` and `MemoryStats::live_window_buffers` /
  `live_window_bytes`. The window feeds the recurrent update and the
  logits. Shared mode shares the ring at fork and copies its W x 8 bytes at
  a branch's first token-applying advance while it is still shared;
  EagerCopy copies it at fork and KEEP. Window bytes count toward
  `max_live_state_bytes`, `shared_bytes` and the copied-byte counters. With
  W = 0, states, logits and memory figures are those of 0.3.0. Not
  available on the llama.cpp backend.
- Tests: `branchforge_golden_tests` (pins the reference model's 0.3.0
  states, logits and memory statistics to fixed digests),
  `branchforge_sampler_kernel_tests` and `branchforge_sampler_tests`, and
  sampling tests in `branchforge_llama_cpp_tests`.
- An `ubuntu-24.04-arm` GCC 13 Release job in CI and in the release
  workflow's test matrix.

### Changed

- `StateView` gains `window_state` and `sampling`, and `MemoryStats` gains
  `live_window_buffers` and `live_window_bytes`, all appended after the
  existing fields. Code that uses the installed package must be rebuilt.
- `scripts/check_install.py` also checks `sample_and_advance` from the
  out-of-tree consumer against the one-token loop.

## [0.3.0] - 2026-11-30

### Added

- `Runtime::advance_async(branch, tokens)` returning a move-only `Operation`
  with `wait()`, `cancel()` and `status()` (`OperationStatus`: Pending,
  Running, Succeeded, Failed, Cancelled). The synchronous API is unchanged.
  While an operation is outstanding, every other call on its branch returns
  `Busy`. Cancellation is cooperative (before start, then after each token,
  or after each llama.cpp chunk) and rolls the branch back to its prior
  boundary; a cancel after the commit has no effect. Works with the
  reference model and the llama.cpp backend.
- `ErrorCode::Cancelled`, appended after the existing values.
- `Config::async_worker_threads` (default 1): worker threads owned by the
  runtime, started on the first `advance_async`. Destroying or
  move-assigning over a runtime cancels its unfinished operations and joins
  the threads.
- `TestHooks` pause points for asynchronous advances (before start, after a
  given token count, after commit) and the `branchforge_async_tests` suite.

### Changed

- The `branchforge` target now links `Threads::Threads`; the installed CMake
  package finds the thread library with `find_dependency(Threads)`.
- A synchronous `advance` no longer holds the branch lock while it computes.
  Other calls on that branch still return `Busy`, as before. Destroying a
  `Branch` handle now waits for the branch's short internal lock instead of
  trying it once; before, a handle destroyed while another thread held that
  lock (for example during `inspect`) could leave the branch unreleased.

## [0.2.0] - 2026-11-30

### Added

- Optional llama.cpp backend (CMake option `BRANCHFORGE_BACKEND_LLAMA_CPP`,
  default off): `branchforge/llama_cpp.hpp` with `LlamaCppConfig` and
  `create_llama_cpp_runtime`, in the build-tree target
  `branchforge::llama_cpp`. llama.cpp is fetched at commit `db11654` (tag
  `b12844`) and built CPU only. Snapshots and branches map to llama.cpp
  sequences; `advance` stays atomic by advancing a scratch copy. Tests
  compare branched continuations bit for bit with straight-line runs of the
  same call schedule on a random-weight model generated at build time.
  Per-sequence caches are the default and the only mode covered by the
  numerical contract: `unified_cache = true` returned different logits on a
  real 8-bit model after repeated fork and release. The cause is numerical:
  reused cache cells change the order of the attention sum, and llama.cpp's
  8-bit rounding of activations magnifies the last-bit difference. Not
  installed or exported yet. See `docs/LLAMA_CPP.md`.
- `MemoryStats::engine_state_bytes`: engine-reported bytes of live state; 0
  for the reference model.
- CI builds and tests the llama.cpp backend on the GCC Release and macOS
  Release jobs.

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

[Unreleased]: https://github.com/kernelworks-com/branchforge/compare/v0.7.1...HEAD
[0.7.1]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.7.1
[0.7.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.7.0
[0.6.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.6.0
[0.5.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.5.0
[0.4.1]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.4.1
[0.4.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.4.0
[0.3.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.3.0
[0.2.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.2.0
[0.1.0]: https://github.com/kernelworks-com/branchforge/releases/tag/v0.1.0
