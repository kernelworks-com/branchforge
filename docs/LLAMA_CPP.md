# llama.cpp backend

An optional adapter that runs Branchforge snapshots and branches on
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT license), pinned to
tag `b12844` (commit `db1165480c214ae0634bb6ad8a6ddc3783f6022b`). It is
experimental and CPU only. It can be used from its build tree or installed as
the optional `llama_cpp` component of the CMake package; see
[Installed package](#installed-package).

The adapter is a thin layer over llama.cpp's sequence operations. llama.cpp
stores and shares the model state; Branchforge maps its handles, lifecycle
rules and errors onto engine sequences.

## Build

Requires CMake 3.28 or newer, a C++20 compiler and network access to fetch
llama.cpp. Nothing else is downloaded.

```sh
cmake -S . -B build-llama -DCMAKE_BUILD_TYPE=Release -DBRANCHFORGE_BACKEND_LLAMA_CPP=ON
cmake --build build-llama --parallel 4
ctest --test-dir build-llama --output-on-failure --no-tests=error
```

CMake fetches llama.cpp at the pinned commit with a full Git clone. To use an
existing checkout of that commit instead, add
`-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp`.

llama.cpp is built as static libraries, CPU only, with Metal, BLAS,
Accelerate, OpenMP, host-specific (`GGML_NATIVE`) code and network support
turned off, and without its tools, examples, server or tests. Warning flags
passed in `CMAKE_CXX_FLAGS` or `CMAKE_C_FLAGS` (such as `-Werror`) are
removed for llama.cpp's own sources so they build with llama.cpp's warning
settings; other flags, such as sanitizers, are kept. Branchforge's own targets
still get every flag.

With the option OFF (the default) nothing changes: no llama.cpp, no extra
targets, and the same installed files.

The test needs a model, which the build generates instead of downloading:
llama.cpp's `test-llama-archs` tool, built from the pinned source, writes a
random-weight LFM2 model (`lfm2-dense.gguf`, about 4.5 MB, vocabulary 128)
with a fixed seed into the build tree. It is a test fixture, not a useful
language model.

## Installed package

`cmake --install` of a build configured with the option ON installs the
backend as the optional `llama_cpp` component of the Branchforge CMake package:
`branchforge/llama_cpp.hpp`, the adapter library `libbranchforge_llama_cpp.a`,
an exported target `branchforge::llama_cpp`, llama.cpp's four static libraries
(`libllama.a`, `libggml.a`, `libggml-cpu.a`, `libggml-base.a`) in the private
directory `lib/branchforge/llama.cpp/`, and llama.cpp's `LICENSE` plus the
notices of individual source files compiled into those libraries in
`share/doc/branchforge/third_party/llama.cpp/`. No llama.cpp header and none
of llama.cpp's CMake or pkg-config files are installed. A program requests the
component with
`find_package(branchforge 0.7 CONFIG REQUIRED COMPONENTS llama_cpp)` and links
`branchforge::llama_cpp`, which brings the llama.cpp libraries and the system
libraries they need (threads, `libm`, and `libdl` on Linux), each library
listed before the ones it depends on. See [build help](BUILDING.md#install-with-the-llamacpp-backend)
for an example. An install built with the option OFF is unchanged and rejects
a request for the component at configure time.

Tested: on macOS arm64 with Apple Clang 17, `scripts/check_install.py
--from-build` installs a build tree, copies the install to a path containing a
space, and builds and runs a consumer that forks, advances and generates on
the generated test model. On Linux (GCC 13, x86-64 and arm64) the same check
runs only in CI. Nothing else is tested; in particular Windows is not.

Limits of the installed package:

- Static libraries only, CPU only, no ABI promise; the backend stays
  experimental.
- Instruction set. llama.cpp is built with `GGML_NATIVE` off, so the libraries
  do not depend on the build machine's CPU but use llama.cpp's non-native
  defaults. On x86-64 those enable SSE4.2, AVX, AVX2, FMA, F16C and BMI2
  (`-msse4.2 -mf16c -mfma -mbmi2 -mavx -mavx2`; no AVX-512, AVX-VNNI or AMX),
  so the program needs a CPU with these extensions. llama.cpp turns these
  defaults off, leaving the compiler's baseline x86-64 target, when CMake
  cross-compiles or `SOURCE_DATE_EPOCH` is set in the environment at configure
  time. On arm64 no architecture flag is added: the compiler's default target
  applies (Apple Clang: `apple-m1`). The x86-64 flags are read from llama.cpp's
  CMake files at the pinned commit, not checked on an x86-64 build here.
- Not position-independent: llama.cpp builds position-independent code only
  for shared libraries, so the installed libraries cannot go into a shared
  library unless the build was configured with
  `-DCMAKE_POSITION_INDEPENDENT_CODE=ON` (that option reaches llama.cpp's
  targets; a shared-library consumer was not tested).
- One copy of llama.cpp per program: do not link another llama.cpp or ggml
  (your own build, or a library that bundles one) into the same program. Their
  symbols would be duplicated or mismatched. The installed llama.cpp libraries
  are private to `branchforge::llama_cpp` and come without headers.
- Build the program with the same compiler and C++ standard library as the
  install; the libraries are C++ and use the standard library internally.

## Use

Link `branchforge::llama_cpp`, the build-tree target or the installed one (see
[above](#installed-package)), and include `branchforge/llama_cpp.hpp`:

```cpp
branchforge::LlamaCppConfig config;
config.model_path = "model.gguf";
auto runtime = branchforge::create_llama_cpp_runtime(config);
if (!runtime) { /* runtime.error().code, runtime.error().message */ }
auto root = runtime.value().root_snapshot();
```

The returned `Runtime` has the same API and handle rules as the reference
runtime: generations, `StaleHandle`, `WrongRuntime`, `Busy`, move-only
branches, KEEP and DISCARD. `Runtime::config().vocabulary_size` is the model's
vocabulary and `max_position` is `context_tokens`.

| `LlamaCppConfig` field | Meaning |
|---|---|
| `model_path` | GGUF model file. The model runs on the CPU. |
| `context_tokens` (4096) | Token positions per snapshot or branch. |
| `max_states` (8) | Live snapshot states plus live branches, 1 to 255 and less than `context_tokens`. Copies of one `Snapshot` handle count once. |
| `threads` (1) | Engine threads for every call, 1 to 512. |
| `unified_cache` (false) | llama.cpp's `kv_unified` setting. Leave it off unless you have read the numerical contract below. |

Differences from the reference model:

- `advance` returns the logits after the last supplied token. An empty
  `advance` returns the logits stored for the current boundary; at the root,
  where no token has been processed, that is an empty vector.
- `inspect` returns the position, the token history and the sampling stream.
  `recurrent_state` and `window_state` are empty and `rng_state` is 0: the
  engine's state is not exposed.
- `sample_and_advance` with `max_tokens >= 1` at position 0 returns
  `InvalidArgument`, because no logits exist there; advance by at least one
  token first. `max_tokens` 0 at position 0 succeeds with empty logits.
- There is no sliding window; see [below](#sliding-window).
- Logging goes to llama.cpp's default log handler (stderr).

## How state maps to the engine

| Branchforge | llama.cpp |
|---|---|
| root snapshot | no engine state |
| `fork(snapshot)` | the branch refers to the snapshot's engine sequence; no engine call |
| `advance(branch, tokens)` | `llama_memory_seq_cp` of the branch's sequence into a free scratch sequence, then `llama_process` of the tokens into it; on success the scratch sequence becomes the branch's sequence and the old one is released |
| `sample_and_advance(branch, config)` | one `llama_memory_seq_cp` into a scratch sequence, then one single-token `llama_process` call per sampled token; published like `advance` (see [Generation](#generation)) |
| KEEP | the snapshot takes the branch's sequence; no engine call |
| DISCARD, last release of a snapshot | whole-sequence `llama_memory_seq_rm` once no snapshot or branch refers to the sequence |

`advance` is atomic. A published sequence is never modified, so a failure
anywhere (engine error, full cache, injected test failure) removes the whole
scratch sequence and leaves the branch at its previous boundary.
llama.cpp cannot remove part of a recurrent state, so the adapter never trims a
sequence back. Tokens are fed in one `llama_process` call when they fit
`min(context_tokens, 512)` tokens, otherwise in chunks of that size.

Every advance copies the branch's engine sequence. With the unified cache
`llama_memory_seq_cp` only marks the existing cells as shared; with
per-sequence caches llama.cpp copies the whole cache buffer of the sequence,
`context_tokens` cells per layer, however few of them are filled.

One llama.cpp context is not thread-safe, so each runtime serializes its
engine calls with a mutex. `advance_async` runs on the runtime's single worker
thread and checks for cancellation after each `llama_process` chunk; a
cancelled advance removes its scratch sequence like a failed one, so the
branch keeps its published sequence. Work inside a chunk is not interrupted.
Separate runtimes, even on the same model file, are
independent; snapshots and branches of one are rejected by the other with
`WrongRuntime`.

## Generation

`sample_and_advance` works on this backend with the same rules as on the
reference model (see [the reference](REFERENCE.md#sampling)); token
selection and sampling streams are done by Branchforge, not by llama.cpp's
samplers.

- A call with `max_tokens >= 1` copies the branch's sequence into a scratch
  sequence once, then decodes one token per `llama_process` call, choosing
  each token from the logits at the boundary reached so far. A call that stops at its
  first choice still pays the copy.
- The runtime's engine lock is held for the whole call, so other advances
  and generations on the same runtime wait until it ends. `max_tokens` 0
  does not touch the engine.
- `sample_and_advance_async` runs the same generation on the runtime's
  single worker thread and gives the same result. Cancellation is checked
  before the generation starts and after each fed token (after each
  one-token `llama_process` call), so a cancel waits for at most one choice
  and one decode. A cancelled generation removes its scratch sequence like
  a failed one: the branch's token history, logits, sampling stream and
  `engine_state_bytes` are unchanged, and a retry samples the same tokens.
- A generation holds the engine lock from its start to its end, also while
  a test hook has paused it. Until it finishes or is cancelled, `fork`,
  `root_snapshot`, `memory_stats`, every advance or generation of another
  branch, and releasing any other branch or snapshot state of that runtime
  (destroying or DISCARDing the last handle of a state) block. Because the runtime has one
  worker, every asynchronous operation queued behind a long generation waits
  for it; cancel the generation, or split it into calls with a smaller
  `max_tokens`, to bound the wait.
- It is all or nothing, like `advance`: any failure removes the scratch
  sequence and leaves the branch, its token history, logits, stream and
  `engine_state_bytes` unchanged. With a full unified cache it returns
  `ResourceExhausted`.
- With per-sequence caches (the default) a generation of k tokens equals
  the loop of `advance(branch, {})` and `advance(branch, {token})` bit for
  bit, and also k calls with `max_tokens` 1 and a fresh one-token-per-call
  replay; `branchforge_llama_cpp_tests` checks this with `memcmp` on the
  generated model, and `branchforge_llama_cpp_validate` did on two real
  models (see [Real-model validation runs](#real-model-validation-runs)). It
  is not guaranteed to equal one multi-token `advance` of the same tokens:
  feeding the same tokens in other chunks changed the logits by about 1e-7
  on the generated model and by up to 0.66 on a real model.
- With `unified_cache = true` this equality is not promised, as for
  `advance`; the tests then compare only token histories and draw counts.
- Repetition penalties work as on the reference model: the window starts
  from the branch's token history, which the runtime reads through the
  backend's state view, and continues with the tokens the call feeds.
  `branchforge_llama_cpp_tests` checks on the generated model that every
  penalized choice is the kernel's choice on the returned logits penalized
  by the test itself over the history it kept (greedy and sampled, with
  `repeat_penalty` below and above 1, negative frequency and presence
  penalties, top-k, top-p and `min_p`, windows of 1 to 64 tokens). It also
  checks that tokens fed by `advance` count, that a fork inherits its
  snapshot's history, that only the last `penalty_last_n` tokens count,
  also while the window slides during one call, that `penalty_last_n` 0 and
  neutral values give exactly the unpenalized generation, that one call of
  k tokens equals k calls of one token and the one-token loop (per-sequence
  cache), and that an asynchronous penalized generation equals the
  synchronous one, also when retried after a cancel. The test fails unless
  the penalties change at least a quarter of the 60 one-token choices it
  checks against the kernel's unpenalized choice; in a local macOS arm64
  Release run they changed 24. They have not been run on a real model.
- A cancelled generation keeps none of the tokens it fed; there is no way
  to stop one and keep its tokens.

The sampling kernel picked the same token for the same logits and stream on
the four CI configurations it is tested on (see
[the reference](REFERENCE.md#how-a-token-is-chosen)). The project has not
compared llama.cpp logits between platforms or builds and makes no promise
that they match. On this backend sampled tokens are therefore only claimed
reproducible for the same build, machine, thread count and call schedule,
which is what the tests check, within one process.

## Sliding window

The reference model's sliding-window component (`Config::window_tokens`) is
not available here: `LlamaCppConfig` has no window setting, and the
internal backend factory rejects a nonzero value.

A model's own short-range state already lives in the engine sequence (in
llama.cpp's source, LFM2's convolution state is part of its recurrent
cache), so forks copy it with the rest of the sequence. A window that drops
old tokens would need llama.cpp's context shift, which removes the oldest
cells and renumbers the remaining positions. In a one-off probe on two
generated random-weight models (llama and LFM2 architectures), a shifted
sequence did not give the same logits as a fresh run of only the kept
tokens: on the llama model all 128 logits differed, by up to 0.058, and on
the LFM2 model by up to 2.6e-7. A shifted context is therefore not a
snapshot of a straight run, and Branchforge does not offer one. This was
measured on the generated models only, not on a real model; no model with
sliding-window attention was tried, and the probe is not part of the test
suite.

## Capacity and errors

The context has `max_states + 1` engine sequences: live states never hold more
than `max_states` distinct sequences, so one is always free for an advance.

- `unified_cache = false` (default): each sequence has its own cache of
  `context_tokens` cells, so the context holds `context_tokens × (max_states +
  1)` cells. Memory grows with both settings; lower `max_states` or
  `context_tokens` for larger models.
- `unified_cache = true`: one attention cache of `context_tokens` cells
  (llama.cpp rounds it up to a multiple of 256) is shared by all states.
  Shared prefixes are stored once, but the total of distinct cells across all
  live states is limited, and an advance fails with `ResourceExhausted` when
  the cache is full. This mode is not reliable; see the numerical contract.

`create_llama_cpp_runtime` checks the configuration before it loads the model
and returns `InvalidArgument` instead of letting llama.cpp abort the process:

- `max_states` must be less than `context_tokens`. llama.cpp reserves one
  output row per engine sequence and stops the process with an assertion when
  there are more sequences than its batch size, which here is
  `min(context_tokens, 512)`. Since there are at most 256 sequences, the 512
  never applies. `context_tokens` 1 is therefore never accepted.
- `threads` must be between 1 and 512 (ggml's `GGML_MAX_N_THREADS`). ggml
  starts that many threads for every engine call and stops the process when
  one cannot be started; within the limit, that can still happen if the
  system has no threads left.

`context_tokens` larger than the model's training context is accepted;
llama.cpp only logs a warning (the test model is trained for 256 positions
and the tests use up to 1024).

| Condition | Error |
|---|---|
| token ID `>=` vocabulary | `InvalidToken` |
| position plus token count `>` `context_tokens` | `PositionLimit` |
| `fork` or `root_snapshot` with `max_states` states live | `ResourceExhausted`, nothing changes |
| unified cache full during `advance` or `sample_and_advance` | `ResourceExhausted`, branch unchanged |
| `sample_and_advance` with `max_tokens >= 1` at position 0 | `InvalidArgument`, branch unchanged |
| model cannot be loaded, or invalid configuration (including `max_states >= context_tokens`) | `InvalidArgument` from `create_llama_cpp_runtime` |
| engine context cannot be created | `ResourceExhausted` from `create_llama_cpp_runtime` |
| snapshot or branch from another runtime | `WrongRuntime` |

## Memory accounting

`MemoryStats::engine_state_bytes` is the sum of `llama_state_seq_get_size`
over the engine sequences held by live snapshots and branches. It is an
engine-reported serialization size, not memory that Branchforge owns or
allocates: llama.cpp allocates its cache buffers once when the context is
created, and their size is not reported. Cells shared by several sequences are
counted once per sequence. Branches that have not advanced share their
snapshot's sequence and add nothing. The other `MemoryStats` fields stay 0 for
this backend.

## Numerical contract

On one thread, a branched continuation gives bit-identical logits to the same
tokens advanced on one branch of a separate, freshly created runtime with the
same model, configuration and advance-call schedule (the same tokens in each
`advance` call). `branchforge_llama_cpp_tests` checks this with
`memcmp` for sibling branches advanced in alternation, a fork depth of three,
a re-fork of a retained snapshot after its children advanced, a slot reused
after DISCARD, KEEP then fork, a chunked 600-token advance, and the state after
rejected and failed advances. Control checks
confirm that a different continuation and a changed shared-prefix token change
the logits. A further test advances four branches from four threads while
every state slot is in use and requires every advance to succeed. The same
`memcmp` check covers `advance_async`: its logits equal the synchronous ones,
after a cancel before start or after the first or last chunk of a 600-token
advance, the branch's boundary logits, token history and
`engine_state_bytes` are unchanged; after an injected failure in an
asynchronous advance its token history and `engine_state_bytes` are unchanged
and no state slot is lost; in each case a retry matches the straight run.
For `sample_and_advance` the same check compares generations with the
one-token loop and a fresh one-token replay (see [Generation](#generation)),
and covers stop tokens, Split and Clone streams, failures at every step,
generations on four threads, and that every outcome releases its scratch
sequence. `sample_and_advance_async` is compared with the synchronous call;
after a cancel before start, after each fed token or after the commit, the
branch's view, stream, boundary logits and `memory_stats()` are checked,
a retry is compared again, and afterwards every engine sequence must be
free. With `min_p` set (five settings, 0.05 to 1, with and without top-k
and top-p), every token chosen by a one-token generation must be the
sampling kernel's choice on the branch's stored logits, in both cache
modes, and in the per-sequence cache one call of 12 tokens must equal the
one-token loop; the test fails if `min_p` below 1 never removes a token.
These generation checks, and the validation program's checks of
generation, asynchronous generation, cancellation and `min_p`, have also
passed on two real models with per-sequence caches (see
[Real-model validation runs](#real-model-validation-runs)). Checks of the
repetition penalties were added later and have run only on the generated
model: every token of a one-token generation must be the kernel's choice
on the stored logits penalized by the test's own arithmetic over the
history the test kept, in both cache modes, and in the per-sequence cache
one call of 12 tokens must equal the one-token calls and the one-token
loop with the same penalties (see [Generation](#generation)).

The contract covers `unified_cache = false` only. With per-sequence caches
every advance check above, the randomized lifecycle test (8 seeds × 80
operations) and the concurrent test were bit-identical on both real-model
files listed under Measurements, in runs of the test program as it was
before generation was added. The current program stops at its first
failure and runs the unified cache first, so on these models it has to be
run with `--cache=per-sequence` to reach the per-sequence checks (see
[Validating a real model](#validating-a-real-model)). Run that way, the
current program passed on LFM2-350M (Q8_0) and SmolLM2-360M-Instruct (Q8_0)
on 2026-12-06.

**`unified_cache = true` is outside the contract and can return different
logits.** The targeted checks above are bit-identical with it, but the
randomized lifecycle test is not:

- Generated test model: 181 of 244 advances bit-identical, largest absolute
  logit difference 1.49e-7. On this model, reusing freed cache cells so that a
  sequence's cells are no longer in position order reproduces a difference of
  that size with plain llama.cpp calls.
- LFM2-350M (Q8_0): 225 of 244 advances bit-identical; the other 19 differed
  by up to 0.62 (logits of magnitude 12 to 16), and the highest-scoring token
  changed in some of them.

The differences are numerical, not a wrong state. One of the 19 cases was
traced to its source:

- It does not need Branchforge or sequence copies. One sequence in a unified
  cache is enough: when a freed cell is reused, a later position sits at a
  lower cell index than earlier ones, and plain llama.cpp calls then return
  the same different logits (0.295 in the reduced case). Per-sequence caches
  never reorder cells, which is why they stay bit-identical.
- The stored keys and values were bit-identical per position in both layouts,
  and the attention mask selected the same positions. Only the order of the
  attention sum changed, which moved the first attention layer's output by
  7.5e-9.
- The model's weights are 8-bit (Q8_0). For such weights llama.cpp rounds the
  input of each matrix multiplication to 8-bit blocks with a 16-bit scale. In
  the traced case that 7.5e-9 difference changed one block's scale, the next
  multiplication differed by 3.3e-6, and the following layers grew it to 0.03
  in the logits at that token and 0.3 one token later.
- For scale: on the same in-order input, llama.cpp with and without flash
  attention differed by 0.475 on this model. With flash attention off, the
  out-of-order layout was bit-identical to the in-order one in the one case
  tried.

An earlier version of this page said that out-of-order cells had been ruled
out on this model; that probe did not reach a case where the rounding tips,
and the statement was wrong.

A 16-bit build of the same model (`LFM2-350M-F16.gguf`) supports this: the
same reduced case differed by 0.0054 instead of 0.295, and the same in-order
flash versus plain comparison by 0.0064 instead of 0.475. In the full
randomized test on that file, 181 of 244 unified-cache advances were
bit-identical, the largest difference was 0.01, and the highest-scoring token
never changed; with per-sequence caches everything was bit-identical. The
differences do not fall to float rounding level, because llama.cpp also rounds
activations to 16 bits for 16-bit weights.

So the unified cache is not bit-reproducible on a real model, and the size of
the difference follows the precision of the model's weights rather than float
rounding alone. The test suite checks the unified cache in the randomized
test only against a tolerance of 1e-5 on the generated model, whose weights
are 32-bit and which does not show this behavior. Do not rely on
`unified_cache = true` for results that must match a straight-line run.

Not verified: the other 18 differing advances on the 8-bit file, real text
rather than random token IDs, quantizations other than Q8_0 and F16, and any
machine other than the one under Measurements.

Not covered: different call schedules. Feeding the same tokens in other
chunks changes the logits by about 1e-7 on the generated model and by up to
0.66 on a real model (see
[Real-model validation runs](#real-model-validation-runs)), so results
depend on how an advance is split into calls. Also not covered: comparing
one thread count with another (each run uses one count throughout), other
machines, compilers or llama.cpp builds, and models other than those named
on this page. The generated model only reacts to roughly its last
30 tokens, so the tests keep prefixes whose influence they rely on under 24
tokens.

## Measurements

One run on an Apple M2 Pro (10 cores), macOS 26.3.1, Apple Clang 17.0.0,
CMake 4.5.1, llama.cpp `b12844`, the generated test model, with the current
tests including generation:

- A clean Release build of all targets with the option ON (llama.cpp from a
  local checkout, 8 parallel jobs) took 58 s.
- `branchforge_llama_cpp_tests`: all checks passed in 3.5 s under CTest
  (Release). In a Debug build with address and undefined-behavior
  sanitizers (applied to llama.cpp's sources too) it passed in 280 s.

From an earlier run on the same machine (Apple Clang 17.0.0, CMake 4.4.5),
before generation was added: controls gave a largest absolute logit
difference of 0.35 for a different continuation and 0.032 for a changed
prefix token.

### Generation timing

One run on an Apple M2 Pro, Apple Clang 17. Two generated random-weight
models (tiny; LFM2 and llama architectures), Release, one engine thread,
per-sequence caches, a 16-token prefix, temperature 1, 64 generated tokens,
median of 7 runs. `sample_and_advance` with `max_tokens` 64 is compared with
the public loop of a zero-token `advance` and a one-token `advance` per
token:

| Model | `context_tokens` | `sample_and_advance` | Public loop |
|---|---|---|---|
| LFM2 | 256 | 11.0 ms | 18.0 ms |
| LFM2 | 4096 | 10.6 ms | 26.7 ms |
| llama | 256 | 10.6 ms | 18.2 ms |
| llama | 4096 | 10.9 ms | 35.6 ms |

The loop pays a sequence copy for every token, and with per-sequence caches
that copy covers `context_tokens` cells per layer, so the gap grows with
`context_tokens`. The generation itself pays one copy per call. These are
tiny models whose per-token compute is small; the figures say nothing about
generation speed with a real model (for real models, see the loaded-machine
figures under [Real-model validation runs](#real-model-validation-runs)).

### Real models

One further local run on the same machine with a real model,
`LFM2-350M-Q8_0.gguf` (379,214,784 bytes, from the `LiquidAI/LFM2-350M-GGUF`
repository; not distributed with Branchforge and not used in CI), made before
generation was added: the test program of that version ran for 43 s with a peak resident size of about 2.0 GB
(`context_tokens` 1024, up to 7 engine sequences). Everything passed with
per-sequence caches; with the unified cache the randomized lifecycle test
failed as described under the numerical contract. Controls on this model:
14.8 for a different continuation and 3.6 for a changed prefix token. With
the default configuration (`context_tokens` 4096, `max_states` 8,
per-sequence caches) loading this model and advancing one branch by four
tokens peaked at about 1.2 GB resident.

A second local run used `LFM2-350M-F16.gguf` (711,482,304 bytes, same
repository, also not distributed or used in CI) with the same test checks:
everything passed with per-sequence caches, peak resident size about 2.7 GB;
the unified-cache result is given under the numerical contract. Controls:
14.5 for a different continuation and 3.4 for a changed prefix token.

Apart from the generation timing above, the loaded-machine timings under
[Real-model validation runs](#real-model-validation-runs) and the
[fork versus replay results](#fork-versus-replay-results), no performance
measurement is made. Those results show what sharing a prompt saved over
evaluating it again; they show no advantage over llama.cpp's own sequence
copy, which does the same engine work, and none is claimed.

## Validating a real model

No model is downloaded by the build or by CI. To check the backend on a GGUF
file you already have, two programs are built with the option ON and
`BUILD_TESTING`:

```sh
build-llama/branchforge_llama_cpp_tests model.gguf --cache=per-sequence [--threads N]
build-llama/branchforge_llama_cpp_validate model.gguf [--threads N] [--context N] [--tokens N] [--siblings N] [--reps N]
```

`branchforge_llama_cpp_tests` is the CI suite. Its defaults (`--cache=both`,
`--threads 1`) are what CTest runs; it uses random token ids and stops at
its first failure, unified cache first.

`branchforge_llama_cpp_validate` uses per-sequence caches only and a fixed
English prompt tokenized by the model's own tokenizer. Defaults: 1 thread,
`context_tokens` 1024, T = 32 generated tokens, 4 siblings, 5 timing
repetitions. It prints the model's architecture and name metadata,
vocabulary, the llama.cpp build and commit, the thread count and context,
then one `PASS` or `FAIL` line per contract check with counts, the largest
logit difference and how often the highest-scoring token changed, and exits
with status 1 if any check failed:

1. N sibling branches forked from one kept prompt snapshot, advanced with
   different texts and generated with different sampling settings in
   alternation, each compared bit for bit (logits after every call and token
   history) with a freshly created runtime replaying the same calls; every
   sampled token must also be the sampling kernel's choice on the replayed
   logits.
2. `sample_and_advance` of T tokens against T calls of one token and against
   the public one-token loop on a fresh runtime (tokens and final logits),
   for greedy, plain and filtered sampling.
3. `sample_and_advance_async` against the synchronous call; a cancel before
   start and one in the middle of the generation leave the branch's view,
   stream, boundary logits and `engine_state_bytes` unchanged, and a retry
   equals the straight run; `advance_async` against `advance`.
4. Sampling with top-k, top-p and `min_p` 0, 0.02, 0.05, 0.1, 0.2 and 0.5:
   every chosen token must be the kernel's choice on the logits the branch
   returns. For each setting it reports at how many steps `min_p` removed
   tokens that the other filters kept, and how often that changed the
   choice.
5. `engine_state_bytes` returns to its baseline once everything is released.
   It runs last, after check 6.
6. Repetition penalties with five settings (greedy with `repeat_penalty`
   1.1 over 64 tokens; greedy with frequency 0.5 and presence 1 over 16;
   T 1 with `repeat_penalty` 0.9 and frequency and presence -0.5 over 32;
   T 0.8 with top-k 40, top-p 0.95, `min_p` 0.05 and penalties 1.3, 0.3,
   0.3 over 64; T 1 with 1.2, 0.2, 0.2 over 1024): every chosen token must
   be the kernel's choice on the logits the branch returns, penalized by the
   program itself over the history it keeps. For each setting it reports at
   how many steps the penalties changed the choice against the kernel's
   choice on the unpenalized logits with the same draw.

Lines marked `REPORT-ONLY` are measurements and never fail the run: the
prompt advanced in calls of 16 tokens versus one call; 1 thread versus
`--threads N` (skipped when N is 1); median timings of the prompt advance, a
T-token generation, and a fork plus a one-token advance, next to raw
llama.cpp calls on the same model doing the same engine work (one sequence
copy and the same decodes, no sampling) in the same process; and the peak
resident memory. The raw comparison loads the model file a second time, so
the final peak includes a second mapping of the weights.

Setting the CMake cache variable `BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL` to
an existing file adds a CTest entry that runs the validation program on it
with the defaults. CI only runs it on the generated model with small sizes
(`branchforge_llama_cpp_validate_smoke`); on that model, with random weights
and a test tokenizer that hashes 5-byte pieces of text into token ids, the
results say nothing about a real model.

### Real-model validation runs

One local run per model on 2026-12-06, with per-sequence caches. Machine:
Apple M2 Pro (10 cores, 16 GB), macOS 26.3.1 (25D2128), on mains power and
**not idle** (other containers running, one-minute load average 4.3 to 4.9).
Apple clang 17.0.0 (clang-1700.0.13.3), CMake 4.5.1, Release, llama.cpp
`b12844` (`db1165480`). The model files are not distributed with Branchforge
and not used in CI. Commands:

```sh
branchforge_llama_cpp_validate <model> --threads 1 --reps 9
branchforge_llama_cpp_validate <model> --threads 4 --reps 9
branchforge_llama_cpp_tests <model> --cache=per-sequence
```

The validation runs used `context_tokens` 1024, T = 32, 4 siblings and the
built-in 585-character prompt. On both models, at 1 and at 4 threads, all
five contract checks passed with the same counts (check 6, repetition
penalties, was added to the program later and has not been run on a real
model):

1. 17 logit vectors compared, all bit-identical; 38 other checks (histories,
   controls, and 32 sampled tokens re-chosen by the kernel on the fresh
   runtime's logits), none failed.
2. 6 logit vectors bit-identical, 18 token and view checks passed (T = 32,
   greedy, plain, and T 0.8 with top-k 40, top-p 0.95, `min_p` 0.05).
3. 11 logit vectors bit-identical, 26 checks passed (async against sync,
   cancel before start and after 17 of 32 tokens, then retry).
4. 576 choices, every one the kernel's choice on the returned logits;
   18 final logit vectors bit-identical.
5. `engine_state_bytes` back to 0 after release.

`branchforge_llama_cpp_tests --cache=per-sequence` (one thread, random token
ids, `context_tokens` 1024) passed on both models.

| SmolLM2-360M-Instruct | |
|---|---|
| File | `smollm2-360m-instruct-q8_0.gguf`, 386,404,992 bytes |
| sha256 | `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201` |
| Publisher repository | Hugging Face `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF` |
| Licence (as stated by the publisher) | Apache-2.0 |
| Metadata | architecture `llama`, Q8_0, 361,821,120 parameters, vocabulary 49,152, training context 8192 |
| Prompt | 120 tokens |
| Contract checks 1-5, 1 and 4 threads | all PASS (counts above) |
| `min_p` effect (check 4) | without top-k/top-p: tokens removed at 32 of 32 steps for every `min_p` from 0.02 to 0.5, choice changed at 15 to 23 steps; with top-k 40 and top-p 0.95: removed at 22 to 32 steps, choice changed at 2 to 8 |
| Test suite, per-sequence | passed, 302 reference replays, 391 s; controls 5.26 (different continuation) and 2.02 (changed prefix token); `min_p` removed tokens at 40 of 60 choices |
| Chunked prompt (16-token calls vs one call) | max logit difference 0.66, argmax unchanged |
| Threads 1 vs 4 | 9 of 9 logit vectors bit-identical |
| Peak resident (`/usr/bin/time -l`) | 2.26 GB (1 thread), 2.36 GB (4 threads), 2.57 GB (test suite) |

| LFM2-350M | |
|---|---|
| File | `LFM2-350M-Q8_0.gguf`, 379,214,784 bytes |
| sha256 | `b7bfeab6495a1ae3ae78811c1297df9f301b35261ff9580d42fb30dc4dc9034b` |
| Publisher repository | Hugging Face `LiquidAI/LFM2-350M-GGUF` |
| Licence (as stated by the publisher) | LFM Open License v1.0 |
| Metadata | architecture `lfm2`, Q8_0, 354,483,968 parameters, vocabulary 65,536, training context 128,000 |
| Prompt | 128 tokens |
| Contract checks 1-5, 1 and 4 threads | all PASS (counts above) |
| `min_p` effect (check 4) | without top-k/top-p: tokens removed at 32 of 32 steps for every `min_p` from 0.02 to 0.5, choice changed at 13 to 22 steps; with top-k 40 and top-p 0.95: removed at 16 to 32 steps, choice changed at 3 to 12 |
| Test suite, per-sequence | passed, 300 reference replays, 333 s; controls 14.76 and 3.62; `min_p` removed tokens at 27 of 60 choices |
| Chunked prompt (16-token calls vs one call) | max logit difference 0.20, argmax unchanged |
| Threads 1 vs 4 | 9 of 9 logit vectors bit-identical |
| Peak resident (`/usr/bin/time -l`) | 2.37 GB (1 thread), 2.30 GB (4 threads), 2.53 GB (test suite) |

**Chunking.** Advancing the prompt in calls of 16 tokens instead of one call
changed the logits by up to 0.66 on SmolLM2 and 0.20 on LFM2 (the highest-
scoring token did not change for this one prompt). That is far larger than
the 1e-7 seen on the generated model: on a real model, results depend on how
an advance is split into calls. The numerical contract only promises equality
for the same call schedule, and the checks above compare only that.

**Thread count.** 1 and 4 threads gave bit-identical logits for the prompt
and 8 one-token advances on both models (9 of 9 vectors). This is an
observation for this prompt on this machine and build, not a promise; the
contract compares runs with the same thread count only.

**Timing, against raw llama.cpp.** Median of 9 runs, Branchforge / raw
llama.cpp doing the same engine work (same decodes and one sequence copy, no
sampling) in the same process. The machine was loaded, so these are
loaded-machine figures and not a basis for any speed claim either way:

| Model, threads | Prompt advance | 32-token generation | Fork + one-token advance |
|---|---|---|---|
| SmolLM2, 1 | 503.0 / 501.6 ms (1.00) | 417.1 / 406.9 ms (1.03) | 13.7 / 14.6 ms (0.94) |
| SmolLM2, 4 | 141.8 / 142.9 ms (0.99) | 224.8 / 379.7 ms (0.59) | 25.2 / 13.2 ms (1.91) |
| LFM2, 1 | 423.6 / 426.2 ms (0.99) | 336.4 / 312.7 ms (1.08) | 10.7 / 10.3 ms (1.04) |
| LFM2, 4 | 108.0 / 108.1 ms (1.00) | 176.7 / 155.2 ms (1.14) | 6.0 / 5.6 ms (1.06) |

At 1 thread the ratios were 0.94 to 1.08. The SmolLM2 4-thread ratios of 0.59
and 1.91 point in opposite directions for closely related work and are taken
as noise from the loaded machine, not as a result. The prompt logits of the
raw calls were bit-identical to Branchforge's in every run.

**Memory.** Peak resident size was about 2.2 to 2.6 GB in every run. The
validation figure includes a second mapping of the model for the raw
llama.cpp comparison. `/usr/bin/time` also reported a peak memory footprint
of 9.3 GB for the SmolLM2 test suite (3.7 GB for LFM2); this was not
investigated.

Not run: other models, quantizations, prompts or context sizes; Linux or any
other machine; GPU; the unified cache (beyond the earlier results under the
numerical contract); repetition penalties; any judgement
of text quality. For timings without other workloads on the machine, see the
[fork versus replay results](#fork-versus-replay-results).

## Fork versus replay benchmark

`branchforge_llama_cpp_benchmark` measures what forking from a shared prompt
saves on a GGUF model, compared with evaluating the prompt again for every
continuation. It is built with the option ON and `BRANCHFORGE_BUILD_BENCHMARKS`
(ON by default), with or without `BUILD_TESTING`, and is not installed:

```sh
build-llama/branchforge_llama_cpp_benchmark model.gguf [--prompt P[,P...]] \
  [--continuations N[,N...]] [--tokens T] [--threads N] [--context N] \
  [--reps N] [--arm fork|replay|raw-replay|raw-fork|all] [--markdown FILE]
```

Defaults: P = 512, N = 8, T = 32, 1 thread, 5 repetitions, all four arms.
`--prompt` and `--continuations` take comma-separated lists; every
combination is one cell. Each cell does the same logical work in four ways,
N continuations of T tokens from one P-token prompt, with per-sequence
caches only:

| Arm | What one run does | Engine work |
|---|---|---|
| `fork` | root snapshot, one branch, `advance` of the whole prompt in one call, KEEP; then N times: `fork` of the kept snapshot with a seeded stream, `sample_and_advance` of T tokens, DISCARD | the prompt once; per continuation one sequence copy and T one-token decodes |
| `replay` | N times: `fork` of the root snapshot with the same seeded stream, `advance` of the prompt, `sample_and_advance` of T tokens, DISCARD | per continuation the prompt, one sequence copy and T one-token decodes |
| `raw-replay` | plain llama.cpp, one sequence: N times decode the prompt, then the recorded T tokens one per call, clear the sequence | per continuation the prompt and T one-token decodes, no copy |
| `raw-fork` | plain llama.cpp: decode the prompt once into sequence 0; N times `llama_memory_seq_cp` 0 to 1, decode the recorded T tokens one per call, remove sequence 1 | the same as `fork` |

`replay`/`fork` is what sharing the prompt saved; `fork`/`raw-fork` is
Branchforge's overhead over the same engine work. The raw arms decode the
prompt in chunks of `min(context_tokens, 512)` tokens, as the adapter does.

- **Timing.** Wall time on a steady clock of one whole run of an arm (all N
  continuations), from the start of the first continuation's work (the
  prompt advance in `fork` and `raw-fork`) to the release of the last
  sequence, snapshot or branch, so every run starts and ends with an empty
  engine. Creating the root snapshot (and, in `fork`, the branch that
  receives the prompt) is outside the timed part. Each arm runs once untimed per cell, then `--reps` times; the
  order of the arms rotates from one repetition to the next. The output
  gives the median, minimum and maximum per arm and cell, the two ratios
  above, the prompt advance alone (inside the `fork` and `raw-fork` runs),
  and, measured separately, a fork of the kept snapshot plus a one-token
  generation next to a raw sequence copy plus a one-token decode.
- **Same tokens.** Continuation i uses the stream (1000 + i, 0, 0) in both
  Branchforge arms. `advance` draws nothing from a stream, so the `replay`
  arm samples from the same draws as the `fork` arm. The raw arms decode the
  tokens the `fork` arm sampled; when `fork` is not run in the same process,
  they decode tokens re-sampled by the sampling kernel from raw llama.cpp
  logits with the same streams (with all arms, that re-sampling is also run
  once and its agreement with the `fork` arm's tokens is reported).
- **Checks.** For every continuation the `fork` and `replay` arms must give
  the same tokens and token history (prompt then the T tokens) and
  bit-identical final logits (`memcmp`), every generation must reach T tokens,
  and every timed repetition of a Branchforge arm must reproduce its untimed
  run; otherwise the program exits with status 1. Whether the raw arms'
  final logits are bit-identical to the `fork` arm's is reported but never
  fails the run.
- **Configuration.** `context_tokens` is one value for the whole run: by
  default the smallest power of two, at least 256, that holds the largest
  P + T. A smaller context is cheaper here because every advance and every
  generation copies `context_tokens` cells per layer with per-sequence
  caches. `--context` sets another value, at least the largest P + T.
  `max_states` is 2, the most either Branchforge arm holds at once (the
  kept snapshot and one branch, or the root snapshot and one branch), so the
  Branchforge context has 3 sequences, `context_tokens × 3` cells. The raw
  contexts have 1 sequence (`raw-replay`) and 2 (`raw-fork`). Sampling is
  temperature 1 over the whole vocabulary, with no top-k, top-p, `min_p`,
  penalties or stop tokens, so no generation ends early.
- **Prompt.** A fixed English text tokenized by the model's own tokenizer
  with its BOS handling, as in the validation program, repeated and cut to
  exactly P tokens.
- **Memory.** The `fork` arm reports `engine_state_bytes` with the kept
  snapshot and one generated branch live, and the program prints the peak
  resident size of the process at exit (`getrusage`). That figure covers
  every arm run in the process, so run one arm per process with `--arm` to
  compare arms. Without a raw arm only the model's vocabulary is loaded
  beside the runtime, so a Branchforge-only run does not hold a second copy
  of the weights.
- **Output.** The header gives the model file name and size, its
  architecture and name metadata, the llama.cpp build and commit, the CPU,
  operating system, compiler, threads, context, `max_states` and
  repetitions. `--markdown FILE` writes the header and a table with one row
  per cell (P, N, T, threads, context, the four medians in milliseconds and
  the two ratios), followed by a table of spreads and parts. The file names
  the model by its file name only.

What it does not show:

- CPU only, one machine per run; per-sequence caches only, not the unified
  cache or llama.cpp's own prefix sharing within one sequence.
- The replay arms run their continuations one after another in one
  sequence (`raw-replay`) or one branch (`replay`), so they need less cache
  memory than holding N states at once; they are a time baseline, not a
  memory one.
- Sampling is done in the Branchforge arms only; the raw arms decode tokens
  chosen beforehand. `fork`/`raw-fork` therefore includes the sampling
  kernel's cost along with Branchforge's bookkeeping.
- One prompt text, one sampling setting and no batched decoding of several
  continuations in one call. It says nothing about text quality.

A CTest entry, `branchforge_llama_cpp_benchmark_smoke`, runs all four arms
and the equality check on the generated test model with tiny sizes; its
timings mean nothing.

### Fork versus replay results

<!-- fork-vs-replay-results:begin -->
One run per model on 2026-12-12. Machine: Apple M2 Pro (10 cores, 16 GB),
macOS 26.3.1 (25D2128), Apple clang 17.0.0 (clang-1700.0.13.3), CMake 4.5.1,
Release, llama.cpp `db1165480`. No containers or other heavy workloads were
running, but the machine was in normal desktop use and nothing else was
controlled: the one-minute load average read between runs was 2.0 to 5.1
(which includes the benchmark's own threads), and the machine was on battery
power when the runs ended. The models are the two files described under
[Real-model validation runs](#real-model-validation-runs). Commands, per
model:

```sh
branchforge_llama_cpp_benchmark <model> --prompt 128,512,2048 --continuations 2,8 --tokens 32 --threads 4 --context 4096 --reps 5
branchforge_llama_cpp_benchmark <model> --prompt 512 --continuations 8 --tokens 32 --threads 1 --context 4096 --reps 5
branchforge_llama_cpp_benchmark <model> --prompt 512 --continuations 8 --tokens 32 --threads 4 --context 4096 --reps 1 --arm <arm>
```

In all 14 cells the `fork` and `replay` arms gave equal tokens and
bit-identical final logits for every continuation, every timed repetition
reproduced its warm-up, and both raw arms' final logits were bit-identical
to the `fork` arm's.

Wall time for all N continuations of T = 32 tokens, median of 5 repetitions,
in milliseconds, `context_tokens` 4096.

SmolLM2-360M-Instruct Q8_0:

| P | N | threads | fork | replay | raw replay | raw fork | replay/fork | fork/raw fork |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 4 | 571.2 | 705.1 | 662.0 | 537.0 | 1.23 | 1.06 |
| 128 | 8 | 4 | 2112.0 | 3117.9 | 2881.5 | 1942.7 | 1.48 | 1.09 |
| 512 | 2 | 4 | 1200.5 | 1853.5 | 1812.0 | 1167.3 | 1.54 | 1.03 |
| 512 | 8 | 4 | 2952.1 | 7793.1 | 7261.8 | 2920.3 | 2.64 | 1.01 |
| 2048 | 2 | 4 | 5143.0 | 9217.5 | 9014.9 | 5128.3 | 1.79 | 1.00 |
| 2048 | 8 | 4 | 8430.3 | 36859.5 | 36563.8 | 8085.4 | 4.37 | 1.04 |
| 512 | 8 | 1 | 7252.6 | 23652.0 | 23463.6 | 7125.4 | 3.26 | 1.02 |

LFM2-350M Q8_0:

| P | N | threads | fork | replay | raw replay | raw fork | replay/fork | fork/raw fork |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2 | 4 | 468.5 | 566.3 | 514.8 | 420.3 | 1.21 | 1.11 |
| 128 | 8 | 4 | 1580.5 | 2272.2 | 2057.2 | 1395.2 | 1.44 | 1.13 |
| 512 | 2 | 4 | 819.1 | 1250.0 | 1198.9 | 771.1 | 1.53 | 1.06 |
| 512 | 8 | 4 | 1979.4 | 5005.6 | 4801.9 | 1795.9 | 2.53 | 1.10 |
| 2048 | 2 | 4 | 2448.1 | 4450.5 | 4399.2 | 2402.3 | 1.82 | 1.02 |
| 2048 | 8 | 4 | 3766.4 | 17999.8 | 17576.0 | 3586.9 | 4.78 | 1.05 |
| 512 | 8 | 1 | 6571.8 | 16966.0 | 16551.2 | 6400.2 | 2.58 | 1.03 |

Parts, medians in milliseconds at 4 threads (the N = 8 cells):

| Model | P | Prompt advance alone | Fork + one-token generation | Raw copy + one-token decode | `engine_state_bytes` (kept snapshot + one branch) |
|---|---:|---:|---:|---:|---:|
| SmolLM2 | 128 | 145.0 | 10.8 | 10.3 | 11,801,552 |
| SmolLM2 | 512 | 639.2 | 13.8 | 13.0 | 43,268,048 |
| SmolLM2 | 2048 | 4343.0 | 19.1 | 19.3 | 169,134,032 |
| LFM2 | 128 | 106.4 | 6.9 | 6.1 | 3,707,128 |
| LFM2 | 512 | 436.5 | 7.4 | 6.9 | 13,153,528 |
| LFM2 | 2048 | 1988.3 | 8.6 | 7.9 | 50,939,128 |

Peak resident size with one arm per process (P 512, N 8, 4 threads, one
repetition, `/usr/bin/time -l`):

| Model | fork | replay | raw replay | raw fork |
|---|---:|---:|---:|---:|
| SmolLM2 | 1.34 GB | 1.34 GB | 0.99 GB | 1.16 GB |
| LFM2 | 0.99 GB | 0.99 GB | 0.87 GB | 0.93 GB |

Reading the numbers:

- **Sharing the prompt.** Forking a kept prompt was 1.2 to 4.8 times faster
  than evaluating the prompt again for every continuation, with the same
  tokens and logits. The gain grows with the prompt length and the number of
  continuations: about 1.2 for a 128-token prompt and 2 continuations, 4.4
  (SmolLM2) and 4.8 (LFM2) for a 2048-token prompt and 8 continuations.
- **Against plain llama.cpp.** Branchforge's `fork` arm took 1.00 to 1.13
  times as long as raw llama.cpp doing the same engine work with its own
  sequence copy, and that figure includes Branchforge's token sampling,
  which the raw arm does not do. The saving itself comes from llama.cpp's
  sequence copy and is equally available to code that calls llama.cpp
  directly (`raw replay` / `raw fork` is about the same ratio). Branchforge
  adds snapshot and branch ownership, atomic advances and the numerical
  contract on top; it is not faster than llama.cpp.
- **A fork is not free.** A fork plus its first token cost 7 to 20 ms at 4
  threads, against 0.8 to 2.1 ms per prompt token for evaluating a prompt
  (0.1 to 4.3 s for the prompts here). With per-sequence caches every
  generation copies `context_tokens` cells per layer, so a larger
  `context_tokens` makes each fork dearer; only 4096 was measured.
- **Memory.** The Branchforge arms held 3 engine sequences and peaked 0.12
  to 0.35 GB above the one-sequence raw replay. Replay through Branchforge
  used the same memory as fork, because the caches are allocated when the
  context is created.
- **Spread.** On LFM2 the fastest and slowest of the 5 repetitions were
  within 6 % of each other in every 4-thread cell. On SmolLM2, which ran
  first, they were up to 80 % apart in one arm of one cell (`raw fork`,
  P 128, N 2) and up to 35 % in the others, so its ratios are less certain;
  the medians of both models tell the same story.

Not measured: other machines or operating systems, other models or
quantizations, other values of `context_tokens`, T or sampling settings,
more than 8 continuations, the unified cache, GPU, repetition penalties, or
several continuations decoded in one batch.
<!-- fork-vs-replay-results:end -->

## Limits

- Branchforge does not own, page or share the engine's memory. Sharing and
  copying are llama.cpp's; Branchforge only decides when to call
  `llama_memory_seq_cp` and `llama_memory_seq_rm` and accounts for states.
- `engine_state_bytes` is engine-reported and counts shared cells once per
  sequence.
- At most `max_states` live states, at most 255 (llama.cpp's sequence
  limit minus the scratch sequence), and fewer than `context_tokens`.
- CPU only. No GPU build is supported or tested.
- The installed package is static, CPU only and bound to one instruction-set
  choice and one compiler; see [Installed package](#installed-package).
- A generation, synchronous or asynchronous, holds the engine lock for the
  whole call, so other engine calls of the runtime wait for it. Every call
  copies the branch's sequence once.
- Every `advance` with at least one token, and every generation with
  `max_tokens >= 1`, also copies the branch's whole token history on the
  host to build the new state's history, so its cost grows with the branch's
  position (at most `context_tokens` tokens of 4 bytes). With per-sequence
  caches it is small next to the engine's sequence copy, which covers
  `context_tokens` cells per layer.
- No sliding-window component.
- Repetition penalties use the same generation path as on the reference
  model and read the branch's token history through the backend's state
  view, which copies the whole history once per call. On llama.cpp they are
  tested only on the generated random-weight model (see
  [Generation](#generation)); the validation program's check 6 has run
  only on that model, and no real-model run has used them.
- Sampling, asynchronous sampling, cancellation and `min_p` have been run on
  a real model only in the two local runs under
  [Real-model validation runs](#real-model-validation-runs) (LFM2-350M and
  SmolLM2-360M-Instruct, Q8_0, one machine, per-sequence caches).
- Tested in CI only with the generated random-weight LFM2 model; the local
  real-model runs are listed above.
- `unified_cache = true` is not bit-reproducible and can return visibly
  different logits on a quantized model; see the numerical contract.
