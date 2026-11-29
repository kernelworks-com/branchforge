# llama.cpp backend

An optional adapter that runs Branchforge snapshots and branches on
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT license), pinned to
tag `b12844` (commit `db1165480c214ae0634bb6ad8a6ddc3783f6022b`). It is
experimental, CPU only, and built in the build tree only: neither the adapter
nor its header nor llama.cpp is installed or exported by `cmake --install`.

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

## Use

Link the build-tree target `branchforge::llama_cpp` and include
`branchforge/llama_cpp.hpp`:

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
| `max_states` (64) | Live snapshot states plus live branches, 1 to 255. Copies of one `Snapshot` handle count once. |
| `threads` (1) | Engine threads for every call. |
| `unified_cache` (true) | llama.cpp's `kv_unified` setting; see capacity below. |

Differences from the reference model:

- `advance` returns the logits after the last supplied token. An empty
  `advance` returns the logits stored for the current boundary; at the root,
  where no token has been processed, that is an empty vector.
- `inspect` returns the position and the token history. `recurrent_state` is
  empty and `rng_state` is 0: the engine's state is not exposed.
- Logging goes to llama.cpp's default log handler (stderr).

## How state maps to the engine

| Branchforge | llama.cpp |
|---|---|
| root snapshot | no engine state |
| `fork(snapshot)` | the branch refers to the snapshot's engine sequence; no engine call |
| `advance(branch, tokens)` | `llama_memory_seq_cp` of the branch's sequence into a free scratch sequence, then `llama_process` of the tokens into it; on success the scratch sequence becomes the branch's sequence and the old one is released |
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
engine calls with a mutex. Separate runtimes, even on the same model file, are
independent; snapshots and branches of one are rejected by the other with
`WrongRuntime`.

## Capacity and errors

The context has `max_states + 1` engine sequences: live states never hold more
than `max_states` distinct sequences, so one is always free for an advance.

- `unified_cache = true`: one attention cache of `context_tokens` cells
  (llama.cpp rounds it up to a multiple of 256) is shared by all states.
  Shared prefixes are stored once, but the total of distinct cells across all
  live states is limited, and an advance fails with `ResourceExhausted` when
  the cache is full.
- `unified_cache = false`: each sequence has its own cache of
  `context_tokens` cells, so the context holds `context_tokens × (max_states +
  1)` cells.

| Condition | Error |
|---|---|
| token ID `>=` vocabulary | `InvalidToken` |
| position plus token count `>` `context_tokens` | `PositionLimit` |
| `fork` or `root_snapshot` with `max_states` states live | `ResourceExhausted`, nothing changes |
| unified cache full during `advance` | `ResourceExhausted`, branch unchanged |
| model cannot be loaded, or invalid configuration | `InvalidArgument` from `create_llama_cpp_runtime` |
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
rejected and failed advances, with both `unified_cache` values. Control checks
confirm that a different continuation and a changed shared-prefix token change
the logits. A further test advances four branches from four threads while
every state slot is in use and requires every advance to succeed; it compares
logits bit for bit only with `unified_cache = false`.

Exception: with `unified_cache = true`, bit-identity holds only while a
state's cells are in position order in the shared cache. After other states
have released cells, llama.cpp can place a branch's new tokens in cells ahead
of its older ones, which changes the summation order inside attention. The
randomized lifecycle test (8 seeds × 80 operations) therefore requires
bit-identity only with `unified_cache = false` and checks the unified cache
against a tolerance of 1e-5.

Not covered: different call schedules (feeding the same tokens in other
chunks changes the summation order), more than one thread, other machines,
compilers or llama.cpp builds, and real models. The test model only reacts to
roughly its last 30 tokens, so the tests keep prefixes whose influence they
rely on under 24 tokens.

## Measurements

One run, Apple M2 Pro (10 cores), macOS 26.3.1, Apple Clang 17.0.0, CMake
4.4.5, Release, llama.cpp `b12844`, the generated test model:

- A clean build of all targets with the option ON (llama.cpp from a local
  checkout, 8 parallel jobs) took 60 s.
- `branchforge_llama_cpp_tests`: all checks passed in 3.2 s under CTest. The
  same test passed in a Debug build with address and undefined-behavior
  sanitizers in 135 s.
- Unified-cache randomized lifecycle: 181 of 244 advances bit-identical to the
  reference, largest absolute logit difference 1.49e-7. With per-sequence
  caches all advances were bit-identical.
- Controls: largest absolute logit difference 0.35 for a different
  continuation and 0.032 for a changed prefix token.

No performance measurement is made, and no performance advantage over
llama.cpp's own sequence sharing is claimed.

## Limits

- Branchforge does not own, page or share the engine's memory. Sharing and
  copying are llama.cpp's; Branchforge only decides when to call
  `llama_memory_seq_cp` and `llama_memory_seq_rm` and accounts for states.
- `engine_state_bytes` is engine-reported and counts shared cells once per
  sequence.
- At most `max_states` live states, and at most 255 (llama.cpp's sequence
  limit minus the scratch sequence).
- CPU only. No GPU build is supported or tested.
- Build tree only: no install, export or package configuration yet.
- No sampler: `advance` consumes supplied token IDs only.
- Tested only with the generated random-weight LFM2 model.
