# Technical reference

Start with the [quick start](../README.md) to run the examples.

## Synchronous API

The public header is [`include/branchforge/branchforge.hpp`](../include/branchforge/branchforge.hpp).
The core operations are:

```cpp
branchforge::Runtime runtime;
auto root = runtime.root_snapshot();
auto branch = runtime.fork(root.value());

std::array<branchforge::TokenId, 2> tokens{4, 8};
auto result = runtime.advance(branch.value(), tokens);
auto kept = runtime.discard_or_keep(
    branch.value(), branchforge::BranchDecision::Keep);
```

`advance` consumes exactly the supplied token IDs. The sequence is not a token
budget, and generation or sampling is not part of this milestone. An empty
sequence is valid and returns logits for the current boundary without changing
state.

Snapshots are immutable and copyable. A snapshot covers the toy model's
append-only attention history, recurrent state, position, and sampling state.

## State storage

`Config::storage_mode` selects how that state is stored. Both modes produce the
same `StateView`, logits, errors, and handle behavior; only storage cost differs.

- `StorageMode::Shared` (default): attention history lives in fixed-size pages of
  `Config::attention_page_tokens` tokens (default 16). Snapshots and branches
  share pages by reference count. Filled slots are never rewritten; a branch
  appends in place only to a page it holds alone, and copies a shared partially
  filled tail page before its first write (copy-on-write). Recurrent state is
  shared at `fork` and copied in full on the branch's first non-empty `advance`,
  so that advance pays the copy that `fork` skipped. KEEP hands the branch's
  storage to the new snapshot without copying.
- `StorageMode::EagerCopy`: `fork` and KEEP copy every component, as the
  runtime did before sharing was added. It is kept as the correctness baseline.

`advance` stages its changes and publishes attention, recurrent, and sampling
state together at the new boundary. A failed advance or KEEP publishes nothing
and frees whatever it staged. For failure atomicity, an advance on unshared
recurrent state computes in a temporary working copy that is not counted as
live state.

`Runtime::memory_stats()` reports live attention pages and recurrent buffers
with their bytes (each physical allocation counted once, pages at full
capacity), bytes referenced by more than one snapshot or branch, cumulative
bytes copied by fork, KEEP, and copy-on-write/first-advance mutation, and
cumulative allocations and frees. Handle and page-table metadata is not counted.
A page or buffer is freed when no snapshot, branch, or in-progress advance
references it; releasing a parent snapshot leaves pages its children still use
alive. After every snapshot and branch is released, live counts return to zero.
`MemoryStats::engine_state_bytes` is a figure reported by a model engine for
its live states, not storage owned by Branchforge; it is always 0 for the
reference model.

`Config::max_live_state_bytes` (0 means unlimited) caps live page and buffer
bytes. An operation that would exceed it returns `ResourceExhausted` and leaves
every branch and snapshot at its prior boundary; retained snapshots are never
evicted. In Shared mode `fork`, KEEP, and empty advances allocate no counted
storage, so the budget can only reject `root_snapshot` and non-empty advances;
in EagerCopy mode it can also reject `fork` and KEEP. Budget outcomes therefore
depend on the storage mode.

No constant-time or zero-copy claim is made. The [CPU benchmark](BENCHMARKS.md)
measures the storage and lifecycle cost of both modes on the toy backend only.

`KEEP` publishes a completed immutable snapshot and consumes the mutable branch.
`DISCARD` invalidates the branch and publishes no snapshot. A branch cannot be
merged back into its parent. Handles carry a checked slot generation, so a
stale branch remains rejected even when its slot is later reused. Operations
that fail validation leave the branch at its prior completed boundary.

The reference toy model accepts token IDs from `0` through
`vocabulary_size - 1`. Its `StateView` is available for deterministic tests and
examples; it is not a representation of a production model's internal state.

## llama.cpp backend

An optional, experimental backend runs the same API on llama.cpp:
`create_llama_cpp_runtime(LlamaCppConfig)` in `branchforge/llama_cpp.hpp`
returns a `Runtime` whose snapshots and branches hold llama.cpp sequence
state. It is built only with `-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON`, is CPU only,
and is not installed. Its numerical contract, capacity limits, extra
`ResourceExhausted` cases and what it delegates to the engine are described in
[the llama.cpp backend page](LLAMA_CPP.md).

## Scope and limitations

This milestone is intentionally synchronous. A branch mutation uses a
try-locked branch guard and reports `Busy` if another mutation is in progress,
but there are no asynchronous operation handles, cancellation, device leases,
waiting backpressure, or device memory yet; a discard during an advance still
returns `Busy`. Finer-grained recurrent deltas, sliding-window components,
checkpoint/replay, eviction policies, real-model benchmarks, packaging of the
llama.cpp adapter, and GPU backends remain future work.

Model and adapter compatibility is represented by each runtime's context
ownership; snapshots cannot be used with another runtime. Sampling stream
splitting and a separate sampler API remain future work. External application
side effects are outside the runtime's state boundary. The public `TestHooks`
type exists for deterministic semantic tests of Busy and failure atomicity; it
is not a scheduler or fault model for production backends.

## Related work

Prefix caching and recurrent-state management already exist in serving systems.
[SGLang's unified cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/components/README.md)
includes multiple attention/state types and copy-on-write behavior.

Branchforge's research question is whether explicit branch operations can provide
useful semantics and measurable efficiency for a supported workload. The API
names alone are not a claim of novelty.
