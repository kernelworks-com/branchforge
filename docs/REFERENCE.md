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

## Asynchronous advance

`Runtime::advance_async(branch, token_ids)` submits the same advance to worker
threads owned by the runtime and returns a `Result<Operation>` at once:

```cpp
auto submitted = runtime.advance_async(branch.value(), tokens);
if (submitted) {
  branchforge::Operation& operation = submitted.value();
  // operation.status(): Pending, Running, Succeeded, Failed or Cancelled
  // operation.cancel(): request cancellation
  auto result = operation.wait();  // Result<AdvanceResult>
}
```

- The tokens are copied at submission. Every check `advance` makes before
  applying a token (handles, `Busy`, `StaleHandle`, `PositionLimit`,
  `InvalidToken`) is reported by `advance_async` itself; errors while applying
  tokens (`ResourceExhausted`, `InternalFailure`, `Cancelled`) by `wait()`.
- While the operation is Pending or Running, every other call on that branch
  (`advance`, `advance_async`, KEEP, DISCARD and `inspect(branch)`) returns
  `Busy` and changes nothing. Snapshots, including the branch's source, other
  branches, `fork`, `root_snapshot` and `memory_stats` keep working.
- Success gives exactly the state and logits of the synchronous `advance`.
  Failure and cancellation roll the branch back to its prior boundary, Ready
  and usable; the staged storage is freed. A branch never holds part of the
  tokens.
- Cancellation is cooperative. A Pending operation is cancelled at once. A
  Running one is checked before it starts and after every token (reference
  model) or every engine chunk of up to 512 tokens (llama.cpp backend). A
  cancel that arrives after the commit does nothing and the operation
  succeeds.
- `wait()` blocks until the operation is final and may be called any number
  of times, from several threads; it always returns the same result. By the
  time it returns, the branch is Ready again.
- Dropping an `Operation` does not cancel it: the advance completes and the
  branch becomes Ready. Dropping the `Branch` handle while an operation is
  outstanding lets the operation finish, then discards the branch.
- `Config::async_worker_threads` (default 1, at least 1) sets the number of
  worker threads. They start on the first `advance_async` call. Operations run
  first in, first out; there is no caller-supplied executor. Destroying a
  runtime, or move-assigning another one over it, cancels its unfinished
  operations (a committed one completes) and joins its threads; this waits for
  at most one token or engine chunk per running operation. An `Operation` may
  outlive its runtime and still reports its final result. Moving a runtime
  keeps its operations running.
- Backpressure is fail-fast, as for the synchronous calls: an exhausted budget
  or llama.cpp state slot fails with `ResourceExhausted`; nothing waits.

The state tables for operations are in [the semantics page](SEMANTICS.md).
The llama.cpp runtime always uses one worker thread, because
`LlamaCppConfig` has no field for it; its engine calls are serialized anyway.

## llama.cpp backend

An optional, experimental backend runs the same API on llama.cpp:
`create_llama_cpp_runtime(LlamaCppConfig)` in `branchforge/llama_cpp.hpp`
returns a `Runtime` whose snapshots and branches hold llama.cpp sequence
state. It is built only with `-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON`, is CPU only,
and is not installed. Its numerical contract, capacity limits, extra
`ResourceExhausted` cases and what it delegates to the engine are described in
[the llama.cpp backend page](LLAMA_CPP.md).

## Scope and limitations

A branch accepts one advance at a time and reports `Busy` to any other call
while one is outstanding; a discard during an advance returns `Busy`. A
synchronous `advance` cannot be cancelled, and cancellation never interrupts
work inside one llama.cpp chunk. There are no device leases, waiting
backpressure, or device memory yet. Finer-grained recurrent deltas, sliding-window components,
checkpoint/replay, eviction policies, real-model benchmarks, packaging of the
llama.cpp adapter, and GPU backends remain future work.

Model and adapter compatibility is represented by each runtime's context
ownership; snapshots cannot be used with another runtime. Sampling stream
splitting and a separate sampler API remain future work. External application
side effects are outside the runtime's state boundary. The public `TestHooks`
type exists for deterministic semantic tests of Busy, failure atomicity and
cancellation (it can pause an asynchronous advance before it starts, after a
given token count, or after its commit); it is not a scheduler or fault model
for production backends.

## Related work

Prefix caching and recurrent-state management already exist in serving systems.
[SGLang's unified cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/components/README.md)
includes multiple attention/state types and copy-on-write behavior.

Branchforge's research question is whether explicit branch operations can provide
useful semantics and measurable efficiency for a supported workload. The API
names alone are not a claim of novelty.
