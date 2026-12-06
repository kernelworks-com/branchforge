# Branch and snapshot semantics

This page states what the CPU reference runtime does today, as implemented in
[`src/branchforge.cpp`](../src/branchforge.cpp). Every row names the test that
demonstrates it: synchronous behavior in
[`tests/runtime_tests.cpp`](../tests/runtime_tests.cpp), asynchronous
operations in [`tests/async_tests.cpp`](../tests/async_tests.cpp),
asynchronous generations in
[`tests/async_sampling_tests.cpp`](../tests/async_sampling_tests.cpp), sampling
and fork stream modes in [`tests/sampler_tests.cpp`](../tests/sampler_tests.cpp),
allocation failure and size limits in
[`tests/allocation_failure_tests.cpp`](../tests/allocation_failure_tests.cpp). Rows marked
*code only* follow from the implementation but no test exercises them yet.
Ownership and API notes are in the [technical reference](REFERENCE.md).

A runtime created by the optional llama.cpp backend follows the same states,
transitions and checks, tested in `tests/llama_cpp_tests.cpp`. It adds
`ResourceExhausted` cases (`fork` and `root_snapshot` when every state slot
is in use, `advance` and `sample_and_advance` when the unified cache is full),
rejects `sample_and_advance` with `max_tokens >= 1` at position 0 with
`InvalidArgument` because no logits exist there, and reports position, token
history and sampling stream only; see [the llama.cpp backend page](LLAMA_CPP.md). Its
asynchronous advances check for cancellation at engine-chunk boundaries
rather than after every token; its asynchronous generations check after
every fed token, as the reference model does.

## States

A branch's runtime-side record is in exactly one state:

| State | Meaning |
|---|---|
| Ready | At a completed token boundary; may be advanced, inspected, kept or discarded. |
| Advancing | An advance holds the branch: a synchronous `advance` or `sample_and_advance` call, or an `advance_async` or `sample_and_advance_async` operation from submission until it finishes (Pending or Running). Internal only: other calls on the branch see `Busy`. |
| Kept | Finalized by KEEP. Its state was published as a snapshot and the branch storage cleared. |
| Discarded | Finalized by DISCARD, by destroying the handle, or by move-assigning over it. |

A `Branch` handle object is *active* (`valid()` is true), *finalized* (it
still refers to a Kept or Discarded record; `valid()` is false), or *empty*
(default-constructed or moved-from). Each live branch occupies a registry slot
with a generation number. Finalizing a branch releases its slot; a later `fork`
may reuse the slot with a higher generation, so the old handle stays stale.

A `Snapshot` is *valid* or *empty* (default-constructed or after `reset()`).
A valid snapshot is immutable. Copies share the same immutable state and id.

`Snapshot`, `Branch`, `Operation` and `SampleOperation` handles may outlive
their `Runtime`.
Destroying, resetting, copying, moving or assigning over such a handle
afterwards is safe, including assignment through `Result` and
`std::optional` and assignment of a handle of another runtime; the last
handle frees the destroyed runtime's remaining storage
(`test_snapshot_outlives_runtime`, `test_branch_outlives_runtime`,
`test_operation_outlives_runtime`; `test_runtime_destruction_and_moves` in
`tests/async_sampling_tests.cpp`). Such a handle cannot be used with any
other runtime (`WrongRuntime`).

An `Operation` returned by `advance_async` and a `SampleOperation` returned
by `sample_and_advance_async` report one of these `OperationStatus` values:

| Status | Meaning |
|---|---|
| Pending | Queued; no worker thread has taken it. |
| Running | A worker thread has taken it. Tokens may be applied to private staged state, and a generation may have used draws of a private copy of the stream; nothing is published until the commit. |
| Succeeded | Committed. The branch is at the new boundary and Ready. |
| Failed | Rolled back after an error. The branch, including its sampling stream, is at its prior boundary and Ready. |
| Cancelled | Rolled back after a cancellation. The branch, including its sampling stream, is at its prior boundary and Ready. |

The last three are final. The branch is Ready (or Discarded, see below)
before `status()` reports a final value or `wait()` returns
(`test_ready_when_final` in `tests/async_sampling_tests.cpp`). An empty
handle (default-constructed or moved-from) reports `Failed`.

## Legal transitions

| From | Operation | Result | Test |
|---|---|---|---|
| — | `root_snapshot()` | New valid snapshot: position 0, empty attention history, recurrent state of `recurrent_width` zeros, RNG state `seed`, sampling stream (0, 0, 0), and with `window_tokens` W > 0 a ring of W zero entries (`window_state` empty). Each call gets a new id. | `test_independent_branches_and_keep`, `test_fork_stream_modes` |
| valid snapshot | copy the `Snapshot` | Both handles valid, same id, same immutable state. | `test_independent_branches_and_keep` |
| valid snapshot | `reset()` | Handle becomes empty (`valid()` false, `id()` 0). Other copies are unaffected. Also after the runtime is destroyed. | `test_snapshot_outlives_runtime` |
| valid snapshot | `fork(snapshot)` | New active branch, Ready, at the snapshot's boundary (storage is shared or copied depending on `Config::storage_mode`). Its sampling stream is the snapshot's next Split child, and the snapshot's split index grows by one. The snapshot, including `inspect(snapshot)`, is unchanged. | `test_independent_branches_and_keep`, `test_fork_stream_modes` |
| valid snapshot | `fork(snapshot, options)` | As `fork(snapshot)`, with the stream chosen by `options.stream`: Split as above; Clone copies the snapshot's stream; Seed starts at (`options.seed`, 0, 0). Clone and Seed take no split index. | `test_fork_stream_modes`, `test_keep_restarts_counter` |
| Ready | `advance(branch, tokens)`, n ≥ 1 valid tokens | Ready → Advancing → Ready. Exactly those tokens are applied in order; position grows by n. Returns the new position and `vocabulary_size` logits. Siblings and the source snapshot are unchanged. | `test_independent_branches_and_keep`, `test_full_state_and_logits_match_eager_reference` |
| Ready | `advance(branch, {})` | Ready, state unchanged; returns logits for the current boundary. | `test_supplied_tokens_and_atomic_failures` |
| Ready | `sample_and_advance(branch, config)`, `max_tokens` m ≥ 1 | Ready → Advancing → Ready. Samples up to m tokens, one draw each, and feeds each to the branch; a sampled stop token ends the call and is reported, not fed. Position grows by the number fed, `draws` by the number sampled. Equal, bit for bit, to the loop of `advance(branch, {})`, one sampled token, `advance(branch, {token})`. | `test_call_splitting`, `test_stop_greedy_and_zero` |
| Ready | `sample_and_advance(branch, config)`, `max_tokens` 0 | Ready, state and stream unchanged; returns the current logits. | `test_stop_greedy_and_zero` |
| Ready | `inspect(branch)` | Ready, unchanged; returns a copy of the state. | `test_independent_branches_and_keep` |
| Ready | `discard_or_keep(branch, Keep)` | Kept. Returns a new snapshot (new id) of the current boundary, including the branch's sampling stream, with a split index of its own starting at 0; the handle becomes finalized and the slot is released. | `test_independent_branches_and_keep`, `test_keep_restarts_counter` |
| Kept snapshot | `fork`, then `advance` the child | The child evolves; the kept snapshot is unchanged. | `test_independent_branches_and_keep` |
| Ready | `discard_or_keep(branch, Discard)` | Discarded. Returns an empty `optional`; the handle becomes finalized and the slot is released. | `test_independent_branches_and_keep` |
| Ready | destroy the handle | Discarded; slot released. | `test_raii_releases_unfinalized_branch` |
| active handle | move-construct | Destination owns the branch; source becomes empty. | `test_checked_contexts_and_handles` |
| active destination | move-assign another branch into it | The destination's previous branch becomes Discarded and its slot is released; the source becomes empty. | `test_move_assignment_releases_destination_slot` |
| Advancing | handle destroyed or move-assigned over while an advance is outstanding | Destruction waits only for the branch's short internal lock, not for the advance. The advance runs to its end and reports its result, then the branch becomes Discarded, its slot is released and its storage freed. | `test_dropped_operation_completes` (async), `test_deferred_free_during_blocked_advance` in `tests/storage_tests.cpp` (sync) |
| Ready | `advance_async(branch, tokens)` | Ready → Advancing; returns an `Operation` in Pending. The tokens are copied. | `test_async_matches_sync`, `test_tokens_are_copied_at_submission` |
| Pending / Running | the operation commits | Advancing → Ready at the new boundary; status Succeeded. State, logits and storage accounting equal those of the same `advance` call, bit for bit. | `test_async_matches_sync` |
| Pending / Running | an error while applying tokens (allocation, budget, injected fault) | Advancing → Ready at the prior boundary; live storage back to its pre-call figures; status Failed. | `test_injected_failure_rolls_back`, `test_budget_exhaustion_is_fail_fast` |
| Pending | `cancel()` | Completes at once: Advancing → Ready, unchanged; status Cancelled, even while every worker is busy. | `test_cancel_pending_operation` |
| Running, not committed | `cancel()` | Takes effect at the next check (before any work, then after each token; after each engine chunk for llama.cpp): Advancing → Ready at the prior boundary, live storage back to its pre-call figures; status Cancelled. A retry then gives the same result as an uninterrupted run. | `test_cancel_at_every_lifecycle_point` |
| Running, committed | `cancel()` | No effect; status Succeeded. | `test_cancel_at_every_lifecycle_point` |
| any | `cancel()` again, after completion, on an empty handle, or after the runtime is gone | No effect. | `test_cancel_at_every_lifecycle_point`, `test_runtime_destroyed_with_operations` |
| any | `wait()` | Blocks until final, then returns the result (the error for Failed and Cancelled). Repeatable and callable from several threads; always the same result. | `test_operation_handle_rules` |
| any | destroy or overwrite the `Operation` | The operation is not cancelled: it runs to its end and its result is dropped. | `test_dropped_operation_completes` |
| Pending / Running | destroy the `Runtime`, or move-assign another runtime over it | Pending operations are cancelled; Running ones are cancelled at their next check unless already committed; then the worker threads are joined. Every `Operation` has a final result afterwards and stays usable. | `test_runtime_destroyed_with_operations`, `test_runtime_move_with_operations` |
| Pending / Running | move-construct the `Runtime` | Operations continue under the new runtime object; the moved-from one returns `InvalidHandle` from every call that returns a `Result`, a default-constructed `Config` from `config()`, and all-zero `memory_stats()`. | `test_runtime_move_with_operations`, `test_moved_from_runtime` |
| Ready | `sample_and_advance_async(branch, config)` | Ready → Advancing; returns a `SampleOperation` in Pending. The configuration is copied; changing or destroying the caller's object afterwards has no effect. | `test_async_matches_sync`, `test_config_copied` (async sampling) |
| Pending / Running generation | the generation commits | Advancing → Ready at the new boundary; status Succeeded. Result (tokens, stop token, position, logits), state, sampling stream and storage accounting equal those of the same `sample_and_advance` call, bit for bit. | `test_async_matches_sync` (async sampling); `test_async_generation_matches_sync` in `tests/llama_cpp_tests.cpp` (per-sequence cache) |
| Pending / Running generation | an error while generating (allocation, budget, injected fault, non-finite logits) | Advancing → Ready at the prior boundary, sampling stream unchanged; status Failed. A retry gives the same tokens. | `test_failures_while_generating` |
| Pending generation | `cancel()` | Completes at once: Advancing → Ready, unchanged; status Cancelled, also while an operation of either kind ahead of it is running. | `test_pending_cancel_in_queue`, `test_busy_matrix` |
| Running generation, not committed | `cancel()` | Takes effect at the next check: before the generation starts, then after each sampled token is fed, on both backends. There is no check between a choice and its feed or after a stop token, so the check after the last fed token (or before start) is the last one. Advancing → Ready at the prior boundary: position, state, sampling stream (including `draws`), boundary logits and live storage as before the call; status Cancelled. A retry gives the same tokens. | `test_cancel_at_every_point`; `test_async_generation_cancel` in `tests/llama_cpp_tests.cpp` |
| Running generation, past its last check | `cancel()` | No effect; status Succeeded. | `test_cancel_at_every_point`, `test_late_cancel_is_ignored` |
| any | destroy or overwrite the `SampleOperation` | The generation is not cancelled: it runs to its end and commits; its result is dropped. If the branch handle was destroyed too, the branch is then Discarded and its storage freed. | `test_handle_and_branch_drops` |
| Pending / Running generation | destroy the `Runtime`, or move-assign another runtime over it | As for advances: queued generations are cancelled at once, a running one at its next check (within one token), and the workers are joined; every `SampleOperation` reports Cancelled afterwards unless it had committed. | `test_runtime_destruction_and_moves`; `test_async_generation_runtime_destroyed` in `tests/llama_cpp_tests.cpp` |
| Advancing | `inspect(snapshot)`, `fork(snapshot)`, `root_snapshot()`, `memory_stats()`, and every call on other branches | Unaffected; snapshots, including the one the branch was forked from, keep their state. | `test_siblings_and_snapshots_unaffected` |
| finalized | slot reuse by a later `fork` | Same slot id, higher generation; the old handle still gets `StaleHandle`. | `test_independent_branches_and_keep` |
| finalized at the maximum generation | later `fork` | The slot is retired and never reused; a fresh slot is allocated. | `test_generation_exhaustion_is_not_reused` |

Branches never merge. KEEP does not combine a branch with its parent; it only
publishes that branch's own boundary. Releasing a snapshot never affects branches already forked from it: in
`EagerCopy` mode they hold their own copies, and in `Shared` mode the storage
they still reference stays alive until the last owner is gone.

## Rejected operations

Every rejection below leaves branch and snapshot state unchanged, unless the
row says otherwise. Checks run in the order listed for each operation, so the
first matching row determines the code.

### `advance(branch, tokens)`

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | `test_moved_from_runtime` |
| Branch handle is empty (default or moved-from) | `InvalidHandle` | unchanged | `test_checked_contexts_and_handles` |
| Branch belongs to another runtime | `WrongRuntime` | unchanged | `test_checked_contexts_and_handles` |
| Another call holds the branch, or an asynchronous operation on it is Pending or Running | `Busy` | unchanged; the in-flight call or operation completes normally | `test_busy_is_deterministic`, `require_busy` in `tests/async_tests.cpp`, `test_busy` in `tests/sampler_tests.cpp` |
| Branch was kept or discarded (including after slot reuse) | `StaleHandle` | unchanged | `test_independent_branches_and_keep` |
| Position plus token count would exceed `max_position` | `PositionLimit` | unchanged (checked before any token is applied) | `test_supplied_tokens_and_atomic_failures` |
| A token ID is `>= vocabulary_size` | `InvalidToken` | unchanged (checked before any token is applied) | `test_supplied_tokens_and_atomic_failures` |
| Allocation fails or `Config::max_live_state_bytes` would be exceeded while computing the new state | `ResourceExhausted` | unchanged; branch Ready at its prior boundary; live storage at its pre-call figures; a retry gives the result of an uninterrupted run | `test_advance_failure_is_atomic_after_partial_candidate_update`, `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| Any other exception while computing | `InternalFailure` | unchanged; branch Ready at its prior boundary | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |

The new state is computed on a private copy and published only on success, so
a failed `advance` never exposes partial state. If the handle was destroyed
during a failed `advance`, the branch still becomes Discarded afterwards.

### `advance_async(branch, tokens)`

The checks of `advance` up to and including `InvalidToken` run in the same
order and are returned by `advance_async` itself; no `Operation` is created.
The remaining rows are returned by the call or by `Operation::wait`:

| Condition | Reported by | `ErrorCode` | State after | Test |
|---|---|---|---|---|
| Runtime is moved-from | call | `InvalidHandle` | unchanged | `test_runtime_move_with_operations` |
| Branch handle is empty | call | `InvalidHandle` | unchanged | `test_operation_handle_rules` |
| Branch belongs to another runtime | call | `WrongRuntime` | unchanged | `test_operation_handle_rules` |
| An advance or other call holds the branch | call | `Busy` | unchanged | `require_busy` in `tests/async_tests.cpp` |
| Branch was kept or discarded | call | `StaleHandle` | unchanged | `test_operation_handle_rules` |
| Position limit, invalid token | call | `PositionLimit`, `InvalidToken` | unchanged | `test_operation_handle_rules` |
| The operation cannot be allocated or queued, or a worker thread cannot be allocated | call | `ResourceExhausted` | unchanged | `sweep_async` in `tests/allocation_failure_tests.cpp` |
| No worker thread can be started (the system refuses the thread) | call | `ResourceExhausted` | unchanged | *code only* |
| Allocation fails or the memory budget would be exceeded | `wait` | `ResourceExhausted` | branch Ready at its prior boundary | `test_budget_exhaustion_is_fail_fast`, `test_injected_failure_rolls_back`, `sweep_async` in `tests/allocation_failure_tests.cpp` |
| Cancelled before the commit | `wait` | `Cancelled` | branch Ready at its prior boundary | `test_cancel_at_every_lifecycle_point`, `test_cancel_pending_operation` |
| Runtime destroyed or move-assigned over before the commit | `wait` | `Cancelled` | branch Ready at its prior boundary (no runtime handle can use it any more) | `test_runtime_destroyed_with_operations` |
| Any other exception while computing | `wait` | `InternalFailure` | branch Ready at its prior boundary | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |

Backpressure is fail-fast: no call waits for memory, a budget, or a llama.cpp
state slot. A branch has at most one outstanding operation, so the queue
never holds more operations than there are live branches.

### `sample_and_advance(branch, config)`

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | `test_validation` |
| Branch handle is empty | `InvalidHandle` | unchanged | `test_validation` |
| Branch belongs to another runtime | `WrongRuntime` | unchanged | `test_validation` |
| Another call holds the branch, or an asynchronous operation on it is Pending or Running | `Busy` | unchanged; the other call or operation completes normally | `test_busy` in `tests/sampler_tests.cpp` |
| Branch was kept or discarded | `StaleHandle` | unchanged | `test_validation` |
| `temperature` negative, NaN, infinite, or so small that `1.4426950408889634 / temperature` is not finite | `InvalidArgument` | unchanged | `test_validation` |
| `top_p` NaN or outside (0, 1] | `InvalidArgument` | unchanged | `test_validation` |
| `min_p` NaN or outside [0, 1] (also with temperature 0 or `max_tokens` 0; a bad `top_p` is reported first) | `InvalidArgument` | unchanged | `test_validation`; `test_min_p_rules` in `tests/sampler_kernel_tests.cpp` |
| `vocabulary_size` above 2^23 | `InvalidArgument` | unchanged | `test_validation` |
| `repeat_penalty` NaN or outside [2^-8, 2^8] | `InvalidArgument` | unchanged | `test_runtime_validation`, `test_config_rules` in `tests/sampler_penalty_tests.cpp` |
| `frequency_penalty` NaN or outside [-256, 256] | `InvalidArgument` | unchanged | `test_runtime_validation`, `test_config_rules` in `tests/sampler_penalty_tests.cpp` |
| `presence_penalty` NaN or outside [-256, 256] | `InvalidArgument` | unchanged | `test_runtime_validation`, `test_config_rules` in `tests/sampler_penalty_tests.cpp` |
| `penalty_last_n` above 2^20 (the four penalty rows also with `penalty_last_n` 0, temperature 0 or `max_tokens` 0; a bad `min_p` or vocabulary is reported first, a bad stop token after) | `InvalidArgument` | unchanged | `test_runtime_validation`, `test_config_rules` in `tests/sampler_penalty_tests.cpp` |
| A stop token `>= vocabulary_size` | `InvalidToken` | unchanged | `test_validation` |
| `max_tokens >= 1` on a model-backend state without logits (llama.cpp at position 0) | `InvalidArgument` | unchanged | `test_backend_streams_and_defaults`; `test_generation_stop_tokens_and_zero` in `tests/llama_cpp_tests.cpp` |
| Position plus `max_tokens` would exceed `max_position`, even if a stop token would end the call earlier | `PositionLimit` | unchanged (checked before sampling) | `test_validation` |
| Allocation fails or `Config::max_live_state_bytes` would be exceeded while feeding a token | `ResourceExhausted` | unchanged, including the sampling stream; a retry gives the identical result | `test_failure_atomicity`, `test_budget_failure_mid_generation`, `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| Allocation of the repetition-penalty buffers or history fails | `ResourceExhausted` | unchanged, including the sampling stream; a retry gives the identical result | `test_allocations` in `tests/sampler_penalty_tests.cpp` |
| Logits from a model backend contain NaN or +inf, or no finite value | `InternalFailure` | unchanged, including the sampling stream | `test_backend_generation` |
| Any other exception while computing | `InternalFailure` | unchanged | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |

The configuration rows apply even when `max_tokens` is 0. Tokens chosen
before a failure are not reported. The synchronous call cannot be cancelled.

Token choice with `min_p` (the rule is in
[How a token is chosen](REFERENCE.md#how-a-token-is-chosen)):

| Behaviour | Test |
|---|---|
| Kept set and token equal a brute-force implementation of the rule (full sort, top-k prefix, top-p prefix, then weight >= threshold, selection in ID order) on all three kernel paths (no top-k, top-k up to 4096, larger top-k), with top-p off and on | `min_p_brute_force_cases` in `tests/sampler_differential_tests.cpp` |
| `min_p` 2^-j keeps weight 2^(40-j) and removes 2^(40-j) - 1 (j = 1..32); one ulp above 2^-j keeps the same set, one ulp below keeps 2^(40-j) - 1 | `test_min_p_powers_of_two` |
| `min_p` 1 keeps exactly the tokens of the largest weight, ties included | `test_min_p_one` |
| Top-p's cut is found before min-p removes tokens; the kept total is recomputed after min-p | `test_min_p_order_and_total` |
| Temperature 0 ignores `min_p` | `test_min_p_greedy` |
| `min_p` below 2^-32, and -0, give the result of the 0.4.0 routine | `test_min_p_powers_of_two`; `min_p_below_resolution_cases` in `tests/sampler_differential_tests.cpp`; `test_min_p_generation` in `tests/sampler_tests.cpp` |
| A threshold at or below every kept weight changes nothing | `min_p_metamorphic_cases` in `tests/sampler_differential_tests.cpp` |
| Golden digests with `min_p` on, kernel and `sample_and_advance` | `test_min_p_digest` in `tests/sampler_kernel_tests.cpp`, `test_min_p_generation` in `tests/sampler_tests.cpp` |

The tests named without a file are in `tests/sampler_kernel_tests.cpp`.

Repetition penalties (the rule is in
[How a token is chosen](REFERENCE.md#how-a-token-is-chosen)):

| Behaviour | Test |
|---|---|
| Exact values: 2 / 2 = 1, -1 * 2 = -2, ±0 keep their sign, c = 3 with frequency 0.5 and presence 0.25 subtracts 1.75, negative penalties raise a logit, truncation (not rounding) to multiples of 2^-32, the rounding to float before the subtraction (a case where a fused multiply-add differs), `c * fq + pq` above 2^53, denormal logits, the clamp at ±FLT_MAX | `test_exact_values` |
| -inf, +inf and NaN logits are copied unchanged; a masked (-inf) token is never chosen; NaN logits still fail | `test_exact_values`, `test_non_finite_logits`, `test_backend` |
| The penalties are off for the defaults, `penalty_last_n` 0, and repeat 1 with both other penalties below 2^-32 | `test_active_rule` |
| Generated rule and penalized-sampling cases equal golden digests and an independent literal implementation | `test_kernel_digests` |
| Penalties that are on but change no logit give tokens, logits and states bit-identical to the same generation with them off | `test_neutral_active` |
| A generation equals an oracle that scans the branch's whole history for its last n tokens, applies the rule literally and samples with the frozen 0.4.0 routine; randomized configurations, both storage modes, with and without the sliding window | `test_randomized_oracle` |
| One call of 6 tokens equals 6 calls of 1, the oracle loop and the asynchronous call | `test_call_splitting` |
| The window holds positions q - n + 1 .. q of a branch whose newest token is at q (q - n is out); prompt tokens fed by `advance` count | `test_window_edges`, `test_history_counts` |
| A stop token is not counted | `test_stop_not_counted` |
| A Clone child of a kept branch continues the parent's penalized generation; Split children equal the oracle over their inherited history | `test_forks_see_history` |
| A retry after an injected failure or a cancellation at every token gives the identical generation | `test_retries` |
| Golden digests of `sample_and_advance` with penalties on, including inexact repeat penalties | `test_generation_digest` |
| The default configuration makes no extra allocation; every allocation of an active generation can fail with `ResourceExhausted` and no change | `test_allocations` |
| Through the backend interface the history comes from the backend's state view, read once per active call and never while the penalties are off | `test_backend` |

These tests are in `tests/sampler_penalty_tests.cpp`.

### `sample_and_advance_async(branch, config)`

After the runtime check, the configuration is copied into the operation;
every later check reads that copy. The checks of `sample_and_advance` up to
and including `PositionLimit` then run in the same order and are returned by
the call itself, with the same codes; no `SampleOperation` is created
(`test_submission_errors` compares each row with the synchronous call).

| Condition | Reported by | `ErrorCode` | State after | Test |
|---|---|---|---|---|
| Runtime is moved-from | call | `InvalidHandle` | unchanged | `test_submission_errors` |
| The operation or the copy of the configuration cannot be allocated | call | `ResourceExhausted` | unchanged | `test_config_copy_allocation_failure`; `sweep_sample_async` and `sweep_rejections` in `tests/allocation_failure_tests.cpp` |
| Branch handle is empty | call | `InvalidHandle` | unchanged | `test_submission_errors` |
| Branch belongs to another runtime | call | `WrongRuntime` | unchanged | `test_submission_errors` |
| Another call holds the branch, or an asynchronous advance or generation on it is Pending or Running | call | `Busy` | unchanged | `test_submission_errors`, `require_busy` in `tests/async_sampling_tests.cpp` |
| Branch was kept or discarded | call | `StaleHandle` | unchanged | `test_submission_errors` |
| `temperature`, `top_p`, `min_p`, `vocabulary_size`, `repeat_penalty`, `frequency_penalty`, `presence_penalty` or `penalty_last_n` as for `sample_and_advance` | call | `InvalidArgument` | unchanged | `test_submission_errors`; `test_runtime_validation` in `tests/sampler_penalty_tests.cpp` |
| A stop token `>= vocabulary_size` | call | `InvalidToken` | unchanged | `test_submission_errors` |
| `max_tokens >= 1` on a model-backend state without logits | call | `InvalidArgument` | unchanged | `test_submission_errors` (test backend) |
| Position plus `max_tokens` would exceed `max_position`, even if a stop token would end the generation earlier | call | `PositionLimit` | unchanged | `test_submission_errors` |
| The operation cannot be queued, or a worker thread cannot be allocated | call | `ResourceExhausted` | unchanged; branch Ready | `sweep_sample_async` |
| No worker thread can be started (the system refuses the thread) | call | `ResourceExhausted` | unchanged | *code only* |
| Allocation fails or the memory budget would be exceeded while feeding a token | `wait` | `ResourceExhausted` | unchanged, including the sampling stream; a retry gives the identical result | `test_failures_while_generating`, `sweep_sample_async` |
| Logits from a model backend contain NaN or +inf, or no finite value | `wait` | `InternalFailure` | unchanged, including the sampling stream | `test_failures_while_generating` |
| Cancelled before its last check | `wait` | `Cancelled` | unchanged, including the sampling stream | `test_cancel_at_every_point`, `test_pending_cancel_in_queue` |
| Runtime destroyed or move-assigned over before the commit | `wait` | `Cancelled` | unchanged (no runtime handle can use it any more) | `test_runtime_destruction_and_moves` |
| Any other exception while computing | `wait` | `InternalFailure` | unchanged | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |

A generation occupies its worker thread from its first token to its last.
Operations queued behind it, of either kind, start only when a worker is
free, so with the default single worker they wait for the whole generation
(`test_mixed_queue`); a Pending operation can still be cancelled at once.

### `Operation` and `SampleOperation`

| Call and condition | Result | Test |
|---|---|---|
| `wait()` on an empty handle | `InvalidHandle` | `test_operation_handle_rules`, `test_empty_handles` |
| `wait()` when the result cannot be copied | `ResourceExhausted`; a later `wait()` can succeed | `test_wait_copy_failure` in `tests/allocation_failure_tests.cpp` (`Operation` and `SampleOperation`) |
| `status()` on an empty handle | `Failed` | `test_operation_handle_rules`, `test_empty_handles` |
| `cancel()` on an empty or finished handle | no effect | `test_operation_handle_rules`, `test_runtime_destroyed_with_operations`, `test_empty_handles` |

The two handle types are distinct: neither converts to the other, and code
written for `Operation` in 0.4.0 compiles unchanged
(`tests/api_compatibility.cpp`).

### `discard_or_keep(branch, decision)`

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | `test_moved_from_runtime` |
| `decision` is neither `Keep` nor `Discard` | `InvalidArgument` | unchanged; handle stays valid | `test_invalid_decision_is_atomic` |
| Branch handle is empty | `InvalidHandle` | unchanged | `test_finalize_and_inspect_handle_checks` |
| Branch belongs to another runtime | `WrongRuntime` | unchanged | `test_finalize_and_inspect_handle_checks` |
| Another call holds the branch, or an asynchronous operation on it is Pending or Running | `Busy` | unchanged | `require_busy` and `test_keep_discard_race` in `tests/async_tests.cpp` |
| Branch was already kept or discarded | `StaleHandle` | unchanged | `test_duplicate_finalization_is_rejected` |
| KEEP cannot allocate the snapshot | `ResourceExhausted` | branch stays Ready and valid with the same state; a retry can succeed. One snapshot id is consumed. | `test_keep_failure_is_atomic`, `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| Any other exception during finalization | `InternalFailure` | branch stays Ready | *code only* |

KEEP on a branch that another call holds returns `Busy`; it never guesses a
snapshot boundary. When KEEP races an asynchronous advance from another
thread, the kept snapshot holds either the complete prior boundary or the
complete new one (`test_keep_discard_race`).

### `fork(snapshot)` and `fork(snapshot, options)`

`fork(snapshot)` is `fork(snapshot, ForkOptions{})` and has the same rows,
except the two option rows, which cannot occur for it. A rejected fork takes
no split index.

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | `test_validation` |
| Snapshot is empty | `InvalidHandle` | unchanged | `test_validation` |
| Snapshot belongs to another runtime | `WrongRuntime` | unchanged | `test_checked_contexts_and_handles`, `test_validation` |
| `options.stream` is not Split, Clone or Seed | `InvalidArgument` | unchanged | `test_fork_stream_modes` |
| `options.seed` is nonzero and `options.stream` is not Seed | `InvalidArgument` | unchanged | `test_fork_stream_modes` |
| The snapshot state has no split counter (an internal fault; Split only) | `InternalFailure` | unchanged | *code only* |
| A test hook forces generation 0 | `InvalidArgument` | unchanged; the forced generation is used up | `test_failed_fork_takes_no_index` |
| Branch state or record cannot be allocated or copied, or `max_live_state_bytes` would be exceeded (EagerCopy) | `ResourceExhausted` | no branch created; a forced generation (test hook) stays armed for the next fork | `test_failed_fork_takes_no_index`; `test_generation_hook_survives_failed_fork` in `tests/runtime_tests.cpp` and in `tests/allocation_failure_tests.cpp`; `sweep_public_calls` |
| Registry slot cannot be allocated | `ResourceExhausted` | no branch created and no slot claimed | `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| Any other exception (a model backend) | `InternalFailure` | no branch created | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |

### `inspect`, `root_snapshot` and `Runtime::create`

| Operation and condition | `ErrorCode` | Test |
|---|---|---|
| `inspect(snapshot)` with an empty snapshot | `InvalidHandle` | `test_checked_contexts_and_handles` |
| `inspect(snapshot)` from another runtime | `WrongRuntime` | `test_finalize_and_inspect_handle_checks` |
| `inspect(branch)` with an empty handle | `InvalidHandle` | `test_finalize_and_inspect_handle_checks` |
| `inspect(branch)` from another runtime | `WrongRuntime` | `test_finalize_and_inspect_handle_checks` |
| `inspect(branch)` while another call holds the branch (including a concurrent `inspect`) or an asynchronous operation on it is Pending or Running | `Busy` | `require_busy` in `tests/async_tests.cpp` |
| `inspect(branch)` after KEEP or DISCARD | `StaleHandle` | `test_independent_branches_and_keep` |
| `inspect` cannot allocate the view | `ResourceExhausted` | `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| `inspect` meets any other exception (a model backend) | `InternalFailure` | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |
| `root_snapshot()` on a moved-from runtime | `InvalidHandle` | `test_moved_from_runtime` |
| `root_snapshot()` cannot allocate, or `max_live_state_bytes` would be exceeded | `ResourceExhausted` | `test_oversized_config` and `sweep_public_calls` in `tests/allocation_failure_tests.cpp`; `test_budget_exhaustion_eager_fork_and_keep` in `tests/storage_tests.cpp` |
| `root_snapshot()` meets any other exception (a model backend) | `InternalFailure` | `test_backend_exceptions` in `tests/async_sampling_tests.cpp` (test backend) |
| `Runtime::create` with `vocabulary_size == 0` | `InvalidArgument` | `test_checked_contexts_and_handles` |
| `Runtime::create` with `recurrent_width == 0` or an empty `adapter_id` | `InvalidArgument` | `test_oversized_config` in `tests/allocation_failure_tests.cpp` |
| `Runtime::create` with `recurrent_width` above `PTRDIFF_MAX / 8` or `attention_page_tokens` above `PTRDIFF_MAX / 4` | `InvalidArgument` | `test_oversized_config` in `tests/allocation_failure_tests.cpp` |
| `Runtime::create` with `async_worker_threads == 0` | `InvalidArgument` | `test_operation_handle_rules` |
| `Runtime::create` with `window_tokens` above 2^20 | `InvalidArgument` | `test_storage_config_validation` in `tests/storage_tests.cpp`, `test_oversized_config` |
| `Runtime::create` cannot allocate the runtime | `ResourceExhausted` | `sweep_public_calls` in `tests/allocation_failure_tests.cpp` |
| A model-backend runtime created with a nonzero `window_tokens` (not reachable through `LlamaCppConfig`, which has no window field) | `InvalidArgument` | `test_backend_rejects_window` in `tests/async_sampling_tests.cpp` |

The `Runtime(Config)` constructor throws `std::invalid_argument` for the same
invalid configurations instead of returning an error
(`test_storage_config_validation`, `test_oversized_config`). Inspection
never changes state.

No call that returns a `Result` throws. Every allocation of
`root_snapshot`, `fork`, `advance`, `sample_and_advance`, KEEP, DISCARD,
`inspect`, `advance_async` and `sample_and_advance_async` (submission and
worker) and `Runtime::create` is failed in turn, alone and together with
every later allocation, in both storage modes with and without a window: the
call returns `ResourceExhausted` or its normal result, leaves every branch
and snapshot and the live figures of `memory_stats()` unchanged, and a retry
equals an uninterrupted run. `Operation::wait` is swept the same way
(`test_wait_copy_failure`). A rejected call keeps its error code when an
allocation fails, except that `advance_async` and `sample_and_advance_async`
allocate their operation (and its copy of the tokens or configuration)
before validating and may report `ResourceExhausted` instead; an error
message that cannot be allocated is left empty (`sweep_public_calls`,
`sweep_async`, `sweep_sample_async`, `sweep_rejections` in
`tests/allocation_failure_tests.cpp`).

## Not implemented

The planned lifecycle has more states and operations than the runtime. None
of the following exist, and no code path produces them:

| Planned item | Status |
|---|---|
| Advancing → Cancelling → Discarded | Not implemented as planned. A cancelled advance or generation rolls the branch back to Ready at its prior boundary instead; a cancel never discards a branch. A synchronous `advance` or `sample_and_advance` cannot be cancelled. |
| Advancing → Poisoned on unrecoverable partial failure | Not implemented. No `Poisoned` state or error code exists; every failure leaves the prior boundary. |
| Stopping work already inside the model engine | Not implemented. A cancel is only observed between tokens (reference model, and generations on llama.cpp) or between llama.cpp advance chunks of up to 512 tokens. |
| Keeping a partial generation (stop and commit what was fed) | Not implemented. A cancelled generation keeps nothing. Splitting a generation into calls of a few tokens gives the same tokens as one call and loses at most the current call on cancel. |
| Waiting backpressure policies | Not implemented. Exhausted budgets and slots fail at once with `ResourceExhausted`. |
| Caller-supplied executors, completion callbacks, priorities | Not implemented. Each runtime runs operations first in, first out on its own `Config::async_worker_threads` threads. |
| Sliding window on a model backend | Not implemented. The window exists in the reference model only. |

`ErrorCode` values used by the runtime today are `InvalidArgument`,
`InvalidHandle`, `StaleHandle`, `WrongRuntime`, `Busy`, `InvalidToken`,
`PositionLimit`, `ResourceExhausted`, `InternalFailure` and `Cancelled`.
