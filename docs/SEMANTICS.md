# Branch and snapshot semantics

This page states what the synchronous CPU reference runtime does today, as
implemented in [`src/branchforge.cpp`](../src/branchforge.cpp). Every row names
the test in [`tests/runtime_tests.cpp`](../tests/runtime_tests.cpp) that
demonstrates it. Rows marked *code only* follow from the implementation but no
test exercises them yet. Ownership and API notes are in the
[technical reference](REFERENCE.md).

A runtime created by the optional llama.cpp backend follows the same states,
transitions and checks, tested in `tests/llama_cpp_tests.cpp`. It adds
`ResourceExhausted` cases (`fork` and `root_snapshot` when every state slot
is in use, `advance` when the unified cache is full) and reports position and
token history only; see [the llama.cpp backend page](LLAMA_CPP.md).

## States

A branch's runtime-side record is in exactly one state:

| State | Meaning |
|---|---|
| Ready | At a completed token boundary; may be advanced, inspected, kept or discarded. |
| Advancing | An `advance` call holds the branch. Internal only: other calls see `Busy`. |
| Kept | Finalized by KEEP. Its state was published as a snapshot and the branch storage cleared. |
| Discarded | Finalized by DISCARD, by destroying the handle, or by move-assigning over it. |

A `Branch` handle object is *active* (`valid()` is true), *finalized* (it
still refers to a Kept or Discarded record; `valid()` is false), or *empty*
(default-constructed or moved-from). Each live branch occupies a registry slot
with a generation number. Finalizing a branch releases its slot; a later `fork`
may reuse the slot with a higher generation, so the old handle stays stale.

A `Snapshot` is *valid* or *empty* (default-constructed or after `reset()`).
A valid snapshot is immutable. Copies share the same immutable state and id.

## Legal transitions

| From | Operation | Result | Test |
|---|---|---|---|
| — | `root_snapshot()` | New valid snapshot: position 0, empty attention history, recurrent state of `recurrent_width` zeros, RNG state `seed`. Each call gets a new id. | `test_independent_branches_and_keep` |
| valid snapshot | copy the `Snapshot` | Both handles valid, same id, same immutable state. | `test_independent_branches_and_keep` |
| valid snapshot | `reset()` | Handle becomes empty (`valid()` false, `id()` 0). Other copies are unaffected. | *code only* |
| valid snapshot | `fork(snapshot)` | New active branch, Ready, at the snapshot's boundary (storage is shared or copied depending on `Config::storage_mode`). The snapshot is unchanged. | `test_independent_branches_and_keep` |
| Ready | `advance(branch, tokens)`, n ≥ 1 valid tokens | Ready → Advancing → Ready. Exactly those tokens are applied in order; position grows by n. Returns the new position and `vocabulary_size` logits. Siblings and the source snapshot are unchanged. | `test_independent_branches_and_keep`, `test_full_state_and_logits_match_eager_reference` |
| Ready | `advance(branch, {})` | Ready, state unchanged; returns logits for the current boundary. | `test_supplied_tokens_and_atomic_failures` |
| Ready | `inspect(branch)` | Ready, unchanged; returns a copy of the state. | `test_independent_branches_and_keep` |
| Ready | `discard_or_keep(branch, Keep)` | Kept. Returns a new snapshot (new id) of the current boundary; the handle becomes finalized and the slot is released. | `test_independent_branches_and_keep` |
| Kept snapshot | `fork`, then `advance` the child | The child evolves; the kept snapshot is unchanged. | `test_independent_branches_and_keep` |
| Ready | `discard_or_keep(branch, Discard)` | Discarded. Returns an empty `optional`; the handle becomes finalized and the slot is released. | `test_independent_branches_and_keep` |
| Ready | destroy the handle | Discarded; slot released. | `test_raii_releases_unfinalized_branch` |
| active handle | move-construct | Destination owns the branch; source becomes empty. | `test_checked_contexts_and_handles` |
| active destination | move-assign another branch into it | The destination's previous branch becomes Discarded and its slot is released; the source becomes empty. | `test_move_assignment_releases_destination_slot` |
| Advancing | handle destroyed or move-assigned over while an `advance` runs on another thread | Destruction does not block. The in-flight `advance` completes and returns its result, then the branch becomes Discarded and its slot is released. Not specified as a supported pattern until asynchronous operations exist. | *code only* |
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
| Runtime is moved-from | `InvalidHandle` | unchanged | *code only* |
| Branch handle is empty (default or moved-from) | `InvalidHandle` | unchanged | `test_checked_contexts_and_handles` |
| Branch belongs to another runtime | `WrongRuntime` | unchanged | `test_checked_contexts_and_handles` |
| Another call holds the branch | `Busy` | unchanged; the in-flight call completes normally | `test_busy_is_deterministic` |
| Branch was kept or discarded (including after slot reuse) | `StaleHandle` | unchanged | `test_independent_branches_and_keep` |
| Position plus token count would exceed `max_position` | `PositionLimit` | unchanged (checked before any token is applied) | `test_supplied_tokens_and_atomic_failures` |
| A token ID is `>= vocabulary_size` | `InvalidToken` | unchanged (checked before any token is applied) | `test_supplied_tokens_and_atomic_failures` |
| Allocation fails or `Config::max_live_state_bytes` would be exceeded while computing the new state | `ResourceExhausted` | unchanged; branch Ready at its prior boundary | `test_advance_failure_is_atomic_after_partial_candidate_update` |
| Any other exception while computing | `InternalFailure` | unchanged; branch Ready at its prior boundary | *code only* |

The new state is computed on a private copy and published only on success, so
a failed `advance` never exposes partial state. If the handle was destroyed
during a failed `advance`, the branch still becomes Discarded afterwards.

### `discard_or_keep(branch, decision)`

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | *code only* |
| `decision` is neither `Keep` nor `Discard` | `InvalidArgument` | unchanged; handle stays valid | `test_invalid_decision_is_atomic` |
| Branch handle is empty | `InvalidHandle` | unchanged | *code only* |
| Branch belongs to another runtime | `WrongRuntime` | unchanged | *code only* |
| Another call holds the branch | `Busy` | unchanged | *code only* |
| Branch was already kept or discarded | `StaleHandle` | unchanged | `test_duplicate_finalization_is_rejected` |
| KEEP cannot allocate the snapshot | `ResourceExhausted` | branch stays Ready and valid with the same state; a retry can succeed. One snapshot id is consumed. | `test_keep_failure_is_atomic` |
| Any other exception during finalization | `InternalFailure` | branch stays Ready | *code only* |

KEEP on a branch that another call holds returns `Busy`; it never guesses a
snapshot boundary.

### `fork(snapshot)`

| Condition | `ErrorCode` | State after | Test |
|---|---|---|---|
| Runtime is moved-from | `InvalidHandle` | unchanged | *code only* |
| Snapshot is empty | `InvalidHandle` | unchanged | *code only* |
| Snapshot belongs to another runtime | `WrongRuntime` | unchanged | `test_checked_contexts_and_handles` |
| A test hook forces generation 0 | `InvalidArgument` | unchanged | *code only* |
| Registry slot or branch state cannot be allocated | `ResourceExhausted` | no branch created; a claimed slot is returned | *code only* |

### `inspect`, `root_snapshot` and `Runtime::create`

| Operation and condition | `ErrorCode` | Test |
|---|---|---|
| `inspect(snapshot)` with an empty snapshot | `InvalidHandle` | `test_checked_contexts_and_handles` |
| `inspect(snapshot)` from another runtime | `WrongRuntime` | *code only* |
| `inspect(branch)` with an empty handle | `InvalidHandle` | *code only* |
| `inspect(branch)` from another runtime | `WrongRuntime` | *code only* |
| `inspect(branch)` while another call holds the branch (including a concurrent `inspect`) | `Busy` | *code only* |
| `inspect(branch)` after KEEP or DISCARD | `StaleHandle` | `test_independent_branches_and_keep` |
| `root_snapshot()` on a moved-from runtime | `InvalidHandle` | *code only* |
| `root_snapshot()` cannot allocate | `ResourceExhausted` | *code only* |
| `Runtime::create` with `vocabulary_size == 0` | `InvalidArgument` | `test_checked_contexts_and_handles` |
| `Runtime::create` with `recurrent_width == 0` or an empty `adapter_id` | `InvalidArgument` | *code only* |

The `Runtime(Config)` constructor throws `std::invalid_argument` for the same
invalid configurations instead of returning an error (*code only*). Inspection
never changes state.

## Not implemented

The planned lifecycle has more states and operations than the synchronous
runtime. None of the following exist, and no code path produces them:

| Planned item | Status |
|---|---|
| Advancing → Cancelling → Discarded | Not implemented. There is no cancel operation; an `advance` always runs to completion or fails atomically. |
| Advancing → Poisoned on unrecoverable partial failure | Not implemented. No `Poisoned` state or error code exists; every failure leaves the prior boundary. |
| Asynchronous operations (operation handles with wait, status, cancel) | Not implemented. All calls are synchronous. |
| Operation leases, deferred physical reclamation, memory backpressure | Not implemented. Finalization clears branch storage immediately. |
| Sampler API (`sample_and_advance`) | Not implemented. `advance` only consumes supplied token IDs. |
| RNG stream splitting for new branches | Not implemented. `fork` copies the RNG state verbatim, so sibling branches start with identical RNG state (see `test_full_state_and_logits_match_eager_reference`). |

`ErrorCode` values used by the runtime today are `InvalidArgument`,
`InvalidHandle`, `StaleHandle`, `WrongRuntime`, `Busy`, `InvalidToken`,
`PositionLimit`, `ResourceExhausted` and `InternalFailure`.
