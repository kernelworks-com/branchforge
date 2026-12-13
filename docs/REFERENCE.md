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
budget; to let the runtime choose tokens, use
[`sample_and_advance`](#sampling). An empty sequence is valid and returns
logits for the current boundary without changing state.

Snapshots are immutable and copyable. A snapshot covers the toy model's
append-only attention history, recurrent state, optional
[sliding window](#sliding-window), position, `rng_state`, and the
[sampling stream](#sampling-streams-and-fork-modes).

## State storage

`Config::storage_mode` selects how that state is stored. Both modes produce the
same `StateView`, logits, errors, and handle behavior; only storage cost differs.

- `StorageMode::Shared` (default): attention history lives in fixed-size pages of
  `Config::attention_page_tokens` tokens (default 16). Snapshots and branches
  share pages by reference count. Filled slots are never rewritten; a branch
  appends in place only to a page it holds alone, and copies a shared partially
  filled tail page before its first write (copy-on-write). Recurrent state and
  the window ring are shared at `fork` and copied in full on the branch's first
  advance that applies a token, if they are still shared then, so that advance
  pays the copy that `fork` skipped. KEEP hands the branch's storage to the new
  snapshot without copying.
- `StorageMode::EagerCopy`: `fork` and KEEP copy every component, as the
  runtime did before sharing was added. It is kept as the correctness baseline.

`advance` and `sample_and_advance` stage their changes and publish attention,
recurrent, window and scalar state (position, `rng_state`, sampling stream)
together at the new boundary. A failed advance or KEEP publishes nothing
and frees whatever it staged. For failure atomicity, an advance on unshared
recurrent state computes in a temporary working copy, and an advance on an
unshared window ring stages its new entries in a temporary overlay of at most
W entries; neither is counted as live state.

`Runtime::memory_stats()` reports live attention pages, recurrent buffers and
window buffers with their bytes (each physical allocation counted once, pages at full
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
bytes, window buffers included. An operation that would exceed it returns `ResourceExhausted` and leaves
every branch and snapshot at its prior boundary; retained snapshots are never
evicted. In Shared mode `fork`, KEEP, and empty advances allocate no counted
storage, so the budget can only reject `root_snapshot`, non-empty advances and
generations that feed a token;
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
  worker threads. They start on the first asynchronous call. Operations start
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

## Sampling

`Runtime::sample_and_advance(branch, config)` lets the runtime choose tokens
from the branch's logits and feed them to the branch, in one synchronous
call:

```cpp
branchforge::SamplingConfig sampling;
sampling.temperature = 0.8;
sampling.top_k = 40;
sampling.max_tokens = 16;
sampling.stop_tokens = {2};
auto generated = runtime.sample_and_advance(branch.value(), sampling);
// generated.value().tokens: the tokens fed, in order
// generated.value().stop_token: the stop token that ended the call, if any
```

| `SamplingConfig` field | Default | Meaning |
|---|---|---|
| `temperature` | 1.0 | 0 (or -0) is greedy decoding: the largest logit after the repetition penalties, lowest token ID on ties; `top_k`, `top_p` and `min_p` are then ignored (but still validated), while the repetition penalties still apply. Otherwise it must be positive and finite, and `1.4426950408889634 / temperature` must be finite. |
| `top_k` | 0 | Keep only the k most likely tokens; 0 turns top-k off. |
| `top_p` | 1.0 | Keep the smallest set of most likely tokens whose weight reaches this fraction of the total; must be in (0, 1], and 1 turns top-p off. |
| `max_tokens` | 1 | Most tokens one call feeds. 0 is legal: nothing is drawn and the current logits are returned. |
| `stop_tokens` | empty | A sampled token in this list ends the call. It is reported in `SampleResult::stop_token` and not fed. |
| `min_p` | 0.0 | After top-k and top-p, keep only the tokens whose weight is at least this fraction of the largest weight; must be in [0, 1], and 0 (or -0) turns min-p off. Values below 2^-32 also turn it off (see [How a token is chosen](#how-a-token-is-chosen)). 1 keeps only the tokens whose weight equals the largest. |
| `repeat_penalty` | 1.0 | For every token that occurs in the penalty window, divide a positive logit by this value and multiply a zero or negative one by it, once however often the token occurs. Must be in [2^-8, 2^8]; values below 1 favour repeated tokens. |
| `frequency_penalty` | 0.0 | Subtract this value times the token's number of occurrences in the window. Must be in [-256, 256]; negative values favour repeated tokens. |
| `presence_penalty` | 0.0 | Subtract this value once from every token that occurs in the window. Must be in [-256, 256]; negative values favour repeated tokens. |
| `penalty_last_n` | 64 | The window: the branch's last `penalty_last_n` tokens. At most 2^20; 0 turns the three penalties off. |

The repetition penalties are off, and cost nothing, when `penalty_last_n` is
0 or when `repeat_penalty` is 1 and `frequency_penalty` and
`presence_penalty` are both below 2^-32 in magnitude; the defaults are off.
The window holds the last `penalty_last_n` tokens of the branch: its history
before the call (prompt tokens fed by `advance` count exactly like sampled
ones, and a forked branch inherits the history of its snapshot) followed by
the tokens this call has fed so far. A stop token is not fed and so never
counted. The exact rule is in [How a token is chosen](#how-a-token-is-chosen).

`SampleResult` holds the branch `position` after the call, the fed `tokens`,
the optional `stop_token`, and the `logits` at that position (the values
`advance(branch, {})` would return there).

Rules:

- **One draw per sampled token.** Every sampled token uses exactly one random
  value from the branch's [sampling stream](#sampling-streams-and-fork-modes),
  including a greedy choice and a stop token. `advance` never draws.
- **Equal to the one-token loop.** A call gives the same tokens, state, stream
  and logits as a loop of `advance(branch, {})`, choosing one token from the
  returned logits with the next draw, and `advance(branch, {token})`. So a
  generation does not depend on how it is split into calls: one call with
  `max_tokens` 16 equals 16 calls with `max_tokens` 1. The tests check this
  bit for bit on the reference model in both storage modes, with and without
  a window, and on the llama.cpp backend with per-sequence caches. With
  repetition penalties the loop applies them to the returned logits over
  the branch's history, and the same holds (checked on the reference model,
  on a test backend, and on the llama.cpp backend with per-sequence caches
  on the generated test model).
- **All or nothing.** On any error the branch's position, state, sampling
  stream and the live `memory_stats()` figures are unchanged, and repeating
  the call gives the identical result. Tokens chosen before the failure are
  not reported.
- **Busy while it runs.** While the call runs, other calls on the branch
  return `Busy`, as for `advance`. The synchronous call cannot be cancelled;
  use `sample_and_advance_async` (below) for a generation that can be.
- **Position limit.** `position + max_tokens` must not exceed
  `Config::max_position`. This is checked before sampling, so a call that a
  stop token would end early is still rejected.

Errors, in the order they are checked:

| Condition | `ErrorCode` |
|---|---|
| Runtime moved-from, or branch handle empty | `InvalidHandle` |
| Branch belongs to another runtime | `WrongRuntime` |
| Another call, or an `advance_async` or `sample_and_advance_async` operation, holds the branch | `Busy` |
| Branch was kept or discarded | `StaleHandle` |
| Temperature negative, NaN, infinite, or so small that `1.4426950408889634 / temperature` is not finite | `InvalidArgument` |
| `top_p` NaN or outside (0, 1] | `InvalidArgument` |
| `min_p` NaN or outside [0, 1] | `InvalidArgument` |
| `Config::vocabulary_size` above 2^23 | `InvalidArgument` |
| `repeat_penalty` NaN or outside [2^-8, 2^8] | `InvalidArgument` |
| `frequency_penalty` NaN or outside [-256, 256] | `InvalidArgument` |
| `presence_penalty` NaN or outside [-256, 256] | `InvalidArgument` |
| `penalty_last_n` above 2^20 | `InvalidArgument` |
| A stop token `>= vocabulary_size` | `InvalidToken` |
| `max_tokens >= 1` on a backend state with no logits (a llama.cpp branch at position 0) | `InvalidArgument` |
| `position + max_tokens > max_position` | `PositionLimit` |
| Allocation fails or `max_live_state_bytes` would be exceeded | `ResourceExhausted` |
| Logits contain NaN or +inf, have no finite value, or have the wrong length | `InternalFailure` |

The configuration checks run even when `max_tokens` is 0, and the penalty
checks also when `penalty_last_n` is 0 and under greedy decoding. The reference
model's logits are always finite, so the last row can only come from a model
backend.

### Asynchronous generation

`Runtime::sample_and_advance_async(branch, config)` submits the same
generation to the runtime's worker threads and returns a
`Result<SampleOperation>` at once. `SampleOperation` has the surface of
`Operation`, with `wait()` returning the `SampleResult`:

```cpp
branchforge::SamplingConfig sampling;
sampling.max_tokens = 256;
sampling.stop_tokens = {2};
auto submitted = runtime.sample_and_advance_async(branch.value(), sampling);
if (submitted) {
  branchforge::SampleOperation& generation = submitted.value();
  // generation.status(): Pending, Running, Succeeded, Failed or Cancelled
  // generation.cancel(): request cancellation; the branch keeps nothing
  auto result = generation.wait();  // Result<SampleResult>
}
```

- The configuration is copied inside the call; `sampling` may change or go
  away afterwards. If the copy cannot be allocated, the call returns
  `ResourceExhausted`. Every check of the table above up to `PositionLimit`
  is made at submission, on the copy, and returned by the call; errors while
  generating (`ResourceExhausted`, `InternalFailure`, `Cancelled`) by
  `wait()`.
- Success gives exactly the result, state, sampling stream and storage
  accounting of the synchronous call.
- Cancellation is checked before the generation starts and after each
  sampled token is fed, on the reference model and on llama.cpp. There is no
  check after a stop token: a cancel that arrives after the check that
  follows the last fed token is ignored, and the generation succeeds. A
  cancelled or failed generation leaves the branch's position, state,
  sampling stream (including `draws`) and the live `memory_stats()` figures
  unchanged, so retrying it samples the same tokens. There is no way to stop
  a generation and keep the tokens fed so far; to bound what a cancel loses,
  submit a long generation as several calls with a smaller `max_tokens`,
  which gives the same tokens (see "Equal to the one-token loop").
- Until the operation is final, every other call on the branch, synchronous
  or asynchronous, advance or generation, KEEP, DISCARD and
  `inspect(branch)`, returns `Busy`.
- Dropping the `SampleOperation` does not cancel the generation; it runs to
  its end and commits. Dropping the `Branch` lets it finish, then discards
  the branch. Destroying or move-assigning over the `Runtime` cancels it, as
  for advances.
- A generation occupies a worker thread from its first token to its last.
  With the default single worker, operations queued behind a long generation
  wait for it; raise `Config::async_worker_threads` or cancel to avoid that.
  On llama.cpp, which always has one worker, see
  [the llama.cpp page](LLAMA_CPP.md#generation) for the engine lock that a
  generation holds.

### How a token is chosen

The selection is a fixed integer approximation of softmax sampling, designed
so that the same logits and the same random value give the same token on any
platform; the evidence is below.
It is implemented in [`src/sampler.cpp`](../src/sampler.cpp):

1. The random value of draw `i` of stream `(seed, stream_id)` is a
   Philox4x32-10 block keyed by `seed`, with `i` and `stream_id` in the
   counter.
2. Repetition penalties, when they are on (see the `SamplingConfig` table),
   apply to a copy of the logits. Let `c` be the number of occurrences of a
   token among the last `penalty_last_n` tokens of the branch, `rp` the
   `repeat_penalty`, and `fq = trunc(frequency_penalty * 2^32)` and
   `pq = trunc(presence_penalty * 2^32)` as 64-bit integers (an exact
   scaling, then truncation toward zero). Every token with `c > 0` whose
   logit `l` is finite becomes `out`, each step correctly rounded:

   ```text
   x   = double(l)
   x   = (x <= 0) ? x * rp : x / rp
   y   = float(clamp(x, -FLT_MAX, FLT_MAX))
   z   = double(y) - double(c * fq + pq) * 2^-32
   out = float(clamp(z, -FLT_MAX, FLT_MAX))
   ```

   `c * fq + pq` is exact integer arithmetic (at most about 2^61 in
   magnitude) and the scaling by 2^-32 is exact. So the repeat penalty
   applies once per token whatever its count, the presence penalty once,
   and the frequency penalty `c` times. The rounding of `y` to float before
   the subtraction is part of the rule: a fused multiply-add of
   `x * rp - penalty` could round differently, and the narrowing keeps
   compilers that contract floating-point expressions from changing a
   result. Logits of tokens with `c = 0`, and -inf, +inf and NaN logits,
   are copied unchanged, so a NaN or +inf still fails in step 3 and a token
   masked with -inf stays masked. Penalties apply under greedy decoding too.
3. NaN or +inf in the logits is an error; -inf logits have weight zero.
4. With temperature 0 the largest logit wins, lowest ID on ties.
5. Otherwise each token's weight is an integer approximation of
   `2^40 * exp((logit - max_logit) / temperature)`, computed from fixed
   tables with integer arithmetic. A token whose exact weight would be below
   2^-40 of the largest gets weight zero and is never chosen.
6. Tokens are ranked by logit (descending, -0 equal to +0), then by ID
   (ascending). Top-k keeps the first k of that ranking. Top-p then keeps the
   shortest prefix of the remaining ranking whose weight sum reaches
   `ceil(total * floor(top_p * 2^32) / 2^32)`, and always at least one token.
   `total` is the weight sum of the tokens top-k kept.
7. Min-p then keeps, of the tokens top-p kept, those whose weight is at least
   `floor(min_p * 2^32) * 2^8`. The largest weight is exactly 2^40, so this is
   `min_p` times the largest weight, rounded down to a multiple of 2^8. A
   `min_p` below 2^-32 gives 0, which keeps every token, the same as
   `min_p` 0; the token with the largest weight is always kept. Top-p's cut
   is found before min-p removes anything, so min-p never changes which
   tokens top-p keeps, only removes some of them.
8. The chosen token is the first kept token, in ascending ID order, whose
   running weight sum exceeds `floor(r * total / 2^64)`, where `r` is the
   64-bit random value and `total` the weight sum of the tokens kept by the
   last step.

The steps run in the order repetition penalties, temperature, top-k, top-p,
min-p, and every choice uses exactly one draw whichever are on.

The repetition penalties have the same definition as llama.cpp's
`penalties` sampler: the repeat penalty once per token (divide a positive
logit, multiply a negative one), the frequency penalty times the count and
the presence penalty once, over a window of the last n tokens; here that
window is the branch's history, prompt tokens included. Results are not
bit-identical with llama.cpp, which computes in float with its own order of
operations and keeps its window as its own record of the tokens passed to
it. Hugging Face transformers' `repetition_penalty` applies the same
divide-or-multiply rule to every token that occurs anywhere in the sequence,
with no window. OpenAI-style penalties that count only the generated tokens,
not the prompt, are not offered: every token in the window counts, however
it was fed.

Min-p is applied after
temperature, as Hugging Face transformers does, so the temperature changes
which tokens it keeps; llama.cpp's default sampler order applies min-p
before temperature, so the same `min_p` can keep a different set there at
temperatures other than 1. In both of those, as here, min-p runs after top-k
and top-p.

Stop tokens take part in the selection like any other token. The vocabulary
is limited to 2^23 tokens so that the weight sums fit in 64 bits. The
results assume the default floating-point environment (round to nearest, no
flush-to-zero or denormals-are-zero mode); `src/sampler.cpp` refuses to
compile with `-ffast-math`.

Evidence: the kernel's hard-coded constants and the
sampler's golden stream IDs and token sequences on the reference model pass
on four CI jobs: Ubuntu 24.04 GCC 13 x86-64 Release, Ubuntu 24.04 Clang 18
Debug with address and undefined-behavior sanitizers, macOS 15 arm64 Apple
Clang Release, and Ubuntu 24.04 arm64 GCC 13 Release. Other compilers and
platforms have not been tried. This covers the token choice only. The
project has not compared llama.cpp logits between platforms or builds and
makes no promise that they match, so on that backend sampled tokens are only
claimed reproducible for the same build, machine, thread count and call
schedule.

Top-p does not sort the candidates: it sums their weights in a 4096-bucket
histogram of the ranking and sorts only the few tokens left after refining
the bucket that holds the cut. Top-k up to 4096 keeps a bounded heap. These
change only the speed: the kept set and the chosen token follow the rules
above exactly, as in 0.4.0. With `min_p` off (0, or below 2^-32) and the
repetition penalties off every result equals 0.4.0's; the tests check this
against a frozen copy of the 0.4.0 routine. One `sample_and_advance` call reuses its working
memory for every token: at most 12 bytes per vocabulary entry plus 96 KiB,
about 1.6 MiB at 131,072 tokens. Measured costs per sampled token are in
[the benchmark page](BENCHMARKS.md#sampling-kernel-timing).

The repetition penalties cost nothing while they are off. While they are
on, a call with `max_tokens` of at least 1 reads the branch's history once
before its first token (on the reference model only the last
`penalty_last_n` tokens; on a model backend through its state view, which
for llama.cpp copies the whole token history), allocates 8 bytes per
vocabulary entry (counts and a penalized copy of the logits) plus up to 8
bytes per window entry, and copies every sampled token's logits once. Their speed
has not been measured.

## Sampling streams and fork modes

Every snapshot and branch carries a `SamplingStream` (`seed`, `stream_id`,
`draws`), reported as `StateView::sampling`. Draw `i` of a stream depends
only on `(seed, stream_id, i)`, so a branch's samples depend only on its
stream and its logits, not on timing, threads or other branches. A root
snapshot has the stream (0, 0, 0). `advance` leaves the stream unchanged;
each sampled token adds one to `draws`. KEEP stores the branch's stream in
the snapshot unchanged.

`fork(snapshot, ForkOptions)` chooses the new branch's stream;
`fork(snapshot)` is the same as `fork(snapshot, ForkOptions{})`:

| `ForkOptions::stream` | Branch stream |
|---|---|
| `StreamMode::Split` (default) | A child stream of its own, `(seed, child_id, 0)` with the snapshot's seed, where `child_id` is derived with Philox from the snapshot's `stream_id`, its `draws` and the split index k. |
| `StreamMode::Clone` | The snapshot's stream itself, so the branch repeats the continuation of the branch the snapshot was kept from. |
| `StreamMode::Seed` | `(ForkOptions::seed, 0, 0)`. Seed 0 gives the same stream as a root snapshot. |

`ForkOptions::seed` must be 0 unless the mode is `Seed`; a nonzero seed with
another mode, or a mode value outside the enumeration, returns
`InvalidArgument`.

The split index k counts the earlier successful Split forks of the same
snapshot. Copies of a `Snapshot` handle share one counter, and all root
snapshots of a runtime share one. A snapshot made by KEEP starts its own
counter at 0; because the Split derivation includes the stream's `draws`, its
children still differ from those of the snapshot it descends from. Clone and
Seed forks and failed forks take no index. Forking the same snapshot again
therefore gives a new stream, and repeating the same sequence of forks in a
new runtime gives the same streams. When several threads fork one snapshot
with Split at the same time, they receive the indices in an unspecified
order. The counter is not part of the boundary: it is not in `StateView`,
and forking never changes `inspect(snapshot)`.

Child stream IDs are 64-bit Philox outputs, not a counter, so two different
children are not guaranteed to get different IDs; in every test they did.

`StateView::rng_state` is something else: mixing state of the reference
model that changes with every token, feeds the logits, and is copied
unchanged by every fork. It is not the sampler's stream and is never used to
draw tokens. The llama.cpp backend reports it as 0.

## Sliding window

`Config::window_tokens` (W) adds a sliding-window component to the reference
model. The default 0 turns it off. The maximum is 2^20 (1048576); a larger
value is rejected with `InvalidArgument` by `Runtime::create`, and the
`Runtime(Config)` constructor throws `std::invalid_argument`.

- With W > 0 each token at position p writes one 64-bit entry into slot
  `p mod W` of a ring of W entries. The entry depends on the token, its
  position and the recurrent state before it, so the window cannot be
  rebuilt from the token history alone.
- A convolution over the newest `min(p + 1, W)` entries, weighted by
  recency so that their order matters, feeds both the recurrent update and
  the logits. Its cost grows with W for every token and every logits
  computation; the [CPU benchmark](BENCHMARKS.md#sliding-window-cases)
  measures it on the toy backend.
- `StateView::window_state` lists the newest `min(position, W)` entries,
  oldest first. It is empty when the window is off and on a model backend.

Storage is one ring of `W * 8` bytes per distinct state:

- `root_snapshot()` allocates a zeroed ring.
- `StorageMode::Shared`: `fork` shares the ring. The branch's first advance
  that applies a token copies the whole ring if it is still shared, counted
  in `mutation_copied_bytes`; a ring the branch holds alone is updated at
  commit from the staging overlay, without a copy. Empty advances,
  `max_tokens` 0 and a generation that stops at its first choice copy
  nothing. KEEP hands the ring to the snapshot.
- `StorageMode::EagerCopy`: `fork` copies the ring (`fork_copied_bytes`) and
  KEEP copies it (`keep_copied_bytes`).

`MemoryStats::live_window_buffers` and `live_window_bytes` count the live
rings, each at `W * 8` bytes. Window bytes also count toward
`max_live_state_bytes`, `shared_bytes`, the three copied-byte counters and
the allocation and free counters, like recurrent buffers. The staging
overlay is transient and not counted.

With W = 0 nothing is allocated, and states, logits and memory figures are
those of 0.3.0: `branchforge_golden_tests` compares them with digests
recorded from 0.3.0.

The window exists in the reference model only. A llama.cpp runtime has no
window setting, its `Config::window_tokens` is 0 and `window_state` is
empty; [the llama.cpp page](LLAMA_CPP.md#sliding-window) explains why.

## llama.cpp backend

An optional, experimental backend runs the same API on llama.cpp:
`create_llama_cpp_runtime(LlamaCppConfig)` in `branchforge/llama_cpp.hpp`
returns a `Runtime` whose snapshots and branches hold llama.cpp sequence
state. It is built only with `-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON`, is CPU only,
and is installed as the optional `llama_cpp` package component of such a
build. Its numerical contract, capacity limits, extra
`ResourceExhausted` cases and what it delegates to the engine are described in
[the llama.cpp backend page](LLAMA_CPP.md).

## Scope and limitations

A branch accepts one advance or generation at a time and reports `Busy` to
any other call while one is outstanding; a discard during an advance returns
`Busy`. A synchronous `advance` or `sample_and_advance` cannot be cancelled,
and cancellation never interrupts work inside one llama.cpp chunk or token
decode. A cancelled generation keeps none of its tokens. There are no device
leases, waiting backpressure, or device memory yet. Further sampling
methods (repetition penalties that count only generated tokens, for example),
a sliding window on the llama.cpp backend, finer-grained recurrent deltas,
checkpoint/replay, eviction policies, real-model benchmarks, release bundles
with the llama.cpp adapter, and GPU backends remain future work.

Concurrent use is tested by running calls from several threads. CI runs the
reference-model tests under ThreadSanitizer on Ubuntu 24.04 with Clang 18,
each up to three times; that job is a required check on `main` (see
[CI details](../.github/CI.md)). That job skips the allocation-failure
sweeps and the other checks that need the test allocation tracker, which
does not work under ThreadSanitizer; they run in the other CI jobs. Local
ThreadSanitizer runs on macOS do not
report races inside `memmove` or `memcpy`, which the state copies use, so
they cover less than the Linux job. The llama.cpp tests have had
ThreadSanitizer only locally, a few times, on one Apple M2 Pro, with no
reports.

Model and adapter compatibility is represented by each runtime's context
ownership; snapshots cannot be used with another runtime. External application
side effects are outside the runtime's state boundary. The public `TestHooks`
type exists for deterministic semantic tests of Busy, failure atomicity and
cancellation (it can pause an asynchronous advance or generation before it
starts, after a given token count, or after its commit); it is not a scheduler or fault model
for production backends.

## Related work

Prefix caching and recurrent-state management already exist in serving systems.
[SGLang's unified cache](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/unified_cache/components/README.md)
includes multiple attention/state types and copy-on-write behavior.

Branchforge's research question is whether explicit branch operations can provide
useful semantics and measurable efficiency for a supported workload. The API
names alone are not a claim of novelty.
