#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace branchforge {

using TokenId = std::uint32_t;

struct RuntimeContext;

namespace detail {
struct RuntimeFactory;
struct OperationRunner;
struct OperationState;
}  // namespace detail

enum class ErrorCode {
  InvalidArgument,
  InvalidHandle,
  StaleHandle,
  WrongRuntime,
  Busy,
  InvalidToken,
  PositionLimit,
  ResourceExhausted,
  InternalFailure,
  // An asynchronous advance or generation was cancelled before it committed.
  // The branch, including its sampling stream, is unchanged.
  Cancelled,
};

struct Error {
  ErrorCode code;
  std::string message;
};

const char* to_string(ErrorCode code) noexcept;

// A small C++20 result type used by all operations that can reject a request.
template <typename T>
class Result {
 public:
  Result(const T& value) : value_(value) {}
  Result(T&& value) : value_(std::move(value)) {}
  Result(const Error& error) : value_(error) {}
  Result(Error&& error) : value_(std::move(error)) {}

  [[nodiscard]] bool has_value() const noexcept {
    return std::holds_alternative<T>(value_);
  }

  explicit operator bool() const noexcept { return has_value(); }

  T& value() &;
  const T& value() const&;
  T&& value() &&;
  const Error& error() const;

 private:
  std::variant<T, Error> value_;
};

template <typename T>
T& Result<T>::value() & {
  return std::get<T>(value_);
}

template <typename T>
const T& Result<T>::value() const& {
  return std::get<T>(value_);
}

template <typename T>
T&& Result<T>::value() && {
  return std::get<T>(std::move(value_));
}

template <typename T>
const Error& Result<T>::error() const {
  return std::get<Error>(value_);
}

enum class BranchDecision { Keep, Discard };

// How branch state is stored. EagerCopy gives every snapshot and branch its own
// copy of every component and is the correctness baseline. Shared lets
// snapshots and branches share immutable attention pages and recurrent state,
// copying only when a branch first mutates shared data. Both modes expose the
// same StateView, logits, errors, and handle behavior; only the storage cost
// reported by Runtime::memory_stats() differs.
enum class StorageMode { EagerCopy, Shared };

struct Config {
  // The reference model consumes token IDs in [0, vocabulary_size).
  std::uint32_t vocabulary_size = 32;
  // Number of 64-bit recurrent values; at least 1 and at most
  // PTRDIFF_MAX / 8.
  std::size_t recurrent_width = 4;
  std::uint64_t max_position = 1'000'000;
  std::uint64_t model_revision = 1;
  std::string adapter_id = "base";
  std::uint64_t seed = 0x6a09e667f3bcc909ULL;
  // Optional deterministic controls for semantic tests. Production callers
  // should leave this empty; the controls do not change model semantics.
  std::shared_ptr<class TestHooks> test_hooks;
  StorageMode storage_mode = StorageMode::Shared;
  // Attention history is stored in fixed-size pages of this many tokens; at
  // least 1 and at most PTRDIFF_MAX / 4.
  std::size_t attention_page_tokens = 16;
  // Upper bound on live attention-page, recurrent-buffer and window-buffer
  // bytes; 0 means unlimited. An operation that would exceed it fails with
  // ResourceExhausted and leaves existing state unchanged.
  std::uint64_t max_live_state_bytes = 0;
  // Number of worker threads that run Runtime::advance_async and
  // Runtime::sample_and_advance_async operations. Must be at least 1. The
  // threads start on the first asynchronous call, so a runtime that only
  // uses synchronous calls starts none. Operations start in submission
  // order; a generation occupies its worker until it ends, so with one
  // worker the operations queued behind a long generation wait for it.
  std::size_t async_worker_threads = 1;
  // Length of the reference model's sliding-window component, in tokens; 0
  // (the default) disables it and allocates nothing. With W > 0 every token
  // at position p writes an entry into slot p mod W of a W-entry ring, and a
  // convolution over the last min(p + 1, W) entries feeds the recurrent
  // update and the logits. At most 1 << 20. A model backend rejects any
  // non-zero value.
  std::size_t window_tokens = 0;
};

// Deterministic controls used by the reference-runtime tests. They make
// failure atomicity and Busy behavior observable without timing assumptions.
class TestHooks {
 public:
  TestHooks();

  void block_next_advance();
  void wait_until_advance_blocked() const;
  void release_advance();
  void fail_next_advance_after_tokens(std::size_t token_count);
  void fail_next_keep();
  void force_next_branch_generation_for_testing(std::uint64_t generation);

  // Pause points of asynchronous operations (advance_async and
  // sample_and_advance_async). Each call arms one pause: the next
  // asynchronous operation that reaches the point stops there, on its worker
  // thread, until resume_async() is called or the operation is cancelled
  // (cancel() wakes a paused operation, which then rolls back unless it has
  // already committed). Synchronous calls never pause here.
  //   before start: the worker has taken the operation; nothing is applied.
  //   after tokens: `token_count` tokens are applied to the private staged
  //     state and nothing is published. For an advance the reference model
  //     passes every token count and the llama.cpp backend the count at the
  //     end of each engine chunk. For a generation `token_count` is the
  //     number of sampled tokens fed so far, and both backends pass every
  //     count from 1: there is no pause before the first token, between a
  //     choice and its feed, or after a stop token. The llama.cpp backend
  //     pauses while holding its engine lock, so other engine calls wait
  //     until it resumes. A pause at the last count is the last point before
  //     the commit.
  //   after commit: the new state is published but the operation is not yet
  //     complete, so the branch still reports Busy. A cancel here is ignored.
  // block_next_advance() also stops asynchronous operations, but neither
  // cancel() nor Runtime destruction releases it; use these pauses instead.
  void pause_next_async_before_start();
  void pause_next_async_after_tokens(std::size_t token_count);
  void pause_next_async_after_commit();
  // Blocks until an operation has reached the armed pause point.
  void wait_until_async_paused() const;
  void resume_async();

 private:
  struct State;
  std::shared_ptr<State> state_;

  friend class Runtime;
  friend struct detail::OperationRunner;
  void wait_at_advance_gate();
  [[nodiscard]] bool fail_after_token_count(std::size_t token_count);
  [[nodiscard]] bool consume_keep_failure();
  [[nodiscard]] std::optional<std::uint64_t> consume_generation_override();
};

// Position in a sampling stream: the random values that
// Runtime::sample_and_advance draws for a branch. Draw i of a stream is a
// pure function of (seed, stream_id, i), so a branch's samples depend only on
// its stream and its logits, not on timing, threads or other branches. A root
// snapshot has the stream (0, 0, 0). `draws` counts the random values used so
// far; each sampled token, including a stop token and a greedy choice, uses
// exactly one, and Runtime::advance uses none.
struct SamplingStream {
  std::uint64_t seed = 0;
  std::uint64_t stream_id = 0;
  std::uint64_t draws = 0;
};

// How Runtime::fork derives the new branch's sampling stream from the
// snapshot's.
//   Split  a stream of its own: the k-th Split fork of a snapshot gets a child
//          stream derived from the snapshot's stream, its draw count and k,
//          starting at draw 0. k counts the earlier successful Split forks of
//          that snapshot (all root snapshots of a runtime count as one), so
//          forking the same snapshot again gives a different stream, and
//          repeating the same sequence of forks reproduces the same streams.
//          Concurrent forks of one snapshot receive their indices in an
//          unspecified order.
//   Clone  the snapshot's stream itself, so the branch reproduces the
//          continuation of the branch the snapshot was kept from.
//   Seed   the stream (ForkOptions::seed, 0, 0).
enum class StreamMode { Split, Clone, Seed };

struct ForkOptions {
  StreamMode stream = StreamMode::Split;
  // Used only by StreamMode::Seed; must be 0 for the other modes.
  std::uint64_t seed = 0;
};

// Token selection of Runtime::sample_and_advance. The selection is a fixed
// integer approximation of softmax sampling that gives the same token on
// every platform for the same logits and random value. The steps apply in
// this order: repetition penalties, temperature, top-k, top-p, min-p.
struct SamplingConfig {
  // 0 (or -0) selects greedy decoding: the maximum logit after the
  // repetition penalties, lowest id on ties; top_k, top_p and min_p are then
  // ignored (but still validated). Must not be negative, NaN or infinite.
  double temperature = 1.0;
  // Keep only the k most likely tokens; 0 disables top-k.
  std::uint32_t top_k = 0;
  // Keep the smallest set of most likely tokens whose weight reaches this
  // fraction of the total; in (0, 1], and 1 disables top-p.
  double top_p = 1.0;
  // Upper bound on the tokens sampled by one call; 0 is legal and samples
  // nothing.
  std::uint32_t max_tokens = 1;
  // A sampled token in this list ends the call. It is reported in
  // SampleResult::stop_token and is not fed to the branch.
  std::vector<TokenId> stop_tokens;
  // Applied after temperature, top-k and top-p: of the tokens they keep,
  // keep only those whose weight is at least this fraction of the largest
  // weight. In [0, 1]; 0 (or -0) disables min-p, and so does any value below
  // 2^-32, the resolution of the rule (see docs/REFERENCE.md). 1 keeps only
  // the tokens whose weight equals the maximum's.
  double min_p = 0.0;
  // Repetition penalties, applied to the logits before every other step,
  // greedy decoding included. They count the occurrences c of each token
  // among the branch's last penalty_last_n tokens: the history before the
  // call (prompt tokens fed by advance included) followed by the tokens this
  // call has fed so far. A stop token is never fed and never counted. Every
  // token with c > 0 and a finite logit l becomes
  //   l' = (l <= 0 ? l * repeat_penalty : l / repeat_penalty)
  //        - c * frequency_penalty - presence_penalty,
  // computed as described in docs/REFERENCE.md (frequency_penalty and
  // presence_penalty are truncated to multiples of 2^-32). Non-finite logits
  // are left as they are.
  // In [2^-8, 2^8]; 1 leaves the logits' scale unchanged.
  double repeat_penalty = 1.0;
  // In [-256, 256]; negative values favour repeated tokens.
  double frequency_penalty = 0.0;
  // In [-256, 256]; negative values favour repeated tokens.
  double presence_penalty = 0.0;
  // Number of most recent tokens counted; at most 2^20. 0 turns the
  // penalties off, and so do repeat_penalty 1 with frequency_penalty and
  // presence_penalty below 2^-32 in magnitude. While they are off a call
  // reads no history and allocates nothing for them.
  std::uint32_t penalty_last_n = 64;
};

struct SampleResult {
  // Branch position after the call.
  std::uint64_t position = 0;
  // Tokens sampled and fed to the branch, in order.
  std::vector<TokenId> tokens;
  // The stop token that ended the call, if any; it was not fed.
  std::optional<TokenId> stop_token;
  // Logits at `position`, as advance(branch, {}) would return them.
  std::vector<float> logits;
};

struct StateView {
  std::uint64_t position = 0;
  std::vector<TokenId> attention_tokens;
  std::vector<std::int64_t> recurrent_state;
  std::uint64_t rng_state = 0;
  // Sliding-window entries, oldest to newest: min(position, window_tokens)
  // values. Empty when the window is disabled or a model backend is in use.
  std::vector<std::int64_t> window_state;
  // The sampling stream of the snapshot or branch. It is part of the state at
  // the boundary: KEEP preserves it and fork derives the branch's stream from
  // it (see StreamMode).
  SamplingStream sampling;
};

// Storage accounting for one runtime. Live figures count each physical page or
// buffer once, however many snapshots and branches reference it. Page bytes
// are the full page capacity. Handle and page-table metadata is not counted.
// Window buffers (Config::window_tokens > 0) count toward
// Config::max_live_state_bytes, shared_bytes, the copied-byte counters and
// the allocation counters like recurrent buffers. The private staging copy of
// an advance in progress is transient and not counted.
struct MemoryStats {
  std::uint64_t live_attention_pages = 0;
  std::uint64_t live_attention_bytes = 0;
  std::uint64_t live_recurrent_buffers = 0;
  std::uint64_t live_recurrent_bytes = 0;
  // Live bytes referenced by more than one snapshot or branch state.
  std::uint64_t shared_bytes = 0;
  // Cumulative bytes copied by completed operations: eager copies made by
  // fork and (in EagerCopy mode) KEEP, and copies made when a branch first
  // mutates a shared partially filled page or shared recurrent state.
  std::uint64_t fork_copied_bytes = 0;
  std::uint64_t keep_copied_bytes = 0;
  std::uint64_t mutation_copied_bytes = 0;
  // Cumulative page and buffer allocations and frees.
  std::uint64_t allocations = 0;
  std::uint64_t frees = 0;
  // Bytes the model engine reports for the state of every live snapshot and
  // branch. This is an engine figure, not storage owned by Branchforge, and
  // none of the fields above include it. Always 0 for the built-in reference
  // model; see docs/LLAMA_CPP.md for the llama.cpp backend.
  std::uint64_t engine_state_bytes = 0;
  // Live sliding-window buffers and their bytes (window_tokens x 8 each).
  std::uint64_t live_window_buffers = 0;
  std::uint64_t live_window_bytes = 0;
};

struct AdvanceResult {
  std::uint64_t position = 0;
  std::vector<float> logits;
};

// State of an asynchronous advance (Operation) or generation
// (SampleOperation).
enum class OperationStatus {
  // Submitted and waiting for a worker thread.
  Pending,
  // A worker thread is applying the tokens or generating.
  Running,
  // The new state was committed; wait() returns the AdvanceResult or the
  // SampleResult.
  Succeeded,
  // The operation failed and the branch, including its sampling stream, is
  // unchanged; wait() returns the error.
  Failed,
  // The operation was cancelled before it committed and the branch,
  // including its sampling stream, is unchanged; wait() returns
  // ErrorCode::Cancelled.
  Cancelled,
};

// Handle of one Runtime::advance_async call. Move-only. While the operation is
// Pending or Running its branch rejects every other call on it with Busy; by
// the time status() reports a final state or wait() returns, the branch is
// Ready again (or Discarded, if its handle was destroyed meanwhile).
//
// Destroying or overwriting an Operation does not cancel it: the advance
// still runs to completion (or is cancelled by Runtime destruction) and its
// result is dropped. An Operation may outlive its Runtime; destroying the
// Runtime cancels unfinished operations and waits for its worker threads, so
// every operation has a final result afterwards.
class Operation {
 public:
  Operation() = default;
  Operation(const Operation&) = delete;
  Operation& operator=(const Operation&) = delete;
  Operation(Operation&&) noexcept = default;
  Operation& operator=(Operation&&) noexcept = default;
  ~Operation() = default;

  // False for a default-constructed or moved-from handle.
  [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }

  // Current state. An empty handle reports Failed.
  [[nodiscard]] OperationStatus status() const noexcept;

  // Requests cancellation. A Pending operation is cancelled immediately; a
  // Running one stops at its next cancellation check (before it starts, and
  // after each token or engine chunk) and rolls the branch back. A request
  // that arrives after the operation committed has no effect, and the
  // operation reports success. Safe to call repeatedly, from any thread, on a
  // finished or empty handle, and after the Runtime is destroyed.
  void cancel() noexcept;

  // Blocks until the operation has finished and returns its result: the
  // AdvanceResult on success, otherwise the error (Cancelled for a cancelled
  // operation). May be called any number of times and from several threads;
  // every call returns the same result. An empty handle returns
  // InvalidHandle at once.
  [[nodiscard]] Result<AdvanceResult> wait() const;

 private:
  friend struct detail::OperationRunner;

  explicit Operation(std::shared_ptr<detail::OperationState> state)
      : state_(std::move(state)) {}

  std::shared_ptr<detail::OperationState> state_;
};

// Handle of one Runtime::sample_and_advance_async call, with the same rules
// as Operation: move-only; the branch is Busy until the operation is final;
// destroying the handle does not cancel the generation; the handle may
// outlive its Runtime, whose destruction cancels the generation. wait()
// returns the SampleResult. A cancelled or failed generation leaves the
// branch's position, state, sampling stream (including its draw count) and
// the live figures of memory_stats() as they were, so repeating it samples
// the same tokens.
class SampleOperation {
 public:
  SampleOperation() = default;
  SampleOperation(const SampleOperation&) = delete;
  SampleOperation& operator=(const SampleOperation&) = delete;
  SampleOperation(SampleOperation&&) noexcept = default;
  SampleOperation& operator=(SampleOperation&&) noexcept = default;
  ~SampleOperation() = default;

  // False for a default-constructed or moved-from handle.
  [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }

  // Current state. An empty handle reports Failed.
  [[nodiscard]] OperationStatus status() const noexcept;

  // Requests cancellation. A Pending generation is cancelled immediately; a
  // Running one stops at its next cancellation check (before it starts, and
  // after each sampled token is fed, but not after a stop token) and rolls
  // the branch back. A request that arrives after the last check has no
  // effect, and the generation reports success. Safe to call repeatedly,
  // from any thread, on a finished or empty handle, and after the Runtime is
  // destroyed.
  void cancel() noexcept;

  // Blocks until the generation has finished and returns its result: the
  // SampleResult on success, otherwise the error (Cancelled for a cancelled
  // generation). May be called any number of times and from several threads;
  // every call returns the same result. An empty handle returns
  // InvalidHandle at once.
  [[nodiscard]] Result<SampleResult> wait() const;

 private:
  friend struct detail::OperationRunner;

  explicit SampleOperation(std::shared_ptr<detail::OperationState> state)
      : state_(std::move(state)) {}

  std::shared_ptr<detail::OperationState> state_;
};

class Runtime;

class Snapshot {
 public:
  // Opaque storage type used by the implementation. It is public only so the
  // library can keep the handle layout stable without exposing model details.
  struct State;

  Snapshot() = default;
  Snapshot(const Snapshot&) = default;
  Snapshot(Snapshot&&) noexcept = default;
  // A snapshot may outlive its Runtime. Assignment, reset() and the
  // destructor release the previous state before the previous runtime
  // context, because the state's storage is accounted in that context and
  // this handle may be the last one holding it.
  Snapshot& operator=(const Snapshot& other) noexcept;
  Snapshot& operator=(Snapshot&& other) noexcept;
  ~Snapshot() = default;

  [[nodiscard]] bool valid() const noexcept { return state_ != nullptr; }
  [[nodiscard]] std::uint64_t id() const noexcept { return id_; }
  void reset() noexcept;

 private:
  friend class Runtime;

  Snapshot(std::shared_ptr<const State> state,
           std::shared_ptr<const RuntimeContext> context,
           std::uint64_t id)
      : context_(std::move(context)), state_(std::move(state)), id_(id) {}

  // Declared before state_, so the destructor releases it after state_.
  std::shared_ptr<const RuntimeContext> context_;
  std::shared_ptr<const State> state_;
  std::uint64_t id_ = 0;
};

class Branch {
 public:
  Branch() = default;
  ~Branch();
  Branch(const Branch&) = delete;
  Branch& operator=(const Branch&) = delete;
  Branch(Branch&& other) noexcept;
  Branch& operator=(Branch&& other) noexcept;

  [[nodiscard]] bool valid() const noexcept {
    return control_ != nullptr && active_;
  }
  [[nodiscard]] std::uint64_t id() const noexcept { return id_; }
  [[nodiscard]] std::uint64_t generation() const noexcept { return generation_; }

 private:
  struct Control;
  friend class Runtime;
  friend struct detail::OperationRunner;

  Branch(std::shared_ptr<Control> control,
         std::uint64_t id,
         std::uint64_t generation)
      : control_(std::move(control)),
        id_(id),
        generation_(generation),
        active_(true) {}

  std::shared_ptr<Control> control_;
  std::uint64_t id_ = 0;
  std::uint64_t generation_ = 0;
  bool active_ = false;

  void abandon_noexcept() noexcept;
};

// Every member function that returns a Result reports failure as an error and
// does not throw. Allocation failure is reported as ResourceExhausted, and an
// unexpected exception from the implementation or a model backend as
// InternalFailure. When even the error message cannot be allocated, the error
// is returned with an empty message.
class Runtime {
 public:
  Runtime();
  explicit Runtime(Config config);

  // Performs configuration validation without throwing. The constructors are
  // convenient for known-valid local configurations and throw
  // std::invalid_argument when a configuration is invalid.
  static Result<Runtime> create(Config config);

  // Moving a runtime moves its worker threads and outstanding operations
  // with it. Move-assigning over a runtime, or destroying it, first cancels
  // its unfinished asynchronous operations (advances and generations) and
  // joins its worker threads: a Pending operation is cancelled at once, a
  // Running one at its next cancellation check, and one that has already
  // committed completes. This waits for at most one token (reference model,
  // and generations on the llama.cpp backend) or one engine chunk (advances
  // on the llama.cpp backend) per running operation and never throws.
  Runtime(Runtime&&) noexcept = default;
  Runtime& operator=(Runtime&& other) noexcept;
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;
  ~Runtime();

  // The runtime's configuration. A moved-from runtime returns a
  // default-constructed Config.
  [[nodiscard]] const Config& config() const noexcept;

  // A root snapshot starts at position zero with empty attention and recurrent
  // state. Snapshots are immutable and may be copied to retain ownership.
  [[nodiscard]] Result<Snapshot> root_snapshot() const;

  // fork creates a branch at the snapshot's boundary. In EagerCopy mode it
  // copies every component; in Shared mode it shares them and the branch's
  // first mutation pays for copying the recurrent state, the window buffer
  // and any shared partially filled attention page.
  // The branch's sampling stream is a Split child of the snapshot's; the
  // snapshot itself, including inspect(snapshot), is unchanged.
  [[nodiscard]] Result<Branch> fork(const Snapshot& snapshot) const;

  // fork with an explicit stream mode; fork(s) is fork(s, ForkOptions{}).
  // Returns InvalidArgument for an unknown mode or for a nonzero seed with a
  // mode other than Seed. A failed fork does not count as a Split fork of the
  // snapshot.
  [[nodiscard]] Result<Branch> fork(const Snapshot& snapshot,
                                    const ForkOptions& options) const;

  // Consumes exactly the supplied token IDs. An empty sequence is legal and
  // leaves state unchanged while returning logits for the current boundary.
  [[nodiscard]] Result<AdvanceResult> advance(
      Branch& branch,
      std::span<const TokenId> token_ids) const;

  // Submits the same advance to the runtime's worker threads and returns at
  // once. The tokens are copied, so `token_ids` need not outlive the call.
  // Every check that advance makes before applying a token (handle, runtime,
  // Busy, StaleHandle, PositionLimit, InvalidToken) is made here and
  // reported as this call's error; errors found while applying tokens
  // (ResourceExhausted, InternalFailure, Cancelled) are reported by
  // Operation::wait. On success the branch is Busy until the operation
  // finishes. Returns ResourceExhausted if a worker thread cannot be started.
  // A cancelled or failed operation leaves the branch exactly at its prior
  // boundary; a succeeded one gives the same state and result as advance.
  [[nodiscard]] Result<Operation> advance_async(
      Branch& branch,
      std::span<const TokenId> token_ids) const;

  // Samples up to config.max_tokens tokens from the branch's logits with its
  // sampling stream and feeds each one to the branch, stopping early at a
  // stop token, which is reported but not fed. Every sampled token, including
  // a greedy choice and the stop token, uses one draw of the stream. The
  // result equals a loop of advance(branch, {}), sampling one token from the
  // returned logits, and advance(branch, {token}), and so does not depend on
  // how a generation is split into calls. max_tokens 0 draws nothing and
  // returns the current logits.
  //
  // The call is all or nothing: on any error the branch's position, state,
  // sampling stream and the live figures of memory_stats() are unchanged,
  // and repeating the call gives the identical result.
  //
  // Errors: handle, runtime, Busy and StaleHandle errors as for advance;
  // InvalidArgument for a temperature that is negative, NaN, infinite or so
  // small that 1.4426950408889634 / temperature is not finite, for top_p
  // outside (0, 1], for min_p NaN or outside [0, 1], for a vocabulary above
  // 2^23, for repeat_penalty NaN or outside [2^-8, 2^8], for
  // frequency_penalty or presence_penalty NaN or outside [-256, 256], for
  // penalty_last_n above 2^20 (checked in that order, and whether or not the
  // penalties are in effect), or for max_tokens >= 1 on a
  // backend state without logits; InvalidToken for a stop token outside the
  // vocabulary; PositionLimit when position + max_tokens exceeds
  // Config::max_position (checked before sampling, whether or not a stop
  // token would end the call earlier); ResourceExhausted as for advance;
  // InternalFailure for logits with a NaN or +inf value or no finite value.
  [[nodiscard]] Result<SampleResult> sample_and_advance(
      Branch& branch,
      const SamplingConfig& config) const;

  // Submits the same generation to the runtime's worker threads and returns
  // at once. `config` is copied, so it need not outlive the call; if the copy
  // cannot be allocated the call returns ResourceExhausted. Every check that
  // sample_and_advance makes before sampling (handle, runtime, Busy,
  // StaleHandle, InvalidArgument, InvalidToken, PositionLimit) is made here,
  // on the copy, and reported as this call's error; errors found while
  // generating (ResourceExhausted, InternalFailure, Cancelled) are reported
  // by SampleOperation::wait. Returns ResourceExhausted if a worker thread
  // cannot be started. On success the branch is Busy for every other call
  // until the operation is final. A succeeded generation gives the same
  // result, state and sampling stream as sample_and_advance; a cancelled or
  // failed one changes nothing.
  [[nodiscard]] Result<SampleOperation> sample_and_advance_async(
      Branch& branch,
      const SamplingConfig& config) const;

  // KEEP creates an immutable snapshot at the completed branch boundary and
  // consumes the branch. DISCARD invalidates the branch and returns no
  // snapshot. Both decisions are atomic with respect to branch mutation.
  [[nodiscard]] Result<std::optional<Snapshot>> discard_or_keep(
      Branch& branch,
      BranchDecision decision) const;

  // inspect(snapshot) works at any time. inspect(branch) returns Busy while an
  // advance or generation (synchronous or asynchronous) is outstanding on
  // that branch.
  [[nodiscard]] Result<StateView> inspect(const Snapshot& snapshot) const;
  [[nodiscard]] Result<StateView> inspect(const Branch& branch) const;

  // Current storage accounting. Physical pages and buffers are reclaimed once
  // no snapshot, branch, or in-progress operation references them.
  [[nodiscard]] MemoryStats memory_stats() const;

 private:
  friend struct detail::RuntimeFactory;

  explicit Runtime(std::shared_ptr<RuntimeContext> context);

  std::shared_ptr<RuntimeContext> context_;
};

}  // namespace branchforge
