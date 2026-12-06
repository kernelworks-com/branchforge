#include "branchforge/branchforge.hpp"

#include "backend.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace branchforge {

namespace {

constexpr std::uint64_t kMixConstant = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kRecurrentModulus = 1'000'000'007ULL;
constexpr std::uint64_t kPositionMix = 0x517cc1b727220a95ULL;
constexpr std::uint64_t kWindowMix = 0xd6e8feb86659fd93ULL;
constexpr std::size_t kMaxWindowTokens = std::size_t{1} << 20U;
// Element counts up to PTRDIFF_MAX / sizeof(element) are within
// std::vector::max_size(), so a vector of that many elements can only fail
// to allocate (std::bad_alloc), never throw std::length_error.
constexpr std::size_t kMaxRecurrentWidth = static_cast<std::size_t>(
    std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::int64_t));
constexpr std::size_t kMaxAttentionPageTokens = static_cast<std::size_t>(
    std::numeric_limits<std::ptrdiff_t>::max() / sizeof(TokenId));

std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += kMixConstant;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

// The calls that return a Result never throw, including when memory runs
// out. An error whose message cannot be allocated is reported with an empty
// message rather than not at all.
Error make_error(ErrorCode code, const char* message) noexcept {
  Error error{code, {}};
  try {
    error.message = message;
  } catch (...) {
    // Reported without a message.
  }
  return error;
}

// `prefix` followed by `detail`, as far as it can be allocated.
Error make_error(ErrorCode code,
                 const char* prefix,
                 const char* detail) noexcept {
  Error error = make_error(code, prefix);
  try {
    error.message += detail;
  } catch (...) {
    // Reported with the prefix only.
  }
  return error;
}

// A copy of an error returned by an internal step, to be returned by a
// public call.
Error copy_error(const Error& error) noexcept {
  Error copy{error.code, {}};
  try {
    copy.message = error.message;
  } catch (...) {
    // Reported without a message.
  }
  return copy;
}

}  // namespace

namespace detail {

// Raised when an allocation would exceed Config::max_live_state_bytes.
class BudgetExhausted : public std::exception {
 public:
  const char* what() const noexcept override {
    return "memory budget exceeded";
  }
};

enum class BlockKind { AttentionPage, RecurrentBuffer, WindowBuffer };
enum class CopyKind { Fork, Keep, Mutation };

class StorageLedger;

// Base of every accounted physical allocation. Blocks are always owned through
// std::shared_ptr; the owner count is the number of snapshot states, branch
// states, and in-progress operations that reference the block.
class StorageBlock : public std::enable_shared_from_this<StorageBlock> {
 public:
  StorageBlock(StorageLedger& ledger, BlockKind kind, std::uint64_t bytes);
  ~StorageBlock();
  StorageBlock(const StorageBlock&) = delete;
  StorageBlock& operator=(const StorageBlock&) = delete;

  [[nodiscard]] BlockKind kind() const noexcept { return kind_; }
  [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] long owners() const noexcept {
    return weak_from_this().use_count();
  }

 private:
  StorageLedger& ledger_;
  BlockKind kind_;
  std::uint64_t bytes_;
};

class StorageLedger {
 public:
  explicit StorageLedger(std::uint64_t budget) : budget_(budget) {}

  void acquire(const StorageBlock* block, BlockKind kind, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    const std::uint64_t live = totals_.live_attention_bytes +
                               totals_.live_recurrent_bytes +
                               totals_.live_window_bytes;
    if (budget_ != 0 && (bytes > budget_ || live > budget_ - bytes)) {
      throw BudgetExhausted();
    }
    live_.insert(block);
    ++totals_.allocations;
    switch (kind) {
      case BlockKind::AttentionPage:
        ++totals_.live_attention_pages;
        totals_.live_attention_bytes += bytes;
        break;
      case BlockKind::RecurrentBuffer:
        ++totals_.live_recurrent_buffers;
        totals_.live_recurrent_bytes += bytes;
        break;
      case BlockKind::WindowBuffer:
        ++totals_.live_window_buffers;
        totals_.live_window_bytes += bytes;
        break;
    }
  }

  void release(const StorageBlock* block,
               BlockKind kind,
               std::uint64_t bytes) noexcept {
    std::lock_guard lock(mutex_);
    if (live_.erase(block) == 0) {
      return;
    }
    ++totals_.frees;
    switch (kind) {
      case BlockKind::AttentionPage:
        --totals_.live_attention_pages;
        totals_.live_attention_bytes -= bytes;
        break;
      case BlockKind::RecurrentBuffer:
        --totals_.live_recurrent_buffers;
        totals_.live_recurrent_bytes -= bytes;
        break;
      case BlockKind::WindowBuffer:
        --totals_.live_window_buffers;
        totals_.live_window_bytes -= bytes;
        break;
    }
  }

  void record_copy(CopyKind kind, std::uint64_t bytes) noexcept {
    std::lock_guard lock(mutex_);
    switch (kind) {
      case CopyKind::Fork:
        totals_.fork_copied_bytes += bytes;
        break;
      case CopyKind::Keep:
        totals_.keep_copied_bytes += bytes;
        break;
      case CopyKind::Mutation:
        totals_.mutation_copied_bytes += bytes;
        break;
    }
  }

  [[nodiscard]] MemoryStats stats() const {
    std::lock_guard lock(mutex_);
    MemoryStats result = totals_;
    result.shared_bytes = 0;
    for (const StorageBlock* block : live_) {
      if (block->owners() > 1) {
        result.shared_bytes += block->bytes();
      }
    }
    return result;
  }

 private:
  mutable std::mutex mutex_;
  std::uint64_t budget_;
  MemoryStats totals_;
  std::unordered_set<const StorageBlock*> live_;
};

StorageBlock::StorageBlock(StorageLedger& ledger,
                           BlockKind kind,
                           std::uint64_t bytes)
    : ledger_(ledger), kind_(kind), bytes_(bytes) {
  ledger_.acquire(this, kind_, bytes_);
}

StorageBlock::~StorageBlock() { ledger_.release(this, kind_, bytes_); }

// A fixed-capacity page of attention history. Slots below an owner's position
// are immutable once written; only an owner holding the page exclusively may
// write slots at or beyond its own position.
struct TokenPage final : StorageBlock {
  TokenPage(StorageLedger& ledger, std::size_t capacity)
      : StorageBlock(ledger, BlockKind::AttentionPage,
                     static_cast<std::uint64_t>(capacity) * sizeof(TokenId)),
        tokens(capacity, 0) {}
  std::vector<TokenId> tokens;
};

struct RecurrentBuffer final : StorageBlock {
  RecurrentBuffer(StorageLedger& ledger, std::span<const std::int64_t> initial)
      : StorageBlock(ledger, BlockKind::RecurrentBuffer,
                     static_cast<std::uint64_t>(initial.size()) *
                         sizeof(std::int64_t)),
        values(initial.begin(), initial.end()) {}
  std::vector<std::int64_t> values;
};

// The sliding-window ring of W entries. The entry of position p lives in slot
// p mod W; no head index is stored, so the owner's position is the only
// source of truth for which slots hold the newest min(position, W) entries.
// A ring is written only while it is private to one advance: either a fresh
// copy made by that advance, or, at its commit, a ring referenced only by the
// advancing branch.
struct WindowBuffer final : StorageBlock {
  WindowBuffer(StorageLedger& ledger, std::span<const std::int64_t> initial)
      : StorageBlock(ledger, BlockKind::WindowBuffer,
                     static_cast<std::uint64_t>(initial.size()) *
                         sizeof(std::int64_t)),
        slots(initial.begin(), initial.end()) {}
  std::vector<std::int64_t> slots;
};

}  // namespace detail

// All components of one consistent token boundary. For the reference model
// the attention history has exactly `position` tokens spread over
// ceil(position / page size) pages. A runtime with a model backend uses only
// `position` and `backend`, which holds the engine's state.
struct Snapshot::State {
  std::uint64_t position = 0;
  std::vector<std::shared_ptr<detail::TokenPage>> pages;
  std::shared_ptr<detail::RecurrentBuffer> recurrent;
  std::uint64_t rng_state = 0;
  std::shared_ptr<detail::BackendState> backend;
  // Null when Config::window_tokens is 0 and for a model backend.
  std::shared_ptr<detail::WindowBuffer> window;
  // The sampling stream at this boundary; kept by the runtime for every
  // backend.
  SamplingStream sampling;
  // Number of Split forks taken from this snapshot so far (the k of
  // split_stream). Held only by snapshot states, never by a branch: it is
  // reset when a branch state is built from a snapshot state, and KEEP gives
  // every new snapshot a fresh counter. All root snapshots of a runtime share
  // one counter, and copies of a Snapshot handle share their state and so
  // their counter. It is not part of the boundary and never appears in a
  // StateView.
  std::shared_ptr<std::atomic<std::uint64_t>> split_forks;
};

namespace detail {

// Lifecycle points of an asynchronous advance at which TestHooks can pause it.
enum class AsyncPoint { None, BeforeStart, AfterTokens, AfterCommit };

}  // namespace detail

struct TestHooks::State {
  mutable std::mutex mutex;
  std::condition_variable condition;
  bool block_next_advance = false;
  bool advance_blocked = false;
  bool release_advance = false;
  std::optional<std::size_t> fail_after_tokens;
  bool fail_keep = false;
  std::optional<std::uint64_t> generation_override;
  // Armed asynchronous pause point; reset when an operation reaches it.
  detail::AsyncPoint async_armed = detail::AsyncPoint::None;
  std::size_t async_armed_tokens = 0;
  // Set when an operation reaches the armed point; stays set until the next
  // pause is armed.
  bool async_reached = false;
  bool async_resume = false;
};

TestHooks::TestHooks() : state_(std::make_shared<State>()) {}

void TestHooks::block_next_advance() {
  std::lock_guard lock(state_->mutex);
  state_->block_next_advance = true;
  state_->advance_blocked = false;
  state_->release_advance = false;
}

void TestHooks::wait_until_advance_blocked() const {
  std::unique_lock lock(state_->mutex);
  state_->condition.wait(lock, [this] { return state_->advance_blocked; });
}

void TestHooks::release_advance() {
  {
    std::lock_guard lock(state_->mutex);
    state_->release_advance = true;
  }
  state_->condition.notify_all();
}

void TestHooks::fail_next_advance_after_tokens(std::size_t token_count) {
  std::lock_guard lock(state_->mutex);
  state_->fail_after_tokens = token_count;
}

void TestHooks::fail_next_keep() {
  std::lock_guard lock(state_->mutex);
  state_->fail_keep = true;
}

void TestHooks::force_next_branch_generation_for_testing(
    std::uint64_t generation) {
  std::lock_guard lock(state_->mutex);
  state_->generation_override = generation;
}

void TestHooks::wait_at_advance_gate() {
  std::unique_lock lock(state_->mutex);
  if (!state_->block_next_advance) {
    return;
  }
  state_->advance_blocked = true;
  state_->condition.notify_all();
  state_->condition.wait(lock, [this] { return state_->release_advance; });
  state_->block_next_advance = false;
  state_->advance_blocked = false;
  state_->release_advance = false;
}

bool TestHooks::fail_after_token_count(std::size_t token_count) {
  std::lock_guard lock(state_->mutex);
  if (!state_->fail_after_tokens.has_value() ||
      *state_->fail_after_tokens != token_count) {
    return false;
  }
  state_->fail_after_tokens.reset();
  return true;
}

bool TestHooks::consume_keep_failure() {
  std::lock_guard lock(state_->mutex);
  if (!state_->fail_keep) {
    return false;
  }
  state_->fail_keep = false;
  return true;
}

std::optional<std::uint64_t> TestHooks::consume_generation_override() {
  std::lock_guard lock(state_->mutex);
  auto value = state_->generation_override;
  state_->generation_override.reset();
  return value;
}

void TestHooks::pause_next_async_before_start() {
  std::lock_guard lock(state_->mutex);
  state_->async_armed = detail::AsyncPoint::BeforeStart;
  state_->async_reached = false;
  state_->async_resume = false;
}

void TestHooks::pause_next_async_after_tokens(std::size_t token_count) {
  std::lock_guard lock(state_->mutex);
  state_->async_armed = detail::AsyncPoint::AfterTokens;
  state_->async_armed_tokens = token_count;
  state_->async_reached = false;
  state_->async_resume = false;
}

void TestHooks::pause_next_async_after_commit() {
  std::lock_guard lock(state_->mutex);
  state_->async_armed = detail::AsyncPoint::AfterCommit;
  state_->async_reached = false;
  state_->async_resume = false;
}

void TestHooks::wait_until_async_paused() const {
  std::unique_lock lock(state_->mutex);
  state_->condition.wait(lock, [this] { return state_->async_reached; });
}

void TestHooks::resume_async() {
  {
    std::lock_guard lock(state_->mutex);
    state_->async_resume = true;
  }
  state_->condition.notify_all();
}

namespace detail {

// The outcome of an asynchronous operation: an advance's or a generation's,
// matching the kind of its job.
using OperationResult =
    std::variant<Result<AdvanceResult>, Result<SampleResult>>;

// Internal operations shared by Runtime, the operation handles, and the
// worker threads. A friend of Branch, Operation, SampleOperation, Runtime,
// and TestHooks.
struct OperationRunner {
  using Control = Branch::Control;

  // Checks that `branch` can be advanced by `tokens` and marks it Advancing.
  // The caller must call finish() once the advance is over.
  static Result<std::shared_ptr<Control>> begin(
      const std::shared_ptr<RuntimeContext>& context,
      const Branch& branch,
      std::span<const TokenId> tokens);

  // Checks that `branch` can run a generation with `config` and marks it
  // Advancing; the same handle and Busy checks as begin(), then the
  // configuration and position checks of Runtime::sample_and_advance. The
  // caller must call finish() once the generation is over.
  static Result<std::shared_ptr<Control>> begin_sample(
      const std::shared_ptr<RuntimeContext>& context,
      const Branch& branch,
      const SamplingConfig& config);

  // Handle, runtime, StaleHandle and Busy checks shared by begin() and
  // begin_sample(); then `check(state)` with the branch mutex held, whose
  // error (if any) is returned. On success the branch is marked Advancing.
  template <typename Check>
  static Result<std::shared_ptr<Control>> begin_checked(
      const std::shared_ptr<RuntimeContext>& context,
      const Branch& branch,
      Check&& check);

  // Runs a generation on a branch marked Advancing and publishes the fed
  // tokens and the new sampling stream together on success; on failure or
  // cancellation the branch, including its stream, is unchanged.
  // `operation` is null for a synchronous generation.
  static Result<SampleResult> execute_sample(RuntimeContext& context,
                                             Control& control,
                                             const SamplingConfig& config,
                                             OperationState* operation);

  // Applies `tokens` to a branch marked Advancing and publishes the new
  // boundary on success; on failure the branch state is unchanged.
  // `operation` is null for a synchronous advance.
  static Result<AdvanceResult> execute(RuntimeContext& context,
                                       Control& control,
                                       std::span<const TokenId> tokens,
                                       OperationState* operation);

  // Ends an advance: the branch becomes Ready, or Discarded if its handle
  // was abandoned meanwhile.
  static void finish(RuntimeContext& context, Control& control) noexcept;

  // The checkpoint a backend calls after each token count of an advance or
  // generation: failure injection, then the pause point and cancellation
  // check of an asynchronous operation. Empty when neither applies. Holds
  // `hooks` by reference.
  static AdvanceCheckpoint backend_checkpoint(
      const std::shared_ptr<TestHooks>& hooks,
      OperationState* operation);

  // The reference model's cancellation checkpoint after `applied` tokens:
  // the pause point, then the cancellation check, which throws
  // AdvanceCancelled. Does nothing for a synchronous call (null operation).
  static void reference_checkpoint(OperationState* operation,
                                   std::size_t applied);

  // Runtime::advance_async (Handle Operation, `source` the token span) and
  // Runtime::sample_and_advance_async (Handle SampleOperation, `source` the
  // SamplingConfig): copies `source` into a new operation as its job, makes
  // the synchronous call's checks on that copy, and queues the operation.
  template <typename Handle, typename Source>
  static Result<Handle> submit(const std::shared_ptr<RuntimeContext>& context,
                               const Branch& branch,
                               const Source& source);

  // The handles' status(), cancel() and wait(); `operation` is null for an
  // empty handle. wait<T> returns the operation's Result<T>.
  static OperationStatus status(const OperationState* operation) noexcept;
  static void cancel(OperationState* operation) noexcept;
  template <typename T>
  static Result<T> wait(OperationState* operation);

  // Worker-thread body of one operation.
  static void run(const std::shared_ptr<OperationState>& operation) noexcept;

  // Completes a Pending operation as Cancelled. Returns false if a worker has
  // already taken it or it is finished.
  static bool cancel_pending(OperationState& operation) noexcept;

  // Sets the cancellation flag and wakes the operation if a test hook has
  // paused it.
  static void request_cancel(OperationState& operation) noexcept;

  // Makes the branch Ready, records the result, and wakes waiters. `result`
  // is of the operation's job kind.
  static void complete(OperationState& operation,
                       OperationResult result) noexcept;

  // `error` as a result of the operation's job kind.
  static OperationResult failure(const OperationState& operation,
                                 Error error) noexcept;

  // The Cancelled result of the operation's job kind; `when` completes the
  // message.
  static OperationResult cancelled(const OperationState& operation,
                                   const char* when) noexcept;

  // Test pause point; returns at once unless a TestHooks pause is armed for
  // this point.
  static void pause(OperationState& operation,
                    AsyncPoint point,
                    std::size_t token_count) noexcept;
};

// Raised inside the reference advance when a cancellation check stops it.
class AdvanceCancelled : public std::exception {
 public:
  const char* what() const noexcept override { return "advance cancelled"; }
};

// The worker threads of one runtime. Threads start on the first submit and
// are joined by shutdown(). Each queued operation belongs to a different
// branch (a branch has at most one outstanding operation), so the queue is
// bounded by the number of live branches.
class AsyncExecutor {
 public:
  using OperationPtr = std::shared_ptr<OperationState>;

  explicit AsyncExecutor(std::size_t thread_count)
      : thread_count_(thread_count) {}
  AsyncExecutor(const AsyncExecutor&) = delete;
  AsyncExecutor& operator=(const AsyncExecutor&) = delete;
  ~AsyncExecutor() { shutdown(); }

  // Queues `operation`. Returns false after shutdown. Throws
  // std::system_error or std::bad_alloc, with nothing queued, when no worker
  // thread can be started or the queue cannot grow.
  bool submit(OperationPtr operation) {
    std::unique_lock lock(mutex_);
    if (stopping_) {
      return false;
    }
    if (threads_.empty()) {
      running_.reserve(thread_count_);
      threads_.reserve(thread_count_);
      try {
        for (std::size_t index = 0; index < thread_count_; ++index) {
          threads_.emplace_back([this] { work(); });
        }
      } catch (...) {
        // Keep whatever threads did start; fail only if there are none.
        if (threads_.empty()) {
          throw;
        }
      }
    }
    queue_.push_back(std::move(operation));
    lock.unlock();
    condition_.notify_one();
    return true;
  }

  // Cancels queued operations, asks running ones to cancel, and joins the
  // threads. Idempotent; nothing can be submitted afterwards.
  void shutdown() noexcept {
    std::deque<OperationPtr> queued;
    std::vector<std::thread> threads;
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      queued.swap(queue_);
      for (const auto& operation : running_) {
        OperationRunner::request_cancel(*operation);
      }
      threads.swap(threads_);
    }
    condition_.notify_all();
    for (const auto& operation : queued) {
      OperationRunner::request_cancel(*operation);
      OperationRunner::cancel_pending(*operation);
    }
    for (auto& thread : threads) {
      try {
        if (thread.get_id() == std::this_thread::get_id()) {
          thread.detach();
        } else {
          thread.join();
        }
      } catch (const std::system_error&) {
        // Nothing sensible remains to do for a thread that cannot be joined.
      }
    }
  }

 private:
  void work() noexcept {
    std::unique_lock lock(mutex_);
    for (;;) {
      condition_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) {
        return;
      }
      OperationPtr operation = std::move(queue_.front());
      queue_.pop_front();
      // Capacity for every worker was reserved before the threads started.
      running_.push_back(operation);
      lock.unlock();
      OperationRunner::run(operation);
      lock.lock();
      const auto found =
          std::find(running_.begin(), running_.end(), operation);
      if (found != running_.end()) {
        *found = std::move(running_.back());
        running_.pop_back();
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<OperationPtr> queue_;
  std::vector<OperationPtr> running_;
  std::vector<std::thread> threads_;
  std::size_t thread_count_;
  bool stopping_ = false;
};

}  // namespace detail

struct RuntimeContext {
  static constexpr std::uint64_t kNoBranchSlot =
      std::numeric_limits<std::uint64_t>::max();

  struct BranchSlot {
    std::uint64_t generation = 0;
    bool active = false;
    bool exhausted = false;
    std::uint64_t next_free = kNoBranchSlot;
  };

  explicit RuntimeContext(Config config_value,
                          std::shared_ptr<detail::Backend> backend_value = {})
      : config(std::move(config_value)),
        ledger(config.max_live_state_bytes),
        backend(std::move(backend_value)),
        root_split_forks(std::make_shared<std::atomic<std::uint64_t>>(0)),
        executor(config.async_worker_threads) {}

  Config config;
  detail::StorageLedger ledger;
  // Null for the built-in reference model.
  std::shared_ptr<detail::Backend> backend;
  // Split-fork counter shared by every root snapshot of this runtime, so
  // that two root_snapshot() handles do not hand out the same child streams.
  std::shared_ptr<std::atomic<std::uint64_t>> root_split_forks;
  // Shut down by the owning Runtime before it releases the context.
  detail::AsyncExecutor executor;
  mutable std::mutex registry_mutex;
  std::vector<BranchSlot> branch_slots;
  std::uint64_t free_branch_head = kNoBranchSlot;
  std::uint64_t next_snapshot_id = 1;

  void release_branch_slot(std::uint64_t id,
                           std::uint64_t generation) noexcept {
    std::lock_guard lock(registry_mutex);
    if (id >= branch_slots.size()) {
      return;
    }
    auto& slot = branch_slots[id];
    if (!slot.active || slot.generation != generation) {
      return;
    }
    slot.active = false;
    if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
      slot.exhausted = true;
      slot.next_free = kNoBranchSlot;
    } else {
      slot.next_free = free_branch_head;
      free_branch_head = id;
    }
  }
};

struct Branch::Control {
  explicit Control(std::shared_ptr<RuntimeContext> context_value,
                   std::uint64_t branch_id,
                   std::uint64_t branch_generation,
                   Snapshot::State initial_state)
      : context(std::move(context_value)),
        id(branch_id),
        generation(branch_generation),
        state(std::move(initial_state)) {}

  std::shared_ptr<RuntimeContext> context;
  std::uint64_t id = 0;
  std::uint64_t generation = 0;
  // Guards `status` and `abandon_requested`, and `state` while the branch is
  // not Advancing. Held only for short sections. While the branch is
  // Advancing, `state` belongs to the advance in progress and nothing else
  // reads or writes it.
  mutable std::mutex mutex;
  // The handle was destroyed or overwritten while the branch was Advancing.
  bool abandon_requested = false;

  enum class Status { Ready, Advancing, Kept, Discarded };
  Status status = Status::Ready;
  Snapshot::State state;
};

// The shared state of one asynchronous operation, behind an Operation or a
// SampleOperation handle.
struct detail::OperationState {
  // The job's alternative index of an advance and of a generation; the
  // result has the same index.
  static constexpr std::size_t kAdvance = 0;
  static constexpr std::size_t kGenerate = 1;

  // Reset when the operation completes.
  std::shared_ptr<detail::OperationRunner::Control> control;
  std::shared_ptr<TestHooks> hooks;
  // The operation's own copy of the tokens to apply or of the sampling
  // configuration. Its buffers are released when the operation completes;
  // its alternative is kept.
  std::variant<std::vector<TokenId>, SamplingConfig> job;
  std::atomic<bool> cancel_requested{false};
  std::atomic<OperationStatus> status{OperationStatus::Pending};

  std::mutex mutex;
  std::condition_variable done_condition;
  // Set by the worker that takes the operation, or by a cancel that
  // completes it before any worker took it; whichever comes first.
  bool claimed = false;
  bool done = false;
  // Set once, by complete(), with the alternative index of `job`.
  std::optional<detail::OperationResult> result;
};

const char* to_string(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::InvalidArgument:
      return "invalid_argument";
    case ErrorCode::InvalidHandle:
      return "invalid_handle";
    case ErrorCode::StaleHandle:
      return "stale_handle";
    case ErrorCode::WrongRuntime:
      return "wrong_runtime";
    case ErrorCode::Busy:
      return "busy";
    case ErrorCode::InvalidToken:
      return "invalid_token";
    case ErrorCode::PositionLimit:
      return "position_limit";
    case ErrorCode::ResourceExhausted:
      return "resource_exhausted";
    case ErrorCode::InternalFailure:
      return "internal_failure";
    case ErrorCode::Cancelled:
      return "cancelled";
  }
  return "unknown";
}

// The state's storage blocks report their release to the ledger in the
// runtime context, and a snapshot may hold the last reference to that
// context after its Runtime is gone. Every way of letting go of a state
// therefore releases the state before the context: reset() explicitly, the
// destructor by member order, and assignment by building the new value in a
// temporary, swapping, and letting the temporary's destructor release the old
// value. The swap also makes self-assignment harmless.
void Snapshot::reset() noexcept {
  state_.reset();
  context_.reset();
  id_ = 0;
}

Snapshot& Snapshot::operator=(const Snapshot& other) noexcept {
  Snapshot copy(other);
  context_.swap(copy.context_);
  state_.swap(copy.state_);
  std::swap(id_, copy.id_);
  return *this;
}

Snapshot& Snapshot::operator=(Snapshot&& other) noexcept {
  Snapshot moved(std::move(other));
  context_.swap(moved.context_);
  state_.swap(moved.state_);
  std::swap(id_, moved.id_);
  return *this;
}

namespace {

// The reason `config` is invalid, or null if it is valid.
const char* config_error(const Config& config) noexcept {
  if (config.vocabulary_size == 0) {
    return "vocabulary_size must be greater than zero";
  }
  if (config.recurrent_width == 0) {
    return "recurrent_width must be greater than zero";
  }
  if (config.recurrent_width > kMaxRecurrentWidth) {
    return "recurrent_width must be at most PTRDIFF_MAX / 8";
  }
  if (config.adapter_id.empty()) {
    return "adapter_id must not be empty";
  }
  if (config.storage_mode != StorageMode::EagerCopy &&
      config.storage_mode != StorageMode::Shared) {
    return "storage_mode must be EagerCopy or Shared";
  }
  if (config.async_worker_threads == 0) {
    return "async_worker_threads must be at least 1";
  }
  if (config.attention_page_tokens == 0) {
    return "attention_page_tokens must be greater than zero";
  }
  if (config.attention_page_tokens > kMaxAttentionPageTokens) {
    return "attention_page_tokens must be at most PTRDIFF_MAX / 4";
  }
  if (config.window_tokens > kMaxWindowTokens) {
    return "window_tokens must be at most 1048576";
  }
  return nullptr;
}

std::shared_ptr<detail::TokenPage> allocate_page(RuntimeContext& context) {
  return std::make_shared<detail::TokenPage>(
      context.ledger, context.config.attention_page_tokens);
}

std::shared_ptr<detail::RecurrentBuffer> allocate_recurrent(
    RuntimeContext& context,
    std::span<const std::int64_t> initial) {
  return std::make_shared<detail::RecurrentBuffer>(context.ledger, initial);
}

std::shared_ptr<detail::WindowBuffer> allocate_window(
    RuntimeContext& context,
    std::span<const std::int64_t> initial) {
  return std::make_shared<detail::WindowBuffer>(context.ledger, initial);
}

std::shared_ptr<Snapshot::State> make_root_state(RuntimeContext& context) {
  auto state = std::make_shared<Snapshot::State>();
  const std::vector<std::int64_t> zeros(context.config.recurrent_width, 0);
  state->recurrent = allocate_recurrent(context, zeros);
  state->rng_state = context.config.seed;
  state->split_forks = context.root_split_forks;
  if (context.config.window_tokens != 0) {
    const std::vector<std::int64_t> empty_window(context.config.window_tokens,
                                                 0);
    state->window = allocate_window(context, empty_window);
  }
  return state;
}

// Ring slot of the window entry at `position`.
std::size_t window_slot(std::uint64_t position, std::size_t window) noexcept {
  return static_cast<std::size_t>(position % window);
}

// Window entry of `token` applied at `position`, where `recurrent0` is the
// first recurrent value before the token. Because it depends on recurrent
// state, the window cannot be rebuilt from the token history alone.
std::int64_t window_entry(TokenId token,
                          std::uint64_t position,
                          std::int64_t recurrent0) noexcept {
  return static_cast<std::int64_t>(
      splitmix64(((static_cast<std::uint64_t>(token) + 1ULL) * kMixConstant) ^
                 (position * kPositionMix) ^
                 static_cast<std::uint64_t>(recurrent0)) %
      kRecurrentModulus);
}

// Convolution over the newest min(count, window) entries before position
// `count`: the sum of (j + 1) * entry(count - 1 - j) mod P, so the newest
// entry has weight 1 and the result depends on the order of the entries.
// `entry_at(q)` returns the entry of position q.
template <typename EntryAt>
std::int64_t window_conv(std::uint64_t count,
                         std::size_t window,
                         EntryAt&& entry_at) {
  const std::uint64_t n = std::min<std::uint64_t>(count, window);
  std::uint64_t sum = 0;
  for (std::uint64_t j = 0; j < n; ++j) {
    const auto entry = static_cast<std::uint64_t>(entry_at(count - 1 - j));
    sum = (sum + ((j + 1) % kRecurrentModulus) * entry) % kRecurrentModulus;
  }
  return static_cast<std::int64_t>(sum);
}

std::size_t filled_tokens(std::uint64_t remaining, std::size_t page_tokens) {
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(remaining, page_tokens));
}

// Copies every component into storage owned only by the result and reports
// the number of bytes copied. The sampling stream is copied too; the Split
// fork counter is not (see Snapshot::State::split_forks).
Snapshot::State deep_copy(RuntimeContext& context,
                          const Snapshot::State& source,
                          std::uint64_t& copied_bytes) {
  const std::size_t page_tokens = context.config.attention_page_tokens;
  Snapshot::State copy;
  copy.position = source.position;
  copy.rng_state = source.rng_state;
  copy.sampling = source.sampling;
  copy.pages.reserve(source.pages.size());
  std::uint64_t remaining = source.position;
  std::uint64_t bytes = 0;
  for (const auto& page : source.pages) {
    const std::size_t filled = filled_tokens(remaining, page_tokens);
    auto fresh = allocate_page(context);
    std::copy_n(page->tokens.begin(), filled, fresh->tokens.begin());
    copy.pages.push_back(std::move(fresh));
    bytes += static_cast<std::uint64_t>(filled) * sizeof(TokenId);
    remaining -= filled;
  }
  copy.recurrent = allocate_recurrent(context, source.recurrent->values);
  bytes += static_cast<std::uint64_t>(source.recurrent->values.size()) *
           sizeof(std::int64_t);
  if (source.window) {
    // Slots are copied in place: the slot of a position is fixed by the
    // position alone.
    copy.window = allocate_window(context, source.window->slots);
    bytes += static_cast<std::uint64_t>(source.window->slots.size()) *
             sizeof(std::int64_t);
  }
  copied_bytes = bytes;
  return copy;
}

StateView view_of(const Snapshot::State& state, const Config& config) {
  const std::size_t page_tokens = config.attention_page_tokens;
  StateView view;
  view.position = state.position;
  view.attention_tokens.reserve(static_cast<std::size_t>(state.position));
  std::uint64_t remaining = state.position;
  for (const auto& page : state.pages) {
    const std::size_t filled = filled_tokens(remaining, page_tokens);
    view.attention_tokens.insert(
        view.attention_tokens.end(), page->tokens.begin(),
        page->tokens.begin() + static_cast<std::ptrdiff_t>(filled));
    remaining -= filled;
  }
  view.recurrent_state = state.recurrent->values;
  view.rng_state = state.rng_state;
  view.sampling = state.sampling;
  if (state.window) {
    const std::size_t window = config.window_tokens;
    const std::uint64_t n = std::min<std::uint64_t>(state.position, window);
    view.window_state.reserve(static_cast<std::size_t>(n));
    for (std::uint64_t q = state.position - n; q < state.position; ++q) {
      view.window_state.push_back(
          state.window->slots.at(window_slot(q, window)));
    }
  }
  return view;
}

// `window_conv` is the window convolution at `position`; 0 without a window,
// which leaves the logits exactly as without the component.
std::vector<float> logits_for(std::uint64_t position,
                              std::uint64_t rng_state,
                              std::span<const std::int64_t> recurrent_state,
                              std::int64_t window_conv,
                              const Config& config) {
  std::vector<float> logits(config.vocabulary_size, 0.0F);
  for (std::uint32_t token = 0; token < config.vocabulary_size; ++token) {
    const std::size_t recurrent_index =
        static_cast<std::size_t>(token) % recurrent_state.size();
    const auto recurrent =
        static_cast<std::uint64_t>(recurrent_state[recurrent_index]);
    const std::uint64_t mixed =
        splitmix64(rng_state ^
                   (static_cast<std::uint64_t>(token) * kMixConstant) ^
                   recurrent ^ (position * kPositionMix)) ^
        (static_cast<std::uint64_t>(window_conv) * kWindowMix);
    const auto bucket = static_cast<std::uint32_t>(mixed % 2'000'001ULL);
    logits[token] = static_cast<float>(bucket) / 100'000.0F - 10.0F;
  }
  return logits;
}

// Applies one token at `position` to the recurrent and sampling components.
// `window_conv` is the window convolution including this token's entry (0
// without a window). The caller writes the token into the attention history
// and the window separately.
void apply_token(std::span<std::int64_t> recurrent_state,
                 std::uint64_t& rng_state,
                 std::uint64_t position,
                 TokenId token,
                 std::int64_t window_conv) {
  for (std::size_t index = 0; index < recurrent_state.size(); ++index) {
    const auto prior = static_cast<std::uint64_t>(recurrent_state[index]);
    const auto contribution =
        (static_cast<std::uint64_t>(token) + 1ULL) * (index + 1ULL) + position +
        static_cast<std::uint64_t>(window_conv);
    recurrent_state[index] = static_cast<std::int64_t>(
        (prior * 1'315'423'911ULL + contribution) % kRecurrentModulus);
  }
  rng_state = splitmix64(rng_state ^ (static_cast<std::uint64_t>(token) + 1ULL) ^
                         (position * kMixConstant));
}

// One reference-model advance of a branch, staged outside its published
// state.
//
// apply() stages one token, logits() computes the logits at the staged
// boundary, and commit() publishes every component at that boundary and
// cannot fail. The caller may run checks (failure injection, cancellation,
// choosing the next token) between apply() calls. Destroying a stage without
// commit() leaves the branch at its prior boundary, and the staged storage is
// reclaimed with the stage; apply() and logits() may throw.
//
// Every model component is staged in the same three steps:
//   begin    before the first token: decide whether the published storage is
//            exclusive to this branch or must be copied on write;
//   write    stage one token;
//   publish  in commit(), move the staged storage into the published state.
// Writes never touch storage another snapshot or branch can observe: an
// exclusively owned tail page is written only at slots beyond the published
// position, a recurrent buffer that is not copied is staged in a private
// working copy, and the entries for a window ring that is not copied are
// staged in an overlay that commit() writes into the ring.
class ReferenceStage {
 public:
  // At most `capacity` tokens can be applied. The capacity bounds only the
  // window overlay, min(capacity, W) entries; nothing else is sized by it, so
  // a generation allowed many tokens that stops after a few allocates for the
  // few. apply() grows the page-table reservation as pages are added, so that
  // commit() does not allocate.
  ReferenceStage(RuntimeContext& context,
                 Snapshot::State& published,
                 std::size_t capacity)
      : context_(context),
        published_(published),
        capacity_(capacity),
        position_(published.position),
        rng_state_(published.rng_state) {
    begin_attention();
    begin_recurrent();
    begin_window();
  }

  ReferenceStage(const ReferenceStage&) = delete;
  ReferenceStage& operator=(const ReferenceStage&) = delete;

  // Stages `token` at position(). Throws BudgetExhausted or std::bad_alloc if
  // copy-on-write or a new page cannot be allocated.
  void apply(TokenId token) {
    if (applied_ == capacity_) {
      throw std::logic_error("staged more tokens than reserved");
    }
    if (applied_ == 0) {
      stage_recurrent_copy();
      stage_window_copy();
    }
    write_attention(token);
    const std::int64_t conv = write_window(token);
    apply_token(recurrent_.values, rng_state_, position_, token, conv);
    ++position_;
    ++applied_;
  }

  [[nodiscard]] std::size_t applied() const noexcept { return applied_; }
  [[nodiscard]] std::uint64_t position() const noexcept { return position_; }

  // Logits at the staged boundary.
  [[nodiscard]] std::vector<float> logits() const {
    const std::span<const std::int64_t> recurrent =
        applied_ == 0
            ? std::span<const std::int64_t>(published_.recurrent->values)
            : std::span<const std::int64_t>(recurrent_.values);
    std::int64_t conv = 0;
    if (window_.size != 0) {
      conv = window_conv(position_, window_.size,
                         [this](std::uint64_t q) { return staged_entry(q); });
    }
    return logits_for(position_, rng_state_, recurrent, conv, context_.config);
  }

  // Publishes attention, recurrent, window, and scalar state at the same
  // boundary and records the bytes copied on write.
  void commit() noexcept {
    publish_attention();
    publish_recurrent();
    publish_window();
    published_.position = position_;
    published_.rng_state = rng_state_;
    context_.ledger.record_copy(detail::CopyKind::Mutation, copied_bytes_);
  }

 private:
  struct Attention {
    std::size_t page_tokens = 0;
    std::size_t published_pages = 0;
    // The published tail page is referenced only by this branch.
    bool tail_exclusive = false;
    // Copy of a shared, partially filled published tail page.
    std::shared_ptr<detail::TokenPage> cow_tail;
    // Pages beyond the published ones, in order.
    std::vector<std::shared_ptr<detail::TokenPage>> new_pages;
  };

  struct Recurrent {
    // The published buffer is referenced only by this branch.
    bool exclusive = false;
    // Copy of a shared published buffer, made at the first token.
    std::shared_ptr<detail::RecurrentBuffer> fresh;
    // Private working copy of an exclusive published buffer.
    std::vector<std::int64_t> working;
    // The staged values: `fresh` or `working`, once the first token applies.
    std::span<std::int64_t> values;
  };

  struct Window {
    // Config::window_tokens, or 0 when the state has no window.
    std::size_t size = 0;
    // The published ring is referenced only by this branch.
    bool exclusive = false;
    // Copy of a shared published ring, made at the first token and written
    // directly; it replaces the published ring at commit.
    std::shared_ptr<detail::WindowBuffer> fresh;
    // Entries staged for an exclusive published ring, which is not written
    // before commit. The entry of staged position q is at
    // (q - start) mod overlay.size(); overlay.size() is min(capacity, W), so
    // it holds the newest entry of every residue the advance can still read.
    std::vector<std::int64_t> overlay;
    std::uint64_t start = 0;
  };

  void begin_attention() noexcept {
    attention_.page_tokens = context_.config.attention_page_tokens;
    attention_.published_pages = published_.pages.size();
    // A page or buffer referenced only by this branch can be updated without
    // a copy. Owner counts can only fall while this branch is Advancing.
    attention_.tail_exclusive = attention_.published_pages != 0 &&
                                published_.pages.back().use_count() == 1;
  }

  // Adds a staged page after the published ones. The published page table
  // is reserved for it first, growing geometrically, so that
  // publish_attention() can append every staged page without allocating.
  // Reserving changes only the table's capacity, never its contents, and the
  // table belongs to this advance while the branch is Advancing. On failure
  // nothing is staged and the page is released.
  void add_page() {
    auto page = allocate_page(context_);
    const std::size_t needed =
        attention_.published_pages + attention_.new_pages.size() + 1;
    if (published_.pages.capacity() < needed) {
      published_.pages.reserve(
          std::max(needed, 2 * published_.pages.capacity()));
    }
    attention_.new_pages.push_back(std::move(page));
  }

  // Whether the published `block` is referenced only by this branch, so that
  // this advance may write it in place at its commit.
  //
  // use_count() == 1 alone is not enough. It is a relaxed load: it shows
  // that every other owner has released its reference, but it orders
  // nothing. Another thread may have read the block through a snapshot (for
  // example inspect(snapshot)) and then dropped that snapshot, with no mutex
  // in common with this advance, and without an ordering those reads and the
  // in-place writes below would be a data race.
  //
  // Taking a second reference and dropping it again provides the ordering.
  // In the standard libraries the reference count is changed only by
  // read-modify-write operations: relaxed increments, and acquire-release
  // decrements (the decrement must order every owner's use before the
  // deleter). An earlier owner's releasing decrement therefore heads a
  // release sequence that contains every later change of the count,
  // including the increment of the copy below; the copy's decrement is an
  // acquire that reads that increment, so it synchronizes with the earlier
  // owner's release. Everything the earlier owner did before releasing its
  // reference then happens before everything this advance does afterwards.
  // No other reference can appear meanwhile: while the branch is Advancing
  // only it can copy the reference, so the count can only fall. A bare
  // acquire fence after use_count() would rely on use_count() being an
  // atomic load, which the standard does not specify, and ThreadSanitizer
  // does not model fences, so it would still report the race.
  //
  // Attention pages need no such step: an exclusive tail page is written
  // only at slots at or beyond the published position, which no other state
  // has read (see TokenPage).
  template <typename Block>
  [[nodiscard]] static bool exclusively_owned(
      const std::shared_ptr<Block>& block) noexcept {
    if (block.use_count() != 1) {
      return false;
    }
    const std::shared_ptr<Block> acquire = block;
    return true;
  }

  void begin_recurrent() noexcept {
    recurrent_.exclusive = exclusively_owned(published_.recurrent);
  }

  void begin_window() noexcept {
    if (!published_.window) {
      return;
    }
    window_.size = context_.config.window_tokens;
    window_.start = position_;
    // As for the other components, owner counts can only fall while this
    // branch is Advancing.
    window_.exclusive = exclusively_owned(published_.window);
  }

  // Called before the first token is applied.
  void stage_window_copy() {
    if (window_.size == 0) {
      return;
    }
    if (window_.exclusive) {
      window_.overlay.assign(
          static_cast<std::size_t>(
              std::min<std::uint64_t>(capacity_, window_.size)),
          0);
    } else {
      // First independent mutation of a shared ring: copy all of it, slot
      // for slot.
      window_.fresh = allocate_window(context_, published_.window->slots);
      copied_bytes_ += static_cast<std::uint64_t>(window_.size) *
                       sizeof(std::int64_t);
    }
  }

  // The window entry of position q, for position() - W <= q < position(), as
  // staged by this advance. For q >= start the overlay entry was written
  // when q was staged and not overwritten since: the next position that
  // shares it is q + overlay.size(), which is either q + W (outside the
  // window) or beyond start + capacity (never staged). This holds however
  // many of the reserved tokens have been applied.
  [[nodiscard]] std::int64_t staged_entry(std::uint64_t q) const {
    const std::size_t slot = window_slot(q, window_.size);
    if (window_.fresh) {
      return window_.fresh->slots.at(slot);
    }
    if (q >= window_.start) {
      return window_.overlay.at(static_cast<std::size_t>(
          (q - window_.start) % window_.overlay.size()));
    }
    return published_.window->slots.at(slot);
  }

  // Stages the window entry of `token` at position() and returns the
  // convolution that includes it; 0 without a window.
  std::int64_t write_window(TokenId token) {
    if (window_.size == 0) {
      return 0;
    }
    const std::int64_t entry =
        window_entry(token, position_, recurrent_.values[0]);
    if (window_.fresh) {
      window_.fresh->slots.at(window_slot(position_, window_.size)) = entry;
    } else {
      window_.overlay.at(static_cast<std::size_t>(
          (position_ - window_.start) % window_.overlay.size())) = entry;
    }
    return window_conv(position_ + 1, window_.size,
                       [this](std::uint64_t q) { return staged_entry(q); });
  }

  void publish_window() noexcept {
    if (window_.fresh) {
      published_.window = std::move(window_.fresh);
      return;
    }
    if (window_.size == 0 || applied_ == 0) {
      return;
    }
    // The newest min(applied_, W) staged positions, each into its own slot.
    // The overlay holds min(capacity_, W) entries, so it can be larger than
    // the number of tokens applied when the advance stopped early; only
    // positions this advance staged are published. Each of them is still
    // in the overlay: positions q and q + overlay.size() share an entry,
    // and q + overlay.size() >= q + W or is beyond the applied tokens.
    // Indexing is in range: start <= q < position_ and q mod W < W.
    const std::size_t entries = window_.overlay.size();
    const std::uint64_t publish =
        std::min<std::uint64_t>(applied_, entries);
    std::vector<std::int64_t>& slots = published_.window->slots;
    for (std::uint64_t q = position_ - publish; q < position_; ++q) {
      slots[window_slot(q, window_.size)] =
          window_.overlay[static_cast<std::size_t>((q - window_.start) %
                                                   entries)];
    }
  }

  // Called before the first token is applied.
  void stage_recurrent_copy() {
    if (recurrent_.exclusive) {
      recurrent_.working = published_.recurrent->values;
      recurrent_.values = recurrent_.working;
    } else {
      // First independent mutation of shared recurrent state: copy it.
      recurrent_.fresh =
          allocate_recurrent(context_, published_.recurrent->values);
      recurrent_.values = recurrent_.fresh->values;
      copied_bytes_ += static_cast<std::uint64_t>(recurrent_.values.size()) *
                       sizeof(std::int64_t);
    }
  }

  void write_attention(TokenId token) {
    const std::size_t page_tokens = attention_.page_tokens;
    const auto page_index = static_cast<std::size_t>(position_ / page_tokens);
    const auto slot = static_cast<std::size_t>(position_ % page_tokens);
    detail::TokenPage* page = nullptr;
    if (page_index < attention_.published_pages) {
      // Only the published tail page can still have free slots.
      if (attention_.tail_exclusive) {
        page = published_.pages.back().get();
      } else {
        if (!attention_.cow_tail) {
          const auto filled =
              static_cast<std::size_t>(published_.position % page_tokens);
          attention_.cow_tail = allocate_page(context_);
          std::copy_n(published_.pages.back()->tokens.begin(), filled,
                      attention_.cow_tail->tokens.begin());
          copied_bytes_ += static_cast<std::uint64_t>(filled) * sizeof(TokenId);
        }
        page = attention_.cow_tail.get();
      }
    } else {
      const std::size_t staged_index = page_index - attention_.published_pages;
      if (staged_index == attention_.new_pages.size()) {
        add_page();
      }
      page = attention_.new_pages[staged_index].get();
    }
    page->tokens[slot] = token;
  }

  void publish_attention() noexcept {
    if (attention_.cow_tail) {
      published_.pages.back() = std::move(attention_.cow_tail);
    }
    for (auto& page : attention_.new_pages) {
      published_.pages.push_back(std::move(page));
    }
  }

  void publish_recurrent() noexcept {
    if (recurrent_.fresh) {
      published_.recurrent = std::move(recurrent_.fresh);
    } else if (applied_ != 0) {
      std::copy(recurrent_.working.begin(), recurrent_.working.end(),
                published_.recurrent->values.begin());
    }
  }

  RuntimeContext& context_;
  Snapshot::State& published_;
  std::size_t capacity_;
  Attention attention_;
  Recurrent recurrent_;
  Window window_;
  std::uint64_t position_;
  std::uint64_t rng_state_;
  std::size_t applied_ = 0;
  std::uint64_t copied_bytes_ = 0;
};

}  // namespace

void Branch::abandon_noexcept() noexcept {
  if (!control_ || !active_) {
    return;
  }
  // Declared before the lock so the released storage is freed after unlock.
  Snapshot::State released;
  // Every section that holds this mutex is short (no model work), so this
  // waits briefly at most.
  std::lock_guard lock(control_->mutex);
  if (control_->status == Branch::Control::Status::Ready) {
    control_->status = Branch::Control::Status::Discarded;
    released = std::move(control_->state);
    control_->state = Snapshot::State{};
    control_->context->release_branch_slot(control_->id, control_->generation);
  } else if (control_->status == Branch::Control::Status::Advancing) {
    // The advance in progress discards the branch when it ends.
    control_->abandon_requested = true;
  }
}

Branch::~Branch() { abandon_noexcept(); }

Branch::Branch(Branch&& other) noexcept
    : control_(std::move(other.control_)),
      id_(other.id_),
      generation_(other.generation_),
      active_(other.active_) {
  other.id_ = 0;
  other.generation_ = 0;
  other.active_ = false;
}

Branch& Branch::operator=(Branch&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  abandon_noexcept();
  control_ = std::move(other.control_);
  id_ = other.id_;
  generation_ = other.generation_;
  active_ = other.active_;
  other.id_ = 0;
  other.generation_ = 0;
  other.active_ = false;
  return *this;
}

Runtime::Runtime() : Runtime(Config{}) {}

Runtime::Runtime(Config config) {
  if (const char* reason = config_error(config)) {
    throw std::invalid_argument(reason);
  }
  context_ = std::make_shared<RuntimeContext>(std::move(config));
}

Runtime::Runtime(std::shared_ptr<RuntimeContext> context)
    : context_(std::move(context)) {}

Runtime::~Runtime() {
  if (context_) {
    context_->executor.shutdown();
  }
}

Runtime& Runtime::operator=(Runtime&& other) noexcept {
  if (this != &other) {
    if (context_) {
      context_->executor.shutdown();
    }
    context_ = std::move(other.context_);
  }
  return *this;
}

Result<Runtime> Runtime::create(Config config) {
  if (const char* reason = config_error(config)) {
    return make_error(ErrorCode::InvalidArgument, reason);
  }
  try {
    return Runtime(std::make_shared<RuntimeContext>(std::move(config)));
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate runtime context");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create runtime: ", exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "unable to create runtime");
  }
}

const Config& Runtime::config() const noexcept {
  if (!context_) {
    // A moved-from runtime has no context. The default Config allocates
    // nothing (its adapter_id fits in the string's inline buffer), so this
    // initialization cannot throw.
    static const Config empty;
    return empty;
  }
  return context_->config;
}

Result<Snapshot> Runtime::root_snapshot() const {
  if (!context_) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  std::uint64_t id = 0;
  {
    std::lock_guard lock(context_->registry_mutex);
    id = context_->next_snapshot_id++;
  }
  try {
    if (context_->backend) {
      auto backend_state = context_->backend->make_root();
      if (!backend_state) {
        return copy_error(backend_state.error());
      }
      auto state = std::make_shared<Snapshot::State>();
      state->backend = std::move(backend_state).value();
      state->split_forks = context_->root_split_forks;
      return Snapshot(std::move(state), context_, id);
    }
    return Snapshot(make_root_state(*context_), context_, id);
  } catch (const detail::BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by root snapshot state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate root snapshot state");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create root snapshot state: ",
                      exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create root snapshot state");
  }
}

Result<Branch> Runtime::fork(const Snapshot& snapshot) const {
  return fork(snapshot, ForkOptions{});
}

Result<Branch> Runtime::fork(const Snapshot& snapshot,
                             const ForkOptions& options) const {
  if (!context_) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  if (!snapshot.valid()) {
    return make_error(ErrorCode::InvalidHandle, "snapshot handle is empty");
  }
  if (snapshot.context_.get() != context_.get()) {
    return make_error(ErrorCode::WrongRuntime,
                      "snapshot belongs to a different runtime");
  }
  if (options.stream != StreamMode::Split &&
      options.stream != StreamMode::Clone &&
      options.stream != StreamMode::Seed) {
    return make_error(ErrorCode::InvalidArgument,
                      "fork stream mode must be Split, Clone or Seed");
  }
  if (options.stream != StreamMode::Seed && options.seed != 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "a fork seed is allowed only with StreamMode::Seed");
  }
  const Snapshot::State& source = *snapshot.state_;
  if (options.stream == StreamMode::Split && !source.split_forks) {
    return make_error(ErrorCode::InternalFailure,
                      "snapshot state has no split fork counter");
  }

  // A test hook that forces generation 0 is rejected, and used up, before
  // any work. Any other forced generation is consumed only by the fork that
  // takes it, below, once that fork can no longer fail.
  const std::shared_ptr<TestHooks>& hooks = context_->config.test_hooks;
  if (hooks) {
    std::lock_guard lock(hooks->state_->mutex);
    if (hooks->state_->generation_override == std::uint64_t{0}) {
      hooks->state_->generation_override.reset();
      return make_error(ErrorCode::InvalidArgument,
                        "branch generation must be greater than zero");
    }
  }

  // Build the branch's initial state and record before reserving a slot, so
  // that a failed copy or allocation leaves the registry untouched. Shared
  // mode only copies page references.
  std::shared_ptr<Branch::Control> control;
  std::uint64_t copied_bytes = 0;
  try {
    Snapshot::State initial_state;
    if (context_->backend) {
      auto backend_state = context_->backend->fork(*snapshot.state_->backend);
      if (!backend_state) {
        return copy_error(backend_state.error());
      }
      initial_state.position = source.position;
      initial_state.backend = std::move(backend_state).value();
    } else if (context_->config.storage_mode == StorageMode::EagerCopy) {
      initial_state = deep_copy(*context_, source, copied_bytes);
    } else {
      initial_state = source;
    }
    // A branch never holds a fork counter (see Snapshot::State).
    initial_state.split_forks.reset();
    // Split replaces this below, once the fork can no longer fail.
    initial_state.sampling = source.sampling;
    if (options.stream == StreamMode::Seed) {
      initial_state.sampling = SamplingStream{options.seed, 0, 0};
    }
    // The slot id and generation are set once the slot is claimed.
    control = std::make_shared<Branch::Control>(context_, 0, 0,
                                                std::move(initial_state));
  } catch (const detail::BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by eager branch state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate branch state");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create branch state: ", exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create branch state");
  }

  std::uint64_t id = 0;
  std::uint64_t generation = 0;
  try {
    std::lock_guard lock(context_->registry_mutex);
    while (context_->free_branch_head != RuntimeContext::kNoBranchSlot &&
           context_->branch_slots[context_->free_branch_head].exhausted) {
      context_->free_branch_head =
          context_->branch_slots[context_->free_branch_head].next_free;
    }
    const bool new_slot =
        context_->free_branch_head == RuntimeContext::kNoBranchSlot;
    if (new_slot &&
        context_->branch_slots.size() == context_->branch_slots.capacity()) {
      // Grow now, so that claiming the slot below cannot fail.
      context_->branch_slots.reserve(
          std::max<std::size_t>(4, 2 * context_->branch_slots.capacity()));
    }
    // Nothing below fails except the defensive check of a malformed forced
    // generation, so the hook is consumed here.
    std::optional<std::uint64_t> forced_generation;
    if (hooks) {
      forced_generation = hooks->consume_generation_override();
      if (forced_generation == std::uint64_t{0}) {
        // Armed again since the check above.
        return make_error(ErrorCode::InvalidArgument,
                          "branch generation must be greater than zero");
      }
    }
    if (new_slot) {
      id = context_->branch_slots.size();
      context_->branch_slots.push_back({});
    } else {
      id = context_->free_branch_head;
      context_->free_branch_head = context_->branch_slots[id].next_free;
    }
    auto& slot = context_->branch_slots[id];
    slot.next_free = RuntimeContext::kNoBranchSlot;
    if (forced_generation) {
      slot.generation = *forced_generation - 1;
      slot.exhausted = false;
    }
    if (slot.exhausted ||
        slot.generation == std::numeric_limits<std::uint64_t>::max()) {
      // An exhausted slot is never put back on the free list. This branch is
      // defensive for a malformed test hook; normal exhausted slots are
      // skipped above and a fresh slot is allocated instead.
      slot.active = false;
      slot.next_free = RuntimeContext::kNoBranchSlot;
      return make_error(ErrorCode::ResourceExhausted,
                        "branch slot generation is exhausted");
    }
    ++slot.generation;
    slot.active = true;
    generation = slot.generation;
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate a branch registry slot");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to reserve a branch registry slot: ",
                      exception.what());
  }

  // Nothing below can fail, so only successful forks take a split index.
  // The branch is not visible to any other thread yet.
  control->id = id;
  control->generation = generation;
  if (options.stream == StreamMode::Split) {
    const std::uint64_t k =
        source.split_forks->fetch_add(1, std::memory_order_relaxed);
    control->state.sampling = detail::split_stream(source.sampling, k);
  }
  context_->ledger.record_copy(detail::CopyKind::Fork, copied_bytes);
  return Branch(std::move(control), id, generation);
}

namespace {

// The error of an advance or a generation cancelled `when`.
Error cancelled_error(bool generation, const char* when) noexcept {
  return make_error(ErrorCode::Cancelled,
                    generation ? "generation cancelled " : "advance cancelled ",
                    when);
}

}  // namespace

template <typename Check>
Result<std::shared_ptr<detail::OperationRunner::Control>>
detail::OperationRunner::begin_checked(
    const std::shared_ptr<RuntimeContext>& context,
    const Branch& branch,
    Check&& check) {
  if (!context) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  if (!branch.control_) {
    return make_error(ErrorCode::InvalidHandle, "branch handle is empty");
  }
  auto control = branch.control_;
  if (!control->context || control->context.get() != context.get()) {
    return make_error(ErrorCode::WrongRuntime,
                      "branch belongs to a different runtime");
  }

  std::unique_lock lock(control->mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return make_error(ErrorCode::Busy, "branch is in use by another call");
  }
  {
    std::lock_guard registry_lock(context->registry_mutex);
    if (control->id >= context->branch_slots.size()) {
      return make_error(ErrorCode::StaleHandle, "branch slot no longer exists");
    }
    const auto& slot = context->branch_slots[control->id];
    if (!slot.active || slot.generation != control->generation) {
      return make_error(ErrorCode::StaleHandle,
                        "branch handle generation is no longer active");
    }
  }
  if (control->status == Control::Status::Advancing) {
    return make_error(ErrorCode::Busy,
                      "branch has an advance in progress");
  }
  if (control->status != Control::Status::Ready) {
    return make_error(ErrorCode::StaleHandle, "branch is no longer mutable");
  }
  std::optional<Error> rejected = check(control->state);
  if (rejected) {
    return std::move(*rejected);
  }
  // From here until finish() the branch state belongs to this advance.
  control->status = Control::Status::Advancing;
  return control;
}

namespace {

// Room left before Config::max_position.
std::uint64_t positions_left(const Config& config,
                             const Snapshot::State& state) noexcept {
  return config.max_position - std::min(config.max_position, state.position);
}

}  // namespace

Result<std::shared_ptr<detail::OperationRunner::Control>>
detail::OperationRunner::begin(const std::shared_ptr<RuntimeContext>& context,
                               const Branch& branch,
                               std::span<const TokenId> tokens) {
  return begin_checked(
      context, branch,
      [&context, tokens](const Snapshot::State& state) -> std::optional<Error> {
        const Config& config = context->config;
        if (tokens.size() > positions_left(config, state)) {
          return make_error(
              ErrorCode::PositionLimit,
              "token sequence exceeds the configured position limit");
        }
        for (const TokenId token : tokens) {
          if (token >= config.vocabulary_size) {
            return make_error(ErrorCode::InvalidToken,
                              "token ID is outside the configured vocabulary");
          }
        }
        return std::nullopt;
      });
}

Result<std::shared_ptr<detail::OperationRunner::Control>>
detail::OperationRunner::begin_sample(
    const std::shared_ptr<RuntimeContext>& context,
    const Branch& branch,
    const SamplingConfig& sampling) {
  return begin_checked(
      context, branch,
      [&context,
       &sampling](const Snapshot::State& state) -> std::optional<Error> {
        const Config& config = context->config;
        switch (check_sampling_config(sampling, config.vocabulary_size)) {
          case SamplingConfigError::None:
            break;
          case SamplingConfigError::Temperature:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling temperature must be 0 or a finite "
                              "positive value whose reciprocal is finite");
          case SamplingConfigError::TopP:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling top_p must be in (0, 1]");
          case SamplingConfigError::MinP:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling min_p must be in [0, 1]");
          case SamplingConfigError::Vocabulary:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling supports at most 2^23 vocabulary "
                              "entries");
          case SamplingConfigError::RepeatPenalty:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling repeat_penalty must be in "
                              "[2^-8, 2^8]");
          case SamplingConfigError::FrequencyPenalty:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling frequency_penalty must be in "
                              "[-256, 256]");
          case SamplingConfigError::PresencePenalty:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling presence_penalty must be in "
                              "[-256, 256]");
          case SamplingConfigError::PenaltyLastN:
            return make_error(ErrorCode::InvalidArgument,
                              "sampling penalty_last_n must be at most 2^20");
          case SamplingConfigError::StopToken:
            return make_error(ErrorCode::InvalidToken,
                              "stop token ID is outside the configured "
                              "vocabulary");
        }
        if (sampling.max_tokens != 0 && context->backend &&
            !context->backend->has_logits(*state.backend)) {
          return make_error(ErrorCode::InvalidArgument,
                            "the branch has no logits to sample from; "
                            "advance it by at least one token first");
        }
        if (sampling.max_tokens > positions_left(config, state)) {
          return make_error(ErrorCode::PositionLimit,
                            "max_tokens exceeds the configured position "
                            "limit");
        }
        return std::nullopt;
      });
}

void detail::OperationRunner::finish(RuntimeContext& context,
                                     Control& control) noexcept {
  // Declared before the lock so the released storage is freed after unlock.
  Snapshot::State released;
  std::lock_guard lock(control.mutex);
  if (control.abandon_requested) {
    control.status = Control::Status::Discarded;
    released = std::move(control.state);
    control.state = Snapshot::State{};
    context.release_branch_slot(control.id, control.generation);
  } else {
    control.status = Control::Status::Ready;
  }
}

detail::AdvanceCheckpoint detail::OperationRunner::backend_checkpoint(
    const std::shared_ptr<TestHooks>& hooks,
    OperationState* operation) {
  if (!hooks && operation == nullptr) {
    return {};
  }
  return [&hooks, operation](std::size_t token_count) {
    if (hooks && hooks->fail_after_token_count(token_count)) {
      return AdvanceCheck::InjectedFailure;
    }
    if (operation != nullptr) {
      pause(*operation, AsyncPoint::AfterTokens, token_count);
      if (operation->cancel_requested.load(std::memory_order_acquire)) {
        return AdvanceCheck::Cancelled;
      }
    }
    return AdvanceCheck::Continue;
  };
}

void detail::OperationRunner::reference_checkpoint(OperationState* operation,
                                                   std::size_t applied) {
  if (operation == nullptr) {
    return;
  }
  pause(*operation, AsyncPoint::AfterTokens, applied);
  if (operation->cancel_requested.load(std::memory_order_acquire)) {
    throw AdvanceCancelled();
  }
}

Result<AdvanceResult> detail::OperationRunner::execute(
    RuntimeContext& context,
    Control& control,
    std::span<const TokenId> token_ids,
    OperationState* operation) {
  // The operation stages every change outside the published state (see
  // ReferenceStage) and publishes all components together, so a failure or
  // cancellation at any point (budget, allocation, injected fault) leaves the
  // branch at its prior boundary and the staged storage is reclaimed when it
  // goes out of scope.
  const auto& hooks = context.config.test_hooks;
  try {
    if (hooks) {
      hooks->wait_at_advance_gate();
    }
    if (context.backend) {
      // The backend stages the new state itself and changes the branch only
      // on success; see Backend::advance.
      const AdvanceCheckpoint checkpoint = backend_checkpoint(hooks, operation);
      auto result =
          context.backend->advance(*control.state.backend, token_ids, checkpoint);
      if (result) {
        control.state.position = result.value().position;
      }
      return result;
    }
    // Reference model: stage the tokens one at a time, with the failure
    // injection and cancellation checks between tokens, then publish.
    // With test hooks the stage is allowed W more tokens than are applied,
    // which makes its window overlay W entries long. Every hooked advance of
    // fewer than W tokens then commits an overlay it filled only partly, as
    // a generation that meets a stop token does. This must not change any
    // output.
    std::size_t capacity = token_ids.size();
    if (hooks) {
      capacity += context.config.window_tokens;
    }
    ReferenceStage stage(context, control.state, capacity);
    for (const TokenId token : token_ids) {
      stage.apply(token);
      if (hooks && hooks->fail_after_token_count(stage.applied())) {
        throw std::bad_alloc();
      }
      reference_checkpoint(operation, stage.applied());
    }
    AdvanceResult result{stage.position(), stage.logits()};
    // Nothing below can fail or be cancelled.
    stage.commit();
    return result;
  } catch (const AdvanceCancelled&) {
    return cancelled_error(false, "before it committed");
  } catch (const BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by the advanced branch state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the advanced branch state");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure, "advance failed: ",
                      exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "advance failed");
  }
}

namespace {

// The token choices of one generation. choose() is the TokenChooser of the
// generation for both the reference model and a backend: it takes the next
// draw of a private copy of the branch's stream, samples one token and
// records the outcome. Nothing here is published unless the generation
// commits. The kernel's working memory is allocated on the first choice and
// reused by every later one.
//
// With repetition penalties in effect the Generation also holds the penalty
// window: the last penalty_last_n tokens of the branch (a ring) and the
// number of occurrences of every token id in it. It is seeded from the
// branch's published history by seed_history() before the first choice,
// updated by every Feed choice, and discarded with the Generation, so a
// failed or cancelled call leaves nothing behind and its retry, like a
// generation split into several calls, sees the same window.
class Generation {
 public:
  enum class Failure { None, NonFiniteLogits, LogitCount, Allocation };

  Generation(const SamplingConfig& config,
             const SamplingStream& stream,
             std::uint32_t vocabulary)
      : config_(config),
        stream_(stream),
        vocabulary_(vocabulary),
        penalized_(detail::penalties_active(config)),
        rule_(detail::penalty_rule(config)) {}

  // Whether the repetition penalties change logits, so that the branch's
  // history must be passed to seed_history() before the first choice.
  [[nodiscard]] bool needs_history() const noexcept {
    return penalized_ && config_.max_tokens != 0;
  }

  // Seeds the penalty window with the last tokens of `history_length`
  // published tokens: allocates the window for at most `history_length` +
  // max_tokens entries, then calls `read(first, count)`, which must return
  // the `count` published tokens starting at position `first` (in order).
  // Returns false, with failure() Allocation, if the buffers cannot be
  // allocated; other exceptions from `read` propagate.
  template <typename Read>
  bool seed_history(std::uint64_t history_length, Read&& read) {
    const std::uint64_t n = config_.penalty_last_n;
    const std::uint64_t capacity =
        std::min<std::uint64_t>(n, history_length + config_.max_tokens);
    const std::uint64_t seeded = std::min<std::uint64_t>(n, history_length);
    try {
      counts_.assign(vocabulary_, 0);
      ring_.assign(static_cast<std::size_t>(capacity), 0);
      penalized_logits_.resize(vocabulary_);
      const auto first = history_length - seeded;
      const auto tail = read(first, static_cast<std::size_t>(seeded));
      for (const TokenId token : tail) {
        if (token >= vocabulary_) {
          throw std::logic_error("history token outside the vocabulary");
        }
        count(token);
      }
    } catch (const std::bad_alloc&) {
      failure_ = Failure::Allocation;
      return false;
    }
    return true;
  }

  // Never throws.
  detail::TokenChoice choose(std::span<const float> logits) noexcept {
    using Kind = detail::TokenChoice::Kind;
    // Every choice uses exactly one draw, whatever its outcome.
    const std::uint64_t r = detail::draw_value(stream_);
    ++stream_.draws;
    if (logits.size() != vocabulary_) {
      failure_ = Failure::LogitCount;
      return {Kind::Fail, 0};
    }
    TokenId token = 0;
    try {
      std::span<const float> sampled = logits;
      if (penalized_) {
        // The window was seeded before the first choice, so the buffers
        // have the vocabulary's size and nothing here allocates.
        detail::apply_penalties(logits, counts_, rule_, penalized_logits_);
        sampled = penalized_logits_;
      }
      if (!detail::sample_token(sampled, config_, r, token, scratch_)) {
        failure_ = Failure::NonFiniteLogits;
        return {Kind::Fail, 0};
      }
      if (std::find(config_.stop_tokens.begin(), config_.stop_tokens.end(),
                    token) != config_.stop_tokens.end()) {
        stop_token_ = token;
        return {Kind::Stop, token};
      }
      tokens_.push_back(token);
    } catch (...) {
      // sample_token and push_back throw only std::bad_alloc.
      failure_ = Failure::Allocation;
      return {Kind::Fail, 0};
    }
    if (penalized_) {
      // The token is fed, so it enters the window.
      count(token);
    }
    return {Kind::Feed, token};
  }

  [[nodiscard]] Failure failure() const noexcept { return failure_; }
  [[nodiscard]] const SamplingStream& stream() const noexcept {
    return stream_;
  }

  // The error of a generation whose chooser returned Fail.
  [[nodiscard]] Error error() const {
    switch (failure_) {
      case Failure::NonFiniteLogits:
        return make_error(ErrorCode::InternalFailure,
                          "logits contain NaN or +inf, or no finite value");
      case Failure::LogitCount:
        return make_error(ErrorCode::InternalFailure,
                          "logits do not match the configured vocabulary");
      case Failure::Allocation:
        return make_error(ErrorCode::ResourceExhausted,
                          "unable to allocate sampling buffers");
      case Failure::None:
        break;
    }
    return make_error(ErrorCode::InternalFailure, "sampling failed");
  }

  // The result at `position` with `logits`; moves the recorded tokens.
  SampleResult result(std::uint64_t position, std::vector<float> logits) {
    SampleResult out;
    out.position = position;
    out.tokens = std::move(tokens_);
    out.stop_token = stop_token_;
    out.logits = std::move(logits);
    return out;
  }

 private:
  // Appends `token` to the window, dropping the oldest entry once the
  // window holds penalty_last_n tokens. The ring never grows: it was sized
  // for every token the call can count.
  void count(TokenId token) noexcept {
    if (ring_.empty()) {
      return;
    }
    if (ring_size_ == ring_.size()) {
      --counts_[ring_[ring_head_]];
      ring_[ring_head_] = token;
      ring_head_ = (ring_head_ + 1) % ring_.size();
    } else {
      ring_[(ring_head_ + ring_size_) % ring_.size()] = token;
      ++ring_size_;
    }
    ++counts_[token];
  }

  const SamplingConfig& config_;
  SamplingStream stream_;
  std::uint32_t vocabulary_;
  detail::SamplerScratch scratch_;
  std::vector<TokenId> tokens_;
  std::optional<TokenId> stop_token_;
  Failure failure_ = Failure::None;
  // Repetition penalties; the buffers stay empty unless penalized_.
  bool penalized_;
  detail::PenaltyRule rule_;
  std::vector<std::uint32_t> counts_;
  std::vector<TokenId> ring_;
  std::size_t ring_head_ = 0;
  std::size_t ring_size_ = 0;
  std::vector<float> penalized_logits_;
};

// Reads `count` tokens of the reference model's attention history from
// position `first` on. The tokens below the published position are
// immutable, so this is safe while the branch is Advancing.
std::vector<TokenId> published_tokens(const Snapshot::State& state,
                                      const Config& config,
                                      std::uint64_t first,
                                      std::size_t count) {
  const std::size_t page_tokens = config.attention_page_tokens;
  std::vector<TokenId> tokens;
  tokens.reserve(count);
  for (std::uint64_t q = first; q < first + count; ++q) {
    tokens.push_back(
        state.pages.at(static_cast<std::size_t>(q / page_tokens))
            ->tokens.at(static_cast<std::size_t>(q % page_tokens)));
  }
  return tokens;
}

}  // namespace

Result<SampleResult> detail::OperationRunner::execute_sample(
    RuntimeContext& context,
    Control& control,
    const SamplingConfig& config,
    OperationState* operation) {
  // Like execute(): every change is staged and published at once, so a
  // failure or cancellation at any point leaves the branch, including its
  // sampling stream, at its prior boundary. The draws of the choices made
  // so far live only in the Generation's private copy of the stream.
  const auto& hooks = context.config.test_hooks;
  const std::size_t max_tokens = config.max_tokens;
  try {
    if (hooks) {
      hooks->wait_at_advance_gate();
    }
    Generation generation(config, control.state.sampling,
                          context.config.vocabulary_size);
    if (generation.needs_history()) {
      // The penalty window starts from the published history, read before
      // anything is staged (and, for a backend, before it takes any engine
      // lock).
      bool seeded = false;
      if (context.backend) {
        const StateView history = context.backend->view(*control.state.backend);
        const std::span<const TokenId> tokens = history.attention_tokens;
        seeded = generation.seed_history(
            tokens.size(), [tokens](std::uint64_t first, std::size_t count) {
              return tokens.subspan(static_cast<std::size_t>(first), count);
            });
      } else {
        const Snapshot::State& published = control.state;
        seeded = generation.seed_history(
            published.position,
            [&published, &context](std::uint64_t first, std::size_t count) {
              return published_tokens(published, context.config, first, count);
            });
      }
      if (!seeded) {
        return generation.error();
      }
    }
    if (context.backend) {
      // The backend calls the checkpoint after each fed token, with the
      // number fed so far, and never after a Stop choice.
      const AdvanceCheckpoint checkpoint = backend_checkpoint(hooks, operation);
      const TokenChooser chooser =
          [&generation](std::span<const float> logits) noexcept {
            return generation.choose(logits);
          };
      auto advanced = context.backend->sample_and_advance(
          *control.state.backend, max_tokens, chooser, checkpoint);
      if (generation.failure() != Generation::Failure::None) {
        // The backend has discarded its staged state.
        return generation.error();
      }
      if (!advanced) {
        return advanced.error();
      }
      SampleResult result = generation.result(
          advanced.value().position, std::move(advanced.value().logits));
      // The backend has published its state; publish the rest with it.
      control.state.position = result.position;
      control.state.sampling = generation.stream();
      return result;
    }
    // Reference model: choose from the staged logits, feed the token, and
    // run the same failure-injection and cancellation checks as advance
    // after each fed token. There is no check after a Stop choice: the check
    // after the last fed token (or before start) is the last one.
    ReferenceStage stage(context, control.state, max_tokens);
    std::vector<float> logits = stage.logits();
    while (stage.applied() < max_tokens) {
      const TokenChoice choice = generation.choose(logits);
      if (choice.kind == TokenChoice::Kind::Fail) {
        return generation.error();
      }
      if (choice.kind == TokenChoice::Kind::Stop) {
        break;
      }
      stage.apply(choice.token);
      if (hooks && hooks->fail_after_token_count(stage.applied())) {
        throw std::bad_alloc();
      }
      reference_checkpoint(operation, stage.applied());
      logits = stage.logits();
    }
    SampleResult result = generation.result(stage.position(), std::move(logits));
    // Nothing below can fail or be cancelled: the fed tokens and the draws
    // they used are published together.
    stage.commit();
    control.state.sampling = generation.stream();
    return result;
  } catch (const AdvanceCancelled&) {
    return cancelled_error(true, "before it committed");
  } catch (const BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by the advanced branch state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the advanced branch state");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure, "sampling failed: ",
                      exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "sampling failed");
  }
}

void detail::OperationRunner::pause(OperationState& operation,
                                    AsyncPoint point,
                                    std::size_t token_count) noexcept {
  if (!operation.hooks) {
    return;
  }
  TestHooks::State& hooks = *operation.hooks->state_;
  try {
    std::unique_lock lock(hooks.mutex);
    if (hooks.async_armed != point ||
        (point == AsyncPoint::AfterTokens &&
         hooks.async_armed_tokens != token_count)) {
      return;
    }
    hooks.async_armed = AsyncPoint::None;
    hooks.async_reached = true;
    hooks.condition.notify_all();
    hooks.condition.wait(lock, [&] {
      return hooks.async_resume ||
             operation.cancel_requested.load(std::memory_order_acquire);
    });
    hooks.async_resume = false;
  } catch (const std::system_error&) {
    // A test pause that cannot wait simply does not pause.
  }
}

void detail::OperationRunner::request_cancel(
    OperationState& operation) noexcept {
  operation.cancel_requested.store(true, std::memory_order_release);
  if (operation.hooks) {
    TestHooks::State& hooks = *operation.hooks->state_;
    try {
      // Taking the mutex orders the flag with a pause that is about to wait.
      std::lock_guard lock(hooks.mutex);
    } catch (const std::system_error&) {
    }
    hooks.condition.notify_all();
  }
}

detail::OperationResult detail::OperationRunner::failure(
    const OperationState& operation, Error error) noexcept {
  if (operation.job.index() == OperationState::kGenerate) {
    return OperationResult(std::in_place_index<OperationState::kGenerate>,
                           std::move(error));
  }
  return OperationResult(std::in_place_index<OperationState::kAdvance>,
                         std::move(error));
}

detail::OperationResult detail::OperationRunner::cancelled(
    const OperationState& operation, const char* when) noexcept {
  return failure(operation,
                 cancelled_error(
                     operation.job.index() == OperationState::kGenerate, when));
}

void detail::OperationRunner::complete(OperationState& operation,
                                       OperationResult result) noexcept {
  std::shared_ptr<Control> control;
  {
    std::lock_guard lock(operation.mutex);
    control = std::move(operation.control);
  }
  // The branch is Ready before anyone can see the operation finished, so a
  // caller that waited can use the branch at once.
  if (control) {
    finish(*control->context, *control);
  }
  const OperationStatus status = std::visit(
      [](const auto& outcome) noexcept {
        if (outcome) {
          return OperationStatus::Succeeded;
        }
        return outcome.error().code == ErrorCode::Cancelled
                   ? OperationStatus::Cancelled
                   : OperationStatus::Failed;
      },
      result);
  {
    std::lock_guard lock(operation.mutex);
    operation.result.emplace(std::move(result));
    operation.done = true;
    // Release the job's buffers; keep its alternative.
    std::visit([](auto& job) noexcept { job = std::decay_t<decltype(job)>{}; },
               operation.job);
    operation.status.store(status, std::memory_order_release);
  }
  operation.done_condition.notify_all();
}

bool detail::OperationRunner::cancel_pending(
    OperationState& operation) noexcept {
  {
    std::lock_guard lock(operation.mutex);
    if (operation.claimed) {
      return false;
    }
    operation.claimed = true;
  }
  complete(operation, cancelled(operation, "before it started"));
  return true;
}

void detail::OperationRunner::run(
    const std::shared_ptr<OperationState>& operation) noexcept {
  std::shared_ptr<Control> control;
  {
    std::lock_guard lock(operation->mutex);
    if (operation->claimed) {
      return;
    }
    operation->claimed = true;
    operation->status.store(OperationStatus::Running,
                            std::memory_order_release);
    control = operation->control;
  }
  std::optional<OperationResult> result;
  pause(*operation, AsyncPoint::BeforeStart, 0);
  if (operation->cancel_requested.load(std::memory_order_acquire)) {
    result.emplace(cancelled(*operation, "before it started"));
  } else {
    // Only this thread reads the job until complete() releases it.
    try {
      if (auto* tokens = std::get_if<OperationState::kAdvance>(&operation->job)) {
        result.emplace(std::in_place_index<OperationState::kAdvance>,
                       execute(*control->context, *control, *tokens,
                               operation.get()));
      } else {
        result.emplace(
            std::in_place_index<OperationState::kGenerate>,
            execute_sample(*control->context, *control,
                           std::get<OperationState::kGenerate>(operation->job),
                           operation.get()));
      }
    } catch (...) {
      // execute and execute_sample report every failure as an error; this
      // is defensive.
      result.emplace(failure(*operation, make_error(ErrorCode::InternalFailure,
                                                    "operation failed")));
    }
    const bool committed = std::visit(
        [](const auto& outcome) noexcept { return outcome.has_value(); },
        *result);
    if (committed) {
      // Committed: a cancel from here on has no effect.
      pause(*operation, AsyncPoint::AfterCommit, 0);
    }
  }
  control.reset();
  complete(*operation, std::move(*result));
}

Result<AdvanceResult> Runtime::advance(Branch& branch,
                                       std::span<const TokenId> token_ids) const {
  auto begun = detail::OperationRunner::begin(context_, branch, token_ids);
  if (!begun) {
    return copy_error(begun.error());
  }
  const auto control = std::move(begun).value();
  auto result =
      detail::OperationRunner::execute(*context_, *control, token_ids, nullptr);
  detail::OperationRunner::finish(*context_, *control);
  return result;
}

Result<SampleResult> Runtime::sample_and_advance(
    Branch& branch,
    const SamplingConfig& config) const {
  auto begun = detail::OperationRunner::begin_sample(context_, branch, config);
  if (!begun) {
    return copy_error(begun.error());
  }
  const auto control = std::move(begun).value();
  auto result = detail::OperationRunner::execute_sample(*context_, *control,
                                                        config, nullptr);
  detail::OperationRunner::finish(*context_, *control);
  return result;
}

Result<Operation> Runtime::advance_async(
    Branch& branch,
    std::span<const TokenId> token_ids) const {
  return detail::OperationRunner::submit<Operation>(context_, branch,
                                                    token_ids);
}

Result<SampleOperation> Runtime::sample_and_advance_async(
    Branch& branch,
    const SamplingConfig& config) const {
  return detail::OperationRunner::submit<SampleOperation>(context_, branch,
                                                          config);
}

template <typename Handle, typename Source>
Result<Handle> detail::OperationRunner::submit(
    const std::shared_ptr<RuntimeContext>& context,
    const Branch& branch,
    const Source& source) {
  constexpr bool kGeneration = std::is_same_v<Handle, SampleOperation>;
  static_assert(kGeneration ? std::is_same_v<Source, SamplingConfig>
                            : std::is_same_v<Handle, Operation> &&
                                  std::is_same_v<Source,
                                                 std::span<const TokenId>>);
  if (!context) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  std::shared_ptr<OperationState> operation;
  try {
    operation = std::make_shared<OperationState>();
    // The operation's own copy of the job: everything below, the checks
    // included, reads only the copy.
    if constexpr (kGeneration) {
      operation->job.template emplace<OperationState::kGenerate>(source);
    } else {
      operation->job.template emplace<OperationState::kAdvance>(source.begin(),
                                                                source.end());
    }
    operation->hooks = context->config.test_hooks;
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the asynchronous operation");
  }
  auto begun = [&] {
    if constexpr (kGeneration) {
      return begin_sample(context, branch,
                          std::get<OperationState::kGenerate>(operation->job));
    } else {
      return begin(context, branch,
                   std::get<OperationState::kAdvance>(operation->job));
    }
  }();
  if (!begun) {
    return copy_error(begun.error());
  }
  operation->control = std::move(begun).value();

  std::optional<Error> failure;
  try {
    if (!context->executor.submit(operation)) {
      failure = make_error(ErrorCode::InvalidHandle, "runtime is shut down");
    }
  } catch (const std::system_error&) {
    failure = make_error(ErrorCode::ResourceExhausted,
                         "unable to start an asynchronous worker thread");
  } catch (const std::bad_alloc&) {
    failure = make_error(ErrorCode::ResourceExhausted,
                         "unable to queue the asynchronous operation");
  }
  if (failure) {
    // Nothing ran: hand the branch back unchanged.
    finish(*context, *operation->control);
    return std::move(*failure);
  }
  return Handle(std::move(operation));
}

OperationStatus detail::OperationRunner::status(
    const OperationState* operation) noexcept {
  if (operation == nullptr) {
    return OperationStatus::Failed;
  }
  return operation->status.load(std::memory_order_acquire);
}

void detail::OperationRunner::cancel(OperationState* operation) noexcept {
  if (operation == nullptr) {
    return;
  }
  request_cancel(*operation);
  cancel_pending(*operation);
}

template <typename T>
Result<T> detail::OperationRunner::wait(OperationState* operation) {
  if (operation == nullptr) {
    return make_error(ErrorCode::InvalidHandle, "operation handle is empty");
  }
  std::unique_lock lock(operation->mutex);
  operation->done_condition.wait(lock, [operation] { return operation->done; });
  const auto* result = std::get_if<Result<T>>(&*operation->result);
  if (result == nullptr) {
    // complete() always stores the job's kind, and each handle type is made
    // only for its own kind.
    return make_error(ErrorCode::InternalFailure,
                      "operation result has the wrong kind");
  }
  try {
    return *result;
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to copy the operation result");
  }
}

OperationStatus Operation::status() const noexcept {
  return detail::OperationRunner::status(state_.get());
}

void Operation::cancel() noexcept {
  detail::OperationRunner::cancel(state_.get());
}

Result<AdvanceResult> Operation::wait() const {
  return detail::OperationRunner::wait<AdvanceResult>(state_.get());
}

OperationStatus SampleOperation::status() const noexcept {
  return detail::OperationRunner::status(state_.get());
}

void SampleOperation::cancel() noexcept {
  detail::OperationRunner::cancel(state_.get());
}

Result<SampleResult> SampleOperation::wait() const {
  return detail::OperationRunner::wait<SampleResult>(state_.get());
}

Result<std::optional<Snapshot>> Runtime::discard_or_keep(
    Branch& branch,
    BranchDecision decision) const {
  if (!context_) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  if (decision != BranchDecision::Keep && decision != BranchDecision::Discard) {
    return make_error(ErrorCode::InvalidArgument,
                      "branch decision must be Keep or Discard");
  }
  if (!branch.control_) {
    return make_error(ErrorCode::InvalidHandle, "branch handle is empty");
  }
  auto control = branch.control_;
  if (!control->context || control->context.get() != context_.get()) {
    return make_error(ErrorCode::WrongRuntime,
                      "branch belongs to a different runtime");
  }
  // Declared before the lock so the released storage is freed after unlock.
  Snapshot::State released;
  std::unique_lock lock(control->mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return make_error(ErrorCode::Busy, "branch is in use by another call");
  }
  {
    std::lock_guard registry_lock(context_->registry_mutex);
    if (control->id >= context_->branch_slots.size()) {
      return make_error(ErrorCode::StaleHandle, "branch slot no longer exists");
    }
    const auto& slot = context_->branch_slots[control->id];
    if (!slot.active || slot.generation != control->generation) {
      return make_error(ErrorCode::StaleHandle,
                        "branch handle generation is no longer active");
    }
  }
  if (control->status != Branch::Control::Status::Ready) {
    return make_error(ErrorCode::Busy, "branch has an advance in progress");
  }

  std::optional<Snapshot> kept;
  try {
    if (decision == BranchDecision::Keep) {
      std::uint64_t snapshot_id = 0;
      {
        std::lock_guard registry_lock(context_->registry_mutex);
        snapshot_id = context_->next_snapshot_id++;
      }
      if (context_->config.test_hooks &&
          context_->config.test_hooks->consume_keep_failure()) {
        throw std::bad_alloc();
      }
      // The snapshot takes every component at the branch's completed
      // boundary in one step. EagerCopy keeps the baseline's independent
      // copy; Shared transfers the branch's storage without copying.
      // The new snapshot's Split fork counter starts at zero. It is
      // allocated before the branch state is moved, so that its failure
      // leaves the branch intact.
      auto split_forks = std::make_shared<std::atomic<std::uint64_t>>(0);
      std::shared_ptr<Snapshot::State> new_state;
      std::uint64_t copied_bytes = 0;
      if (context_->config.storage_mode == StorageMode::EagerCopy) {
        new_state = std::make_shared<Snapshot::State>(
            deep_copy(*context_, control->state, copied_bytes));
      } else {
        new_state =
            std::make_shared<Snapshot::State>(std::move(control->state));
      }
      new_state->split_forks = std::move(split_forks);
      std::shared_ptr<const Snapshot::State> immutable_state =
          std::move(new_state);
      context_->ledger.record_copy(detail::CopyKind::Keep, copied_bytes);
      kept = Snapshot(std::move(immutable_state),
                      std::shared_ptr<const RuntimeContext>(context_), snapshot_id);
      control->status = Branch::Control::Status::Kept;
    } else {
      control->status = Branch::Control::Status::Discarded;
    }

    {
      std::lock_guard registry_lock(context_->registry_mutex);
      auto& slot = context_->branch_slots[control->id];
      if (slot.active && slot.generation == control->generation) {
        slot.active = false;
        if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
          slot.exhausted = true;
          slot.next_free = RuntimeContext::kNoBranchSlot;
        } else {
          slot.next_free = context_->free_branch_head;
          context_->free_branch_head = control->id;
        }
      }
    }
    // The branch is Ready, so no advance holds its state. Clearing the
    // mutable copy releases its storage after logical invalidation, once the
    // branch mutex is released.
    released = std::move(control->state);
    control->state = Snapshot::State{};
    branch.active_ = false;
    return kept;
  } catch (const detail::BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by the kept snapshot");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to publish the kept snapshot");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure, "branch finalization failed: ",
                      exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "branch finalization failed");
  }
}

Result<StateView> Runtime::inspect(const Snapshot& snapshot) const {
  if (!context_) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  if (!snapshot.valid()) {
    return make_error(ErrorCode::InvalidHandle, "snapshot handle is empty");
  }
  if (snapshot.context_.get() != context_.get()) {
    return make_error(ErrorCode::WrongRuntime,
                      "snapshot belongs to a different runtime");
  }
  try {
    if (context_->backend) {
      StateView view = context_->backend->view(*snapshot.state_->backend);
      view.sampling = snapshot.state_->sampling;
      return view;
    }
    return view_of(*snapshot.state_, context_->config);
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the state view");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to build the state view: ", exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to build the state view");
  }
}

Result<StateView> Runtime::inspect(const Branch& branch) const {
  if (!context_) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  if (!branch.control_) {
    return make_error(ErrorCode::InvalidHandle, "branch handle is empty");
  }
  auto control = branch.control_;
  if (!control->context || control->context.get() != context_.get()) {
    return make_error(ErrorCode::WrongRuntime,
                      "branch belongs to a different runtime");
  }
  std::unique_lock lock(control->mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return make_error(ErrorCode::Busy, "branch has a mutating operation in progress");
  }
  {
    std::lock_guard registry_lock(context_->registry_mutex);
    if (control->id >= context_->branch_slots.size()) {
      return make_error(ErrorCode::StaleHandle, "branch slot no longer exists");
    }
    const auto& slot = context_->branch_slots[control->id];
    if (!slot.active || slot.generation != control->generation) {
      return make_error(ErrorCode::StaleHandle,
                        "branch handle generation is no longer active");
    }
  }
  if (control->status != Branch::Control::Status::Ready) {
    return make_error(ErrorCode::Busy, "branch is not at a readable boundary");
  }
  try {
    if (context_->backend) {
      StateView view = context_->backend->view(*control->state.backend);
      view.sampling = control->state.sampling;
      return view;
    }
    return view_of(control->state, context_->config);
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the state view");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to build the state view: ", exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to build the state view");
  }
}

MemoryStats Runtime::memory_stats() const {
  if (!context_) {
    return MemoryStats{};
  }
  MemoryStats stats = context_->ledger.stats();
  if (context_->backend) {
    stats.engine_state_bytes = context_->backend->engine_state_bytes();
  }
  return stats;
}

Result<Runtime> detail::RuntimeFactory::create(
    Config config,
    std::shared_ptr<Backend> backend) {
  if (!backend) {
    return make_error(ErrorCode::InvalidArgument, "backend must not be null");
  }
  // A backend runtime keeps its state in the engine. Shared mode makes KEEP
  // hand the branch's state to the snapshot without a reference-model copy.
  config.storage_mode = StorageMode::Shared;
  config.max_live_state_bytes = 0;
  if (config.window_tokens != 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "window_tokens is supported only by the reference model");
  }
  if (const char* reason = config_error(config)) {
    return make_error(ErrorCode::InvalidArgument, reason);
  }
  try {
    return Runtime(
        std::make_shared<RuntimeContext>(std::move(config), std::move(backend)));
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate runtime context");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      "unable to create runtime: ", exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "unable to create runtime");
  }
}

}  // namespace branchforge
