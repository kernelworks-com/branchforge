#include "branchforge/branchforge.hpp"

#include "backend.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace branchforge {

namespace {

constexpr std::uint64_t kMixConstant = 0x9e3779b97f4a7c15ULL;
constexpr std::uint64_t kRecurrentModulus = 1'000'000'007ULL;
constexpr std::uint64_t kPositionMix = 0x517cc1b727220a95ULL;
constexpr std::uint64_t kWindowMix = 0xd6e8feb86659fd93ULL;
constexpr std::size_t kMaxWindowTokens = std::size_t{1} << 20U;

std::uint64_t splitmix64(std::uint64_t value) noexcept {
  value += kMixConstant;
  value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31U);
}

Error make_error(ErrorCode code, std::string message) {
  return Error{code, std::move(message)};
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

// Internal operations shared by Runtime, Operation, and the worker threads.
// A friend of Branch, Operation, Runtime, and TestHooks.
struct OperationRunner {
  using Control = Branch::Control;
  using OperationState = Operation::State;

  // Checks that `branch` can be advanced by `tokens` and marks it Advancing.
  // The caller must call finish() once the advance is over.
  static Result<std::shared_ptr<Control>> begin(
      const std::shared_ptr<RuntimeContext>& context,
      const Branch& branch,
      std::span<const TokenId> tokens);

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

  // Runtime::advance_async.
  static Result<Operation> submit(const std::shared_ptr<RuntimeContext>& context,
                                  const Branch& branch,
                                  std::span<const TokenId> tokens);

  // Worker-thread body of one operation.
  static void run(const std::shared_ptr<OperationState>& operation) noexcept;

  // Completes a Pending operation as Cancelled. Returns false if a worker has
  // already taken it or it is finished.
  static bool cancel_pending(OperationState& operation) noexcept;

  // Sets the cancellation flag and wakes the operation if a test hook has
  // paused it.
  static void request_cancel(OperationState& operation) noexcept;

  // Makes the branch Ready, records the result, and wakes waiters.
  static void complete(OperationState& operation,
                       Result<AdvanceResult> result) noexcept;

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
  using OperationPtr = std::shared_ptr<OperationRunner::OperationState>;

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
        executor(config.async_worker_threads) {}

  Config config;
  detail::StorageLedger ledger;
  // Null for the built-in reference model.
  std::shared_ptr<detail::Backend> backend;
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

struct Operation::State {
  // Reset when the operation completes.
  std::shared_ptr<detail::OperationRunner::Control> control;
  std::shared_ptr<TestHooks> hooks;
  std::vector<TokenId> tokens;
  std::atomic<bool> cancel_requested{false};
  std::atomic<OperationStatus> status{OperationStatus::Pending};

  std::mutex mutex;
  std::condition_variable done_condition;
  // Set by the worker that takes the operation, or by a cancel that
  // completes it before any worker took it; whichever comes first.
  bool claimed = false;
  bool done = false;
  std::optional<Result<AdvanceResult>> result;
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

void Snapshot::reset() noexcept {
  context_.reset();
  state_.reset();
  id_ = 0;
}

namespace {

bool valid_config(const Config& config, std::string* reason) {
  if (config.vocabulary_size == 0) {
    if (reason != nullptr) {
      *reason = "vocabulary_size must be greater than zero";
    }
    return false;
  }
  if (config.recurrent_width == 0) {
    if (reason != nullptr) {
      *reason = "recurrent_width must be greater than zero";
    }
    return false;
  }
  if (config.adapter_id.empty()) {
    if (reason != nullptr) {
      *reason = "adapter_id must not be empty";
    }
    return false;
  }
  if (config.storage_mode != StorageMode::EagerCopy &&
      config.storage_mode != StorageMode::Shared) {
    if (reason != nullptr) {
      *reason = "storage_mode must be EagerCopy or Shared";
    }
    return false;
  }
  if (config.async_worker_threads == 0) {
    if (reason != nullptr) {
      *reason = "async_worker_threads must be at least 1";
    }
    return false;
  }
  if (config.attention_page_tokens == 0 ||
      config.attention_page_tokens >
          std::numeric_limits<std::size_t>::max() / sizeof(TokenId)) {
    if (reason != nullptr) {
      *reason = "attention_page_tokens must be greater than zero";
    }
    return false;
  }
  if (config.window_tokens > kMaxWindowTokens) {
    if (reason != nullptr) {
      *reason = "window_tokens must be at most 1048576";
    }
    return false;
  }
  return true;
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
// the number of bytes copied.
Snapshot::State deep_copy(RuntimeContext& context,
                          const Snapshot::State& source,
                          std::uint64_t& copied_bytes) {
  const std::size_t page_tokens = context.config.attention_page_tokens;
  Snapshot::State copy;
  copy.position = source.position;
  copy.rng_state = source.rng_state;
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
  // At most `capacity` tokens can be applied. The page table is reserved for
  // them up front, so that commit() does not allocate.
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

  void begin_attention() {
    attention_.page_tokens = context_.config.attention_page_tokens;
    attention_.published_pages = published_.pages.size();
    const std::uint64_t end = position_ + capacity_;
    const std::size_t needed_pages =
        static_cast<std::size_t>(end / attention_.page_tokens +
                                 (end % attention_.page_tokens != 0 ? 1U : 0U));
    // Reserving page-table capacity up front keeps publication
    // allocation-free.
    published_.pages.reserve(needed_pages);
    // A page or buffer referenced only by this branch can be updated without
    // a copy. Owner counts can only fall while this branch is Advancing.
    attention_.tail_exclusive = attention_.published_pages != 0 &&
                                published_.pages.back().use_count() == 1;
    attention_.new_pages.reserve(needed_pages - attention_.published_pages);
  }

  void begin_recurrent() noexcept {
    recurrent_.exclusive = published_.recurrent.use_count() == 1;
  }

  void begin_window() noexcept {
    if (!published_.window) {
      return;
    }
    window_.size = context_.config.window_tokens;
    window_.start = position_;
    // As for the other components, owner counts can only fall while this
    // branch is Advancing.
    window_.exclusive = published_.window.use_count() == 1;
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
        attention_.new_pages.push_back(allocate_page(context_));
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
  std::string reason;
  if (!valid_config(config, &reason)) {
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
  std::string reason;
  if (!valid_config(config, &reason)) {
    return make_error(ErrorCode::InvalidArgument, std::move(reason));
  }
  try {
    return Runtime(std::make_shared<RuntimeContext>(std::move(config)));
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate runtime context");
  }
}

const Config& Runtime::config() const noexcept { return context_->config; }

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
        return backend_state.error();
      }
      auto state = std::make_shared<Snapshot::State>();
      state->backend = std::move(backend_state).value();
      return Snapshot(std::move(state), context_, id);
    }
    return Snapshot(make_root_state(*context_), context_, id);
  } catch (const detail::BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by root snapshot state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate root snapshot state");
  }
}

Result<Branch> Runtime::fork(const Snapshot& snapshot) const {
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

  std::uint64_t id = 0;
  std::uint64_t generation = 0;
  std::optional<std::uint64_t> forced_generation;
  if (context_->config.test_hooks) {
    forced_generation =
        context_->config.test_hooks->consume_generation_override();
    if (forced_generation && *forced_generation == 0) {
      return make_error(ErrorCode::InvalidArgument,
                        "branch generation must be greater than zero");
    }
  }

  // Build the branch's initial state before reserving a slot so a failed copy
  // leaves the registry untouched. Shared mode only copies page references.
  Snapshot::State initial_state;
  std::uint64_t copied_bytes = 0;
  try {
    if (context_->backend) {
      auto backend_state = context_->backend->fork(*snapshot.state_->backend);
      if (!backend_state) {
        return backend_state.error();
      }
      initial_state.position = snapshot.state_->position;
      initial_state.backend = std::move(backend_state).value();
    } else if (context_->config.storage_mode == StorageMode::EagerCopy) {
      initial_state = deep_copy(*context_, *snapshot.state_, copied_bytes);
    } else {
      initial_state = *snapshot.state_;
    }
  } catch (const detail::BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by eager branch state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate branch state");
  }

  try {
    std::lock_guard lock(context_->registry_mutex);
    while (context_->free_branch_head != RuntimeContext::kNoBranchSlot &&
           context_->branch_slots[context_->free_branch_head].exhausted) {
      context_->free_branch_head =
          context_->branch_slots[context_->free_branch_head].next_free;
    }
    if (context_->free_branch_head == RuntimeContext::kNoBranchSlot) {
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
  }

  try {
    auto control = std::make_shared<Branch::Control>(
        context_, id, generation, std::move(initial_state));
    context_->ledger.record_copy(detail::CopyKind::Fork, copied_bytes);
    return Branch(std::move(control), id, generation);
  } catch (const std::bad_alloc&) {
    std::lock_guard lock(context_->registry_mutex);
    auto& slot = context_->branch_slots[id];
    if (slot.active && slot.generation == generation) {
      slot.active = false;
      if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
        slot.exhausted = true;
        slot.next_free = RuntimeContext::kNoBranchSlot;
      } else {
        slot.next_free = context_->free_branch_head;
        context_->free_branch_head = id;
      }
    }
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate eager branch state");
  }
}

namespace {

Error cancelled_error(const std::string& when) {
  return make_error(ErrorCode::Cancelled, "advance cancelled " + when);
}

}  // namespace

Result<std::shared_ptr<detail::OperationRunner::Control>>
detail::OperationRunner::begin(const std::shared_ptr<RuntimeContext>& context,
                               const Branch& branch,
                               std::span<const TokenId> tokens) {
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

  if (tokens.size() >
      static_cast<std::size_t>(context->config.max_position -
                               std::min(context->config.max_position,
                                        control->state.position))) {
    return make_error(ErrorCode::PositionLimit,
                      "token sequence exceeds the configured position limit");
  }
  for (const TokenId token : tokens) {
    if (token >= context->config.vocabulary_size) {
      return make_error(ErrorCode::InvalidToken,
                        "token ID is outside the configured vocabulary");
    }
  }
  // From here until finish() the branch state belongs to this advance.
  control->status = Control::Status::Advancing;
  return control;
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
      AdvanceCheckpoint checkpoint;
      if (hooks || operation != nullptr) {
        checkpoint = [&hooks, operation](std::size_t token_count) {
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
      auto result =
          context.backend->advance(*control.state.backend, token_ids, checkpoint);
      if (result) {
        control.state.position = result.value().position;
      }
      return result;
    }
    // Reference model: stage the tokens one at a time, with the failure
    // injection and cancellation checks between tokens, then publish.
    // With test hooks the stage reserves room for W + 1 more tokens than
    // are applied, so every hooked advance also commits a stage that stopped
    // short of its capacity, as a generation loop that meets a stop token
    // does. The reservation must not change any output.
    std::size_t capacity = token_ids.size();
    if (hooks) {
      const std::uint64_t slack =
          static_cast<std::uint64_t>(context.config.window_tokens) + 1U;
      if (slack <= std::numeric_limits<std::uint64_t>::max() -
                       control.state.position - capacity) {
        capacity += static_cast<std::size_t>(slack);
      }
    }
    ReferenceStage stage(context, control.state, capacity);
    for (const TokenId token : token_ids) {
      stage.apply(token);
      if (hooks && hooks->fail_after_token_count(stage.applied())) {
        throw std::bad_alloc();
      }
      if (operation != nullptr) {
        pause(*operation, AsyncPoint::AfterTokens, stage.applied());
        if (operation->cancel_requested.load(std::memory_order_acquire)) {
          throw AdvanceCancelled();
        }
      }
    }
    AdvanceResult result{stage.position(), stage.logits()};
    // Nothing below can fail or be cancelled.
    stage.commit();
    return result;
  } catch (const AdvanceCancelled&) {
    return cancelled_error("before it committed");
  } catch (const BudgetExhausted&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "memory budget exceeded by the advanced branch state");
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the advanced branch state");
  } catch (const std::exception& exception) {
    return make_error(ErrorCode::InternalFailure,
                      std::string("advance failed: ") + exception.what());
  } catch (...) {
    return make_error(ErrorCode::InternalFailure, "advance failed");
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

void detail::OperationRunner::complete(OperationState& operation,
                                       Result<AdvanceResult> result) noexcept {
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
  OperationStatus status = OperationStatus::Succeeded;
  if (!result) {
    status = result.error().code == ErrorCode::Cancelled
                 ? OperationStatus::Cancelled
                 : OperationStatus::Failed;
  }
  {
    std::lock_guard lock(operation.mutex);
    operation.result.emplace(std::move(result));
    operation.done = true;
    operation.tokens = std::vector<TokenId>{};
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
  complete(operation, cancelled_error("before it started"));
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
  std::optional<Result<AdvanceResult>> result;
  pause(*operation, AsyncPoint::BeforeStart, 0);
  if (operation->cancel_requested.load(std::memory_order_acquire)) {
    result.emplace(cancelled_error("before it started"));
  } else {
    try {
      result.emplace(execute(*control->context, *control, operation->tokens,
                             operation.get()));
    } catch (...) {
      // execute reports every failure as an error; this is defensive.
      result.emplace(make_error(ErrorCode::InternalFailure, "advance failed"));
    }
    if (*result) {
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
    return begun.error();
  }
  const auto control = std::move(begun).value();
  auto result =
      detail::OperationRunner::execute(*context_, *control, token_ids, nullptr);
  detail::OperationRunner::finish(*context_, *control);
  return result;
}

Result<Operation> Runtime::advance_async(
    Branch& branch,
    std::span<const TokenId> token_ids) const {
  return detail::OperationRunner::submit(context_, branch, token_ids);
}

Result<Operation> detail::OperationRunner::submit(
    const std::shared_ptr<RuntimeContext>& context,
    const Branch& branch,
    std::span<const TokenId> token_ids) {
  if (!context) {
    return make_error(ErrorCode::InvalidHandle, "runtime is not initialized");
  }
  std::shared_ptr<OperationState> operation;
  try {
    operation = std::make_shared<OperationState>();
    operation->tokens.assign(token_ids.begin(), token_ids.end());
    operation->hooks = context->config.test_hooks;
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the asynchronous operation");
  }
  auto begun = begin(context, branch, operation->tokens);
  if (!begun) {
    return begun.error();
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
  return Operation(std::move(operation));
}

OperationStatus Operation::status() const noexcept {
  if (!state_) {
    return OperationStatus::Failed;
  }
  return state_->status.load(std::memory_order_acquire);
}

void Operation::cancel() noexcept {
  if (!state_) {
    return;
  }
  detail::OperationRunner::request_cancel(*state_);
  detail::OperationRunner::cancel_pending(*state_);
}

Result<AdvanceResult> Operation::wait() const {
  if (!state_) {
    return make_error(ErrorCode::InvalidHandle, "operation handle is empty");
  }
  std::unique_lock lock(state_->mutex);
  state_->done_condition.wait(lock, [this] { return state_->done; });
  try {
    return *state_->result;
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to copy the operation result");
  }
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
      std::shared_ptr<const Snapshot::State> immutable_state;
      std::uint64_t copied_bytes = 0;
      if (context_->config.storage_mode == StorageMode::EagerCopy) {
        immutable_state = std::make_shared<const Snapshot::State>(
            deep_copy(*context_, control->state, copied_bytes));
      } else {
        immutable_state =
            std::make_shared<const Snapshot::State>(std::move(control->state));
      }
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
    return make_error(ErrorCode::InternalFailure,
                      std::string("branch finalization failed: ") + exception.what());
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
  if (context_->backend) {
    return context_->backend->view(*snapshot.state_->backend);
  }
  return view_of(*snapshot.state_, context_->config);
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
  if (context_->backend) {
    return context_->backend->view(*control->state.backend);
  }
  return view_of(control->state, context_->config);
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
  std::string reason;
  if (!valid_config(config, &reason)) {
    return make_error(ErrorCode::InvalidArgument, std::move(reason));
  }
  try {
    return Runtime(
        std::make_shared<RuntimeContext>(std::move(config), std::move(backend)));
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate runtime context");
  }
}

}  // namespace branchforge
