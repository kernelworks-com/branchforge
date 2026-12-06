// Tests of Runtime::sample_and_advance_async and SampleOperation.
//
// Two kinds of runtime are used: the reference model (both storage modes,
// window 0 and 3) and a small deterministic model backend behind the
// internal Backend interface, so that the backend generation path, which the
// llama.cpp adapter also takes, is covered without llama.cpp. Expected
// results come from synchronous sample_and_advance calls on fresh runtimes of
// the same kind.
//
// Lifecycle points are reached with the TestHooks pause controls. A missing
// pause point would make wait_until_async_paused() block forever, so a
// watchdog ends the process with the name of the stalled step, and the CTest
// TIMEOUT is a second line of defence.

#include "branchforge/branchforge.hpp"
#include "allocation_tracker.hpp"
#include "backend.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace branchforge_test {
int run_api_compatibility_patterns(const branchforge::Runtime& runtime,
                                   branchforge::Branch& branch);
int api_compatibility_pattern_count();
}  // namespace branchforge_test

namespace {

using branchforge::AdvanceResult;
using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::Config;
using branchforge::Error;
using branchforge::ErrorCode;
using branchforge::ForkOptions;
using branchforge::MemoryStats;
using branchforge::Operation;
using branchforge::OperationStatus;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::SampleOperation;
using branchforge::SampleResult;
using branchforge::SamplingConfig;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::same_bits;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;

// A default SamplingConfig changed by `set`. Used instead of aggregate
// initialisation, which some compilers flag for every member left out
// (-Wmissing-field-initializers) and which would need updating whenever a
// member is added.
template <typename Set>
SamplingConfig sampling_config(Set&& set) {
  SamplingConfig config;
  set(config);
  return config;
}

// ---------------------------------------------------------------------------
// Watchdog: names the step that stopped making progress.

class Watchdog {
 public:
  explicit Watchdog(std::chrono::seconds limit)
      : limit_(limit), last_(Clock::now()), thread_([this] { watch(); }) {}
  Watchdog(const Watchdog&) = delete;
  Watchdog& operator=(const Watchdog&) = delete;
  ~Watchdog() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    condition_.notify_all();
    thread_.join();
  }

  void step(const std::string& name) {
    std::lock_guard lock(mutex_);
    name_ = name;
    last_ = Clock::now();
  }

 private:
  using Clock = std::chrono::steady_clock;

  void watch() {
    std::unique_lock lock(mutex_);
    while (!stop_) {
      condition_.wait_for(lock, std::chrono::milliseconds(200));
      if (!stop_ && Clock::now() - last_ > limit_) {
        std::cerr << "FAILED: no progress for " << limit_.count()
                  << " s; stalled at: " << name_ << std::endl;
        std::_Exit(1);
      }
    }
  }

  std::chrono::seconds limit_;
  std::mutex mutex_;
  std::condition_variable condition_;
  Clock::time_point last_;
  std::string name_ = "start";
  bool stop_ = false;
  std::thread thread_;
};

Watchdog* g_watchdog = nullptr;

void step(const std::string& name) {
  if (g_watchdog != nullptr) {
    g_watchdog->step(name);
  }
}

// ---------------------------------------------------------------------------
// A small deterministic model backend. It applies tokens to a private copy
// and publishes only on success, calls the checkpoint after every token (fed
// token, for a generation) and maps its results as the llama.cpp adapter
// does. With `nan_at` its logits at that position contain a NaN. throw_next()
// makes one later call throw instead of returning an error.

class TestBackendState final : public branchforge::detail::BackendState {
 public:
  Tokens tokens;
};

// Thrown by the test backend for an exception of a type that does not derive
// from std::exception.
struct NotAStandardException {};

class TestBackend final : public branchforge::detail::Backend {
 public:
  static constexpr std::uint32_t kVocabulary = 16;

  // The call that throw_next() makes throw. Advance and Generate throw after
  // they have staged two tokens.
  enum class Fault { None, MakeRoot, Fork, Advance, Generate, View };

  explicit TestBackend(std::optional<std::size_t> nan_at) : nan_at_(nan_at) {}

  // The next call of kind `fault` throws a std::runtime_error, or with
  // `standard` false a NotAStandardException. Disarmed when it fires.
  void throw_next(Fault fault, bool standard) {
    throw_standard_.store(standard, std::memory_order_relaxed);
    fault_.store(fault, std::memory_order_release);
  }

  Result<std::shared_ptr<branchforge::detail::BackendState>> make_root()
      override {
    throw_if_armed(Fault::MakeRoot);
    return std::shared_ptr<branchforge::detail::BackendState>(
        std::make_shared<TestBackendState>());
  }

  Result<std::shared_ptr<branchforge::detail::BackendState>> fork(
      const branchforge::detail::BackendState& source) override {
    throw_if_armed(Fault::Fork);
    auto state = std::make_shared<TestBackendState>();
    state->tokens = static_cast<const TestBackendState&>(source).tokens;
    return std::shared_ptr<branchforge::detail::BackendState>(state);
  }

  Result<AdvanceResult> advance(
      branchforge::detail::BackendState& state_ref,
      std::span<const TokenId> tokens,
      const branchforge::detail::AdvanceCheckpoint& checkpoint) override {
    auto& state = static_cast<TestBackendState&>(state_ref);
    Tokens staged = state.tokens;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      staged.push_back(tokens[index]);
      if (index + 1 == 2) {
        throw_if_armed(Fault::Advance);
      }
      if (auto error = check(checkpoint, index + 1)) {
        return *error;
      }
    }
    state.tokens = std::move(staged);
    return AdvanceResult{state.tokens.size(), logits_of(state.tokens)};
  }

  bool has_logits(const branchforge::detail::BackendState& state_ref)
      const override {
    // Like llama.cpp: a root state has no logits.
    return !static_cast<const TestBackendState&>(state_ref).tokens.empty();
  }

  Result<AdvanceResult> sample_and_advance(
      branchforge::detail::BackendState& state_ref,
      std::size_t max_tokens,
      const branchforge::detail::TokenChooser& chooser,
      const branchforge::detail::AdvanceCheckpoint& checkpoint) override {
    using Kind = branchforge::detail::TokenChoice::Kind;
    auto& state = static_cast<TestBackendState&>(state_ref);
    Tokens staged = state.tokens;
    for (std::size_t fed = 0; fed < max_tokens;) {
      const std::vector<float> logits = logits_of(staged);
      const branchforge::detail::TokenChoice choice = chooser(logits);
      if (choice.kind == Kind::Fail) {
        return Error{ErrorCode::InternalFailure, "chooser failed"};
      }
      if (choice.kind == Kind::Stop) {
        break;
      }
      staged.push_back(choice.token);
      ++fed;
      if (fed == 2) {
        throw_if_armed(Fault::Generate);
      }
      if (auto error = check(checkpoint, fed)) {
        return *error;
      }
    }
    state.tokens = std::move(staged);
    return AdvanceResult{state.tokens.size(), logits_of(state.tokens)};
  }

  StateView view(const branchforge::detail::BackendState& state_ref)
      const override {
    throw_if_armed(Fault::View);
    const auto& state = static_cast<const TestBackendState&>(state_ref);
    StateView out;
    out.position = state.tokens.size();
    out.attention_tokens = state.tokens;
    return out;
  }

  std::uint64_t engine_state_bytes() const override { return 0; }

 private:
  void throw_if_armed(Fault here) const {
    Fault expected = here;
    if (fault_.compare_exchange_strong(expected, Fault::None,
                                       std::memory_order_acquire)) {
      if (throw_standard_.load(std::memory_order_relaxed)) {
        throw std::runtime_error("test backend failure");
      }
      throw NotAStandardException{};
    }
  }

  static std::optional<Error> check(
      const branchforge::detail::AdvanceCheckpoint& checkpoint,
      std::size_t count) {
    using branchforge::detail::AdvanceCheck;
    const AdvanceCheck result =
        checkpoint ? checkpoint(count) : AdvanceCheck::Continue;
    switch (result) {
      case AdvanceCheck::Continue:
        return std::nullopt;
      case AdvanceCheck::InjectedFailure:
        return Error{ErrorCode::ResourceExhausted, "injected failure"};
      case AdvanceCheck::Cancelled:
        return Error{ErrorCode::Cancelled, "cancelled in the backend"};
    }
    return Error{ErrorCode::InternalFailure, "unknown checkpoint result"};
  }

  std::vector<float> logits_of(const Tokens& tokens) const {
    std::uint64_t mix = tokens.size() * 0x9E3779B97F4A7C15ULL;
    for (const TokenId token : tokens) {
      mix = (mix ^ (token + 1U)) * 0xBF58476D1CE4E5B9ULL;
    }
    std::vector<float> logits(kVocabulary);
    for (std::uint32_t token = 0; token < kVocabulary; ++token) {
      const std::uint64_t value = (mix ^ (token * 0x94D049BB133111EBULL)) >> 40;
      logits[token] = static_cast<float>(value % 1000U) / 100.0F;
    }
    if (nan_at_ && tokens.size() == *nan_at_) {
      logits[3] = std::numeric_limits<float>::quiet_NaN();
    }
    return logits;
  }

  std::optional<std::size_t> nan_at_;
  mutable std::atomic<Fault> fault_{Fault::None};
  std::atomic<bool> throw_standard_{true};
};

// ---------------------------------------------------------------------------
// Runtimes, branches and expected results.

enum class Model { Reference, Backend };

Model g_model = Model::Reference;
StorageMode g_mode = StorageMode::Shared;
std::size_t g_window = 0;

std::string where() {
  if (g_model == Model::Backend) {
    return "[backend]";
  }
  return std::string("[") +
         (g_mode == StorageMode::Shared ? "shared" : "eager") + ", window " +
         std::to_string(g_window) + "]";
}

Runtime make_runtime(std::shared_ptr<TestHooks> hooks = {},
                     std::size_t workers = 1,
                     std::optional<std::size_t> nan_at = std::nullopt) {
  Config config;
  config.test_hooks = std::move(hooks);
  config.async_worker_threads = workers;
  if (g_model == Model::Backend) {
    config.vocabulary_size = TestBackend::kVocabulary;
    return take(branchforge::detail::RuntimeFactory::create(
                    config, std::make_shared<TestBackend>(nan_at)),
                "backend runtime");
  }
  config.storage_mode = g_mode;
  config.attention_page_tokens = 2;
  config.window_tokens = g_window;
  return take(Runtime::create(config), "runtime");
}

const Tokens kPrefix{3, 1, 4};

// A branch with its own stream (Seed `seed`) after kPrefix.
Branch seeded_branch(const Runtime& runtime, std::uint64_t seed) {
  const Snapshot root = take(runtime.root_snapshot(), "root");
  ForkOptions options;
  options.stream = StreamMode::Seed;
  options.seed = seed;
  Branch branch = take(runtime.fork(root, options), "fork");
  take(runtime.advance(branch, kPrefix), "prefix");
  return branch;
}

struct Expected {
  SampleResult result;
  StateView view;
};

// The synchronous generation on a fresh runtime of the current kind.
Expected straight(std::uint64_t seed, const SamplingConfig& config) {
  Runtime runtime = make_runtime();
  Branch branch = seeded_branch(runtime, seed);
  Expected expected;
  expected.result = take(runtime.sample_and_advance(branch, config), "sync");
  expected.view = take(runtime.inspect(branch), "sync inspect");
  return expected;
}

bool same_result(const SampleResult& left, const SampleResult& right) {
  return left.position == right.position && left.tokens == right.tokens &&
         left.stop_token == right.stop_token &&
         same_bits(left.logits, right.logits);
}

// The live storage figures that a cancelled or failed operation must leave
// unchanged.
struct Live {
  std::uint64_t pages = 0;
  std::uint64_t page_bytes = 0;
  std::uint64_t recurrent = 0;
  std::uint64_t recurrent_bytes = 0;
  std::uint64_t windows = 0;
  std::uint64_t window_bytes = 0;
  std::uint64_t shared = 0;
  std::uint64_t engine = 0;
  bool operator==(const Live&) const = default;
};

Live live(const Runtime& runtime) {
  const MemoryStats stats = runtime.memory_stats();
  return {stats.live_attention_pages,  stats.live_attention_bytes,
          stats.live_recurrent_buffers, stats.live_recurrent_bytes,
          stats.live_window_buffers,   stats.live_window_bytes,
          stats.shared_bytes,          stats.engine_state_bytes};
}

bool nothing_live(const Runtime& runtime) {
  const MemoryStats stats = runtime.memory_stats();
  return stats.live_attention_pages == 0 && stats.live_recurrent_buffers == 0 &&
         stats.live_window_buffers == 0 && stats.allocations == stats.frees;
}

// Everything observable about a branch at its boundary: the view, including
// the sampling stream, and the boundary logits.
struct Boundary {
  StateView view;
  std::vector<float> logits;
};

Boundary boundary(const Runtime& runtime, Branch& branch,
                  const std::string& context) {
  Boundary out;
  out.view = take(runtime.inspect(branch), context + ": inspect");
  out.logits = take(runtime.advance(branch, Tokens{}), context + ": logits").logits;
  return out;
}

void require_same_boundary(const Boundary& actual,
                           const Boundary& expected,
                           const std::string& context) {
  require(same_view(actual.view, expected.view),
          context + ": view (including the sampling stream) changed");
  require(same_bits(actual.logits, expected.logits),
          context + ": boundary logits changed");
}

bool is_final(OperationStatus status) {
  return status != OperationStatus::Pending &&
         status != OperationStatus::Running;
}

// Every call on `branch` is Busy while an operation is outstanding on it.
void require_busy(const Runtime& runtime, Branch& branch,
                  const std::string& context) {
  const Tokens one{1};
  SamplingConfig two;
  two.max_tokens = 2;
  require_error(runtime.advance(branch, one), ErrorCode::Busy,
                context + ": advance");
  require_error(runtime.advance(branch, Tokens{}), ErrorCode::Busy,
                context + ": empty advance");
  require_error(runtime.advance_async(branch, one), ErrorCode::Busy,
                context + ": advance_async");
  require_error(runtime.sample_and_advance(branch, two), ErrorCode::Busy,
                context + ": sample_and_advance");
  require_error(runtime.sample_and_advance(branch, sampling_config([](SamplingConfig& c) { c.max_tokens = 0; })),
                ErrorCode::Busy, context + ": sample_and_advance of 0 tokens");
  require_error(runtime.sample_and_advance_async(branch, two), ErrorCode::Busy,
                context + ": sample_and_advance_async");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::Busy, context + ": KEEP");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Discard),
                ErrorCode::Busy, context + ": DISCARD");
  require_error(runtime.inspect(branch), ErrorCode::Busy,
                context + ": inspect");
}

// Generation settings: plain, greedy, top-k with top-p, zero tokens, and (if
// one exists) a stop token first sampled as the fourth choice of `plain`.
std::vector<SamplingConfig> configs() {
  std::vector<SamplingConfig> out;
  SamplingConfig plain;
  plain.max_tokens = 6;
  out.push_back(plain);
  SamplingConfig greedy = plain;
  greedy.temperature = 0.0;
  out.push_back(greedy);
  SamplingConfig narrow = plain;
  narrow.top_k = 3;
  narrow.top_p = 0.8;
  narrow.temperature = 0.7;
  out.push_back(narrow);
  SamplingConfig zero;
  zero.max_tokens = 0;
  out.push_back(zero);
  const Expected free_run = straight(11, plain);
  const Tokens& tokens = free_run.result.tokens;
  if (tokens.size() > 3 &&
      std::find(tokens.begin(), tokens.begin() + 3, tokens[3]) ==
          tokens.begin() + 3) {
    SamplingConfig stop = plain;
    stop.stop_tokens = {tokens[3], TestBackend::kVocabulary - 1};
    if (tokens[3] == TestBackend::kVocabulary - 1 ||
        std::find(tokens.begin(), tokens.begin() + 3,
                  TestBackend::kVocabulary - 1) != tokens.begin() + 3) {
      stop.stop_tokens = {tokens[3]};
    }
    out.push_back(stop);
  }
  return out;
}

std::string describe(const SamplingConfig& config) {
  return "t" + std::to_string(config.temperature) + " k" +
         std::to_string(config.top_k) + " p" + std::to_string(config.top_p) +
         " max " + std::to_string(config.max_tokens) + " stops " +
         std::to_string(config.stop_tokens.size());
}

// ---------------------------------------------------------------------------
// Tests.

// Success equals the synchronous call bit for bit: result, view including
// the sampling stream, boundary logits, and live storage.
void test_async_matches_sync() {
  for (const std::size_t workers : {std::size_t{1}, std::size_t{3}}) {
    Runtime runtime = make_runtime({}, workers);
    Runtime oracle_runtime = make_runtime();
    for (const SamplingConfig& config : configs()) {
      const std::string context =
          where() + " sync == async, " + describe(config);
      step(context);
      Branch oracle = seeded_branch(oracle_runtime, 11);
      const SampleResult expected =
          take(oracle_runtime.sample_and_advance(oracle, config), context);
      Branch branch = seeded_branch(runtime, 11);
      SampleOperation operation =
          take(runtime.sample_and_advance_async(branch, config), context);
      require(operation.valid(), context + ": handle not valid");
      const SampleResult actual = take(operation.wait(), context + ": wait");
      require(operation.status() == OperationStatus::Succeeded,
              context + ": status");
      require(same_result(actual, expected), context + ": result differs");
      require(same_result(take(operation.wait(), context), expected),
              context + ": second wait differs");
      require_same_boundary(boundary(runtime, branch, context),
                            boundary(oracle_runtime, oracle, context), context);
      require(live(runtime) == live(oracle_runtime),
              context + ": live storage differs");
      // A generation continues from where the async one ended exactly as
      // from the synchronous one.
      SamplingConfig more = config;
      more.max_tokens = 3;
      require(same_result(
                  take(runtime.sample_and_advance(branch, more), context),
                  take(oracle_runtime.sample_and_advance(oracle, more), context)),
              context + ": continuation differs");
      take(runtime.discard_or_keep(branch, BranchDecision::Discard), context);
      take(oracle_runtime.discard_or_keep(oracle, BranchDecision::Discard),
           context);
    }
  }
}

// The operation works on its own copy of the configuration: changing or
// destroying the caller's object after submission has no effect.
void test_config_copied() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_runtime(hooks);
  SamplingConfig original;
  original.max_tokens = 5;
  original.temperature = 0.9;
  original.stop_tokens = {TestBackend::kVocabulary - 2};
  const Expected expected = straight(11, original);
  for (const bool destroy : {false, true}) {
    const std::string context =
        where() + " config copied" + (destroy ? " (destroyed)" : " (changed)");
    step(context);
    Branch branch = seeded_branch(runtime, 11);
    auto caller = std::make_unique<SamplingConfig>(original);
    hooks->pause_next_async_before_start();
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, *caller), context);
    hooks->wait_until_async_paused();
    if (destroy) {
      caller.reset();
    } else {
      caller->max_tokens = 1;
      caller->temperature = 0.0;
      caller->top_k = 1;
      caller->stop_tokens.assign(1000, 0);
    }
    hooks->resume_async();
    require(same_result(take(operation.wait(), context), expected.result),
            context + ": the caller's configuration was used after submission");
    require(same_view(take(runtime.inspect(branch), context), expected.view),
            context + ": view");
  }
}

enum class Point { BeforeStart, AfterTokens, AfterCommit };

// Cancellation at every pause point: before start, after each fed token
// (the last of which is the last check before the commit), and after the
// commit, where it is ignored. A cancelled generation leaves the branch, its
// stream, its logits and live storage unchanged, and a retry reproduces the
// uninterrupted result.
void test_cancel_at_every_point() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_runtime(hooks);
  for (const SamplingConfig& config : configs()) {
    const Expected expected = straight(11, config);
    const std::size_t fed = expected.result.tokens.size();
    std::vector<std::pair<Point, std::size_t>> cases{{Point::BeforeStart, 0}};
    for (std::size_t count = 1; count <= fed; ++count) {
      cases.emplace_back(Point::AfterTokens, count);
    }
    cases.emplace_back(Point::AfterCommit, 0);
    for (const auto& [point, count] : cases) {
      const std::string context =
          where() + " cancel " +
          (point == Point::BeforeStart
               ? std::string("before start")
               : point == Point::AfterCommit
                     ? std::string("after commit")
                     : "after " + std::to_string(count) + " of " +
                           std::to_string(fed) + " tokens") +
          ", " + describe(config);
      step(context);
      Branch branch = seeded_branch(runtime, 11);
      const Boundary before = boundary(runtime, branch, context + " before");
      const Live live_before = live(runtime);
      switch (point) {
        case Point::BeforeStart:
          hooks->pause_next_async_before_start();
          break;
        case Point::AfterTokens:
          hooks->pause_next_async_after_tokens(count);
          break;
        case Point::AfterCommit:
          hooks->pause_next_async_after_commit();
          break;
      }
      SampleOperation operation =
          take(runtime.sample_and_advance_async(branch, config), context);
      hooks->wait_until_async_paused();
      require(operation.status() == OperationStatus::Running,
              context + ": status while paused");
      require_busy(runtime, branch, context);
      operation.cancel();
      const Result<SampleResult> result = operation.wait();
      operation.cancel();
      if (point == Point::AfterCommit) {
        require(result.has_value(),
                context + ": a cancel after the commit must be ignored");
        require(same_result(result.value(), expected.result),
                context + ": committed result");
        require(operation.status() == OperationStatus::Succeeded,
                context + ": status after a cancel after the commit");
        require(same_view(take(runtime.inspect(branch), context), expected.view),
                context + ": committed view");
        continue;
      }
      require_error(result, ErrorCode::Cancelled, context);
      require(operation.status() == OperationStatus::Cancelled,
              context + ": status of a cancelled generation");
      require(live(runtime) == live_before,
              context + ": live storage changed by a cancelled generation");
      require_same_boundary(boundary(runtime, branch, context), before,
                            context + " (not rolled back)");
      SampleOperation retry =
          take(runtime.sample_and_advance_async(branch, config),
               context + ": retry");
      require(same_result(take(retry.wait(), context + ": retry"),
                          expected.result),
              context + ": retry differs from the uninterrupted generation");
      require(same_view(take(runtime.inspect(branch), context), expected.view),
              context + ": view after the retry");
    }
  }
}

// A cancel that arrives after the last check is ignored: here the worker
// has passed the check after the last fed token and stops after the commit.
// Also a cancel of a finished generation.
void test_late_cancel_is_ignored() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_runtime(hooks);
  SamplingConfig config;
  config.max_tokens = 4;
  const Expected expected = straight(12, config);
  const std::string context = where() + " late cancel";
  step(context);
  Branch branch = seeded_branch(runtime, 12);
  hooks->pause_next_async_after_tokens(config.max_tokens);
  SampleOperation operation =
      take(runtime.sample_and_advance_async(branch, config), context);
  hooks->wait_until_async_paused();
  hooks->pause_next_async_after_commit();
  hooks->resume_async();
  hooks->wait_until_async_paused();
  operation.cancel();
  hooks->resume_async();
  require(same_result(take(operation.wait(), context), expected.result),
          context + ": result");
  operation.cancel();
  require(operation.status() == OperationStatus::Succeeded,
          context + ": status after cancelling a finished generation");
  require(same_view(take(runtime.inspect(branch), context), expected.view),
          context + ": view");
}

// Failures found while generating are reported by wait() with the branch
// unchanged, and a retry reproduces the uninterrupted result.
void test_failures_while_generating() {
  SamplingConfig config;
  config.max_tokens = 6;
  const Expected expected = straight(13, config);
  for (std::size_t after = 1; after <= expected.result.tokens.size(); ++after) {
    const std::string context =
        where() + " injected failure after " + std::to_string(after);
    step(context);
    auto hooks = std::make_shared<TestHooks>();
    Runtime runtime = make_runtime(hooks);
    Branch branch = seeded_branch(runtime, 13);
    const Boundary before = boundary(runtime, branch, context);
    const Live live_before = live(runtime);
    hooks->fail_next_advance_after_tokens(after);
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, config), context);
    require_error(operation.wait(), ErrorCode::ResourceExhausted, context);
    require(operation.status() == OperationStatus::Failed,
            context + ": status");
    require(live(runtime) == live_before, context + ": live storage changed");
    require_same_boundary(boundary(runtime, branch, context), before, context);
    SampleOperation retry =
        take(runtime.sample_and_advance_async(branch, config), context);
    require(same_result(take(retry.wait(), context), expected.result),
            context + ": retry differs");
  }
  if (g_model == Model::Backend) {
    // Non-finite logits two tokens into the generation.
    const std::string context = where() + " NaN logits";
    step(context);
    Runtime runtime = make_runtime({}, 1, kPrefix.size() + 2);
    Branch branch = seeded_branch(runtime, 13);
    const StateView before = take(runtime.inspect(branch), context);
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, config), context);
    require_error(operation.wait(), ErrorCode::InternalFailure, context);
    require(operation.status() == OperationStatus::Failed,
            context + ": status");
    require(same_view(take(runtime.inspect(branch), context), before),
            context + ": view changed");
    require_error(runtime.sample_and_advance(branch, config),
                  ErrorCode::InternalFailure, context + ": sync");
  }
}

// Every check of sample_and_advance before sampling is made at submission
// and returned by the call, with the same code as the synchronous call, and
// leaves the branch Ready and unchanged.
void test_submission_errors() {
  const std::string base = where() + " submission error";
  step(base);
  Runtime runtime = make_runtime();
  Branch branch = seeded_branch(runtime, 14);
  const StateView before = take(runtime.inspect(branch), base);
  const auto both = [&](Branch& target, const SamplingConfig& config,
                        ErrorCode expected, const std::string& row,
                        const Runtime* on = nullptr) {
    const Runtime& used = on != nullptr ? *on : runtime;
    const std::string context = base + ": " + row;
    require_error(used.sample_and_advance(target, config), expected,
                  context + " (sync)");
    require_error(used.sample_and_advance_async(target, config), expected,
                  context + " (async)");
    require(same_view(take(runtime.inspect(branch), context), before),
            context + ": branch changed or not Ready");
  };
  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kInf = std::numeric_limits<double>::infinity();
  both(branch, sampling_config([](SamplingConfig& c) { c.temperature = -1.0; }), ErrorCode::InvalidArgument,
       "negative temperature");
  both(branch, sampling_config([&](SamplingConfig& c) { c.temperature = kNaN; }), ErrorCode::InvalidArgument,
       "NaN temperature");
  both(branch, sampling_config([&](SamplingConfig& c) { c.temperature = kInf; }), ErrorCode::InvalidArgument,
       "infinite temperature");
  both(branch, sampling_config([](SamplingConfig& c) { c.temperature = 1e-310; }), ErrorCode::InvalidArgument,
       "temperature whose reciprocal is not finite");
  both(branch, sampling_config([](SamplingConfig& c) { c.top_p = 0.0; }), ErrorCode::InvalidArgument, "top_p 0");
  both(branch, sampling_config([](SamplingConfig& c) { c.top_p = 1.5; }), ErrorCode::InvalidArgument, "top_p above 1");
  both(branch, sampling_config([&](SamplingConfig& c) { c.top_p = kNaN; }), ErrorCode::InvalidArgument, "top_p NaN");
  both(branch, sampling_config([&](SamplingConfig& c) { c.min_p = kNaN; }), ErrorCode::InvalidArgument, "min_p NaN");
  both(branch, sampling_config([](SamplingConfig& c) { c.min_p = -0.5; }), ErrorCode::InvalidArgument,
       "min_p negative");
  both(branch, sampling_config([](SamplingConfig& c) { c.min_p = 2.0; }), ErrorCode::InvalidArgument,
       "min_p above 1");
  both(branch, sampling_config([](SamplingConfig& c) { c.min_p = std::nextafter(1.0, 2.0); }),
       ErrorCode::InvalidArgument, "min_p nextafter(1, 2)");
  both(branch, sampling_config([&](SamplingConfig& c) {
         c.temperature = 0.0;
         c.min_p = kNaN;
       }),
       ErrorCode::InvalidArgument, "min_p NaN under greedy");
  both(branch, sampling_config([&](SamplingConfig& c) {
         c.min_p = kNaN;
         c.stop_tokens = {1000};
       }),
       ErrorCode::InvalidArgument, "min_p NaN before a bad stop token");
  both(branch, sampling_config([](SamplingConfig& c) { c.repeat_penalty = 0.0; }), ErrorCode::InvalidArgument,
       "repeat_penalty 0");
  both(branch, sampling_config([&](SamplingConfig& c) { c.frequency_penalty = kNaN; }),
       ErrorCode::InvalidArgument, "frequency_penalty NaN");
  both(branch, sampling_config([](SamplingConfig& c) { c.presence_penalty = -300.0; }),
       ErrorCode::InvalidArgument, "presence_penalty -300");
  both(branch, sampling_config([](SamplingConfig& c) { c.penalty_last_n = (1U << 20) + 1; }),
       ErrorCode::InvalidArgument, "penalty_last_n above 2^20");
  both(branch, sampling_config([&](SamplingConfig& c) {
         c.temperature = 0.0;
         c.repeat_penalty = kNaN;
         c.penalty_last_n = 0;
       }),
       ErrorCode::InvalidArgument, "repeat_penalty NaN under greedy with penalty_last_n 0");
  both(branch, sampling_config([](SamplingConfig& c) {
         c.penalty_last_n = ~0U;
         c.stop_tokens = {1000};
       }),
       ErrorCode::InvalidArgument, "penalty_last_n before a bad stop token");
  {
    // The asynchronous call reports the same message as the synchronous one,
    // and a bad top_p before a bad min_p.
    const auto messages = [&](const SamplingConfig& config, const std::string& named, const std::string& row) {
      const auto sync = runtime.sample_and_advance(branch, config);
      const auto async = runtime.sample_and_advance_async(branch, config);
      require(!sync && !async && sync.error().message == async.error().message &&
                  sync.error().message.find(named) != std::string::npos,
              base + ": " + row + ": messages differ or do not name " + named);
    };
    messages(sampling_config([](SamplingConfig& c) { c.min_p = -1.0; }), "min_p", "min_p message");
    messages(sampling_config([](SamplingConfig& c) { c.repeat_penalty = 0.0; }), "repeat_penalty",
             "repeat_penalty message");
    messages(sampling_config([](SamplingConfig& c) { c.frequency_penalty = 257.0; }), "frequency_penalty",
             "frequency_penalty message");
    messages(sampling_config([](SamplingConfig& c) { c.presence_penalty = 257.0; }), "presence_penalty",
             "presence_penalty message");
    messages(sampling_config([](SamplingConfig& c) { c.penalty_last_n = ~0U; }), "penalty_last_n",
             "penalty_last_n message");
    messages(sampling_config([&](SamplingConfig& c) {
               c.min_p = kNaN;
               c.repeat_penalty = kNaN;
             }),
             "min_p", "min_p before repeat_penalty");
    messages(sampling_config([&](SamplingConfig& c) {
               c.top_p = 0.0;
               c.min_p = kNaN;
             }),
             "top_p", "top_p before min_p");
  }
  both(branch, sampling_config([](SamplingConfig& c) { c.stop_tokens = {1, 1000}; }), ErrorCode::InvalidToken,
       "stop token outside the vocabulary");
  // Rejected even with max_tokens 0, as by the synchronous call.
  both(branch, sampling_config([](SamplingConfig& c) {
         c.max_tokens = 0;
         c.stop_tokens = {1000};
       }),
       ErrorCode::InvalidToken, "stop token outside the vocabulary, 0 tokens");

  Branch empty;
  both(empty, {}, ErrorCode::InvalidHandle, "empty branch");
  Runtime other = make_runtime();
  Branch foreign = seeded_branch(other, 1);
  both(foreign, {}, ErrorCode::WrongRuntime, "branch of another runtime");
  Branch stale = seeded_branch(runtime, 2);
  take(runtime.discard_or_keep(stale, BranchDecision::Discard), base);
  both(stale, {}, ErrorCode::StaleHandle, "discarded branch");
  Branch kept = seeded_branch(runtime, 3);
  take(runtime.discard_or_keep(kept, BranchDecision::Keep), base);
  both(kept, {}, ErrorCode::StaleHandle, "kept branch");
  Runtime moved_to = make_runtime();
  Runtime moved_from = std::move(moved_to);
  both(branch, {}, ErrorCode::InvalidHandle, "moved-from runtime", &moved_to);

  // Busy while an asynchronous advance is outstanding.
  {
    auto hooks = std::make_shared<TestHooks>();
    Runtime hooked = make_runtime(hooks);
    Branch busy = seeded_branch(hooked, 4);
    hooks->pause_next_async_before_start();
    Operation advance = take(hooked.advance_async(busy, Tokens{5}), base);
    hooks->wait_until_async_paused();
    require_error(hooked.sample_and_advance_async(busy, {}), ErrorCode::Busy,
                  base + ": during advance_async");
    require_error(hooked.sample_and_advance(busy, {}), ErrorCode::Busy,
                  base + ": sync during advance_async");
    hooks->resume_async();
    take(advance.wait(), base);
  }

  // PositionLimit: position + max_tokens above max_position, whether or not
  // a stop token would end the generation earlier.
  {
    Config config;
    if (g_model == Model::Backend) {
      config.vocabulary_size = TestBackend::kVocabulary;
    }
    config.max_position = kPrefix.size() + 2;
    Runtime limited =
        g_model == Model::Backend
            ? take(branchforge::detail::RuntimeFactory::create(
                       config, std::make_shared<TestBackend>(std::nullopt)),
                   "limited backend runtime")
            : take(Runtime::create(config), "limited runtime");
    Branch near_end = seeded_branch(limited, 5);
    const std::string context = base + ": position limit";
    for (TokenId token = 0; token < TestBackend::kVocabulary; ++token) {
      SamplingConfig over;
      over.max_tokens = 3;
      over.stop_tokens.push_back(token);
      require_error(limited.sample_and_advance(near_end, over),
                    ErrorCode::PositionLimit, context + " (sync)");
      require_error(limited.sample_and_advance_async(near_end, over),
                    ErrorCode::PositionLimit, context + " (async)");
    }
    SamplingConfig fits;
    fits.max_tokens = 2;
    take(take(limited.sample_and_advance_async(near_end, fits), context).wait(),
         context + ": generation up to the limit");
  }

  if (g_model == Model::Backend) {
    // A backend state without logits cannot be sampled from.
    Runtime fresh = make_runtime();
    const Snapshot root = take(fresh.root_snapshot(), base);
    Branch at_root = take(fresh.fork(root), base);
    require_error(fresh.sample_and_advance_async(at_root, {}),
                  ErrorCode::InvalidArgument, base + ": no logits (async)");
    require_error(fresh.sample_and_advance(at_root, {}),
                  ErrorCode::InvalidArgument, base + ": no logits (sync)");
    SampleOperation zero = take(
        fresh.sample_and_advance_async(at_root, sampling_config([](SamplingConfig& c) { c.max_tokens = 0; })), base);
    require(take(zero.wait(), base + ": 0 tokens at the root").tokens.empty(),
            base + ": 0 tokens at the root");
  } else {
    // A vocabulary above 2^23 is rejected by sampling.
    Config config;
    config.vocabulary_size = (1U << 23U) + 1U;
    Runtime huge = take(Runtime::create(config), "huge-vocabulary runtime");
    const Snapshot root = take(huge.root_snapshot(), base);
    Branch wide = take(huge.fork(root), base);
    require_error(huge.sample_and_advance_async(wide, {}),
                  ErrorCode::InvalidArgument, base + ": vocabulary (async)");
    require_error(huge.sample_and_advance(wide, {}),
                  ErrorCode::InvalidArgument, base + ": vocabulary (sync)");
    take(huge.inspect(wide), base + ": wide branch not Ready");
  }
}

// Whether allocation_tracker.cpp can fail allocations (set in main), and how
// many checks were skipped because it cannot (a ThreadSanitizer build).
bool g_tracking_available = true;
std::size_t g_tracking_skipped = 0;

// The configuration is copied inside the call, so an allocation failure of
// the copy is returned as ResourceExhausted rather than thrown, and leaves
// the branch Ready.
void test_config_copy_allocation_failure() {
  const std::string context = where() + " config copy allocation failure";
  step(context);
  if (!g_tracking_available) {
    ++g_tracking_skipped;
    return;
  }
  Runtime runtime = make_runtime();
  Branch branch = seeded_branch(runtime, 15);
  SamplingConfig config;
  config.max_tokens = 3;
  // 800 KB of stop tokens (all of them repeats of one id); the copy is the
  // only allocation of the call above 400 KB.
  config.stop_tokens.assign(200'000, TestBackend::kVocabulary - 1);
  const StateView before = take(runtime.inspect(branch), context);
  Result<SampleOperation> submitted = Error{ErrorCode::InternalFailure, "unset"};
  try {
    branchforge_test::fail_allocations_larger_than(400'000);
    submitted = runtime.sample_and_advance_async(branch, config);
    branchforge_test::fail_allocations_larger_than(
        std::numeric_limits<std::size_t>::max());
  } catch (const std::exception& exception) {
    branchforge_test::fail_allocations_larger_than(
        std::numeric_limits<std::size_t>::max());
    throw std::runtime_error(context + ": exception escaped: " +
                             exception.what());
  }
  require_error(submitted, ErrorCode::ResourceExhausted, context);
  require(same_view(take(runtime.inspect(branch), context), before),
          context + ": branch changed or left Busy");
  // Without the injected failure the same call succeeds.
  const Expected expected = straight(15, config);
  SampleOperation operation =
      take(runtime.sample_and_advance_async(branch, config), context);
  require(same_result(take(operation.wait(), context), expected.result),
          context + ": result after the failure");
}

// While a generation is outstanding (queued, paused before start, after a
// token, after the commit) every call on its branch is Busy, and calls that
// do not touch the branch work.
void test_busy_matrix() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_runtime(hooks, 1);
  SamplingConfig config;
  config.max_tokens = 4;
  const Expected expected = straight(16, config);
  for (const Point point :
       {Point::BeforeStart, Point::AfterTokens, Point::AfterCommit}) {
    const std::string context =
        where() + " busy " + std::to_string(static_cast<int>(point));
    step(context);
    Branch branch = seeded_branch(runtime, 16);
    Branch other = seeded_branch(runtime, 17);
    const Snapshot root = take(runtime.root_snapshot(), context);
    if (point == Point::BeforeStart) {
      hooks->pause_next_async_before_start();
    } else if (point == Point::AfterTokens) {
      hooks->pause_next_async_after_tokens(2);
    } else {
      hooks->pause_next_async_after_commit();
    }
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, config), context);
    hooks->wait_until_async_paused();
    require_busy(runtime, branch, context);
    // Not branch-local: unaffected.
    take(runtime.inspect(root), context + ": inspect(snapshot)");
    (void)runtime.memory_stats();
    Branch forked = take(runtime.fork(root), context + ": fork");
    take(runtime.advance(other, Tokens{2}), context + ": other branch");
    // Queued behind the paused generation (one worker): Busy too.
    SampleOperation queued =
        take(runtime.sample_and_advance_async(other, config), context);
    require(queued.status() == OperationStatus::Pending,
            context + ": queued status");
    require_busy(runtime, other, context + " (queued)");
    hooks->resume_async();
    require(same_result(take(operation.wait(), context), expected.result),
            context + ": result");
    take(queued.wait(), context + ": queued");
    take(runtime.inspect(branch), context + ": Ready after the generation");
    take(runtime.inspect(other), context + ": Ready after the queued one");
  }
}

// The branch is Ready by the time the operation is seen to be final,
// through status() or wait(); repeated many times so that a branch released
// after the completion is published would be observed.
void test_ready_when_final() {
  const std::string context = where() + " ready when final";
  step(context);
  Runtime runtime = make_runtime({}, 1);
  Branch branch = seeded_branch(runtime, 18);
  SamplingConfig config;
  config.max_tokens = 1;
  for (int round = 0; round < 1500; ++round) {
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, config),
             context + ": submit round " + std::to_string(round));
    if (round % 2 == 0) {
      while (!is_final(operation.status())) {
      }
    } else {
      take(operation.wait(), context);
    }
    require(runtime.inspect(branch).has_value(),
            context + ": branch not Ready when the operation was final (round " +
                std::to_string(round) + ")");
    take(operation.wait(), context);
  }
}

// Advances and generations on different branches share the queue, with one
// worker and with several; each equals its synchronous counterpart.
void test_mixed_queue() {
  for (const std::size_t workers : {std::size_t{1}, std::size_t{4}}) {
    const std::string context =
        where() + " mixed queue, " + std::to_string(workers) + " workers";
    step(context);
    constexpr std::size_t kBranches = 8;
    Runtime runtime = make_runtime({}, workers);
    Runtime oracle_runtime = make_runtime();
    std::vector<Branch> branches;
    std::vector<Branch> oracles;
    std::vector<Operation> advances;
    std::vector<SampleOperation> generations;
    std::vector<AdvanceResult> expected_advances;
    std::vector<SampleResult> expected_generations;
    SamplingConfig config;
    config.max_tokens = 7;
    config.top_k = 5;
    for (std::size_t index = 0; index < kBranches; ++index) {
      branches.push_back(seeded_branch(runtime, 100 + index));
      oracles.push_back(seeded_branch(oracle_runtime, 100 + index));
      if (index % 2 == 0) {
        const Tokens tokens{static_cast<TokenId>(index % 7), 2, 5};
        expected_advances.push_back(
            take(oracle_runtime.advance(oracles.back(), tokens), context));
        advances.push_back(
            take(runtime.advance_async(branches.back(), tokens), context));
      } else {
        expected_generations.push_back(
            take(oracle_runtime.sample_and_advance(oracles.back(), config),
                 context));
        generations.push_back(
            take(runtime.sample_and_advance_async(branches.back(), config),
                 context));
      }
    }
    for (std::size_t index = 0; index < advances.size(); ++index) {
      const AdvanceResult result = take(advances[index].wait(), context);
      require(result.position == expected_advances[index].position &&
                  same_bits(result.logits, expected_advances[index].logits),
              context + ": advance result differs");
    }
    for (std::size_t index = 0; index < generations.size(); ++index) {
      require(same_result(take(generations[index].wait(), context),
                          expected_generations[index]),
              context + ": generation result differs");
    }
    for (std::size_t index = 0; index < kBranches; ++index) {
      require(same_view(take(runtime.inspect(branches[index]), context),
                        take(oracle_runtime.inspect(oracles[index]), context)),
              context + ": view differs");
    }
  }
}

// A Pending operation is cancelled at once, with the result type of its own
// kind, while the one ahead of it (of the other kind) is paused.
void test_pending_cancel_in_queue() {
  for (const bool generation_ahead : {true, false}) {
    const std::string context =
        where() + " pending cancel behind " +
        (generation_ahead ? "a generation" : "an advance");
    step(context);
    auto hooks = std::make_shared<TestHooks>();
    Runtime runtime = make_runtime(hooks, 1);
    Branch first = seeded_branch(runtime, 1);
    Branch second = seeded_branch(runtime, 2);
    Branch third = seeded_branch(runtime, 3);
    const StateView second_before = take(runtime.inspect(second), context);
    SamplingConfig config;
    config.max_tokens = 4;
    const Expected expected_third = straight(3, config);
    hooks->pause_next_async_before_start();
    std::optional<Operation> advance_ahead;
    std::optional<SampleOperation> generation_ahead_op;
    if (generation_ahead) {
      generation_ahead_op.emplace(
          take(runtime.sample_and_advance_async(first, config), context));
    } else {
      advance_ahead.emplace(take(runtime.advance_async(first, Tokens{5, 6}), context));
    }
    hooks->wait_until_async_paused();
    if (generation_ahead) {
      // An advance behind a generation.
      Operation queued = take(runtime.advance_async(second, Tokens{1, 2}), context);
      require(queued.status() == OperationStatus::Pending, context + ": pending");
      queued.cancel();
      require(queued.status() == OperationStatus::Cancelled,
              context + ": not cancelled at once");
      require_error(queued.wait(), ErrorCode::Cancelled, context);
    } else {
      SampleOperation queued =
          take(runtime.sample_and_advance_async(second, config), context);
      require(queued.status() == OperationStatus::Pending, context + ": pending");
      queued.cancel();
      require(queued.status() == OperationStatus::Cancelled,
              context + ": not cancelled at once");
      require_error(queued.wait(), ErrorCode::Cancelled, context);
    }
    require(same_view(take(runtime.inspect(second), context), second_before),
            context + ": cancelled branch changed");
    // A generation queued after the cancelled one still runs.
    SampleOperation behind =
        take(runtime.sample_and_advance_async(third, config), context);
    hooks->resume_async();
    if (generation_ahead) {
      take(generation_ahead_op->wait(), context + ": the generation ahead");
    } else {
      take(advance_ahead->wait(), context + ": the advance ahead");
    }
    require(same_result(take(behind.wait(), context), expected_third.result),
            context + ": generation behind");
  }
}

// Dropping the handle does not cancel: the generation finishes and is
// committed. Dropping the branch lets the generation finish and then
// discards the branch, reclaiming its storage.
void test_handle_and_branch_drops() {
  SamplingConfig config;
  config.max_tokens = 5;
  const Expected expected = straight(19, config);
  {
    const std::string context = where() + " handle dropped";
    step(context);
    auto hooks = std::make_shared<TestHooks>();
    Runtime runtime = make_runtime(hooks);
    Branch branch = seeded_branch(runtime, 19);
    hooks->pause_next_async_after_tokens(2);
    std::optional<SampleOperation> operation(
        take(runtime.sample_and_advance_async(branch, config), context));
    hooks->wait_until_async_paused();
    operation.reset();
    hooks->resume_async();
    Result<StateView> view = runtime.inspect(branch);
    while (!view && view.error().code == ErrorCode::Busy) {
      std::this_thread::yield();
      view = runtime.inspect(branch);
    }
    require(view.has_value() && same_view(view.value(), expected.view),
            context + ": the generation did not complete");
  }
  for (const bool drop_handle : {false, true}) {
    const std::string context =
        where() + " branch dropped" + (drop_handle ? " with its handle" : "");
    step(context);
    auto hooks = std::make_shared<TestHooks>();
    Runtime runtime = make_runtime(hooks);
    std::optional<Branch> branch(seeded_branch(runtime, 19));
    hooks->pause_next_async_after_tokens(2);
    std::optional<SampleOperation> operation(
        take(runtime.sample_and_advance_async(*branch, config), context));
    hooks->wait_until_async_paused();
    branch.reset();
    if (drop_handle) {
      operation.reset();
    }
    hooks->resume_async();
    if (operation) {
      require(same_result(take(operation->wait(), context), expected.result),
              context + ": the generation did not finish");
    } else {
      // One worker: a probe queued behind it completes after it.
      Branch probe = seeded_branch(runtime, 20);
      take(take(runtime.sample_and_advance_async(probe, config), context).wait(),
           context + ": probe");
      take(runtime.discard_or_keep(probe, BranchDecision::Discard), context);
    }
    require(nothing_live(runtime),
            context + ": the dropped branch was not reclaimed");
  }
}

// Destroying or move-assigning over the Runtime cancels a running and a
// queued generation (and a queued advance) and joins; moving the Runtime
// keeps them.
void test_runtime_destruction_and_moves() {
  SamplingConfig config;
  config.max_tokens = 5;
  for (const bool move_assign : {false, true}) {
    const std::string context =
        where() + (move_assign ? " runtime move-assigned over"
                               : " runtime destroyed");
    step(context);
    auto hooks = std::make_shared<TestHooks>();
    std::optional<Runtime> runtime(make_runtime(hooks, 1));
    Branch running = seeded_branch(*runtime, 5);
    Branch queued = seeded_branch(*runtime, 6);
    Branch queued_advance = seeded_branch(*runtime, 7);
    hooks->pause_next_async_after_tokens(3);
    SampleOperation first =
        take(runtime->sample_and_advance_async(running, config), context);
    hooks->wait_until_async_paused();
    SampleOperation second =
        take(runtime->sample_and_advance_async(queued, config), context);
    Operation third =
        take(runtime->advance_async(queued_advance, Tokens{1, 2}), context);
    if (move_assign) {
      *runtime = make_runtime();
    } else {
      runtime.reset();
    }
    // Final before wait(): the runtime joined its workers.
    require(first.status() == OperationStatus::Cancelled,
            context + ": running generation not cancelled");
    require(second.status() == OperationStatus::Cancelled,
            context + ": queued generation not cancelled");
    require(third.status() == OperationStatus::Cancelled,
            context + ": queued advance not cancelled");
    require_error(first.wait(), ErrorCode::Cancelled, context + ": running");
    require_error(second.wait(), ErrorCode::Cancelled, context + ": queued");
    require_error(third.wait(), ErrorCode::Cancelled, context + ": advance");
    first.cancel();
    second.cancel();
  }
  {
    const std::string context = where() + " runtime moved";
    step(context);
    const Expected expected = straight(5, config);
    auto hooks = std::make_shared<TestHooks>();
    Runtime source = make_runtime(hooks, 1);
    Branch branch = seeded_branch(source, 5);
    hooks->pause_next_async_after_tokens(2);
    SampleOperation operation =
        take(source.sample_and_advance_async(branch, config), context);
    hooks->wait_until_async_paused();
    Runtime moved(std::move(source));
    hooks->resume_async();
    require(same_result(take(operation.wait(), context), expected.result),
            context + ": result");
    require(same_view(take(moved.inspect(branch), context), expected.view),
            context + ": view");
  }
}

void test_empty_handles() {
  const std::string context = where() + " empty handles";
  step(context);
  SampleOperation empty;
  require(!empty.valid(), context + ": default handle valid");
  require(empty.status() == OperationStatus::Failed, context + ": status");
  empty.cancel();
  require_error(empty.wait(), ErrorCode::InvalidHandle, context);

  Runtime runtime = make_runtime();
  Branch branch = seeded_branch(runtime, 9);
  SampleOperation source = take(
      runtime.sample_and_advance_async(branch, sampling_config([](SamplingConfig& c) { c.max_tokens = 2; })), context);
  SampleOperation target(std::move(source));
  require(!source.valid() && target.valid(), context + ": move");
  require(source.status() == OperationStatus::Failed,
          context + ": moved-from status");
  source.cancel();
  require_error(source.wait(), ErrorCode::InvalidHandle,
                context + ": moved-from wait");
  SampleOperation assigned;
  assigned = std::move(target);
  require(!target.valid() && assigned.valid(), context + ": move assignment");
  take(assigned.wait(), context);
}

// Several threads submit generations and advances, cancel at random, wait,
// and drop handles and branches. Every outcome must be legal: a success
// equals the oracle and a cancellation changes nothing.
void test_stress(unsigned seed) {
  constexpr int kThreads = 6;
  constexpr int kRounds = 30;
  SamplingConfig config;
  config.max_tokens = 150;
  const Expected expected = straight(77, config);
  const Tokens tokens(40, 9);
  AdvanceResult expected_advance;
  StateView expected_advance_view;
  {
    Runtime oracle = make_runtime();
    Branch branch = seeded_branch(oracle, 77);
    expected_advance = take(oracle.advance(branch, tokens), "oracle advance");
    expected_advance_view = take(oracle.inspect(branch), "oracle view");
  }
  Runtime runtime = make_runtime({}, 3);
  std::atomic<int> succeeded{0};
  std::atomic<int> cancelled{0};
  std::atomic<int> dropped{0};
  std::vector<std::string> failures(kThreads);
  std::vector<std::thread> threads;
  for (int thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([&, thread] {
      try {
        std::mt19937 random(seed * 100U + static_cast<unsigned>(thread));
        for (int round = 0; round < kRounds; ++round) {
          step(where() + " stress seed " + std::to_string(seed) + " thread " +
               std::to_string(thread) + " round " + std::to_string(round));
          std::optional<Branch> branch(seeded_branch(runtime, 77));
          const StateView before = take(runtime.inspect(*branch), "before");
          const bool generate = random() % 3 != 0;
          std::optional<SampleOperation> generation;
          std::optional<Operation> advance;
          if (generate) {
            generation.emplace(
                take(runtime.sample_and_advance_async(*branch, config), "submit"));
          } else {
            advance.emplace(take(runtime.advance_async(*branch, tokens), "submit"));
          }
          const unsigned action = random() % 6;
          if (action <= 2) {
            for (unsigned spin = random() % 3000; spin > 0; --spin) {
              if (spin % 32 == 0) {
                (void)(generate ? generation->status() : advance->status());
              }
              std::this_thread::yield();
            }
            if (generate) {
              generation->cancel();
            } else {
              advance->cancel();
            }
          }
          if (action == 3) {
            // Drop the handle (and sometimes the branch) without waiting.
            generation.reset();
            advance.reset();
            if (random() % 2 == 0) {
              branch.reset();
            }
            ++dropped;
            continue;
          }
          if (action == 4) {
            // Cancel from another thread while this one waits.
            std::thread canceller([&] {
              std::this_thread::yield();
              if (generate) {
                generation->cancel();
              } else {
                advance->cancel();
              }
            });
            const bool ok =
                generate ? generation->wait().has_value() : advance->wait().has_value();
            canceller.join();
            (void)ok;
          }
          bool ok = false;
          if (generate) {
            const Result<SampleResult> result = generation->wait();
            const StateView after = take(runtime.inspect(*branch), "after");
            if (result) {
              require(same_result(result.value(), expected.result),
                      "stress: generation result");
              require(same_view(after, expected.view), "stress: generation view");
              ok = true;
            } else {
              require(result.error().code == ErrorCode::Cancelled,
                      "stress: generation error " +
                          std::string(branchforge::to_string(result.error().code)));
              require(same_view(after, before), "stress: not rolled back");
            }
          } else {
            const Result<AdvanceResult> result = advance->wait();
            const StateView after = take(runtime.inspect(*branch), "after");
            if (result) {
              require(result.value().position == expected_advance.position &&
                          same_bits(result.value().logits, expected_advance.logits),
                      "stress: advance result");
              require(same_view(after, expected_advance_view),
                      "stress: advance view");
              ok = true;
            } else {
              require(result.error().code == ErrorCode::Cancelled,
                      "stress: advance error");
              require(same_view(after, before), "stress: not rolled back");
            }
          }
          if (ok) {
            ++succeeded;
          } else {
            ++cancelled;
          }
          if (round % 2 == 0) {
            take(runtime.discard_or_keep(*branch, BranchDecision::Discard),
                 "discard");
          }
        }
      } catch (const std::exception& exception) {
        failures[static_cast<std::size_t>(thread)] = exception.what();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const std::string& failure : failures) {
    require(failure.empty(), where() + " stress: " + failure);
  }
  std::cout << "  stress " << where() << " seed " << seed << ": "
            << succeeded.load() << " succeeded, " << cancelled.load()
            << " cancelled, " << dropped.load() << " dropped\n";
}

void test_api_compatibility() {
  const std::string context = where() + " API compatibility";
  step(context);
  Runtime runtime = make_runtime();
  Branch branch = seeded_branch(runtime, 31);
  require(branchforge_test::run_api_compatibility_patterns(runtime, branch) ==
              branchforge_test::api_compatibility_pattern_count(),
          context + ": a 0.4.0 usage pattern or the new call failed");
}

// A model backend that throws while computing, an exception derived from
// std::exception or of any other type: every call, synchronous or
// asynchronous, reports InternalFailure and leaves every branch and snapshot
// as it was. A failed fork creates no branch and takes no split index, and
// after all the failures the branch generates what a branch that never met
// one generates.
void test_backend_exceptions() {
  using Fault = TestBackend::Fault;
  SamplingConfig generate;
  generate.max_tokens = 5;
  const Tokens more{2, 7, 1};

  // The undisturbed run: fork, kPrefix, generation, on a fresh runtime.
  Runtime oracle_runtime = make_runtime();
  const Snapshot oracle_root = take(oracle_runtime.root_snapshot(), "oracle root");
  Branch oracle = take(oracle_runtime.fork(oracle_root), "oracle fork");
  take(oracle_runtime.advance(oracle, kPrefix), "oracle prefix");
  const StateView oracle_view = take(oracle_runtime.inspect(oracle), "oracle view");
  const SampleResult expected =
      take(oracle_runtime.sample_and_advance(oracle, generate), "oracle generation");

  for (const bool standard : {true, false}) {
    const std::string context =
        where() + " backend exceptions (" +
        (standard ? "std::runtime_error" : "not a std::exception") + ")";
    step(context);
    auto backend = std::make_shared<TestBackend>(std::nullopt);
    Config config;
    config.vocabulary_size = TestBackend::kVocabulary;
    // Exactly room for the generation after kPrefix, so that a failed call
    // that moved the runtime's own position makes later calls PositionLimit.
    config.max_position = kPrefix.size() + generate.max_tokens;
    Runtime runtime = take(
        branchforge::detail::RuntimeFactory::create(config, backend),
        context + ": runtime");

    backend->throw_next(Fault::MakeRoot, standard);
    require_error(runtime.root_snapshot(), ErrorCode::InternalFailure,
                  context + ": root_snapshot");
    const Snapshot root = take(runtime.root_snapshot(), context + ": root");

    backend->throw_next(Fault::Fork, standard);
    require_error(runtime.fork(root), ErrorCode::InternalFailure,
                  context + ": fork");
    Branch branch = take(runtime.fork(root), context + ": fork after a failure");
    take(runtime.advance(branch, kPrefix), context + ": prefix");
    require(same_view(take(runtime.inspect(branch), context + ": view"),
                      oracle_view),
            context + ": the failed fork created a branch or took a split index");
    const Boundary before = boundary(runtime, branch, context + ": before");

    backend->throw_next(Fault::View, standard);
    require_error(runtime.inspect(branch), ErrorCode::InternalFailure,
                  context + ": inspect(branch)");
    backend->throw_next(Fault::View, standard);
    require_error(runtime.inspect(root), ErrorCode::InternalFailure,
                  context + ": inspect(snapshot)");
    require(take(runtime.inspect(root), context + ": root view").position == 0,
            context + ": a failed inspect changed the root snapshot");
    require_same_boundary(boundary(runtime, branch, context + ": after inspect"),
                          before, context + ": after inspect");

    // Each generation below directly follows a failed advance: it would
    // report PositionLimit if the failed advance had moved the branch.
    backend->throw_next(Fault::Advance, standard);
    require_error(runtime.advance(branch, more), ErrorCode::InternalFailure,
                  context + ": advance");
    backend->throw_next(Fault::Generate, standard);
    require_error(runtime.sample_and_advance(branch, generate),
                  ErrorCode::InternalFailure, context + ": sample_and_advance");
    require_same_boundary(
        boundary(runtime, branch, context + ": after sample_and_advance"),
        before, context + ": after sample_and_advance");

    backend->throw_next(Fault::Advance, standard);
    Operation advance =
        take(runtime.advance_async(branch, more), context + ": advance_async");
    require_error(advance.wait(), ErrorCode::InternalFailure,
                  context + ": advance_async wait");
    require(advance.status() == OperationStatus::Failed,
            context + ": advance_async status is not Failed");
    backend->throw_next(Fault::Generate, standard);
    SampleOperation generation = take(
        runtime.sample_and_advance_async(branch, generate),
        context + ": sample_and_advance_async");
    require_error(generation.wait(), ErrorCode::InternalFailure,
                  context + ": sample_and_advance_async wait");
    require(generation.status() == OperationStatus::Failed,
            context + ": sample_and_advance_async status is not Failed");
    require_same_boundary(
        boundary(runtime, branch, context + ": after sample_and_advance_async"),
        before, context + ": after sample_and_advance_async");

    const SampleResult retry =
        take(runtime.sample_and_advance(branch, generate), context + ": retry");
    require(same_result(retry, expected),
            context + ": the retry differs from an undisturbed generation");
  }
}

// A backend runtime has no sliding window: RuntimeFactory rejects a nonzero
// window_tokens, which LlamaCppConfig cannot set.
void test_backend_rejects_window() {
  step("[backend] window_tokens rejected");
  Config config;
  config.vocabulary_size = TestBackend::kVocabulary;
  config.window_tokens = 3;
  require_error(branchforge::detail::RuntimeFactory::create(
                    config, std::make_shared<TestBackend>(std::nullopt)),
                ErrorCode::InvalidArgument, "[backend] window_tokens 3");
  config.window_tokens = 0;
  take(branchforge::detail::RuntimeFactory::create(
           config, std::make_shared<TestBackend>(std::nullopt)),
       "[backend] window_tokens 0");
}

void run_suite() {
  test_async_matches_sync();
  test_config_copied();
  test_cancel_at_every_point();
  test_late_cancel_is_ignored();
  test_failures_while_generating();
  test_submission_errors();
  test_config_copy_allocation_failure();
  test_busy_matrix();
  test_ready_when_final();
  test_mixed_queue();
  test_pending_cancel_in_queue();
  test_handle_and_branch_drops();
  test_runtime_destruction_and_moves();
  test_empty_handles();
  test_api_compatibility();
}

}  // namespace

int main() {
  // Before the watchdog thread starts: the probe needs no other thread to
  // allocate.
  g_tracking_available = branchforge_test::allocation_tracking_available();
  if (!g_tracking_available && !branchforge_test::kThreadSanitizerBuild) {
    std::cerr << "branchforge_async_sampling_tests: allocation tracking does "
                 "not work in a build without ThreadSanitizer\n";
    return 1;
  }
  // ThreadSanitizer slows every step several times over, more on a small CI
  // runner; the limit is for a step that makes no progress at all.
  Watchdog watchdog(std::chrono::seconds(
      branchforge_test::kThreadSanitizerBuild ? 240 : 60));
  g_watchdog = &watchdog;
  int status = 0;
  try {
    g_model = Model::Reference;
    for (const StorageMode mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
      for (const std::size_t window : {std::size_t{0}, std::size_t{3}}) {
        g_mode = mode;
        g_window = window;
        run_suite();
      }
    }
    g_mode = StorageMode::Shared;
    g_window = 3;
    test_stress(1);
    g_window = 0;
    test_stress(2);
    g_model = Model::Backend;
    run_suite();
    test_backend_exceptions();
    test_backend_rejects_window();
    test_stress(3);
  } catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << '\n';
    status = 1;
  }
  g_watchdog = nullptr;
  if (status == 0) {
    if (!g_tracking_available) {
      std::cout << "branchforge_async_sampling_tests: allocation tracking is "
                   "not available in this build; skipped "
                << g_tracking_skipped
                << " checks (allocation failure of the configuration copy)\n";
    }
    std::cout << "branchforge_async_sampling_tests: all "
              << (g_tracking_available ? "" : "other ") << "checks passed\n";
  }
  return status;
}
