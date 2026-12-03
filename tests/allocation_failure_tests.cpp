// Allocation failure and oversized configurations: every public call that
// returns a Result reports failure as an error and never throws.
//
// The sweeps fail every allocation a call makes, one at a time (and, in a
// second pass, every allocation from some point on), through the replacement
// operator new of allocation_tracker.cpp. After each injected failure the
// call must return an error or a correct result, leave every branch and
// snapshot and the live memory figures as they were, and a retry without
// injection must equal an uninterrupted run.
//
// In a ThreadSanitizer build the tracker cannot inject failures (see
// allocation_tracker.hpp): only the checks that need no injection run, and
// the program says on stdout how many it skipped.

#include "branchforge/branchforge.hpp"
#include "allocation_tracker.hpp"
#include "test_support.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::Config;
using branchforge::Error;
using branchforge::ErrorCode;
using branchforge::ForkOptions;
using branchforge::MemoryStats;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::SamplingConfig;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge_test::require;
using branchforge_test::require_error;

// ---------------------------------------------------------------------------
// Injection around one library call.

struct Injection {
  std::size_t skip = 0;
  bool persistent = false;
};

std::optional<Injection> g_injection;
bool g_fired = false;

// Runs `call` with the current injection armed, on every thread, for exactly
// the duration of the call (the result is constructed inside it).
template <typename Call>
auto armed(Call&& call) {
  struct Disarm {
    ~Disarm() {
      if (g_injection && branchforge_test::disarm_allocation_failure()) {
        g_fired = true;
      }
    }
  };
  if (g_injection) {
    branchforge_test::fail_allocations_after(g_injection->skip,
                                             g_injection->persistent);
  }
  const Disarm disarm;
  return call();
}

// ---------------------------------------------------------------------------
// Observation of state.

std::string describe(const StateView& view) {
  std::ostringstream out;
  out << "p" << view.position << " t";
  for (const TokenId token : view.attention_tokens) {
    out << token << ',';
  }
  out << " r";
  for (const std::int64_t value : view.recurrent_state) {
    out << value << ',';
  }
  out << " g" << view.rng_state << " w";
  for (const std::int64_t value : view.window_state) {
    out << value << ',';
  }
  out << " s" << view.sampling.seed << '/' << view.sampling.stream_id << '/'
      << view.sampling.draws;
  return out.str();
}

template <typename Handle>
std::string describe(const Runtime& runtime, const Handle& handle) {
  const auto view = runtime.inspect(handle);
  if (!view) {
    return std::string("error:") + branchforge::to_string(view.error().code);
  }
  return describe(view.value());
}

// Live figures: what a failed call must leave unchanged.
std::string describe_live(const MemoryStats& stats) {
  std::ostringstream out;
  out << "pages " << stats.live_attention_pages << '/'
      << stats.live_attention_bytes << " recurrent "
      << stats.live_recurrent_buffers << '/' << stats.live_recurrent_bytes
      << " window " << stats.live_window_buffers << '/'
      << stats.live_window_bytes << " shared " << stats.shared_bytes;
  return out.str();
}

// Copy counters, recorded only by calls that succeed. The allocation and
// free counters are not compared: a failed call may allocate and free.
std::string describe_copies(const MemoryStats& stats) {
  std::ostringstream out;
  out << "copied " << stats.fork_copied_bytes << '/'
      << stats.keep_copied_bytes << '/' << stats.mutation_copied_bytes;
  return out.str();
}

std::string logits_digest(const std::vector<float>& logits) {
  std::uint64_t hash = 1469598103934665603ULL;
  for (const float value : logits) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof bits);
    hash = (hash ^ bits) * 1099511628211ULL;
  }
  return std::to_string(logits.size()) + ":" + std::to_string(hash);
}

// A runtime with snapshots and branches in every sharing situation:
//   root   the root snapshot;
//   kept   a snapshot kept from an advanced branch;
//   a      a branch of `kept`, advanced, so it shares only full pages;
//   b      a branch of `kept`, not advanced, so it shares everything;
//   stale  a discarded branch handle.
// `other` is a second runtime for wrong-runtime calls.
struct World {
  explicit World(const Config& config) : runtime(config), other(config) {
    root = runtime.root_snapshot().value();
    Branch seed = runtime.fork(root).value();
    const std::array<TokenId, 5> prefix{3, 1, 4, 1, 5};
    require(runtime.advance(seed, prefix), "world: prefix advance");
    kept = *runtime.discard_or_keep(seed, BranchDecision::Keep).value();
    a = runtime.fork(kept).value();
    const std::array<TokenId, 3> more{9, 2, 6};
    require(runtime.advance(a, more), "world: advance a");
    b = runtime.fork(kept).value();
    stale = runtime.fork(root).value();
    require(runtime.discard_or_keep(stale, BranchDecision::Discard),
            "world: discard");
    other_root = other.root_snapshot().value();
  }

  [[nodiscard]] std::string observe() const {
    const MemoryStats stats = runtime.memory_stats();
    return describe(runtime, root) + " | " + describe(runtime, kept) + " | " +
           describe(runtime, a) + " | " + describe(runtime, b) + " | " +
           describe_live(stats) + " | " + describe_copies(stats);
  }

  [[nodiscard]] std::string observe_live() const {
    const MemoryStats stats = runtime.memory_stats();
    return describe(runtime, root) + " | " + describe(runtime, kept) + " | " +
           describe(runtime, a) + " | " + describe(runtime, b) + " | " +
           describe_live(stats);
  }

  Runtime runtime;
  Runtime other;
  Snapshot root;
  Snapshot kept;
  Branch a;
  Branch b;
  Branch stale;
  Snapshot other_root;
};

// A successful call digests its result into a string; a failed one returns
// its error.
using Operation = std::function<Result<std::string>(World&)>;

std::string name_of(const std::string& scenario,
                    const Config& config,
                    const Injection& injection) {
  std::ostringstream out;
  out << scenario << " ["
      << (config.storage_mode == StorageMode::Shared ? "shared" : "eager")
      << ", window " << config.window_tokens << ", "
      << (injection.persistent ? "every allocation from #" : "allocation #")
      << injection.skip << ']';
  return out.str();
}

// Sweeps every allocation of the call that `operation` arms, first one at a
// time, then every allocation from a point on. Returns the number of
// failure points. Without `exact_copies`, the operation also makes calls
// that succeed before the armed one, so a failed attempt adds to the
// cumulative copy counters and only live figures are compared after a retry.
std::size_t sweep(const std::string& scenario,
                  const Config& config,
                  const Operation& operation,
                  bool exact_copies = true) {
  std::string oracle_result;
  std::string oracle_state;
  std::string oracle_live;
  {
    World world(config);
    const auto result = operation(world);
    require(result.has_value(),
            scenario + ": uninjected run failed: " +
                (result ? std::string() : result.error().message));
    oracle_result = result.value();
    oracle_state = world.observe();
    oracle_live = world.observe_live();
  }
  std::size_t points = 0;
  for (const bool persistent : {false, true}) {
    for (std::size_t skip = 0;; ++skip) {
      const Injection injection{skip, persistent};
      const std::string name = name_of(scenario, config, injection);
      World world(config);
      const std::string before = world.observe_live();
      Result<std::string> result = Error{ErrorCode::InternalFailure, "unset"};
      g_injection = injection;
      g_fired = false;
      try {
        result = operation(world);
      } catch (const std::exception& exception) {
        g_injection.reset();
        throw std::runtime_error(name + ": exception escaped: " +
                                 exception.what());
      }
      g_injection.reset();
      if (!g_fired) {
        // Past the call's last allocation: an ordinary run.
        require(result.has_value() && result.value() == oracle_result &&
                    world.observe() == oracle_state,
                name + ": uninjected call differs from the oracle");
        break;
      }
      ++points;
      if (result) {
        // The call coped with the failure (for example a worker thread that
        // could not start while another did); it must still be exact.
        require(result.value() == oracle_result,
                name + ": succeeded with a different result");
        require(world.observe() == oracle_state,
                name + ": succeeded with a different state");
        continue;
      }
      require(result.error().code == ErrorCode::ResourceExhausted,
              name + ": expected resource_exhausted, got " +
                  branchforge::to_string(result.error().code) + " (" +
                  result.error().message + ")");
      const std::string after = world.observe_live();
      require(after == before, name + ": state changed by a failed call\n  " +
                                   before + "\n  " + after);
      const auto retry = operation(world);
      require(retry.has_value(), name + ": retry failed");
      require(retry.value() == oracle_result,
              name + ": retry differs from an uninterrupted run\n  " +
                  retry.value() + "\n  " + oracle_result);
      const std::string retried =
          exact_copies ? world.observe() : world.observe_live();
      const std::string expected =
          exact_copies ? oracle_state : oracle_live;
      require(retried == expected,
              name + ": state after retry differs from an uninterrupted run\n  " +
                  retried + "\n  " + expected);
    }
  }
  return points;
}

// A rejected call: every allocation failure still gives `expected` (the
// message may be lost) and changes nothing. With `allocates_first` the call
// allocates before it validates, so a failed allocation may instead give
// ResourceExhausted.
std::size_t sweep_rejection(const std::string& scenario,
                            const Config& config,
                            ErrorCode expected,
                            const std::function<Error(World&)>& call,
                            bool allocates_first = false) {
  std::size_t points = 0;
  for (const bool persistent : {false, true}) {
    for (std::size_t skip = 0;; ++skip) {
      const Injection injection{skip, persistent};
      const std::string name = name_of(scenario, config, injection);
      World world(config);
      const std::string before = world.observe();
      std::optional<Error> error;
      g_injection = injection;
      g_fired = false;
      try {
        error = call(world);
      } catch (const std::exception& exception) {
        g_injection.reset();
        throw std::runtime_error(name + ": exception escaped: " +
                                 exception.what());
      }
      g_injection.reset();
      require(error->code == expected ||
                  (allocates_first && g_fired &&
                   error->code == ErrorCode::ResourceExhausted),
              name + ": expected " + branchforge::to_string(expected) +
                  ", got " + branchforge::to_string(error->code));
      require(world.observe() == before, name + ": state changed");
      if (!g_fired) {
        require(!error->message.empty(), name + ": message missing");
        break;
      }
      ++points;
    }
  }
  return points;
}

std::string sample_digest(const branchforge::SampleResult& result) {
  std::string out = std::to_string(result.position) + ":";
  for (const TokenId token : result.tokens) {
    out += std::to_string(token) + ",";
  }
  out += result.stop_token ? "stop " + std::to_string(*result.stop_token)
                           : std::string("-");
  return out + ":" + logits_digest(result.logits);
}

template <typename T>
Error error_of(const Result<T>& result) {
  require(!result.has_value(), "rejected call succeeded");
  return result.error();
}

void sweep_public_calls(const Config& config) {
  const std::array<TokenId, 7> tokens{7, 7, 2, 8, 1, 8, 2};
  std::size_t points = 0;

  points += sweep("root_snapshot", config, [](World& world) -> Result<std::string> {
    auto snapshot = armed([&] { return world.runtime.root_snapshot(); });
    if (!snapshot) {
      return snapshot.error();
    }
    return describe(world.runtime, snapshot.value());
  });
  points += sweep("create", config, [&config](World&) -> Result<std::string> {
    auto runtime = armed([&] { return Runtime::create(config); });
    if (!runtime) {
      return runtime.error();
    }
    const Snapshot root = runtime.value().root_snapshot().value();
    return describe(runtime.value(), root);
  });
  for (const StreamMode mode :
       {StreamMode::Split, StreamMode::Clone, StreamMode::Seed}) {
    const ForkOptions options{mode, mode == StreamMode::Seed ? 77U : 0U};
    points += sweep(
        "fork mode " + std::to_string(static_cast<int>(mode)), config,
        [options](World& world) -> Result<std::string> {
          auto branch =
              armed([&] { return world.runtime.fork(world.kept, options); });
          if (!branch) {
            return branch.error();
          }
          // A failed fork takes no split index: the next Split fork is the
          // one an uninterrupted run gets.
          Branch next = world.runtime.fork(world.kept).value();
          return describe(world.runtime, branch.value()) + " / " +
                 describe(world.runtime, next);
        });
  }
  // A fork that needs a new registry slot. The world uses three slots and
  // has one free; after two more forks the next one appends a slot, and
  // with the present growth policy (capacity 4, then doubling) it is the
  // one that grows the registry.
  points += sweep("fork into a new slot", config,
                  [](World& world) -> Result<std::string> {
                    // Clone forks take no split index, so the forks of a
                    // failed attempt do not change the retry's streams.
                    const ForkOptions clone{StreamMode::Clone, 0};
                    const Branch first =
                        world.runtime.fork(world.kept, clone).value();
                    const Branch second =
                        world.runtime.fork(world.kept, clone).value();
                    auto branch = armed(
                        [&] { return world.runtime.fork(world.kept, clone); });
                    if (!branch) {
                      return branch.error();
                    }
                    return std::to_string(branch.value().id()) + "/" +
                           std::to_string(branch.value().generation()) + " " +
                           describe(world.runtime, branch.value());
                  },
                  false);
  for (const bool shared_branch : {true, false}) {
    points += sweep(
        shared_branch ? "advance b" : "advance a", config,
        [&tokens, shared_branch](World& world) -> Result<std::string> {
          Branch& branch = shared_branch ? world.b : world.a;
          auto result =
              armed([&] { return world.runtime.advance(branch, tokens); });
          if (!result) {
            return result.error();
          }
          return std::to_string(result.value().position) + ":" +
                 logits_digest(result.value().logits);
        });
    points += sweep(
        shared_branch ? "sample_and_advance b" : "sample_and_advance a",
        config, [shared_branch](World& world) -> Result<std::string> {
          SamplingConfig sampling;
          sampling.temperature = 0.9;
          sampling.top_k = 11;
          sampling.top_p = 0.93;
          sampling.max_tokens = 9;
          sampling.stop_tokens = {5, 17};
          Branch& branch = shared_branch ? world.b : world.a;
          auto result = armed(
              [&] { return world.runtime.sample_and_advance(branch, sampling); });
          if (!result) {
            return result.error();
          }
          return sample_digest(result.value());
        });
    points += sweep(
        shared_branch ? "keep b" : "keep a", config,
        [shared_branch](World& world) -> Result<std::string> {
          Branch& branch = shared_branch ? world.b : world.a;
          auto kept = armed([&] {
            return world.runtime.discard_or_keep(branch, BranchDecision::Keep);
          });
          if (!kept) {
            return kept.error();
          }
          Branch child = world.runtime.fork(*kept.value()).value();
          return describe(world.runtime, *kept.value()) + " / " +
                 describe(world.runtime, child);
        });
    points += sweep(
        shared_branch ? "inspect(branch b)" : "inspect(branch a)", config,
        [shared_branch](World& world) -> Result<std::string> {
          const Branch& branch = shared_branch ? world.b : world.a;
          auto view = armed([&] { return world.runtime.inspect(branch); });
          if (!view) {
            return view.error();
          }
          return describe(view.value());
        });
  }
  points += sweep("advance empty", config, [](World& world) -> Result<std::string> {
    auto result = armed([&] { return world.runtime.advance(world.a, {}); });
    if (!result) {
      return result.error();
    }
    return logits_digest(result.value().logits);
  });
  points += sweep("discard", config, [](World& world) -> Result<std::string> {
    auto result = armed([&] {
      return world.runtime.discard_or_keep(world.b, BranchDecision::Discard);
    });
    if (!result) {
      return result.error();
    }
    return std::string(result.value() ? "snapshot" : "none");
  });
  for (const bool root : {true, false}) {
    points += sweep(root ? "inspect(root)" : "inspect(kept)", config,
                    [root](World& world) -> Result<std::string> {
                      const Snapshot& snapshot = root ? world.root : world.kept;
                      auto view =
                          armed([&] { return world.runtime.inspect(snapshot); });
                      if (!view) {
                        return view.error();
                      }
                      return describe(view.value());
                    });
  }
  points += sweep("memory_stats", config, [](World& world) -> Result<std::string> {
    const MemoryStats stats = armed([&] { return world.runtime.memory_stats(); });
    return describe_live(stats);
  });

  std::cout << "  " << (config.storage_mode == StorageMode::Shared ? "shared" : "eager")
            << " window " << config.window_tokens << ": " << points
            << " failure points in synchronous calls\n";
}

// advance_async: allocations of the submitting call, and allocations of the
// worker thread. A test hook holds the worker before it starts so that each
// phase is injected alone.
void sweep_async(const Config& base) {
  Config config = base;
  config.test_hooks = std::make_shared<TestHooks>();
  const std::array<TokenId, 7> tokens{7, 7, 2, 8, 1, 8, 2};
  std::size_t points = 0;
  points += sweep("advance_async submit", config,
                  [&tokens](World& world) -> Result<std::string> {
                    TestHooks& hooks = *world.runtime.config().test_hooks;
                    hooks.pause_next_async_before_start();
                    auto operation = armed(
                        [&] { return world.runtime.advance_async(world.b, tokens); });
                    if (!operation) {
                      return operation.error();
                    }
                    hooks.wait_until_async_paused();
                    hooks.resume_async();
                    auto result = operation.value().wait();
                    if (!result) {
                      return result.error();
                    }
                    return std::to_string(result.value().position) + ":" +
                           logits_digest(result.value().logits);
                  });
  points += sweep("advance_async worker", config,
                  [&tokens](World& world) -> Result<std::string> {
                    TestHooks& hooks = *world.runtime.config().test_hooks;
                    hooks.pause_next_async_before_start();
                    auto operation =
                        world.runtime.advance_async(world.b, tokens).value();
                    hooks.wait_until_async_paused();
                    armed([&] {
                      hooks.resume_async();
                      // Spin without allocating until the worker is done.
                      for (;;) {
                        const auto status = operation.status();
                        if (status != branchforge::OperationStatus::Pending &&
                            status != branchforge::OperationStatus::Running) {
                          return status;
                        }
                      }
                    });
                    auto result = operation.wait();
                    if (!result) {
                      return result.error();
                    }
                    return std::to_string(result.value().position) + ":" +
                           logits_digest(result.value().logits);
                  });
  std::cout << "  " << (config.storage_mode == StorageMode::Shared ? "shared" : "eager")
            << " window " << config.window_tokens << ": " << points
            << " failure points in advance_async\n";
}

// sample_and_advance_async: allocations of the submitting call (including
// the copy of the configuration, whose failure must be reported, not
// thrown) and of the worker thread, held as in sweep_async.
void sweep_sample_async(const Config& base) {
  Config config = base;
  config.test_hooks = std::make_shared<TestHooks>();
  SamplingConfig sampling;
  sampling.temperature = 0.9;
  sampling.top_k = 11;
  sampling.top_p = 0.93;
  sampling.max_tokens = 9;
  sampling.stop_tokens = {5, 17};
  std::size_t points = 0;
  for (const bool shared_branch : {true, false}) {
    const std::string name = shared_branch ? " b" : " a";
    points += sweep(
        "sample_and_advance_async submit" + name, config,
        [&sampling, shared_branch](World& world) -> Result<std::string> {
          Branch& branch = shared_branch ? world.b : world.a;
          TestHooks& hooks = *world.runtime.config().test_hooks;
          hooks.pause_next_async_before_start();
          auto operation = armed(
              [&] { return world.runtime.sample_and_advance_async(branch, sampling); });
          if (!operation) {
            return operation.error();
          }
          hooks.wait_until_async_paused();
          hooks.resume_async();
          auto result = operation.value().wait();
          if (!result) {
            return result.error();
          }
          return sample_digest(result.value());
        });
    points += sweep(
        "sample_and_advance_async worker" + name, config,
        [&sampling, shared_branch](World& world) -> Result<std::string> {
          Branch& branch = shared_branch ? world.b : world.a;
          TestHooks& hooks = *world.runtime.config().test_hooks;
          hooks.pause_next_async_before_start();
          auto operation =
              world.runtime.sample_and_advance_async(branch, sampling).value();
          hooks.wait_until_async_paused();
          armed([&] {
            hooks.resume_async();
            // Spin without allocating until the worker is done.
            for (;;) {
              const auto status = operation.status();
              if (status != branchforge::OperationStatus::Pending &&
                  status != branchforge::OperationStatus::Running) {
                return status;
              }
            }
          });
          auto result = operation.wait();
          if (!result) {
            return result.error();
          }
          return sample_digest(result.value());
        });
  }
  std::cout << "  " << (config.storage_mode == StorageMode::Shared ? "shared" : "eager")
            << " window " << config.window_tokens << ": " << points
            << " failure points in sample_and_advance_async\n";
}

// Fails every allocation of wait() on the finished `operation` in turn, alone
// and together with every later one: each such wait() reports
// ResourceExhausted, and the next wait() returns the stored result.
template <typename Handle, typename Digest>
void sweep_wait_copy(const std::string& name, const Handle& operation,
                     const Digest& digest) {
  const auto expected = operation.wait();
  require(expected.has_value(), name + " wait: operation failed");
  const std::string expected_digest = digest(expected.value());
  std::size_t points = 0;
  for (const bool persistent : {false, true}) {
    for (std::size_t skip = 0;; ++skip) {
      g_injection = Injection{skip, persistent};
      g_fired = false;
      const auto result = armed([&] { return operation.wait(); });
      g_injection.reset();
      if (!g_fired) {
        require(result.has_value(), name + " wait: uninjected wait failed");
        break;
      }
      ++points;
      require_error(result, ErrorCode::ResourceExhausted,
                    name + " wait copy failure");
      const auto again = operation.wait();
      require(again.has_value() && digest(again.value()) == expected_digest,
              name + " wait after a copy failure differs");
    }
  }
  require(points > 0, name + " wait: no allocation was failed");
}

// Operation::wait and SampleOperation::wait copy the stored result; when the
// copy cannot be allocated they report ResourceExhausted and a later wait()
// succeeds.
void test_wait_copy_failure() {
  Config config;
  config.attention_page_tokens = 2;
  World world(config);
  const std::array<TokenId, 3> tokens{1, 2, 3};
  const auto operation = world.runtime.advance_async(world.b, tokens).value();
  sweep_wait_copy("Operation", operation,
                  [](const branchforge::AdvanceResult& result) {
                    return std::to_string(result.position) + ":" +
                           logits_digest(result.logits);
                  });
  SamplingConfig sampling;
  sampling.max_tokens = 4;
  const auto generation =
      world.runtime.sample_and_advance_async(world.a, sampling).value();
  sweep_wait_copy("SampleOperation", generation,
                  [](const branchforge::SampleResult& result) {
                    return sample_digest(result);
                  });
}

// The generation-override test hook is consumed only by a fork that
// succeeds: a fork that fails at any allocation leaves it armed for the next
// fork. Before the fix the hook was consumed before the branch state and
// record were allocated.
void test_generation_hook_survives_failed_fork() {
  for (const StorageMode mode : {StorageMode::EagerCopy, StorageMode::Shared}) {
    Config config;
    config.storage_mode = mode;
    config.window_tokens = 3;
    config.attention_page_tokens = 2;
    auto hooks = std::make_shared<TestHooks>();
    config.test_hooks = hooks;
    std::size_t points = 0;
    for (std::size_t skip = 0;; ++skip) {
      World world(config);
      // As in "fork into a new slot": the armed fork also grows the
      // registry.
      const ForkOptions clone{StreamMode::Clone, 0};
      const Branch first = world.runtime.fork(world.kept, clone).value();
      const Branch second = world.runtime.fork(world.kept, clone).value();
      hooks->force_next_branch_generation_for_testing(7000);
      g_injection = Injection{skip, false};
      g_fired = false;
      auto branch = armed([&] { return world.runtime.fork(world.kept); });
      g_injection.reset();
      if (!branch) {
        require_error(branch, ErrorCode::ResourceExhausted,
                      "fork with an injected allocation failure");
        require(g_fired, "fork failed without an injected failure");
        branch = world.runtime.fork(world.kept);
      }
      require(branch && branch.value().generation() == 7000,
              "the forced generation was lost by a failed fork (allocation #" +
                  std::to_string(skip) + ")");
      // Used up by the successful fork.
      const Branch next = world.runtime.fork(world.kept).value();
      require(next.generation() != 7000,
              "the forced generation was applied twice");
      if (!g_fired) {
        break;
      }
      ++points;
    }
    require(points > 0, "fork made no allocation to fail");
  }
}

void sweep_rejections(const Config& config) {
  const std::array<TokenId, 2> invalid{1, 1000};
  std::size_t points = 0;
  points += sweep_rejection("advance invalid token", config,
                            ErrorCode::InvalidToken, [&invalid](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.advance(world.a, invalid);
                              }));
                            });
  points += sweep_rejection("advance stale", config, ErrorCode::StaleHandle,
                            [](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.advance(world.stale, {});
                              }));
                            });
  points += sweep_rejection("advance_async invalid token", config,
                            ErrorCode::InvalidToken, [&invalid](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.advance_async(world.a,
                                                                   invalid);
                              }));
                            },
                            true);
  points += sweep_rejection(
      "sample_and_advance bad temperature", config, ErrorCode::InvalidArgument,
      [](World& world) {
        SamplingConfig sampling;
        sampling.temperature = -1.0;
        return error_of(armed(
            [&] { return world.runtime.sample_and_advance(world.a, sampling); }));
      });
  // The configuration is copied before it is checked.
  points += sweep_rejection(
      "sample_and_advance_async bad temperature", config,
      ErrorCode::InvalidArgument,
      [](World& world) {
        SamplingConfig sampling;
        sampling.temperature = -1.0;
        sampling.stop_tokens = {1, 2};
        return error_of(armed([&] {
          return world.runtime.sample_and_advance_async(world.a, sampling);
        }));
      },
      true);
  points += sweep_rejection(
      "sample_and_advance_async stale", config, ErrorCode::StaleHandle,
      [](World& world) {
        SamplingConfig sampling;
        sampling.stop_tokens = {1, 2};
        return error_of(armed([&] {
          return world.runtime.sample_and_advance_async(world.stale, sampling);
        }));
      },
      true);
  points += sweep_rejection("fork wrong runtime", config,
                            ErrorCode::WrongRuntime, [](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.fork(world.other_root);
                              }));
                            });
  points += sweep_rejection("keep stale", config, ErrorCode::StaleHandle,
                            [](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.discard_or_keep(
                                    world.stale, BranchDecision::Keep);
                              }));
                            });
  points += sweep_rejection("inspect empty snapshot", config,
                            ErrorCode::InvalidHandle, [](World& world) {
                              const Snapshot empty;
                              return error_of(armed(
                                  [&] { return world.runtime.inspect(empty); }));
                            });
  points += sweep_rejection("inspect stale branch", config,
                            ErrorCode::StaleHandle, [](World& world) {
                              return error_of(armed([&] {
                                return world.runtime.inspect(world.stale);
                              }));
                            });
  points += sweep_rejection("create invalid", config,
                            ErrorCode::InvalidArgument, [&config](World&) {
                              Config invalid = config;
                              invalid.recurrent_width = 0;
                              return error_of(armed(
                                  [&] { return Runtime::create(invalid); }));
                            });
  points += sweep_rejection("root_snapshot moved-from", config,
                            ErrorCode::InvalidHandle, [&config](World&) {
                              Runtime source(config);
                              const Runtime moved(std::move(source));
                              return error_of(armed(
                                  [&] { return source.root_snapshot(); }));
                            });
  std::cout << "  " << (config.storage_mode == StorageMode::Shared ? "shared" : "eager")
            << " window " << config.window_tokens << ": " << points
            << " failure points in rejected calls\n";
}

// ---------------------------------------------------------------------------
// Oversized configurations.

// Whether allocation_tracker.cpp can observe and fail allocations (set in
// main), and how many checks were skipped because it cannot.
bool g_tracking_available = true;
std::size_t g_tracking_skipped = 0;

constexpr std::size_t kMaxRecurrentWidth = static_cast<std::size_t>(
    std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::int64_t));
constexpr std::size_t kMaxPageTokens = static_cast<std::size_t>(
    std::numeric_limits<std::ptrdiff_t>::max() / sizeof(TokenId));

void require_rejected(const Config& config, const std::string& context) {
  const auto created = Runtime::create(config);
  require_error(created, ErrorCode::InvalidArgument, context);
  require(created.error().message.find("at most") != std::string::npos,
          context + ": message does not state the bound: " +
              created.error().message);
  bool threw = false;
  try {
    const Runtime runtime(config);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, context + ": constructor did not throw invalid_argument");
}

// Sizes beyond what std::vector can hold were accepted, and the first call
// that sized a vector by them threw std::length_error out of root_snapshot
// (recurrent_width) or failed with InternalFailure (attention_page_tokens on
// some standard libraries). They are rejected by create now; sizes at the
// bound are accepted and fail to allocate with ResourceExhausted.
void test_oversized_config() {
  for (const StorageMode mode : {StorageMode::EagerCopy, StorageMode::Shared}) {
    Config base;
    base.storage_mode = mode;
    for (const std::size_t width :
         {std::numeric_limits<std::size_t>::max(),
          std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t),
          kMaxRecurrentWidth + 1}) {
      Config config = base;
      config.recurrent_width = width;
      require_rejected(config, "recurrent_width " + std::to_string(width));
    }
    for (const std::size_t page :
         {std::numeric_limits<std::size_t>::max(),
          std::numeric_limits<std::size_t>::max() / sizeof(TokenId),
          kMaxPageTokens + 1}) {
      Config config = base;
      config.attention_page_tokens = page;
      require_rejected(config, "attention_page_tokens " + std::to_string(page));
    }
    {
      Config config = base;
      config.attention_page_tokens = 0;
      require_error(Runtime::create(config), ErrorCode::InvalidArgument,
                    "attention_page_tokens 0");
      config = base;
      config.recurrent_width = 0;
      require_error(Runtime::create(config), ErrorCode::InvalidArgument,
                    "recurrent_width 0");
      config = base;
      config.adapter_id.clear();
      require_error(Runtime::create(config), ErrorCode::InvalidArgument,
                    "empty adapter_id");
      config = base;
      config.window_tokens = (std::size_t{1} << 20U) + 1;
      require_error(Runtime::create(config), ErrorCode::InvalidArgument,
                    "window_tokens above 2^20");
      config.window_tokens = std::size_t{1} << 20U;
      require(Runtime::create(config), "window_tokens 2^20 rejected");
    }

    // At the bounds. The tracker refuses the huge requests itself, so that
    // a sanitizer's allocator does not abort on them. Without the tracker
    // these calls would ask the allocator for about 2^63 bytes, which the
    // ThreadSanitizer allocator answers by aborting the process.
    if (!g_tracking_available) {
      ++g_tracking_skipped;
      continue;
    }
    branchforge_test::fail_allocations_larger_than(std::size_t{1} << 40U);
    try {
      Config config = base;
      config.recurrent_width = kMaxRecurrentWidth;
      auto runtime = Runtime::create(config);
      require(runtime, "recurrent_width at the bound rejected");
      require_error(runtime.value().root_snapshot(),
                    ErrorCode::ResourceExhausted,
                    "root_snapshot with recurrent_width at the bound");
      require(runtime.value().memory_stats().live_recurrent_buffers == 0,
              "failed root_snapshot left a live buffer");

      config = base;
      config.attention_page_tokens = kMaxPageTokens;
      runtime = Runtime::create(config);
      require(runtime, "attention_page_tokens at the bound rejected");
      Runtime& paged = runtime.value();
      const Snapshot root = paged.root_snapshot().value();
      Branch branch = paged.fork(root).value();
      const std::array<TokenId, 1> token{1};
      require_error(paged.advance(branch, token), ErrorCode::ResourceExhausted,
                    "advance with attention_page_tokens at the bound");
      const auto view = paged.inspect(branch);
      require(view && view.value().position == 0,
              "failed advance changed the branch");
      require(paged.memory_stats().live_attention_pages == 0,
              "failed advance left a live page");
    } catch (...) {
      branchforge_test::fail_allocations_larger_than(
          std::numeric_limits<std::size_t>::max());
      throw;
    }
    branchforge_test::fail_allocations_larger_than(
        std::numeric_limits<std::size_t>::max());
  }
}

}  // namespace

// Runs one check and reports its failure; the remaining checks still run.
bool run(const std::string& name, const std::function<void()>& check) {
  try {
    check();
    return true;
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_allocation_failure_tests: " << name << ": "
              << exception.what() << '\n';
    return false;
  }
}

int main() {
  g_tracking_available = branchforge_test::allocation_tracking_available();
  if (!g_tracking_available && !branchforge_test::kThreadSanitizerBuild) {
    std::cerr << "branchforge_allocation_failure_tests: allocation tracking "
                 "does not work in a build without ThreadSanitizer\n";
    return 1;
  }
  bool passed = run("oversized configuration", test_oversized_config);
  // Everything below injects allocation failures: two single checks and four
  // sweeps (synchronous calls, advance_async, sample_and_advance_async,
  // rejected calls) for each of four configurations.
  if (!g_tracking_available) {
    g_tracking_skipped += 2 + 4 * 4;
    if (!passed) {
      return 1;
    }
    std::cout << "branchforge_allocation_failure_tests: allocation tracking "
                 "is not available in this build; skipped "
              << g_tracking_skipped
              << " checks (oversized configurations at the bound, wait copy "
                 "failure, generation hook after a failed fork, and every "
                 "allocation-failure sweep)\n"
              << "branchforge_allocation_failure_tests: all other checks "
                 "passed\n";
    return 0;
  }
  passed = run("wait copy failure", test_wait_copy_failure) && passed;
  passed = run("generation hook after a failed fork",
               test_generation_hook_survives_failed_fork) &&
           passed;
  for (const StorageMode mode : {StorageMode::EagerCopy, StorageMode::Shared}) {
    for (const std::size_t window : {std::size_t{0}, std::size_t{3}}) {
      Config config;
      config.storage_mode = mode;
      config.window_tokens = window;
      // Small pages make the histories span several pages.
      config.attention_page_tokens = 2;
      passed = run("synchronous calls", [&] { sweep_public_calls(config); }) &&
               passed;
      passed = run("advance_async", [&] { sweep_async(config); }) && passed;
      passed = run("sample_and_advance_async",
                   [&] { sweep_sample_async(config); }) &&
               passed;
      passed = run("rejected calls", [&] { sweep_rejections(config); }) &&
               passed;
    }
  }
  if (!passed) {
    return 1;
  }
  std::cout << "branchforge_allocation_failure_tests: all checks passed\n";
  return 0;
}
