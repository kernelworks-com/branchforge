// Shared-storage and lifecycle tests. Shared mode is checked against the
// EagerCopy baseline and against token histories tracked by the test itself;
// storage accounting is checked for sharing, copying, and reclamation.

#include "branchforge/branchforge.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using branchforge::AdvanceResult;
using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::Config;
using branchforge::ErrorCode;
using branchforge::MemoryStats;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::same_bits;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;

Config make_config(StorageMode mode, std::size_t page_tokens) {
  Config config;
  config.storage_mode = mode;
  config.attention_page_tokens = page_tokens;
  return config;
}

Tokens sequence(std::size_t count, TokenId first) {
  Tokens tokens(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens[index] = static_cast<TokenId>((first + index) % 32U);
  }
  return tokens;
}

Tokens concat(const Tokens& left, const Tokens& right) {
  Tokens result = left;
  result.insert(result.end(), right.begin(), right.end());
  return result;
}

StateView view(const Runtime& runtime, const Branch& branch) {
  return take(runtime.inspect(branch), "inspect branch");
}

StateView view(const Runtime& runtime, const Snapshot& snapshot) {
  return take(runtime.inspect(snapshot), "inspect snapshot");
}

std::vector<float> logits(const Runtime& runtime, Branch& branch) {
  return take(runtime.advance(branch, std::span<const TokenId>{}),
              "zero-token advance")
      .logits;
}

std::vector<float> logits(const Runtime& runtime, const Snapshot& snapshot) {
  Branch probe = take(runtime.fork(snapshot), "probe fork");
  auto result = logits(runtime, probe);
  take(runtime.discard_or_keep(probe, BranchDecision::Discard), "probe discard");
  return result;
}

void require_tokens(const StateView& state,
                    const Tokens& expected,
                    const std::string& context) {
  require(state.position == expected.size(), context + ": wrong position");
  require(state.attention_tokens == expected, context + ": wrong history");
}

std::uint64_t live_bytes(const MemoryStats& stats) {
  return stats.live_attention_bytes + stats.live_recurrent_bytes;
}

void require_same_live(const MemoryStats& before,
                       const MemoryStats& after,
                       const std::string& context) {
  require(before.live_attention_pages == after.live_attention_pages &&
              before.live_attention_bytes == after.live_attention_bytes &&
              before.live_recurrent_buffers == after.live_recurrent_buffers &&
              before.live_recurrent_bytes == after.live_recurrent_bytes,
          context + ": live storage changed");
  require(after.allocations - after.frees ==
              after.live_attention_pages + after.live_recurrent_buffers,
          context + ": allocation count does not match live storage");
}

void require_reclaimed(const Runtime& runtime, const std::string& context) {
  const MemoryStats stats = runtime.memory_stats();
  require(stats.live_attention_pages == 0 && stats.live_attention_bytes == 0,
          context + ": attention pages still live");
  require(stats.live_recurrent_buffers == 0 && stats.live_recurrent_bytes == 0,
          context + ": recurrent buffers still live");
  require(stats.shared_bytes == 0, context + ": shared bytes still reported");
  require(stats.allocations == stats.frees,
          context + ": allocations and frees differ");
}

// The same operations applied to a Shared runtime and an EagerCopy runtime.
// Every helper requires identical observable results from both.
struct TwinSnapshot {
  Snapshot shared;
  Snapshot eager;
  void reset() {
    shared.reset();
    eager.reset();
  }
};

struct TwinBranch {
  Branch shared;
  Branch eager;
};

class Twin {
 public:
  explicit Twin(Config base)
      : shared_hooks_(std::make_shared<TestHooks>()),
        eager_hooks_(std::make_shared<TestHooks>()),
        shared_(with(base, StorageMode::Shared, shared_hooks_)),
        eager_(with(base, StorageMode::EagerCopy, eager_hooks_)) {}

  Runtime& shared() { return shared_; }
  Runtime& eager() { return eager_; }
  TestHooks& shared_hooks() { return *shared_hooks_; }
  TestHooks& eager_hooks() { return *eager_hooks_; }

  TwinSnapshot root() {
    return {take(shared_.root_snapshot(), "shared root"),
            take(eager_.root_snapshot(), "eager root")};
  }

  TwinBranch fork(const TwinSnapshot& snapshot) {
    TwinBranch branch{take(shared_.fork(snapshot.shared), "shared fork"),
                      take(eager_.fork(snapshot.eager), "eager fork")};
    require(branch.shared.id() == branch.eager.id() &&
                branch.shared.generation() == branch.eager.generation(),
            "fork handles differ between modes");
    return branch;
  }

  std::vector<float> advance(TwinBranch& branch, const Tokens& tokens) {
    const AdvanceResult shared =
        take(shared_.advance(branch.shared, tokens), "shared advance");
    const AdvanceResult eager =
        take(eager_.advance(branch.eager, tokens), "eager advance");
    require(shared.position == eager.position && shared.logits == eager.logits,
            "advance results differ between modes");
    return shared.logits;
  }

  TwinSnapshot keep(TwinBranch& branch) {
    auto shared =
        take(shared_.discard_or_keep(branch.shared, BranchDecision::Keep),
             "shared keep");
    auto eager = take(eager_.discard_or_keep(branch.eager, BranchDecision::Keep),
                      "eager keep");
    require(shared.has_value() && eager.has_value(), "KEEP returned nothing");
    return {*shared, *eager};
  }

  void discard(TwinBranch& branch) {
    take(shared_.discard_or_keep(branch.shared, BranchDecision::Discard),
         "shared discard");
    take(eager_.discard_or_keep(branch.eager, BranchDecision::Discard),
         "eager discard");
  }

  // Compares the state and the boundary logits of both modes and returns the
  // state; the logits are stored in `logits_out` when it is given.
  StateView check(TwinBranch& branch,
                  const std::string& context,
                  std::vector<float>* logits_out = nullptr) {
    const StateView shared = view(shared_, branch.shared);
    require(same_view(shared, view(eager_, branch.eager)),
            context + ": branch state differs between modes");
    std::vector<float> shared_logits = logits(shared_, branch.shared);
    require(shared_logits == logits(eager_, branch.eager),
            context + ": branch logits differ between modes");
    if (logits_out != nullptr) {
      *logits_out = std::move(shared_logits);
    }
    return shared;
  }

  StateView check(const TwinSnapshot& snapshot,
                  const std::string& context,
                  std::vector<float>* logits_out = nullptr) {
    const StateView shared = view(shared_, snapshot.shared);
    require(same_view(shared, view(eager_, snapshot.eager)),
            context + ": snapshot state differs between modes");
    std::vector<float> shared_logits = logits(shared_, snapshot.shared);
    require(shared_logits == logits(eager_, snapshot.eager),
            context + ": snapshot logits differ between modes");
    if (logits_out != nullptr) {
      *logits_out = std::move(shared_logits);
    }
    return shared;
  }

  void require_reclaimed_both(const std::string& context) {
    require_reclaimed(shared_, context + " (shared)");
    require_reclaimed(eager_, context + " (eager)");
  }

 private:
  static Config with(Config config,
                     StorageMode mode,
                     std::shared_ptr<TestHooks> hooks) {
    config.storage_mode = mode;
    config.test_hooks = std::move(hooks);
    return config;
  }

  std::shared_ptr<TestHooks> shared_hooks_;
  std::shared_ptr<TestHooks> eager_hooks_;
  Runtime shared_;
  Runtime eager_;
};

// ---------------------------------------------------------------------------
// Randomized lifecycle comparison.

class Rng {
 public:
  explicit Rng(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    state_ += 0x9e3779b97f4a7c15ULL;
    std::uint64_t value = state_;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
  }
  std::size_t below(std::size_t bound) {
    return static_cast<std::size_t>(next() % bound);
  }

 private:
  std::uint64_t state_;
};

struct ModelSnapshot {
  TwinSnapshot handles;
  Tokens tokens;
  std::uint64_t state_id = 0;  // copies of one snapshot handle share state
};

struct ModelBranch {
  TwinBranch handles;
  Tokens tokens;
};

template <typename T>
void compare_outcome(const Result<T>& shared,
                     const Result<T>& eager,
                     const std::string& context) {
  require(shared.has_value() == eager.has_value(),
          context + ": success differs between modes");
  if (!shared) {
    require(shared.error().code == eager.error().code,
            context + ": error code differs between modes");
  }
}

std::size_t pages_for(std::size_t tokens, std::size_t page_tokens) {
  return (tokens + page_tokens - 1) / page_tokens;
}

// Oracle independent of the Shared-vs-Eager comparison: the state reached by
// applying a whole token history to a fresh root in one advance, on a
// separate runtime with the default page size that never forks anything but
// its root and never keeps. The logits it returns are those of that single
// advance, so a component the commit fails to publish shows up as a
// difference from the live state, even when both storage modes share the
// fault.
class Replay {
 public:
  explicit Replay(std::size_t recurrent_width)
      : runtime_(config(recurrent_width)),
        root_(take(runtime_.root_snapshot(), "replay root")) {}

  void check(const StateView& state,
             const std::vector<float>& state_logits,
             const Tokens& history,
             const std::string& context) {
    const Expected& expected = replay(history);
    require(same_view(state, expected.state),
            context + ": state differs from a replay of its history");
    require(same_bits(state_logits, expected.logits),
            context + ": logits differ from a replay of its history");
  }

 private:
  struct Expected {
    StateView state;
    std::vector<float> logits;
  };

  static Config config(std::size_t recurrent_width) {
    Config config;
    config.recurrent_width = recurrent_width;
    return config;
  }

  const Expected& replay(const Tokens& history) {
    auto found = cache_.find(history);
    if (found != cache_.end()) {
      return found->second;
    }
    Branch branch = take(runtime_.fork(root_), "replay fork");
    AdvanceResult result = take(runtime_.advance(branch, history), "replay");
    require(result.position == history.size(), "replay position");
    Expected expected{view(runtime_, branch), std::move(result.logits)};
    take(runtime_.discard_or_keep(branch, BranchDecision::Discard),
         "replay discard");
    return cache_.emplace(history, std::move(expected)).first->second;
  }

  Runtime runtime_;
  Snapshot root_;
  // Histories already replayed; the replay is deterministic.
  std::map<Tokens, Expected> cache_;
};

void verify_random_state(Twin& twin,
                         Replay& replay,
                         std::vector<ModelBranch>& branches,
                         const std::vector<ModelSnapshot>& snapshots,
                         std::size_t page_tokens,
                         std::size_t recurrent_width,
                         const std::string& context) {
  std::vector<float> state_logits;
  for (auto& branch : branches) {
    const StateView state = twin.check(branch.handles, context, &state_logits);
    require_tokens(state, branch.tokens, context + ": branch model");
    replay.check(state, state_logits, branch.tokens, context + ": branch");
  }
  std::set<std::uint64_t> distinct_snapshots;
  std::size_t expected_pages = 0;
  std::size_t largest_pages = 0;
  for (const auto& snapshot : snapshots) {
    const StateView state =
        twin.check(snapshot.handles, context, &state_logits);
    require_tokens(state, snapshot.tokens, context + ": snapshot model");
    replay.check(state, state_logits, snapshot.tokens, context + ": snapshot");
    if (distinct_snapshots.insert(snapshot.state_id).second) {
      expected_pages += pages_for(snapshot.tokens.size(), page_tokens);
    }
    largest_pages =
        std::max(largest_pages, pages_for(snapshot.tokens.size(), page_tokens));
  }
  for (const auto& branch : branches) {
    expected_pages += pages_for(branch.tokens.size(), page_tokens);
    largest_pages =
        std::max(largest_pages, pages_for(branch.tokens.size(), page_tokens));
  }
  const std::size_t states = distinct_snapshots.size() + branches.size();

  // EagerCopy gives every state its own pages and recurrent buffer.
  const MemoryStats eager = twin.eager().memory_stats();
  require(eager.live_attention_pages == expected_pages,
          context + ": eager page count does not match independent states");
  require(eager.live_attention_bytes ==
              expected_pages * page_tokens * sizeof(TokenId),
          context + ": eager page bytes do not match independent states");
  require(eager.live_recurrent_buffers == states,
          context + ": eager recurrent buffer count is wrong");
  require(eager.live_recurrent_bytes ==
              states * recurrent_width * sizeof(std::int64_t),
          context + ": eager recurrent bytes are wrong");
  require(eager.shared_bytes == 0 && eager.mutation_copied_bytes == 0,
          context + ": eager mode shared or copied on mutation");

  // Shared storage never holds more than the eager baseline and never less
  // than the largest single state needs.
  const MemoryStats shared = twin.shared().memory_stats();
  require(shared.live_attention_pages <= eager.live_attention_pages &&
              shared.live_attention_pages >= largest_pages,
          context + ": shared page count out of bounds");
  require(shared.live_recurrent_buffers <= states &&
              (states == 0 || shared.live_recurrent_buffers >= 1),
          context + ": shared recurrent buffer count out of bounds");
  require(shared.shared_bytes <= live_bytes(shared),
          context + ": shared bytes exceed live bytes");
  require(shared.allocations - shared.frees ==
              shared.live_attention_pages + shared.live_recurrent_buffers,
          context + ": shared allocations do not match live storage");
}

void run_random_lifecycle(std::uint64_t seed,
                          std::size_t page_tokens,
                          std::size_t recurrent_width,
                          std::size_t steps) {
  constexpr std::size_t kMaxBranches = 12;
  constexpr std::size_t kMaxSnapshots = 12;
  constexpr std::size_t kMaxTokens = 160;
  const std::string base_context = "random seed " + std::to_string(seed);

  Config config = make_config(StorageMode::Shared, page_tokens);
  config.recurrent_width = recurrent_width;
  Twin twin(config);
  Replay replay(recurrent_width);
  Rng rng(seed);
  std::vector<ModelBranch> branches;
  std::vector<ModelSnapshot> snapshots;
  std::vector<TwinBranch> finalized;
  std::uint64_t next_state_id = 1;
  bool observed_sharing = false;
  snapshots.push_back({twin.root(), {}, next_state_id++});

  const std::array<std::size_t, 8> count_choices{
      0, 1, page_tokens - 1, page_tokens, page_tokens + 1, 2 * page_tokens,
      3 * page_tokens + 1, 0};

  for (std::size_t step = 0; step < steps; ++step) {
    const std::string context = base_context + " step " + std::to_string(step);
    const std::size_t op = rng.below(100);
    if (op < 20) {
      if (!snapshots.empty() && branches.size() < kMaxBranches) {
        const auto& parent = snapshots[rng.below(snapshots.size())];
        auto shared = twin.shared().fork(parent.handles.shared);
        auto eager = twin.eager().fork(parent.handles.eager);
        compare_outcome(shared, eager, context + " fork");
        require(shared.has_value(), context + ": fork failed");
        branches.push_back({{std::move(shared).value(), std::move(eager).value()},
                            parent.tokens});
      }
    } else if (op < 63) {
      if (!branches.empty()) {
        auto& branch = branches[rng.below(branches.size())];
        std::size_t count = count_choices[rng.below(count_choices.size())];
        if (count == 0 && rng.below(2) == 0) {
          count = rng.below(3 * page_tokens + 2);
        }
        if (branch.tokens.size() + count > kMaxTokens) {
          count = kMaxTokens - branch.tokens.size();
        }
        Tokens tokens(count);
        for (auto& token : tokens) {
          token = static_cast<TokenId>(rng.below(32));
        }
        const bool invalid = count != 0 && rng.below(20) == 0;
        const bool inject = !invalid && count != 0 && op >= 55;
        if (invalid) {
          tokens[rng.below(count)] = 32;
        }
        if (inject) {
          const std::size_t fail_after = 1 + rng.below(count);
          twin.shared_hooks().fail_next_advance_after_tokens(fail_after);
          twin.eager_hooks().fail_next_advance_after_tokens(fail_after);
        }
        auto shared = twin.shared().advance(branch.handles.shared, tokens);
        auto eager = twin.eager().advance(branch.handles.eager, tokens);
        compare_outcome(shared, eager, context + " advance");
        if (invalid) {
          require_error(shared, ErrorCode::InvalidToken, context);
        } else if (inject) {
          require_error(shared, ErrorCode::ResourceExhausted, context);
        } else {
          require(shared.has_value(), context + ": advance failed");
          require(shared.value().position == eager.value().position &&
                      shared.value().logits == eager.value().logits,
                  context + ": advance results differ between modes");
          branch.tokens = concat(branch.tokens, tokens);
        }
      }
    } else if (op < 73) {
      if (!branches.empty() && snapshots.size() < kMaxSnapshots) {
        const std::size_t index = rng.below(branches.size());
        auto& branch = branches[index];
        if (rng.below(5) == 0) {
          twin.shared_hooks().fail_next_keep();
          twin.eager_hooks().fail_next_keep();
          auto shared = twin.shared().discard_or_keep(branch.handles.shared,
                                                      BranchDecision::Keep);
          auto eager = twin.eager().discard_or_keep(branch.handles.eager,
                                                    BranchDecision::Keep);
          compare_outcome(shared, eager, context + " failed keep");
          require_error(shared, ErrorCode::ResourceExhausted, context);
        } else {
          snapshots.push_back(
              {twin.keep(branch.handles), branch.tokens, next_state_id++});
          finalized.push_back(std::move(branch.handles));
          branches.erase(branches.begin() + static_cast<std::ptrdiff_t>(index));
        }
      }
    } else if (op < 83) {
      if (!branches.empty()) {
        const std::size_t index = rng.below(branches.size());
        twin.discard(branches[index].handles);
        finalized.push_back(std::move(branches[index].handles));
        branches.erase(branches.begin() + static_cast<std::ptrdiff_t>(index));
      }
    } else if (op < 91) {
      if (!snapshots.empty()) {
        const std::size_t index = rng.below(snapshots.size());
        snapshots[index].handles.reset();
        snapshots.erase(snapshots.begin() + static_cast<std::ptrdiff_t>(index));
      }
    } else if (op < 95) {
      if (!snapshots.empty() && snapshots.size() < kMaxSnapshots) {
        const ModelSnapshot copy = snapshots[rng.below(snapshots.size())];
        snapshots.push_back(copy);
      }
    } else if (op < 98) {
      if (!finalized.empty()) {
        auto& stale = finalized[rng.below(finalized.size())];
        const std::array<TokenId, 1> token{1};
        require(!stale.shared.valid() && !stale.eager.valid(),
                context + ": finalized handle still valid");
        auto shared = twin.shared().advance(stale.shared, token);
        auto eager = twin.eager().advance(stale.eager, token);
        compare_outcome(shared, eager, context + " stale advance");
        require_error(shared, ErrorCode::StaleHandle, context);
        auto shared_discard =
            twin.shared().discard_or_keep(stale.shared, BranchDecision::Discard);
        auto eager_discard =
            twin.eager().discard_or_keep(stale.eager, BranchDecision::Discard);
        compare_outcome(shared_discard, eager_discard, context + " stale discard");
        require_error(shared_discard, ErrorCode::StaleHandle, context);
      }
    } else if (snapshots.size() < kMaxSnapshots) {
      snapshots.push_back({twin.root(), {}, next_state_id++});
    }
    if (finalized.size() > 8) {
      finalized.erase(finalized.begin());
    }

    verify_random_state(twin, replay, branches, snapshots, page_tokens,
                        recurrent_width, context);
    observed_sharing =
        observed_sharing || twin.shared().memory_stats().shared_bytes != 0;
  }

  require(observed_sharing, base_context + ": shared storage never shared");
  for (auto& branch : branches) {
    twin.discard(branch.handles);
  }
  branches.clear();
  snapshots.clear();
  twin.require_reclaimed_both(base_context + " after release");
}

void test_randomized_lifecycle_matches_eager_baseline() {
  run_random_lifecycle(1, 1, 4, 2000);
  run_random_lifecycle(2, 3, 4, 2000);
  run_random_lifecycle(3, 4, 2, 2000);
  run_random_lifecycle(0xdecafbadULL, 8, 5, 2000);
  run_random_lifecycle(0x5eedULL, 5, 1, 2000);
}

// ---------------------------------------------------------------------------
// Targeted cases.

constexpr std::uint64_t kPageBytes4 = 4 * sizeof(TokenId);
constexpr std::uint64_t kRecurrentBytes4 = 4 * sizeof(std::int64_t);

void test_zero_one_and_page_boundary_tokens() {
  Twin twin(make_config(StorageMode::Shared, 4));
  Runtime& shared = twin.shared();
  TwinSnapshot root = twin.root();

  // A snapshot whose tail page is partially filled (6 tokens, page size 4).
  TwinBranch builder = twin.fork(root);
  const Tokens six = sequence(6, 1);
  twin.advance(builder, six);
  TwinSnapshot partial = twin.keep(builder);

  // Zero tokens: no copy, no allocation, logits of the snapshot boundary.
  TwinBranch child = twin.fork(partial);
  const auto partial_logits = logits(shared, partial.shared);
  require(partial_logits == logits(twin.eager(), partial.eager),
          "snapshot logits differ between modes");
  MemoryStats before = shared.memory_stats();
  require(twin.advance(child, {}) == partial_logits,
          "zero-token advance changed the boundary logits");
  MemoryStats after = shared.memory_stats();
  require_same_live(before, after, "zero-token advance");
  require(after.allocations == before.allocations &&
              after.mutation_copied_bytes == before.mutation_copied_bytes,
          "zero-token advance copied shared state");

  // One token: copies the shared partial tail page and the recurrent state.
  before = shared.memory_stats();
  twin.advance(child, {9});
  after = shared.memory_stats();
  require(after.live_attention_pages == before.live_attention_pages + 1,
          "one-token advance did not copy the shared tail page");
  require(after.live_recurrent_buffers == before.live_recurrent_buffers + 1,
          "one-token advance did not copy shared recurrent state");
  require(after.mutation_copied_bytes - before.mutation_copied_bytes ==
              2 * sizeof(TokenId) + kRecurrentBytes4,
          "one-token advance copied an unexpected number of bytes");
  require_tokens(twin.check(child, "one token"), concat(six, {9}), "one token");
  require_tokens(twin.check(partial, "parent after one token"), six,
                 "parent after one token");

  // The child's tail and recurrent state are now private: no further copies.
  before = shared.memory_stats();
  twin.advance(child, {10});
  after = shared.memory_stats();
  require_same_live(before, after, "advance into private tail");
  require(after.mutation_copied_bytes == before.mutation_copied_bytes,
          "advance into a private tail copied state");
  twin.advance(child, {11});
  require(shared.memory_stats().live_attention_pages ==
              after.live_attention_pages + 1,
          "crossing a page boundary did not allocate exactly one page");
  require_tokens(twin.check(child, "private tail"), concat(six, {9, 10, 11}),
                 "private tail");

  // Exactly page-boundary snapshot: the tail page is full, so the first
  // advance copies only the recurrent state.
  TwinBranch boundary_builder = twin.fork(root);
  const Tokens eight = sequence(8, 3);
  before = shared.memory_stats();
  twin.advance(boundary_builder, eight);
  after = shared.memory_stats();
  require(after.live_attention_pages == before.live_attention_pages + 2,
          "eight tokens did not fill exactly two pages");
  TwinSnapshot full = twin.keep(boundary_builder);
  TwinBranch full_child = twin.fork(full);
  before = shared.memory_stats();
  twin.advance(full_child, {5});
  after = shared.memory_stats();
  require(after.live_attention_pages == before.live_attention_pages + 1,
          "advance past a full shared page did not allocate one new page");
  require(after.mutation_copied_bytes - before.mutation_copied_bytes ==
              kRecurrentBytes4,
          "advance past a full shared page copied attention tokens");
  before = shared.memory_stats();
  twin.advance(full_child, sequence(3, 7));
  require_same_live(before, shared.memory_stats(), "filling a private page");
  before = shared.memory_stats();
  twin.advance(full_child, sequence(4, 9));
  require(shared.memory_stats().live_attention_pages ==
              before.live_attention_pages + 1,
          "advancing exactly one page did not allocate exactly one page");
  require_tokens(twin.check(full_child, "page boundary"),
                 concat(concat(concat(eight, {5}), sequence(3, 7)),
                        sequence(4, 9)),
                 "page boundary");
  require_tokens(twin.check(full, "full parent"), eight, "full parent");

  twin.discard(child);
  twin.discard(full_child);
  root.reset();
  partial.reset();
  full.reset();
  twin.require_reclaimed_both("boundary cases");
}

void test_shared_tail_mutation_by_siblings() {
  Twin twin(make_config(StorageMode::Shared, 4));
  Runtime& shared = twin.shared();
  TwinSnapshot root = twin.root();
  TwinBranch builder = twin.fork(root);
  const Tokens six = sequence(6, 2);
  twin.advance(builder, six);
  TwinSnapshot parent = twin.keep(builder);
  root.reset();

  TwinBranch left = twin.fork(parent);
  TwinBranch right = twin.fork(parent);
  MemoryStats stats = shared.memory_stats();
  require(stats.live_attention_pages == 2 && stats.live_recurrent_buffers == 1,
          "forking siblings allocated storage");
  require(stats.shared_bytes == 2 * kPageBytes4 + kRecurrentBytes4,
          "siblings do not report the parent's storage as shared");

  twin.advance(left, {20, 21, 22});
  twin.advance(right, {30});
  require_tokens(twin.check(left, "left"), concat(six, {20, 21, 22}), "left");
  require_tokens(twin.check(right, "right"), concat(six, {30}), "right");
  require_tokens(twin.check(parent, "parent"), six, "parent");

  // Parent: 2 pages. Left: shared first page, private tail copy, new page.
  // Right: shared first page, private tail copy.
  stats = shared.memory_stats();
  require(stats.live_attention_pages == 5,
          "sibling tail mutation did not share the full prefix page");
  require(stats.shared_bytes == kPageBytes4,
          "only the full prefix page should still be shared");

  parent.reset();
  stats = shared.memory_stats();
  require(stats.live_attention_pages == 4,
          "releasing the parent did not free its private tail page");
  require_tokens(twin.check(left, "left after parent release"),
                 concat(six, {20, 21, 22}), "left after parent release");
  require_tokens(twin.check(right, "right after parent release"),
                 concat(six, {30}), "right after parent release");
  twin.discard(left);
  twin.discard(right);
  twin.require_reclaimed_both("shared tail mutation");
}

void test_many_siblings_share_one_prefix() {
  constexpr std::size_t kSiblings = 32;
  constexpr std::size_t kPrefix = 100;
  constexpr std::size_t kPage = 8;
  Twin twin(make_config(StorageMode::Shared, kPage));
  TwinSnapshot root = twin.root();
  TwinBranch builder = twin.fork(root);
  const Tokens prefix = sequence(kPrefix, 4);
  twin.advance(builder, prefix);
  TwinSnapshot parent = twin.keep(builder);
  root.reset();
  const std::uint64_t prefix_pages = pages_for(kPrefix, kPage);
  const std::uint64_t page_bytes = kPage * sizeof(TokenId);

  const MemoryStats shared_before = twin.shared().memory_stats();
  const MemoryStats eager_before = twin.eager().memory_stats();
  require(shared_before.live_attention_pages == prefix_pages,
          "prefix page count is wrong");

  // Extra handles to the same snapshot do not add storage.
  std::vector<TwinSnapshot> handle_copies(5, parent);
  require_same_live(shared_before, twin.shared().memory_stats(),
                    "copying snapshot handles");

  std::vector<TwinBranch> siblings;
  for (std::size_t index = 0; index < kSiblings; ++index) {
    siblings.push_back(twin.fork(parent));
  }
  const MemoryStats shared_forked = twin.shared().memory_stats();
  require_same_live(shared_before, shared_forked, "forking siblings");
  require(shared_forked.shared_bytes == live_bytes(shared_forked),
          "a page shared by many branches is not reported as shared");
  require(shared_forked.fork_copied_bytes == 0,
          "shared fork copied state");
  const MemoryStats eager_forked = twin.eager().memory_stats();
  require(eager_forked.live_attention_bytes ==
              (kSiblings + 1) * eager_before.live_attention_bytes,
          "eager forks did not copy the prefix pages");
  require(eager_forked.fork_copied_bytes - eager_before.fork_copied_bytes ==
              kSiblings * (kPrefix * sizeof(TokenId) + kRecurrentBytes4),
          "eager fork copied an unexpected number of bytes");

  for (std::size_t index = 0; index < kSiblings; ++index) {
    twin.advance(siblings[index], {static_cast<TokenId>(index)});
  }
  // Each sibling copies only its partially filled tail page and its
  // recurrent state; the full prefix pages remain shared.
  const MemoryStats shared_advanced = twin.shared().memory_stats();
  require(shared_advanced.live_attention_pages == prefix_pages + kSiblings,
          "sibling advances copied more than the tail page");
  require(shared_advanced.live_recurrent_buffers == 1 + kSiblings,
          "sibling advances did not each copy the recurrent state");
  require(shared_advanced.shared_bytes == (prefix_pages - 1) * page_bytes,
          "full prefix pages should remain shared after sibling advances");
  for (std::size_t index = 0; index < kSiblings; ++index) {
    require_tokens(twin.check(siblings[index], "sibling"),
                   concat(prefix, {static_cast<TokenId>(index)}), "sibling");
  }
  require_tokens(twin.check(parent, "parent of siblings"), prefix,
                 "parent of siblings");

  for (auto& sibling : siblings) {
    twin.discard(sibling);
  }
  handle_copies.clear();
  parent.reset();
  twin.require_reclaimed_both("many siblings");
}

void test_deep_fork_tree() {
  constexpr std::size_t kDepth = 40;
  Twin twin(make_config(StorageMode::Shared, 3));
  std::vector<TwinSnapshot> chain;
  std::vector<Tokens> chain_tokens;
  std::vector<TwinBranch> side_branches;
  std::vector<Tokens> side_tokens;
  chain.push_back(twin.root());
  chain_tokens.push_back({});
  for (std::size_t depth = 1; depth <= kDepth; ++depth) {
    TwinBranch next = twin.fork(chain.back());
    const Tokens step = sequence(depth % 5, static_cast<TokenId>(depth));
    twin.advance(next, step);
    chain_tokens.push_back(concat(chain_tokens.back(), step));
    chain.push_back(twin.keep(next));
    if (depth % 4 == 0) {
      // A live sibling at this depth that diverges from the chain.
      side_branches.push_back(twin.fork(chain[depth - 1]));
      const Tokens side = sequence(depth % 7 + 1, 17);
      twin.advance(side_branches.back(), side);
      side_tokens.push_back(concat(chain_tokens[depth - 1], side));
    }
  }
  const auto check_all = [&](std::size_t first_retained,
                             const std::string& context) {
    for (std::size_t depth = first_retained; depth < chain.size(); ++depth) {
      require_tokens(twin.check(chain[depth], context), chain_tokens[depth],
                     context + ": chain snapshot");
    }
    for (std::size_t index = 0; index < side_branches.size(); ++index) {
      require_tokens(twin.check(side_branches[index], context),
                     side_tokens[index], context + ": side branch");
    }
  };
  check_all(0, "deep tree");
  require(twin.shared().memory_stats().live_attention_bytes <
              twin.eager().memory_stats().live_attention_bytes,
          "deep tree does not share prefix pages");

  // Release ancestors first; descendants must keep the shared pages alive.
  for (std::size_t depth = 0; depth < chain.size(); ++depth) {
    chain[depth].reset();
    if (depth % 8 == 0) {
      check_all(depth + 1, "deep tree after releasing ancestors");
    }
  }
  for (auto& side : side_branches) {
    twin.discard(side);
  }
  twin.require_reclaimed_both("deep tree");
}

void test_parent_released_before_children() {
  Runtime runtime(make_config(StorageMode::Shared, 4));
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch builder = take(runtime.fork(root), "builder fork");
  const Tokens ten = sequence(10, 5);
  take(runtime.advance(builder, ten), "builder advance");
  Snapshot parent =
      *take(runtime.discard_or_keep(builder, BranchDecision::Keep), "keep");
  root.reset();

  Branch first = take(runtime.fork(parent), "first child");
  Branch second = take(runtime.fork(parent), "second child");
  const MemoryStats with_parent = runtime.memory_stats();
  parent.reset();
  MemoryStats stats = runtime.memory_stats();
  require_same_live(with_parent, stats, "releasing the parent snapshot");
  require(stats.live_attention_pages == 3 && stats.shared_bytes == live_bytes(stats),
          "children no longer share the released parent's storage");
  require_tokens(view(runtime, first), ten, "first child after parent release");
  require_tokens(view(runtime, second), ten, "second child after parent release");

  take(runtime.discard_or_keep(first, BranchDecision::Discard), "discard first");
  stats = runtime.memory_stats();
  require(stats.live_attention_pages == 3 && stats.shared_bytes == 0,
          "the last child does not own the parent's pages exclusively");
  require_tokens(view(runtime, second), ten, "second child after sibling discard");
  take(runtime.discard_or_keep(second, BranchDecision::Discard), "discard second");
  require_reclaimed(runtime, "parent released before children");
}

void test_deferred_free_during_blocked_advance() {
  auto hooks = std::make_shared<TestHooks>();
  Config config = make_config(StorageMode::Shared, 4);
  config.test_hooks = hooks;
  Runtime runtime(config);
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch builder = take(runtime.fork(root), "builder fork");
  const Tokens ten = sequence(10, 6);
  take(runtime.advance(builder, ten), "builder advance");
  Snapshot parent =
      *take(runtime.discard_or_keep(builder, BranchDecision::Keep), "keep");
  root.reset();
  const MemoryStats parent_only = runtime.memory_stats();

  // Release the parent while its only child is inside an advance.
  {
    Branch child = take(runtime.fork(parent), "child fork");
    const Tokens extra = sequence(3, 20);
    hooks->block_next_advance();
    std::optional<Result<AdvanceResult>> outcome;
    std::thread worker([&] { outcome = runtime.advance(child, extra); });
    hooks->wait_until_advance_blocked();
    parent.reset();
    require_same_live(parent_only, runtime.memory_stats(),
                      "parent release during advance");
    require_error(runtime.discard_or_keep(child, BranchDecision::Discard),
                  ErrorCode::Busy, "discard during blocked advance");
    hooks->release_advance();
    worker.join();
    require(outcome.has_value() && outcome->has_value(),
            "blocked advance did not complete");
    require_tokens(view(runtime, child), concat(ten, extra),
                   "child after parent released mid-advance");
    take(runtime.discard_or_keep(child, BranchDecision::Discard), "child discard");
  }
  require_reclaimed(runtime, "deferred free during advance");

  // Abandoning a branch handle while its advance is blocked frees its storage
  // only after the advance finishes.
  root = take(runtime.root_snapshot(), "second root");
  Branch child = take(runtime.fork(root), "abandoned child fork");
  hooks->block_next_advance();
  std::optional<Result<AdvanceResult>> outcome;
  const Tokens tokens = sequence(5, 1);
  std::thread worker([&] { outcome = runtime.advance(child, tokens); });
  hooks->wait_until_advance_blocked();
  child = Branch{};
  root.reset();
  const MemoryStats during = runtime.memory_stats();
  require(during.live_recurrent_buffers == 1,
          "shared recurrent state was freed while an advance referenced it");
  hooks->release_advance();
  worker.join();
  require(outcome.has_value() && outcome->has_value(),
          "abandoned advance did not complete");
  require_reclaimed(runtime, "abandoned branch after advance");
}

void test_recurrent_state_copying() {
  for (const auto mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
    const bool sharing = mode == StorageMode::Shared;
    Runtime runtime(make_config(mode, 4));
    Snapshot root = take(runtime.root_snapshot(), "root");
    MemoryStats before = runtime.memory_stats();
    Branch branch = take(runtime.fork(root), "fork");
    MemoryStats after = runtime.memory_stats();
    require(after.live_recurrent_buffers ==
                before.live_recurrent_buffers + (sharing ? 0U : 1U),
            "fork recurrent buffer count is wrong");
    require(after.fork_copied_bytes - before.fork_copied_bytes ==
                (sharing ? 0U : kRecurrentBytes4),
            "fork copied an unexpected amount of recurrent state");

    // The first advance after a shared fork pays the full recurrent copy.
    before = after;
    take(runtime.advance(branch, sequence(2, 1)), "first advance");
    after = runtime.memory_stats();
    require(after.live_recurrent_buffers ==
                before.live_recurrent_buffers + (sharing ? 1U : 0U),
            "first advance recurrent buffer count is wrong");
    require(after.mutation_copied_bytes - before.mutation_copied_bytes ==
                (sharing ? kRecurrentBytes4 : 0U),
            "first advance did not account for the recurrent copy");

    before = after;
    take(runtime.advance(branch, sequence(2, 3)), "second advance");
    after = runtime.memory_stats();
    require(after.mutation_copied_bytes == before.mutation_copied_bytes &&
                after.live_recurrent_buffers == before.live_recurrent_buffers,
            "later advance copied private recurrent state");
    require(view(runtime, root).recurrent_state ==
                std::vector<std::int64_t>(4, 0),
            "advance changed the root's recurrent state");

    // KEEP: Shared transfers storage, EagerCopy publishes a separate copy.
    before = after;
    Snapshot kept =
        *take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
    after = runtime.memory_stats();
    require_same_live(before, after, "keep");
    require(after.keep_copied_bytes - before.keep_copied_bytes ==
                (sharing ? 0U : 4 * sizeof(TokenId) + kRecurrentBytes4),
            "keep copied an unexpected number of bytes");
    require(after.allocations - before.allocations == (sharing ? 0U : 2U),
            "keep allocation count is wrong");
    require_tokens(view(runtime, kept), concat(sequence(2, 1), sequence(2, 3)),
                   "kept snapshot");
    kept.reset();
    root.reset();
    require_reclaimed(runtime, "recurrent copying");
  }
}

void test_budget_exhaustion_mid_advance() {
  // Both modes reach 80 live bytes (two recurrent buffers, one page) before
  // the advance, so the same budget applies to each.
  for (const auto mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
    Config config = make_config(mode, 4);
    config.max_live_state_bytes = 2 * kRecurrentBytes4 + 2 * kPageBytes4;
    Runtime runtime(config);
    Snapshot root = take(runtime.root_snapshot(), "root");
    Branch branch = take(runtime.fork(root), "fork");
    take(runtime.advance(branch, sequence(2, 1)), "setup advance");
    const MemoryStats before = runtime.memory_stats();
    require(live_bytes(before) == 2 * kRecurrentBytes4 + kPageBytes4,
            "unexpected live bytes before budget test");
    const StateView state_before = view(runtime, branch);

    // Nine tokens fill the private tail, then need two new pages; the
    // second exceeds the budget after the first was staged.
    require_error(runtime.advance(branch, sequence(9, 3)),
                  ErrorCode::ResourceExhausted, "advance over budget");
    require(same_view(state_before, view(runtime, branch)),
            "failed advance published part of its update");
    require_same_live(before, runtime.memory_stats(), "failed advance");
    require(runtime.memory_stats().mutation_copied_bytes ==
                before.mutation_copied_bytes,
            "failed advance recorded copied bytes");

    // A smaller advance that fits succeeds from the unchanged boundary.
    take(runtime.advance(branch, sequence(6, 3)), "advance within budget");
    require_tokens(view(runtime, branch), concat(sequence(2, 1), sequence(6, 3)),
                   "advance within budget");
    require(view(runtime, root).position == 0, "root changed");
    take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
    root.reset();
    require_reclaimed(runtime, "budget mid-advance");
  }
}

void test_budget_exhaustion_eager_fork_and_keep() {
  Config config = make_config(StorageMode::EagerCopy, 4);
  config.max_live_state_bytes = 128;
  Runtime runtime(config);
  Snapshot root = take(runtime.root_snapshot(), "root");          // 32
  Branch branch = take(runtime.fork(root), "fork");               // 64
  const Tokens six = sequence(6, 2);
  take(runtime.advance(branch, six), "advance");                  // 96

  // An eager KEEP needs a full copy (64 bytes) before the branch is freed.
  MemoryStats before = runtime.memory_stats();
  require_error(runtime.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::ResourceExhausted, "eager keep over budget");
  require(branch.valid(), "failed KEEP consumed the branch");
  require_tokens(view(runtime, branch), six, "branch after failed keep");
  require_same_live(before, runtime.memory_stats(), "failed keep");

  root.reset();                                                    // 64
  Snapshot kept =
      *take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
  Branch child = take(runtime.fork(kept), "fork within budget");   // 128
  before = runtime.memory_stats();
  require_error(runtime.fork(kept), ErrorCode::ResourceExhausted,
                "eager fork over budget");
  require_same_live(before, runtime.memory_stats(), "failed fork");
  require(runtime.memory_stats().fork_copied_bytes == before.fork_copied_bytes,
          "failed fork recorded copied bytes");
  // The retained snapshot is never evicted to make room.
  require_tokens(view(runtime, kept), six, "retained snapshot after failures");
  require_tokens(view(runtime, child), six, "child after failed fork");

  // After freeing a branch, a fork reuses its slot and fits again.
  const auto child_id = child.id();
  take(runtime.discard_or_keep(child, BranchDecision::Discard), "discard child");
  Branch retry = take(runtime.fork(kept), "fork after discard");
  require(retry.id() == child_id, "failed fork leaked a branch slot");
  take(runtime.discard_or_keep(retry, BranchDecision::Discard), "discard retry");
  kept.reset();
  require_reclaimed(runtime, "eager budget");

  Config tiny = make_config(StorageMode::Shared, 4);
  tiny.max_live_state_bytes = kRecurrentBytes4 - 1;
  Runtime tiny_runtime(tiny);
  require_error(tiny_runtime.root_snapshot(), ErrorCode::ResourceExhausted,
                "root snapshot over budget");
  require_reclaimed(tiny_runtime, "tiny budget");
}

void test_budget_shared_fork_and_keep_need_no_storage() {
  Config config = make_config(StorageMode::Shared, 4);
  // Root buffer, one branch buffer, and two pages: exactly the setup below.
  config.max_live_state_bytes = 2 * kRecurrentBytes4 + 2 * kPageBytes4;
  Runtime runtime(config);
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch builder = take(runtime.fork(root), "builder");
  const Tokens six = sequence(6, 8);
  take(runtime.advance(builder, six), "builder advance");
  require(live_bytes(runtime.memory_stats()) == config.max_live_state_bytes,
          "budget is not exactly full");
  Snapshot parent =
      *take(runtime.discard_or_keep(builder, BranchDecision::Keep), "keep at budget");

  std::vector<Branch> children;
  for (int index = 0; index < 5; ++index) {
    children.push_back(take(runtime.fork(parent), "fork at full budget"));
  }
  take(runtime.advance(children[0], std::span<const TokenId>{}),
       "zero-token advance at full budget");
  const MemoryStats before = runtime.memory_stats();
  require_error(runtime.advance(children[0], sequence(1, 1)),
                ErrorCode::ResourceExhausted, "first mutation at full budget");
  require_same_live(before, runtime.memory_stats(), "failed first mutation");
  Snapshot kept = *take(runtime.discard_or_keep(children[1], BranchDecision::Keep),
                        "shared keep at full budget");
  require_tokens(view(runtime, kept), six, "kept at full budget");
  require_tokens(view(runtime, parent), six, "parent at full budget");
  require_tokens(view(runtime, root), {}, "root at full budget");
  for (auto& child : children) {
    if (child.valid()) {
      take(runtime.discard_or_keep(child, BranchDecision::Discard), "discard");
    }
  }
  kept.reset();
  parent.reset();
  root.reset();
  require_reclaimed(runtime, "shared budget");
}

void test_duplicate_discard_and_stale_generation_with_sharing() {
  Runtime runtime(make_config(StorageMode::Shared, 4));
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch builder = take(runtime.fork(root), "builder");
  const Tokens seven = sequence(7, 3);
  take(runtime.advance(builder, seven), "builder advance");
  Snapshot parent =
      *take(runtime.discard_or_keep(builder, BranchDecision::Keep), "keep");

  Branch first = take(runtime.fork(parent), "first");
  Branch second = take(runtime.fork(parent), "second");
  take(runtime.advance(first, sequence(3, 9)), "first advance");
  take(runtime.discard_or_keep(first, BranchDecision::Discard), "first discard");
  const MemoryStats after_discard = runtime.memory_stats();
  require_error(runtime.discard_or_keep(first, BranchDecision::Discard),
                ErrorCode::StaleHandle, "duplicate discard");
  require_error(runtime.discard_or_keep(first, BranchDecision::Keep),
                ErrorCode::StaleHandle, "keep after discard");
  const MemoryStats after_duplicate = runtime.memory_stats();
  require_same_live(after_discard, after_duplicate, "duplicate discard");
  require(after_duplicate.frees == after_discard.frees,
          "duplicate discard freed storage again");
  require_tokens(view(runtime, second), seven, "sibling after duplicate discard");
  require_tokens(view(runtime, parent), seven, "parent after duplicate discard");

  // The slot is reused with a new generation; the old handle stays stale and
  // cannot reach the new branch's shared storage.
  Branch reused = take(runtime.fork(parent), "reused");
  require(reused.id() == first.id() && reused.generation() != first.generation(),
          "slot was not reused with a new generation");
  require_error(runtime.advance(first, sequence(1, 1)), ErrorCode::StaleHandle,
                "stale advance");
  require_error(runtime.inspect(first), ErrorCode::StaleHandle, "stale inspect");
  require_tokens(view(runtime, reused), seven, "reused branch");
  require_same_live(after_duplicate, runtime.memory_stats(),
                    "stale operations and shared fork");

  take(runtime.discard_or_keep(second, BranchDecision::Discard), "discard second");
  take(runtime.discard_or_keep(reused, BranchDecision::Discard), "discard reused");
  parent.reset();
  root.reset();
  require_reclaimed(runtime, "duplicate discard and stale generation");
}

void test_failed_advance_and_keep_with_sharing() {
  Twin twin(make_config(StorageMode::Shared, 4));
  TwinSnapshot root = twin.root();
  TwinBranch builder = twin.fork(root);
  const Tokens six = sequence(6, 11);
  twin.advance(builder, six);
  TwinSnapshot parent = twin.keep(builder);
  TwinBranch left = twin.fork(parent);
  TwinBranch right = twin.fork(parent);
  const MemoryStats before = twin.shared().memory_stats();

  // The failing advance needs a tail copy, a recurrent copy, and new pages;
  // all are staged and discarded.
  const Tokens seven = sequence(7, 1);
  twin.shared_hooks().fail_next_advance_after_tokens(5);
  twin.eager_hooks().fail_next_advance_after_tokens(5);
  require_error(twin.shared().advance(left.shared, seven),
                ErrorCode::ResourceExhausted, "shared failed advance");
  require_error(twin.eager().advance(left.eager, seven),
                ErrorCode::ResourceExhausted, "eager failed advance");
  const MemoryStats after = twin.shared().memory_stats();
  require_same_live(before, after, "failed advance with sharing");
  require(after.mutation_copied_bytes == before.mutation_copied_bytes,
          "failed advance recorded copies");
  require_tokens(twin.check(left, "failed branch"), six, "failed branch");
  require_tokens(twin.check(right, "sibling of failed branch"), six,
                 "sibling of failed branch");
  require_tokens(twin.check(parent, "parent of failed branch"), six,
                 "parent of failed branch");

  twin.advance(left, seven);
  require_tokens(twin.check(left, "retried branch"), concat(six, seven),
                 "retried branch");

  // A failure while writing into a private partially filled tail must not
  // leave stray tokens visible to the next successful advance.
  twin.shared_hooks().fail_next_advance_after_tokens(2);
  twin.eager_hooks().fail_next_advance_after_tokens(2);
  require_error(twin.shared().advance(left.shared, Tokens{25, 26, 27}),
                ErrorCode::ResourceExhausted, "shared private-tail failure");
  require_error(twin.eager().advance(left.eager, Tokens{25, 26, 27}),
                ErrorCode::ResourceExhausted, "eager private-tail failure");
  require_tokens(twin.check(left, "private-tail failure"), concat(six, seven),
                 "private-tail failure");
  twin.advance(left, {31});
  require_tokens(twin.check(left, "after private-tail failure"),
                 concat(concat(six, seven), {31}), "after private-tail failure");

  // Failed KEEP leaves the branch and storage unchanged in both modes.
  const MemoryStats before_keep = twin.shared().memory_stats();
  twin.shared_hooks().fail_next_keep();
  twin.eager_hooks().fail_next_keep();
  require_error(
      twin.shared().discard_or_keep(right.shared, BranchDecision::Keep),
      ErrorCode::ResourceExhausted, "shared failed keep");
  require_error(twin.eager().discard_or_keep(right.eager, BranchDecision::Keep),
                ErrorCode::ResourceExhausted, "eager failed keep");
  require_same_live(before_keep, twin.shared().memory_stats(), "failed keep");
  require_tokens(twin.check(right, "after failed keep"), six, "after failed keep");
  TwinSnapshot kept = twin.keep(right);
  require_tokens(twin.check(kept, "kept after retry"), six, "kept after retry");

  twin.discard(left);
  root.reset();
  parent.reset();
  kept.reset();
  twin.require_reclaimed_both("failed advance with sharing");
}

void test_storage_config_validation() {
  Config zero_page;
  zero_page.attention_page_tokens = 0;
  require_error(Runtime::create(zero_page), ErrorCode::InvalidArgument,
                "zero attention page size");
  Config bad_mode;
  bad_mode.storage_mode = static_cast<StorageMode>(7);
  require_error(Runtime::create(bad_mode), ErrorCode::InvalidArgument,
                "invalid storage mode");
  bool threw = false;
  try {
    Runtime runtime(zero_page);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "constructor accepted a zero page size");
  const Config defaults;
  require(defaults.storage_mode == StorageMode::Shared &&
              defaults.attention_page_tokens > 0 &&
              defaults.max_live_state_bytes == 0,
          "unexpected storage defaults");
}

}  // namespace

int main() {
  try {
    test_storage_config_validation();
    test_zero_one_and_page_boundary_tokens();
    test_shared_tail_mutation_by_siblings();
    test_many_siblings_share_one_prefix();
    test_deep_fork_tree();
    test_parent_released_before_children();
    test_deferred_free_during_blocked_advance();
    test_recurrent_state_copying();
    test_budget_exhaustion_mid_advance();
    test_budget_exhaustion_eager_fork_and_keep();
    test_budget_shared_fork_and_keep_need_no_storage();
    test_duplicate_discard_and_stale_generation_with_sharing();
    test_failed_advance_and_keep_with_sharing();
    test_randomized_lifecycle_matches_eager_baseline();
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_storage_tests: " << exception.what() << '\n';
    return 1;
  }
  std::cout << "branchforge_storage_tests: all storage checks passed\n";
  return 0;
}
