// Tests of the llama.cpp backend against a small random-weight LFM2 model
// (one convolution layer, one attention layer, vocabulary 128) generated at
// build time.
//
// Numerical contract under test: on one thread (or the --threads count, used
// by every runtime of a run), a branched continuation gives bit-identical
// logits to the same tokens advanced in a separate, freshly created runtime
// with the same advance-call schedule, and a generation (sample_and_advance)
// of k tokens equals k one-token advances with the same choices. Nothing here
// compares other schedules, two thread counts, machines or builds.
//
// With unified_cache = true the contract holds only while each state's cache
// cells are in position order. After other states have freed cells the engine
// can place a branch's new tokens before its older ones, which changes the
// summation order inside attention. The randomized lifecycle therefore checks
// the unified cache against a small tolerance and reports how many advances
// were bit-identical; the targeted tests keep exact checks for both settings.
//
// The model only reacts to roughly the last 30 tokens, so every prefix whose
// influence a test relies on is kept under 24 tokens.
//
// Usage: branchforge_llama_cpp_tests <model.gguf>
//            [--cache=per-sequence|unified|both] [--threads N]
// The defaults (both cache modes, unified first, and one engine thread) are
// what CTest runs on the generated model. The whole suite stops at the first
// failure, so on a real model, where the unified cache is known to differ
// (docs/LLAMA_CPP.md), run it with --cache=per-sequence to reach the checks
// the numerical contract covers. With --threads N every runtime, the fresh
// reference runtimes included, uses N engine threads.

#include "branchforge/branchforge.hpp"
#include "branchforge/llama_cpp.hpp"
#include "llama_cpp_min_p.hpp"
#include "llama_cpp_testing.hpp"
#include "penalty_oracle.hpp"
#include "sampler.hpp"
#include "test_support.hpp"

#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using branchforge::AdvanceResult;
using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::ErrorCode;
using branchforge::ForkOptions;
using branchforge::LlamaCppConfig;
using branchforge::MemoryStats;
using branchforge::Operation;
using branchforge::Runtime;
using branchforge::SampleResult;
using branchforge::SamplingConfig;
using branchforge::SamplingStream;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge::detail::LlamaCppTestHooks;
using branchforge::detail::draw_value;
using branchforge::detail::sample_token;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::same_model_view;
using branchforge_test::same_stream;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;
using Logits = std::vector<float>;
// The token lists of successive advance calls, starting at the root.
using Schedule = std::vector<Tokens>;

constexpr std::uint32_t kContextTokens = 1024;

std::string g_model_path;
bool g_unified = true;
int g_threads = 1;
std::uint32_t g_vocabulary = 0;

bool same_bits(const Logits& a, const Logits& b) {
  return a.size() == b.size() && !a.empty() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

double max_abs_diff(const Logits& a, const Logits& b) {
  require(a.size() == b.size(), "logit vectors differ in size");
  double worst = 0.0;
  for (std::size_t index = 0; index < a.size(); ++index) {
    worst = std::max(worst, std::fabs(static_cast<double>(a[index]) -
                                      static_cast<double>(b[index])));
  }
  return worst;
}

void require_same(const Logits& actual,
                  const Logits& expected,
                  const std::string& context) {
  require(actual.size() == g_vocabulary,
          context + ": expected one logit per vocabulary entry");
  if (!same_bits(actual, expected)) {
    throw std::runtime_error(
        context + ": logits are not bit-identical to the reference (max |diff| " +
        std::to_string(max_abs_diff(actual, expected)) + ")");
  }
}

// Unified-cache randomized lifecycle only; see the comment at the top. The
// controls require real differences to be far larger than this.
constexpr double kUnifiedTolerance = 1e-5;
constexpr double kControlMinimum = 1e-3;
std::size_t g_unified_checks = 0;
std::size_t g_unified_exact = 0;
double g_unified_worst = 0.0;

LlamaCppConfig config(std::uint32_t max_states,
                      std::uint32_t context_tokens = kContextTokens) {
  LlamaCppConfig result;
  result.model_path = g_model_path;
  result.context_tokens = context_tokens;
  result.max_states = max_states;
  result.threads = g_threads;
  result.unified_cache = g_unified;
  return result;
}

Runtime make_runtime(std::uint32_t max_states,
                     std::uint32_t context_tokens = kContextTokens) {
  return take(branchforge::create_llama_cpp_runtime(
                  config(max_states, context_tokens)),
              "create_llama_cpp_runtime");
}

// Deterministic tokens in [4, vocabulary).
Tokens make_tokens(std::uint64_t seed, std::size_t count) {
  Tokens tokens;
  for (std::size_t index = 0; index < count; ++index) {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    tokens.push_back(static_cast<TokenId>(4 + (seed >> 33U) % (g_vocabulary - 4)));
  }
  return tokens;
}

Tokens concat(const Schedule& schedule) {
  Tokens all;
  for (const auto& call : schedule) {
    all.insert(all.end(), call.begin(), call.end());
  }
  return all;
}

// Straight-line reference: the schedule advanced on one branch of a freshly
// created runtime. Returns the logits after each call. Results are cached per
// cache mode, so each distinct schedule gets its own fresh runtime once.
std::map<std::tuple<bool, std::uint32_t, Schedule>, std::vector<Logits>> g_replays;

const std::vector<Logits>& replay(const Schedule& schedule,
                                  std::uint32_t context_tokens = kContextTokens) {
  const auto key = std::make_tuple(g_unified, context_tokens, schedule);
  const auto found = g_replays.find(key);
  if (found != g_replays.end()) {
    return found->second;
  }
  Runtime runtime = make_runtime(2, context_tokens);
  const Snapshot root = take(runtime.root_snapshot(), "reference root");
  Branch branch = take(runtime.fork(root), "reference fork");
  std::vector<Logits> logits;
  for (const auto& call : schedule) {
    logits.push_back(take(runtime.advance(branch, call), "reference advance").logits);
  }
  return g_replays.emplace(key, std::move(logits)).first->second;
}

const Logits& replay_last(const Schedule& schedule) {
  return replay(schedule).back();
}

void require_history(const Runtime& runtime,
                     const Branch& branch,
                     const Tokens& expected,
                     const std::string& context) {
  const auto view = take(runtime.inspect(branch), context + ": inspect");
  require(view.position == expected.size(), context + ": unexpected position");
  require(view.attention_tokens == expected, context + ": unexpected history");
  require(view.recurrent_state.empty() && view.rng_state == 0,
          context + ": backend state view should only carry tokens");
}

Logits advance(const Runtime& runtime,
               Branch& branch,
               const Tokens& tokens,
               const std::string& context) {
  auto result = take(runtime.advance(branch, tokens), context);
  return std::move(result.logits);
}

// Advances a fresh branch of `snapshot` through `schedule` and returns it.
Branch branch_with(const Runtime& runtime,
                   const Snapshot& snapshot,
                   const Schedule& schedule) {
  Branch branch = take(runtime.fork(snapshot), "fork");
  for (const auto& call : schedule) {
    advance(runtime, branch, call, "advance");
  }
  return branch;
}

Snapshot keep(const Runtime& runtime, Branch& branch) {
  auto kept = take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
  require(kept.has_value(), "KEEP returned no snapshot");
  return std::move(*kept);
}

// --- Controls: the comparisons below could not pass by accident. ----------

void test_controls() {
  const Tokens prefix = make_tokens(1, 20);
  const Tokens c = make_tokens(2, 8);
  const Tokens d = make_tokens(3, 8);
  Tokens changed_prefix = prefix;
  changed_prefix[2] = changed_prefix[2] == 5 ? 6 : 5;

  const Logits base = replay_last({prefix, c});
  const double continuation = max_abs_diff(base, replay_last({prefix, d}));
  const double shared_prefix = max_abs_diff(base, replay_last({changed_prefix, c}));
  std::cout << "controls (" << (g_unified ? "unified" : "per-sequence")
            << " cache): max |diff| " << continuation
            << " for a different continuation, " << shared_prefix
            << " for a changed prefix token\n";
  require(continuation > kControlMinimum,
          "control: a different continuation must change the logits");
  require(shared_prefix > kControlMinimum,
          "control: changing a shared-prefix token must change the logits");

  // Two independent fresh runtimes agree with each other.
  Runtime runtime = make_runtime(2);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  advance(runtime, branch, prefix, "prefix");
  require_same(advance(runtime, branch, c, "continuation"), base,
               "control: repeated straight-line run");
}

// --- Branched continuations versus straight-line replay. ------------------

void test_siblings_advanced_in_alternation() {
  const Tokens prefix = make_tokens(11, 18);
  const Tokens a1 = make_tokens(12, 5), a2 = make_tokens(13, 4);
  const Tokens b1 = make_tokens(14, 5), b2 = make_tokens(15, 4);
  Runtime runtime = make_runtime(8);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch trunk = branch_with(runtime, root, {prefix});
  const Snapshot shared = keep(runtime, trunk);

  Branch a = take(runtime.fork(shared), "fork a");
  Branch b = take(runtime.fork(shared), "fork b");
  const Logits la1 = advance(runtime, a, a1, "a1");
  const Logits lb1 = advance(runtime, b, b1, "b1");
  const Logits la2 = advance(runtime, a, a2, "a2");
  const Logits lb2 = advance(runtime, b, b2, "b2");

  require_same(la1, replay({prefix, a1, a2})[1], "sibling a after a1");
  require_same(la2, replay({prefix, a1, a2})[2], "sibling a after a2");
  require_same(lb1, replay({prefix, b1, b2})[1], "sibling b after b1");
  require_same(lb2, replay({prefix, b1, b2})[2], "sibling b after b2");
  require(!same_bits(la2, lb2), "siblings must differ");
  require_history(runtime, a, concat({prefix, a1, a2}), "sibling a");
  require_history(runtime, b, concat({prefix, b1, b2}), "sibling b");
}

void test_depth_three_and_refork_of_retained_snapshot() {
  const Tokens prefix = make_tokens(21, 12);
  const Tokens s1 = make_tokens(22, 4), s2 = make_tokens(23, 3);
  const Tokens s3 = make_tokens(24, 3), s4 = make_tokens(25, 2);
  Runtime runtime = make_runtime(10);
  const Snapshot root = take(runtime.root_snapshot(), "root");

  Branch level0 = branch_with(runtime, root, {prefix});
  const Snapshot depth0 = keep(runtime, level0);
  Branch level1 = branch_with(runtime, depth0, {s1});
  const Snapshot depth1 = keep(runtime, level1);
  Branch level2 = branch_with(runtime, depth1, {s2});
  const Snapshot depth2 = keep(runtime, level2);
  Branch level3 = take(runtime.fork(depth2), "fork depth 3");
  const Logits l3 = advance(runtime, level3, s3, "depth 3");
  const Logits l4 = advance(runtime, level3, s4, "depth 3 second call");
  require_same(l3, replay({prefix, s1, s2, s3, s4})[3], "depth 3 first call");
  require_same(l4, replay({prefix, s1, s2, s3, s4})[4], "depth 3 second call");

  // Re-fork the retained depth-0 snapshot after its descendants advanced;
  // it must still be at its own boundary.
  Branch again = take(runtime.fork(depth0), "re-fork depth 0");
  require_history(runtime, again, prefix, "re-forked snapshot");
  const Logits refork = advance(runtime, again, s1, "re-fork advance");
  require_same(refork, replay({prefix, s1})[1], "re-fork of retained snapshot");
  const Logits other = advance(runtime, again, s3, "re-fork divergent advance");
  require_same(other, replay({prefix, s1, s3})[2], "re-fork divergence");

  // An empty advance returns the logits of the current boundary unchanged.
  const auto empty = take(runtime.advance(level3, Tokens{}), "empty advance");
  require(empty.position == concat({prefix, s1, s2, s3, s4}).size(),
          "empty advance must not move the position");
  require_same(empty.logits, l4, "empty advance logits");
}

void test_keep_then_fork() {
  const Tokens prefix = make_tokens(31, 16);
  const Tokens k = make_tokens(32, 3);
  const Tokens x = make_tokens(33, 4), y = make_tokens(34, 4);
  Runtime runtime = make_runtime(6);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = branch_with(runtime, root, {prefix});
  const Logits before_keep = advance(runtime, branch, k, "before keep");
  const Snapshot kept = keep(runtime, branch);
  require(!branch.valid(), "KEEP must consume the branch");
  const auto view = take(runtime.inspect(kept), "inspect kept snapshot");
  require(view.attention_tokens == concat({prefix, k}), "kept snapshot history");

  // A branch forked from the kept snapshot starts with the kept logits.
  Branch first = take(runtime.fork(kept), "fork kept 1");
  Branch second = take(runtime.fork(kept), "fork kept 2");
  require_same(take(runtime.advance(first, Tokens{}), "empty").logits,
               before_keep, "fork of kept snapshot keeps boundary logits");
  require_same(advance(runtime, first, x, "x"), replay({prefix, k, x})[2],
               "first fork of kept snapshot");
  require_same(advance(runtime, second, y, "y"), replay({prefix, k, y})[2],
               "second fork of kept snapshot");
}

// Sampling streams are kept by the runtime, not the adapter: fork modes,
// KEEP and inspect work on a llama.cpp runtime as on the reference model.
void test_sampling_streams() {
  Runtime runtime = make_runtime(6);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const auto root_view = take(runtime.inspect(root), "inspect root");
  require(root_view.sampling.seed == 0 && root_view.sampling.stream_id == 0 &&
              root_view.sampling.draws == 0,
          "root stream is not (0, 0, 0)");
  Branch first = take(runtime.fork(root), "split 1");
  Branch second = take(runtime.fork(root), "split 2");
  const auto first_stream = take(runtime.inspect(first), "first").sampling;
  const auto second_stream = take(runtime.inspect(second), "second").sampling;
  require(first_stream.stream_id != second_stream.stream_id &&
              first_stream.stream_id != 0 && first_stream.draws == 0,
          "Split children of one snapshot share a stream");
  Branch cloned = take(
      runtime.fork(root, ForkOptions{StreamMode::Clone, 0}), "clone");
  Branch seeded = take(runtime.fork(root, ForkOptions{StreamMode::Seed, 77}),
                       "seed");
  const auto clone_stream = take(runtime.inspect(cloned), "clone").sampling;
  const auto seed_stream = take(runtime.inspect(seeded), "seed").sampling;
  require(clone_stream.stream_id == 0 && seed_stream.seed == 77 &&
              seed_stream.stream_id == 0,
          "Clone or Seed stream is wrong");
  require_error(runtime.fork(root, ForkOptions{StreamMode::Split, 1}),
                ErrorCode::InvalidArgument, "Split with a seed");
  advance(runtime, first, make_tokens(35, 3), "advance first");
  const Snapshot kept = keep(runtime, first);
  const auto kept_view = take(runtime.inspect(kept), "inspect kept");
  require(kept_view.sampling.stream_id == first_stream.stream_id,
          "KEEP lost the stream");
  Branch child = take(runtime.fork(kept), "split of kept");
  require(take(runtime.inspect(child), "child").sampling.stream_id !=
              first_stream.stream_id,
          "Split child of the kept snapshot copied its stream");
  const auto root_after = take(runtime.inspect(root), "inspect root again");
  require(root_after.sampling.stream_id == 0 &&
              root_after.sampling.draws == 0 &&
              root_after.position == root_view.position,
          "forks changed the root view");
}

void test_slot_reuse_after_discard() {
  const Tokens prefix = make_tokens(41, 14);
  const Tokens a = make_tokens(42, 6), b = make_tokens(43, 6), c = make_tokens(44, 6);
  // Root + snapshot + two branches fill all four slots.
  Runtime runtime = make_runtime(4);
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch trunk = branch_with(runtime, root, {prefix});
  const Snapshot shared = keep(runtime, trunk);
  Branch first = take(runtime.fork(shared), "fork first");
  Branch second = take(runtime.fork(shared), "fork second");
  advance(runtime, first, a, "first");
  advance(runtime, second, b, "second");
  require_error(runtime.fork(shared), ErrorCode::ResourceExhausted,
                "fork with every slot in use");

  require(!take(runtime.discard_or_keep(second, BranchDecision::Discard),
                "discard").has_value(),
          "DISCARD returns no snapshot");
  Branch third = take(runtime.fork(shared), "fork into the freed slot");
  require_same(advance(runtime, third, c, "third"), replay({prefix, c})[1],
               "branch in a reused slot");
  require_same(advance(runtime, first, c, "first again"),
               replay({prefix, a, c})[2], "surviving sibling after discard");
}

void test_chunked_advance() {
  // More tokens than one llama_process call takes (512); compared with the
  // same call in a fresh runtime, which uses the same chunking.
  const Tokens prefix = make_tokens(51, 10);
  const Tokens big = make_tokens(52, 600);
  Runtime runtime = make_runtime(4);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch trunk = branch_with(runtime, root, {prefix});
  const Snapshot shared = keep(runtime, trunk);
  Branch branch = take(runtime.fork(shared), "fork");
  require_same(advance(runtime, branch, big, "chunked"), replay({prefix, big})[1],
               "chunked advance");
}

// Random fork / advance / keep / discard / release sequences. After every
// advance the returned logits must equal a straight-line replay of that
// state's whole call schedule, and every live state's history must be intact.
void test_randomized_lifecycle(std::uint64_t seed) {
  constexpr std::uint32_t kMaxStates = 6;
  constexpr std::size_t kMaxPosition = 40;
  std::mt19937_64 random(seed);
  const auto pick = [&](std::size_t bound) {
    return static_cast<std::size_t>(random() % bound);
  };
  Runtime runtime = make_runtime(kMaxStates);
  // `logits` is what the state's last advance returned (empty at the root).
  struct LiveSnapshot {
    Snapshot handle;
    Schedule schedule;
    Logits logits;
  };
  struct LiveBranch {
    Branch handle;
    Schedule schedule;
    Logits logits;
  };
  std::vector<LiveSnapshot> snapshots;
  std::vector<LiveBranch> branches;
  snapshots.push_back({take(runtime.root_snapshot(), "root"), {}, {}});
  const std::string where = "seed " + std::to_string(seed);

  for (int step = 0; step < 80; ++step) {
    const std::size_t live = snapshots.size() + branches.size();
    const std::size_t op = pick(10);
    if (op < 3 && !snapshots.empty()) {
      LiveSnapshot& source = snapshots[pick(snapshots.size())];
      auto forked = runtime.fork(source.handle);
      if (live >= kMaxStates) {
        require_error(forked, ErrorCode::ResourceExhausted, where + ": full fork");
      } else {
        branches.push_back({take(std::move(forked), where + ": fork"),
                            source.schedule, source.logits});
      }
    } else if (op < 7 && !branches.empty()) {
      LiveBranch& branch = branches[pick(branches.size())];
      const std::size_t position = concat(branch.schedule).size();
      if (position >= kMaxPosition) {
        continue;
      }
      const Tokens tokens =
          make_tokens(random(), 1 + pick(std::min<std::size_t>(6, kMaxPosition - position)));
      Logits logits = advance(runtime, branch.handle, tokens, where + ": advance");
      branch.schedule.push_back(tokens);
      const Logits expected = replay_last(branch.schedule);
      if (g_unified) {
        const double diff = max_abs_diff(logits, expected);
        ++g_unified_checks;
        g_unified_exact += same_bits(logits, expected) ? 1U : 0U;
        g_unified_worst = std::max(g_unified_worst, diff);
        require(diff <= kUnifiedTolerance,
                where + ": unified-cache logits outside tolerance: " +
                    std::to_string(diff));
      } else {
        require_same(logits, expected, where + ": advance");
      }
      branch.logits = std::move(logits);
    } else if (op < 8 && !branches.empty()) {
      const std::size_t index = pick(branches.size());
      Snapshot kept = keep(runtime, branches[index].handle);
      snapshots.push_back({std::move(kept), std::move(branches[index].schedule),
                           std::move(branches[index].logits)});
      branches.erase(branches.begin() + static_cast<std::ptrdiff_t>(index));
    } else if (op < 9 && !branches.empty()) {
      const std::size_t index = pick(branches.size());
      take(runtime.discard_or_keep(branches[index].handle, BranchDecision::Discard),
           where + ": discard");
      branches.erase(branches.begin() + static_cast<std::ptrdiff_t>(index));
    } else if (!snapshots.empty()) {
      snapshots.erase(snapshots.begin() +
                      static_cast<std::ptrdiff_t>(pick(snapshots.size())));
    }
    if (snapshots.empty() && branches.empty()) {
      snapshots.push_back({take(runtime.root_snapshot(), where + ": root"), {}, {}});
    }
    for (auto& branch : branches) {
      require_history(runtime, branch.handle, concat(branch.schedule), where);
      // Boundary logits are stored with the state and must come back
      // unchanged in both cache modes.
      const Logits stored =
          take(runtime.advance(branch.handle, Tokens{}), where + ": empty advance").logits;
      require(stored == branch.logits, where + ": stored logits changed");
    }
    for (const auto& snapshot : snapshots) {
      const auto view = take(runtime.inspect(snapshot.handle), where + ": inspect");
      require(view.attention_tokens == concat(snapshot.schedule),
              where + ": snapshot history changed");
    }
  }
  branches.clear();
  snapshots.clear();
  require(runtime.memory_stats().engine_state_bytes == 0,
          where + ": engine state not released");
}

// --- Errors, atomicity, slots and accounting. -----------------------------

void test_invalid_token_and_position_limit() {
  const Tokens prefix = make_tokens(61, 10);
  const Tokens next = make_tokens(62, 4);
  Runtime runtime = make_runtime(4, 256);
  require(runtime.config().vocabulary_size == g_vocabulary,
          "runtime vocabulary must come from the model");
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = branch_with(runtime, root, {prefix});

  Tokens bad = next;
  bad[1] = g_vocabulary;
  require_error(runtime.advance(branch, bad), ErrorCode::InvalidToken, "token >= vocabulary");
  require_error(runtime.advance(branch, make_tokens(63, 256 - prefix.size() + 1)),
                ErrorCode::PositionLimit, "past context_tokens");
  require_history(runtime, branch, prefix, "after rejected advances");
  require_same(advance(runtime, branch, next, "after rejections"),
               replay({prefix, next}, 256)[1], "state after rejected advances");
  // Exactly reaching context_tokens is allowed.
  const std::size_t rest = 256 - prefix.size() - next.size();
  advance(runtime, branch, make_tokens(64, rest), "fill to the limit");
  require_error(runtime.advance(branch, Tokens{5}), ErrorCode::PositionLimit,
                "one past the limit");
}

void test_root_and_empty_advance() {
  Runtime runtime = make_runtime(2);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const auto root_view = take(runtime.inspect(root), "inspect root");
  require(root_view.position == 0 && root_view.attention_tokens.empty(),
          "root is empty");
  Branch branch = take(runtime.fork(root), "fork");
  const auto empty = take(runtime.advance(branch, Tokens{}), "empty advance at root");
  require(empty.position == 0 && empty.logits.empty(),
          "empty advance at the root returns no logits");
}

void test_atomic_failure_and_retry() {
  const Tokens prefix = make_tokens(71, 12);
  const Tokens next = make_tokens(72, 5);
  const Tokens big = make_tokens(73, 600);
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = take(
      branchforge::detail::create_llama_cpp_runtime_with_hooks(config(4), hooks),
      "runtime with hooks");
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = branch_with(runtime, root, {prefix});
  const Logits at_prefix = take(runtime.advance(branch, Tokens{}), "boundary").logits;
  const auto bytes_before = runtime.memory_stats().engine_state_bytes;

  // Fails after the engine processed all tokens, before publication.
  hooks->fail_next_advance_after_tokens(next.size());
  require_error(runtime.advance(branch, next), ErrorCode::ResourceExhausted,
                "injected failure after the last token");
  require_history(runtime, branch, prefix, "after injected failure");
  require_same(take(runtime.advance(branch, Tokens{}), "boundary").logits, at_prefix,
               "boundary logits after injected failure");
  require(runtime.memory_stats().engine_state_bytes == bytes_before,
          "failed advance must release its scratch state");

  // Fails between two llama_process calls of a chunked advance.
  hooks->fail_next_advance_after_tokens(512);
  require_error(runtime.advance(branch, big), ErrorCode::ResourceExhausted,
                "injected failure after the first chunk");
  require_history(runtime, branch, prefix, "after mid-advance failure");
  require(runtime.memory_stats().engine_state_bytes == bytes_before,
          "mid-advance failure must release its scratch state");

  // The retry continues from the unchanged boundary.
  require_same(advance(runtime, branch, next, "retry"), replay({prefix, next})[1],
               "retry after failures");
}

void test_unified_cache_full_is_atomic() {
  if (!g_unified) {
    return;
  }
  // The unified cache holds context_tokens (256) cells shared by all states.
  Runtime runtime = make_runtime(4, 256);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch first = take(runtime.fork(root), "fork first");
  Branch second = take(runtime.fork(root), "fork second");
  const Tokens a = make_tokens(81, 200), b = make_tokens(82, 200);
  advance(runtime, first, a, "first");
  require_error(runtime.advance(second, b), ErrorCode::ResourceExhausted,
                "advance with the shared cache full");
  require_history(runtime, second, Tokens{}, "after cache-full failure");
  require_same(advance(runtime, first, Tokens{7}, "first continues"),
               replay({a, Tokens{7}}, 256)[1], "sibling after cache-full failure");
  take(runtime.discard_or_keep(first, BranchDecision::Discard), "discard first");
  require_same(advance(runtime, second, b, "second after discard"), replay({b}, 256)[0],
               "advance after cache space was freed");
}

void test_state_slot_exhaustion_and_recovery() {
  const Tokens prefix = make_tokens(91, 8);
  Runtime runtime = make_runtime(3);
  const auto baseline = runtime.memory_stats().engine_state_bytes;
  Snapshot root = take(runtime.root_snapshot(), "root");
  Snapshot root_copy = root;  // copies share one slot
  Branch a = take(runtime.fork(root), "fork a");
  Branch b = take(runtime.fork(root_copy), "fork b");
  require_error(runtime.fork(root), ErrorCode::ResourceExhausted, "fourth state");
  require_error(runtime.root_snapshot(), ErrorCode::ResourceExhausted, "extra root");

  // Advancing never needs a slot: the scratch sequence is reserved.
  require_same(advance(runtime, a, prefix, "a"), replay({prefix})[0], "a while full");
  require_same(advance(runtime, b, prefix, "b"), replay({prefix})[0], "b while full");
  require(runtime.memory_stats().engine_state_bytes > baseline,
          "engine state bytes must grow with live state");
  // KEEP turns a branch into a snapshot without a new slot.
  Snapshot kept = keep(runtime, a);
  require_error(runtime.fork(kept), ErrorCode::ResourceExhausted, "still full");

  root.reset();
  root_copy.reset();
  Branch c = take(runtime.fork(kept), "fork after releasing the root");
  require_same(advance(runtime, c, Tokens{9, 10}, "c"), replay({prefix, Tokens{9, 10}})[1],
               "branch after recovery");

  c = Branch{};
  kept.reset();
  take(runtime.discard_or_keep(b, BranchDecision::Discard), "discard b");
  require(runtime.memory_stats().engine_state_bytes == baseline,
          "engine state bytes must return to the baseline");
}

void test_engine_state_bytes() {
  require(Runtime{}.memory_stats().engine_state_bytes == 0,
          "reference model reports no engine state");
  Runtime runtime = make_runtime(4);
  const auto baseline = runtime.memory_stats();
  {
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch branch = take(runtime.fork(root), "fork");
    advance(runtime, branch, make_tokens(101, 10), "advance");
    const auto during = runtime.memory_stats();
    require(during.engine_state_bytes > baseline.engine_state_bytes,
            "engine_state_bytes must be non-zero with live engine state");
    require(during.live_attention_bytes == 0 && during.live_recurrent_bytes == 0,
            "the backend owns no reference-model storage");
  }
  require(runtime.memory_stats().engine_state_bytes == baseline.engine_state_bytes,
          "engine_state_bytes must return to its baseline");
}

void test_cross_runtime_and_handles() {
  Runtime first = make_runtime(3);
  Runtime second = make_runtime(3);
  const Snapshot root = take(first.root_snapshot(), "root");
  Branch branch = take(first.fork(root), "fork");
  require_error(second.fork(root), ErrorCode::WrongRuntime, "fork across runtimes");
  require_error(second.advance(branch, Tokens{5}), ErrorCode::WrongRuntime,
                "advance across runtimes");
  require_error(second.inspect(branch), ErrorCode::WrongRuntime, "inspect across runtimes");
  require_error(second.inspect(root), ErrorCode::WrongRuntime,
                "inspect snapshot across runtimes");
  require_error(second.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::WrongRuntime, "keep across runtimes");

  // Branch handle rules are unchanged.
  Branch moved = std::move(branch);
  require_error(first.advance(branch, Tokens{5}), ErrorCode::InvalidHandle,
                "moved-from branch");
  take(first.discard_or_keep(moved, BranchDecision::Discard), "discard");
  require_error(first.advance(moved, Tokens{5}), ErrorCode::StaleHandle, "discarded branch");
  require_error(first.discard_or_keep(moved, BranchDecision::Discard),
                ErrorCode::StaleHandle, "second discard");
}

void test_busy() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = take(
      branchforge::detail::create_llama_cpp_runtime_with_hooks(config(3), hooks),
      "runtime with hooks");
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  hooks->block_next_advance();
  std::optional<branchforge::Result<branchforge::AdvanceResult>> first;
  std::thread worker([&] { first = runtime.advance(branch, Tokens{5, 6}); });
  hooks->wait_until_advance_blocked();
  const auto busy = runtime.advance(branch, Tokens{7});
  const auto busy_keep = runtime.discard_or_keep(branch, BranchDecision::Keep);
  hooks->release_advance();
  worker.join();
  require_error(busy, ErrorCode::Busy, "advance during advance");
  require_error(busy_keep, ErrorCode::Busy, "keep during advance");
  require(first.has_value() && first->has_value(), "blocked advance completes");
  require_same(first->value().logits, replay({Tokens{5, 6}})[0], "blocked advance");
}

void test_configuration_errors() {
  LlamaCppConfig missing = config(2);
  missing.model_path = g_model_path + ".missing";
  require_error(branchforge::create_llama_cpp_runtime(missing),
                ErrorCode::InvalidArgument, "missing model file");
  LlamaCppConfig empty = config(2);
  empty.model_path.clear();
  require_error(branchforge::create_llama_cpp_runtime(empty),
                ErrorCode::InvalidArgument, "empty model path");
  require_error(branchforge::create_llama_cpp_runtime(config(0)),
                ErrorCode::InvalidArgument, "max_states 0");
  require_error(branchforge::create_llama_cpp_runtime(config(1000)),
                ErrorCode::InvalidArgument, "max_states above the engine limit");
  require_error(branchforge::create_llama_cpp_runtime(config(2, 0)),
                ErrorCode::InvalidArgument, "context_tokens 0");
  for (const int count : {0, -1, GGML_MAX_N_THREADS + 1,
                          std::numeric_limits<int>::max()}) {
    LlamaCppConfig threads = config(2);
    threads.threads = count;
    require_error(branchforge::create_llama_cpp_runtime(threads),
                  ErrorCode::InvalidArgument,
                  "threads " + std::to_string(count));
  }
  // The largest thread count is accepted; it is not run, since starting that
  // many threads for each call is slow and depends on the system's limits.
  LlamaCppConfig most_threads = config(2);
  most_threads.threads = GGML_MAX_N_THREADS;
  take(branchforge::create_llama_cpp_runtime(most_threads),
       "threads at ggml's maximum");
}

// llama.cpp reserves one output row per engine sequence (max_states + 1) and
// aborts the process when that exceeds its batch size, which is
// min(context_tokens, 512). Such a configuration must be rejected instead:
// max_states must be less than context_tokens. Before that check, these
// configurations ended the test program with llama.cpp's GGML_ASSERT.
void test_state_limit_boundary() {
  std::size_t created = 0;
  std::size_t rejected = 0;
  for (const std::uint32_t context :
       {1U, 2U, 3U, 7U, 8U, 15U, 16U, 17U, 200U, 255U, 256U, 257U, 511U, 512U,
        513U, 600U}) {
    std::vector<std::uint32_t> candidates{context - 2, context - 1, context,
                                          context + 1, 1U, 254U, 255U};
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()),
                     candidates.end());
    for (const std::uint32_t states : candidates) {
      if (states < 1 || states > 255) {
        continue;  // outside 1..255: covered by test_configuration_errors
      }
      const std::string where = "context_tokens " + std::to_string(context) +
                                ", max_states " + std::to_string(states);
      auto result =
          branchforge::create_llama_cpp_runtime(config(states, context));
      if (states < context) {
        Runtime runtime = take(std::move(result), where);
        require(runtime.config().max_position == context,
                where + ": max_position must be context_tokens");
        take(runtime.root_snapshot(), where + ": root");
        ++created;
      } else {
        require_error(result, ErrorCode::InvalidArgument, where);
        require(result.error().message.find("max_states") != std::string::npos,
                where + ": the error must name max_states");
        ++rejected;
      }
    }
  }
  require(created > 0 && rejected > 0, "boundary table is not exercised");

  // The check runs before the model is loaded: a bad pair with a missing
  // model file reports the pair, not the file.
  LlamaCppConfig no_model = config(16, 16);
  no_model.model_path = g_model_path + ".missing";
  const auto early = branchforge::create_llama_cpp_runtime(no_model);
  require_error(early, ErrorCode::InvalidArgument, "bad pair, missing model");
  require(early.error().message.find("max_states") != std::string::npos,
          "bad pair, missing model: rejected before loading");
}

// --- Asynchronous advances. -----------------------------------------------

Runtime make_hooked_runtime(const std::shared_ptr<TestHooks>& hooks,
                            std::uint32_t max_states) {
  return take(branchforge::detail::create_llama_cpp_runtime_with_hooks(
                  config(max_states), hooks),
              "runtime with hooks");
}

Logits wait_logits(branchforge::Result<Operation>&& submitted,
                   const std::string& context) {
  Operation operation = take(std::move(submitted), context + ": submit");
  return take(operation.wait(), context + ": wait").logits;
}

// Branch-local calls only: while an operation is paused inside the engine
// it holds the engine lock, so calls that use the engine would wait.
void require_busy(const Runtime& runtime, Branch& branch, const std::string& context) {
  require_error(runtime.advance(branch, Tokens{5}), ErrorCode::Busy,
                context + ": advance");
  require_error(runtime.advance_async(branch, Tokens{5}), ErrorCode::Busy,
                context + ": advance_async");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::Busy, context + ": KEEP");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Discard),
                ErrorCode::Busy, context + ": DISCARD");
  require_error(runtime.inspect(branch), ErrorCode::Busy, context + ": inspect");
}

void test_async_matches_sync() {
  const Schedule schedule{make_tokens(81, 14), make_tokens(82, 6), Tokens{9}};
  Runtime runtime = make_runtime(4);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  for (std::size_t call = 0; call < schedule.size(); ++call) {
    require_same(wait_logits(runtime.advance_async(branch, schedule[call]),
                             "async call"),
                 replay(schedule)[call], "async call " + std::to_string(call));
  }
  require_history(runtime, branch, concat(schedule), "async history");
}

// Cancellation before start, between engine chunks, after the last chunk
// (the last check before the commit) and after the commit.
void test_async_cancel_and_retry() {
  const Tokens prefix = make_tokens(91, 12);
  const Tokens big = make_tokens(92, 600);
  const Logits expected = replay({prefix, big})[1];
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, 4);
  const Snapshot root = take(runtime.root_snapshot(), "root");

  enum class Point { BeforeStart, AfterFirstChunk, AfterLastChunk, AfterCommit };
  for (const Point point : {Point::BeforeStart, Point::AfterFirstChunk,
                            Point::AfterLastChunk, Point::AfterCommit}) {
    const std::string context =
        "async cancel point " + std::to_string(static_cast<int>(point));
    Branch branch = branch_with(runtime, root, {prefix});
    const Logits at_prefix =
        take(runtime.advance(branch, Tokens{}), context + ": boundary").logits;
    const auto bytes_before = runtime.memory_stats().engine_state_bytes;
    switch (point) {
      case Point::BeforeStart:
        hooks->pause_next_async_before_start();
        break;
      case Point::AfterFirstChunk:
        hooks->pause_next_async_after_tokens(512);
        break;
      case Point::AfterLastChunk:
        hooks->pause_next_async_after_tokens(big.size());
        break;
      case Point::AfterCommit:
        hooks->pause_next_async_after_commit();
        break;
    }
    Operation operation = take(runtime.advance_async(branch, big), context);
    hooks->wait_until_async_paused();
    require(operation.status() == branchforge::OperationStatus::Running,
            context + ": status while paused");
    require_busy(runtime, branch, context);
    if (point == Point::BeforeStart || point == Point::AfterCommit) {
      // The engine lock is free here: other states keep working.
      Branch sibling = take(runtime.fork(root), context + ": sibling fork");
      require_same(advance(runtime, sibling, prefix, context + ": sibling"),
                   replay({prefix})[0], context + ": sibling");
      require(take(runtime.inspect(root), context + ": root").position == 0,
              context + ": root snapshot changed");
    }
    operation.cancel();
    const auto result = operation.wait();
    operation.cancel();
    if (point == Point::AfterCommit) {
      require(result.has_value(), context + ": committed advance must succeed");
      require(operation.status() == branchforge::OperationStatus::Succeeded,
              context + ": status");
      require_same(result.value().logits, expected, context);
      require_history(runtime, branch, concat({prefix, big}), context);
    } else {
      require_error(result, ErrorCode::Cancelled, context);
      require(operation.status() == branchforge::OperationStatus::Cancelled,
              context + ": status");
      require_history(runtime, branch, prefix, context + ": rolled back");
      require_same(take(runtime.advance(branch, Tokens{}), context).logits,
                   at_prefix, context + ": boundary after cancel");
      require(runtime.memory_stats().engine_state_bytes == bytes_before,
              context + ": cancelled advance must release its scratch state");
      require_same(wait_logits(runtime.advance_async(branch, big), context + ": retry"),
                   expected, context + ": retry");
    }
  }
}

void test_async_failure_releases_everything() {
  const Tokens prefix = make_tokens(101, 10);
  const Tokens big = make_tokens(102, 600);
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, 4);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = branch_with(runtime, root, {prefix});
  const auto bytes_before = runtime.memory_stats().engine_state_bytes;

  hooks->fail_next_advance_after_tokens(512);
  Operation operation = take(runtime.advance_async(branch, big), "failing submit");
  require_error(operation.wait(), ErrorCode::ResourceExhausted, "async failure");
  require(operation.status() == branchforge::OperationStatus::Failed,
          "failure status");
  require_history(runtime, branch, prefix, "after async failure");
  require(runtime.memory_stats().engine_state_bytes == bytes_before,
          "failed async advance must release its scratch state");

  // No state slot leaked: root and branch hold two of four.
  Branch third = take(runtime.fork(root), "third state");
  Branch fourth = take(runtime.fork(root), "fourth state");
  require_error(runtime.fork(root), ErrorCode::ResourceExhausted,
                "fifth state must not fit");
  take(runtime.discard_or_keep(fourth, BranchDecision::Discard), "discard fourth");
  require_same(wait_logits(runtime.advance_async(branch, big), "retry"),
               replay({prefix, big})[1], "retry after async failure");
}

void test_async_runtime_destroyed_with_operations() {
  const Tokens big = make_tokens(111, 600);
  auto hooks = std::make_shared<TestHooks>();
  auto runtime = std::make_unique<Runtime>(make_hooked_runtime(hooks, 4));
  const Snapshot root = take(runtime->root_snapshot(), "root");
  Branch running_branch = take(runtime->fork(root), "running fork");
  Branch queued_branch = take(runtime->fork(root), "queued fork");
  Branch done_branch = take(runtime->fork(root), "done fork");
  Operation done = take(runtime->advance_async(done_branch, Tokens{5, 6}), "done");
  take(done.wait(), "done wait");
  hooks->pause_next_async_after_tokens(512);
  Operation running = take(runtime->advance_async(running_branch, big), "running");
  hooks->wait_until_async_paused();
  Operation queued = take(runtime->advance_async(queued_branch, Tokens{7}), "queued");
  runtime.reset();
  require_error(running.wait(), ErrorCode::Cancelled, "running after destruction");
  require_error(queued.wait(), ErrorCode::Cancelled, "queued after destruction");
  require_same(take(done.wait(), "done after destruction").logits,
               replay({Tokens{5, 6}})[0], "done after destruction");
  // Branch and snapshot handles are released after their runtime.
}

// Two threads submit asynchronous advances on their own branches; the
// runtime's worker runs them one at a time against the shared engine.
void test_async_from_several_threads() {
  constexpr std::size_t kThreads = 2;
  constexpr std::size_t kBranches = 2;
  constexpr std::size_t kSteps = 12;
  Runtime runtime = make_runtime(kThreads * kBranches + 1);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  std::vector<std::vector<Branch>> branches(kThreads);
  std::vector<std::vector<Schedule>> schedules(kThreads,
                                               std::vector<Schedule>(kBranches));
  std::vector<std::vector<Logits>> last(kThreads, std::vector<Logits>(kBranches));
  for (std::size_t thread = 0; thread < kThreads; ++thread) {
    for (std::size_t index = 0; index < kBranches; ++index) {
      branches[thread].push_back(take(runtime.fork(root), "fork"));
      const Tokens tokens = make_tokens(400 + thread * 10 + index, kSteps * 2);
      for (std::size_t step = 0; step < kSteps; ++step) {
        schedules[thread][index].push_back(
            Tokens(tokens.begin() + static_cast<std::ptrdiff_t>(step * 2),
                   tokens.begin() + static_cast<std::ptrdiff_t>(step * 2 + 2)));
      }
    }
  }
  std::vector<std::string> failures(kThreads);
  std::vector<std::thread> threads;
  for (std::size_t thread = 0; thread < kThreads; ++thread) {
    threads.emplace_back([&, thread] {
      for (std::size_t step = 0; step < kSteps; ++step) {
        std::vector<Operation> operations;
        for (std::size_t index = 0; index < kBranches; ++index) {
          auto submitted = runtime.advance_async(branches[thread][index],
                                                 schedules[thread][index][step]);
          if (!submitted) {
            failures[thread] = submitted.error().message;
            return;
          }
          operations.push_back(std::move(submitted).value());
        }
        for (std::size_t index = 0; index < kBranches; ++index) {
          auto result = operations[index].wait();
          if (!result) {
            failures[thread] = result.error().message;
            return;
          }
          last[thread][index] = std::move(result.value().logits);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (std::size_t thread = 0; thread < kThreads; ++thread) {
    require(failures[thread].empty(), "async thread failed: " + failures[thread]);
    for (std::size_t index = 0; index < kBranches; ++index) {
      require_history(runtime, branches[thread][index],
                      concat(schedules[thread][index]), "async thread branch");
      if (!g_unified) {
        require_same(last[thread][index], replay_last(schedules[thread][index]),
                     "async thread branch");
      }
    }
  }
}

// --- Generation (sample_and_advance). --------------------------------------
//
// The oracle is the public-API loop in the same process: logits from
// advance(branch, {}), one token from the sampling kernel with the next draw
// of the branch's stream, then a one-token advance(branch, {token}). In the
// per-sequence cache a generation must equal it bit for bit. It is not
// compared with one multi-token advance, and no sampled token value is
// hard-coded: logits, and so tokens, may differ between platforms. In the
// unified cache only structure and atomicity are checked.

SamplingConfig sampling(double temperature,
                        std::uint32_t top_k,
                        double top_p,
                        std::uint32_t max_tokens,
                        Tokens stop_tokens = {}) {
  SamplingConfig result;
  result.temperature = temperature;
  result.top_k = top_k;
  result.top_p = top_p;
  result.max_tokens = max_tokens;
  result.stop_tokens = std::move(stop_tokens);
  return result;
}

// Greedy, plain temperature, and temperature with top-k and top-p.
std::vector<SamplingConfig> sampling_configs(std::uint32_t max_tokens) {
  return {sampling(0.0, 0, 1.0, max_tokens), sampling(1.0, 0, 1.0, max_tokens),
          sampling(0.8, 20, 0.9, max_tokens), sampling(1.5, 0, 0.7, max_tokens)};
}

const ForkOptions kClone{StreamMode::Clone, 0};

StateView view_of(const Runtime& runtime,
                  const Branch& branch,
                  const std::string& context) {
  return take(runtime.inspect(branch), context + ": inspect");
}

Logits boundary(const Runtime& runtime, Branch& branch, const std::string& context) {
  return take(runtime.advance(branch, Tokens{}), context + ": boundary").logits;
}

bool same_stats(const MemoryStats& a, const MemoryStats& b) {
  return a.live_attention_pages == b.live_attention_pages &&
         a.live_attention_bytes == b.live_attention_bytes &&
         a.live_recurrent_buffers == b.live_recurrent_buffers &&
         a.live_recurrent_bytes == b.live_recurrent_bytes &&
         a.shared_bytes == b.shared_bytes &&
         a.fork_copied_bytes == b.fork_copied_bytes &&
         a.keep_copied_bytes == b.keep_copied_bytes &&
         a.mutation_copied_bytes == b.mutation_copied_bytes &&
         a.allocations == b.allocations && a.frees == b.frees &&
         a.engine_state_bytes == b.engine_state_bytes &&
         a.live_window_buffers == b.live_window_buffers &&
         a.live_window_bytes == b.live_window_bytes;
}

struct LoopResult {
  SampleResult result;
  SamplingStream stream;
};

// The public-API loop described above, starting from `stream`.
LoopResult public_loop(const Runtime& runtime,
                       Branch& branch,
                       SamplingStream stream,
                       const SamplingConfig& config) {
  LoopResult out;
  AdvanceResult current =
      take(runtime.advance(branch, Tokens{}), "loop logits");
  for (std::uint32_t step = 0; step < config.max_tokens; ++step) {
    const std::uint64_t r = draw_value(stream);
    ++stream.draws;
    TokenId token = 0;
    require(sample_token(current.logits, config, r, token),
            "kernel rejected the loop logits");
    if (std::find(config.stop_tokens.begin(), config.stop_tokens.end(),
                  token) != config.stop_tokens.end()) {
      out.result.stop_token = token;
      break;
    }
    out.result.tokens.push_back(token);
    current = take(runtime.advance(branch, Tokens{token}), "loop advance");
  }
  out.result.position = current.position;
  out.result.logits = std::move(current.logits);
  out.stream = stream;
  return out;
}

// One-token-per-call schedule: `prefix` as one call, then each token alone.
Schedule one_token_schedule(const Tokens& prefix, const Tokens& tokens) {
  Schedule schedule{prefix};
  for (const TokenId token : tokens) {
    schedule.push_back(Tokens{token});
  }
  return schedule;
}

// `generated` (from `branch`) equals `expected` (from `oracle`, whose stream
// the loop tracked) bit for bit: tokens, stop token, position, logits, the
// model view and the sampling stream.
void require_same_generation(const Runtime& runtime,
                             const SampleResult& generated,
                             const Branch& branch,
                             const LoopResult& expected,
                             const Branch& oracle,
                             const std::string& context) {
  require(generated.tokens == expected.result.tokens,
          context + ": tokens differ from the one-token loop");
  require(generated.stop_token == expected.result.stop_token,
          context + ": stop token differs from the one-token loop");
  require(generated.position == expected.result.position,
          context + ": position differs from the one-token loop");
  require(generated.logits.size() == expected.result.logits.size() &&
              (generated.logits.empty() ||
               same_bits(generated.logits, expected.result.logits)),
          context + ": logits are not bit-identical to the one-token loop");
  const StateView got = view_of(runtime, branch, context);
  const StateView want = view_of(runtime, oracle, context + " oracle");
  require(same_model_view(got, want),
          context + ": branch view differs from the one-token loop");
  require(same_stream(got.sampling, expected.stream),
          context + ": sampling stream differs from the one-token loop");
}

// A branch at the end of `prefix`, kept as a snapshot.
Snapshot prefix_snapshot(const Runtime& runtime, const Tokens& prefix) {
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch trunk = branch_with(runtime, root, {prefix});
  return keep(runtime, trunk);
}

// Requires that no engine sequence was lost, after the caller has released
// every state of `runtime`: no engine state is left, every one of the
// `max_states` slots can be filled with a state owning a sequence of its own,
// and then advances and generations still find the one reserved scratch
// sequence. A single leaked sequence id makes the second round fail.
void require_all_sequences_free(const Runtime& runtime,
                                std::uint32_t max_states,
                                const std::string& context) {
  require(runtime.memory_stats().engine_state_bytes == 0,
          context + ": engine state left behind");
  Snapshot root = take(runtime.root_snapshot(), context + ": root");
  Branch first = take(runtime.fork(root), context + ": fork");
  advance(runtime, first, Tokens{5}, context + ": first token");
  const Snapshot kept = keep(runtime, first);
  root.reset();
  std::vector<Branch> branches;
  for (std::uint32_t index = 1; index < max_states; ++index) {
    branches.push_back(take(runtime.fork(kept), context + ": fill slots"));
  }
  require_error(runtime.fork(kept), ErrorCode::ResourceExhausted,
                context + ": every slot must be in use");
  for (std::size_t index = 0; index < branches.size(); ++index) {
    advance(runtime, branches[index],
            Tokens{static_cast<TokenId>(6 + index % (g_vocabulary - 6))},
            context + ": own sequence");
  }
  for (auto& branch : branches) {
    advance(runtime, branch, Tokens{7}, context + ": advance with all owned");
    take(runtime.sample_and_advance(branch, sampling(0.0, 0, 1.0, 2)),
         context + ": generation with all owned");
  }
  branches.clear();
}

void test_generation_matches_one_token_loop() {
  const Tokens prefix = make_tokens(201, 12);
  constexpr std::uint32_t kTokens = 16;
  Runtime runtime = make_runtime(6);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  std::size_t varied_configs = 0;
  int index = 0;
  for (const SamplingConfig& config : sampling_configs(kTokens)) {
    const std::string context = "generation config " + std::to_string(index++);
    Branch branch = take(runtime.fork(start, kClone), context + ": fork");
    const SamplingStream stream = view_of(runtime, branch, context).sampling;
    const SampleResult generated =
        take(runtime.sample_and_advance(branch, config), context);
    require(generated.tokens.size() == kTokens && !generated.stop_token,
            context + ": expected max_tokens tokens");
    Tokens history = prefix;
    history.insert(history.end(), generated.tokens.begin(),
                   generated.tokens.end());
    require_history(runtime, branch, history, context);
    require(view_of(runtime, branch, context).sampling.draws ==
                stream.draws + kTokens,
            context + ": one draw per sampled token");
    require(boundary(runtime, branch, context) == generated.logits,
            context + ": stored logits differ from the result");
    Tokens distinct = generated.tokens;
    std::sort(distinct.begin(), distinct.end());
    varied_configs +=
        std::unique(distinct.begin(), distinct.end()) - distinct.begin() > 2;

    // N calls of one token give the same generation as one call of N.
    Branch ones = take(runtime.fork(start, kClone), context + ": fork ones");
    SampleResult last;
    Tokens one_by_one;
    for (std::uint32_t step = 0; step < kTokens; ++step) {
      SamplingConfig one = config;
      one.max_tokens = 1;
      last = take(runtime.sample_and_advance(ones, one), context + ": one");
      one_by_one.insert(one_by_one.end(), last.tokens.begin(), last.tokens.end());
    }
    if (g_unified) {
      require_history(runtime, ones, concat({prefix, one_by_one}),
                      context + ": ones");
      require(view_of(runtime, ones, context).sampling.draws ==
                  stream.draws + kTokens,
              context + ": ones draws");
      continue;
    }
    require(one_by_one == generated.tokens,
            context + ": N calls of 1 differ from 1 call of N");
    require_same(last.logits, generated.logits, context + ": N calls of 1");
    require(same_view(view_of(runtime, ones, context),
                      view_of(runtime, branch, context)),
            context + ": N calls of 1 leave another view");

    // The public one-token loop on a Clone sibling.
    Branch oracle = take(runtime.fork(start, kClone), context + ": fork oracle");
    const LoopResult expected = public_loop(runtime, oracle, stream, config);
    require_same_generation(runtime, generated, branch, expected, oracle, context);
    // And a straight one-token-per-call replay in a fresh runtime.
    require_same(generated.logits,
                 replay_last(one_token_schedule(prefix, generated.tokens)),
                 context + ": fresh one-token replay");
    take(runtime.discard_or_keep(oracle, BranchDecision::Discard), "discard");
    take(runtime.discard_or_keep(ones, BranchDecision::Discard), "discard");
    take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
  }
  require(varied_configs >= 2,
          "control: sampled generations should not all repeat one token");
}

void test_generation_stop_tokens_and_zero() {
  const Tokens prefix = make_tokens(211, 12);
  constexpr std::uint32_t kTokens = 12;
  Runtime runtime = make_runtime(6);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  const SamplingConfig config = sampling(1.0, 0, 1.0, kTokens);

  Branch first = take(runtime.fork(start, kClone), "first run");
  const Tokens free_run = take(runtime.sample_and_advance(first, config), "first run").tokens;
  take(runtime.discard_or_keep(first, BranchDecision::Discard), "discard");
  // A stop token that first occurs in the middle of the free run, and the
  // first token of the run (a stop at the very first choice).
  std::size_t stop_at = free_run.size() / 2;
  while (stop_at > 0 &&
         std::find(free_run.begin(),
                   free_run.begin() + static_cast<std::ptrdiff_t>(stop_at),
                   free_run[stop_at]) !=
             free_run.begin() + static_cast<std::ptrdiff_t>(stop_at)) {
    --stop_at;
  }
  // In the unified cache a rerun need not reproduce the free run past the
  // first choice, which reads the stored logits.
  std::vector<std::size_t> stops{std::size_t{0}};
  if (!g_unified) {
    require(stop_at > 0, "control: no token first occurs mid-run");
    stops.push_back(stop_at);
  }
  for (const std::size_t at : stops) {
    const std::string context = "stop token at " + std::to_string(at);
    SamplingConfig stopping = config;
    stopping.stop_tokens = {free_run[at]};
    Branch branch = take(runtime.fork(start, kClone), context);
    const StateView before = view_of(runtime, branch, context);
    const Logits at_start = boundary(runtime, branch, context);
    const MemoryStats stats_before = runtime.memory_stats();
    const SampleResult generated =
        take(runtime.sample_and_advance(branch, stopping), context);
    require(generated.stop_token == free_run[at], context + ": stop token");
    require(generated.tokens ==
                Tokens(free_run.begin(),
                       free_run.begin() + static_cast<std::ptrdiff_t>(at)),
            context + ": tokens before the stop token");
    require(generated.position == prefix.size() + at, context + ": position");
    const StateView after = view_of(runtime, branch, context);
    require(after.sampling.draws == before.sampling.draws + at + 1,
            context + ": the stop token consumes one draw");
    require_history(runtime, branch, concat({prefix, generated.tokens}), context);
    if (at == 0) {
      require(same_model_view(after, before), context + ": boundary moved");
      require_same(generated.logits, at_start, context + ": logits");
      require(same_stats(runtime.memory_stats(), stats_before),
              context + ": the scratch sequence must be released");
    }
    if (!g_unified) {
      Branch oracle = take(runtime.fork(start, kClone), context + ": oracle");
      require_same_generation(runtime, generated, branch,
                              public_loop(runtime, oracle, before.sampling,
                                          stopping),
                              oracle, context);
    }
  }

  // max_tokens 0 returns the boundary logits and changes nothing.
  Branch branch = take(runtime.fork(start, kClone), "zero");
  const StateView before = view_of(runtime, branch, "zero");
  const SampleResult zero =
      take(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 0)), "zero");
  require(zero.tokens.empty() && !zero.stop_token &&
              zero.position == prefix.size(),
          "max_tokens 0 must not sample");
  require_same(zero.logits, boundary(runtime, branch, "zero"), "max_tokens 0 logits");
  require(same_view(view_of(runtime, branch, "zero"), before),
          "max_tokens 0 changed the branch");

  // The root has no logits: max_tokens >= 1 is rejected; max_tokens 0
  // succeeds with position 0, no logits and no draw.
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch at_root = take(runtime.fork(root), "fork root");
  const StateView root_before = view_of(runtime, at_root, "root");
  require_error(runtime.sample_and_advance(at_root, sampling(0.0, 0, 1.0, 1)),
                ErrorCode::InvalidArgument, "generation at the root");
  require(same_view(view_of(runtime, at_root, "root"), root_before),
          "rejected generation changed the root branch");
  const SampleResult root_zero =
      take(runtime.sample_and_advance(at_root, sampling(0.0, 0, 1.0, 0)),
           "max_tokens 0 at the root");
  require(root_zero.position == 0 && root_zero.logits.empty() &&
              root_zero.tokens.empty() && !root_zero.stop_token,
          "max_tokens 0 at the root returns position 0 and no logits");
  require(same_view(view_of(runtime, at_root, "root"), root_before),
          "max_tokens 0 changed the root branch");

  // Position limit: checked before anything runs; exactly reaching it works.
  Runtime small = make_runtime(3, 32);
  const Snapshot small_root = take(small.root_snapshot(), "small root");
  Branch near_end = branch_with(small, small_root, {make_tokens(212, 28)});
  const StateView near_before = view_of(small, near_end, "near end");
  require_error(small.sample_and_advance(near_end, sampling(1.0, 0, 1.0, 5)),
                ErrorCode::PositionLimit, "generation past context_tokens");
  require(same_view(view_of(small, near_end, "near end"), near_before),
          "rejected generation changed the branch");
  require(take(small.sample_and_advance(near_end, sampling(1.0, 0, 1.0, 4)),
               "generation to the limit")
                  .position == 32,
          "generation must reach context_tokens exactly");
}

void test_generation_streams() {
  if (g_unified) {
    return;  // equal generations need equal logits
  }
  const Tokens prefix = make_tokens(221, 12);
  const SamplingConfig config = sampling(1.0, 0, 1.0, 12);
  Runtime runtime = make_runtime(8);
  const Snapshot start = prefix_snapshot(runtime, prefix);

  Branch split_a = take(runtime.fork(start), "split a");
  Branch split_b = take(runtime.fork(start), "split b");
  const SampleResult a = take(runtime.sample_and_advance(split_a, config), "a");
  const SampleResult b = take(runtime.sample_and_advance(split_b, config), "b");
  require(a.tokens != b.tokens, "Split children sampled the same continuation");

  Branch clone_a = take(runtime.fork(start, kClone), "clone a");
  Branch clone_b = take(runtime.fork(start, kClone), "clone b");
  const SampleResult ca = take(runtime.sample_and_advance(clone_a, config), "ca");
  const SampleResult cb = take(runtime.sample_and_advance(clone_b, config), "cb");
  require(ca.tokens == cb.tokens, "Clone children differ");
  require_same(ca.logits, cb.logits, "Clone children");
  require(same_view(view_of(runtime, clone_a, "ca"), view_of(runtime, clone_b, "cb")),
          "Clone children views differ");

  // KEEP in the middle, then a Clone fork of the kept snapshot, continues
  // exactly like the uninterrupted generation.
  SamplingConfig half = config;
  half.max_tokens = 5;
  Branch part = take(runtime.fork(start, kClone), "part");
  const SampleResult first = take(runtime.sample_and_advance(part, half), "first");
  const Snapshot kept = keep(runtime, part);
  Branch resumed = take(runtime.fork(kept, kClone), "resumed");
  half.max_tokens = 7;
  const SampleResult second = take(runtime.sample_and_advance(resumed, half), "second");
  require(concat({first.tokens, second.tokens}) == ca.tokens,
          "KEEP and Clone fork changed the continuation");
  require_same(second.logits, ca.logits, "resumed generation");
  require(same_view(view_of(runtime, resumed, "resumed"),
                    view_of(runtime, clone_a, "ca")),
          "resumed generation view");
}

// min-p on this backend. Each token is generated by its own call, so the
// logits the kernel chooses from are the branch's stored boundary logits,
// which advance(branch, {}) returns exactly in both cache modes: every chosen
// token must be the kernel's choice on them with the branch's next draw, and
// min-p must remove at least one token that the other filters kept somewhere
// (otherwise the check proves nothing). In the per-sequence cache one
// multi-token call must also equal the public one-token loop bit for bit.
void test_generation_min_p() {
  const Tokens prefix = make_tokens(241, 12);
  constexpr std::uint32_t kTokens = 12;
  Runtime runtime = make_runtime(6);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  std::vector<SamplingConfig> configs;
  for (const auto& [temperature, top_k, top_p, min_p] :
       std::vector<std::tuple<double, std::uint32_t, double, double>>{
           {1.0, 0, 1.0, 0.05}, {0.1, 0, 1.0, 0.2}, {0.05, 20, 0.9, 0.1},
           {0.1, 0, 0.95, 0.5}, {2.0, 50, 1.0, 1.0}}) {
    SamplingConfig config = sampling(temperature, top_k, top_p, kTokens);
    config.min_p = min_p;
    configs.push_back(config);
  }
  std::size_t steps = 0;
  std::size_t steps_filtered = 0;
  std::size_t tokens_removed = 0;
  std::size_t choices_changed = 0;
  // Steps where min-p removed a token, per configuration.
  std::vector<std::size_t> filtered(configs.size(), 0);
  for (std::size_t index = 0; index < configs.size(); ++index) {
    const SamplingConfig& config = configs[index];
    const std::string context = "min-p config " + std::to_string(index);
    SamplingConfig one = config;
    one.max_tokens = 1;
    SamplingConfig without = one;
    without.min_p = 0.0;
    Branch branch = take(runtime.fork(start, kClone), context + ": fork");
    const SamplingStream first_stream = view_of(runtime, branch, context).sampling;
    Tokens chosen;
    for (std::uint32_t step = 0; step < kTokens; ++step) {
      const std::string where = context + " step " + std::to_string(step);
      const Logits logits = boundary(runtime, branch, where);
      const SamplingStream stream = view_of(runtime, branch, where).sampling;
      const std::uint64_t r = draw_value(stream);
      TokenId expected = 0;
      require(sample_token(logits, one, r, expected),
              where + ": kernel rejected the logits");
      const SampleResult result =
          take(runtime.sample_and_advance(branch, one), where);
      require(result.tokens == Tokens{expected},
              where + ": token is not the kernel's choice on the logits");
      chosen.push_back(expected);
      const branchforge_test::MinPEffect effect =
          branchforge_test::min_p_effect(logits, one, expected);
      require(effect.token_kept,
              where + ": chosen token is outside the min-p kept set");
      TokenId unfiltered = 0;
      require(sample_token(logits, without, r, unfiltered),
              where + ": kernel rejected the logits without min-p");
      ++steps;
      steps_filtered += effect.after_min_p < effect.before_min_p;
      filtered[index] += effect.after_min_p < effect.before_min_p;
      tokens_removed += effect.before_min_p - effect.after_min_p;
      choices_changed += unfiltered != expected;
    }
    require(view_of(runtime, branch, context).sampling.draws ==
                first_stream.draws + kTokens,
            context + ": one draw per sampled token");
    if (g_unified) {
      continue;  // a multi-token call need not reproduce the one-token calls
    }
    Branch whole = take(runtime.fork(start, kClone), context + ": whole");
    const SampleResult generated =
        take(runtime.sample_and_advance(whole, config), context + ": whole");
    require(generated.tokens == chosen,
            context + ": one call of N differs from N calls of 1");
    Branch oracle = take(runtime.fork(start, kClone), context + ": oracle");
    require_same_generation(runtime, generated, whole,
                            public_loop(runtime, oracle, first_stream, config),
                            oracle, context);
    require_same(generated.logits,
                 replay_last(one_token_schedule(prefix, generated.tokens)),
                 context + ": fresh one-token replay");
  }
  std::cout << "min-p (" << (g_unified ? "unified" : "per-sequence")
            << " cache): " << steps << " choices, min-p removed tokens in "
            << steps_filtered << " (" << tokens_removed
            << " tokens in all), changed the choice in " << choices_changed
            << "; per configuration:";
  bool filtered_below_one = false;
  for (std::size_t index = 0; index < configs.size(); ++index) {
    std::cout << ' ' << filtered[index] << '/' << kTokens;
    filtered_below_one |= configs[index].min_p < 1.0 && filtered[index] > 0;
  }
  std::cout << '\n';
  // min_p 1 removes every token below the maximum weight; a smaller value
  // must also have removed a token somewhere.
  require(steps_filtered > 0 && filtered_below_one,
          "control: min-p below 1 never removed a token");
}

void test_generation_atomicity() {
  const Tokens prefix = make_tokens(231, 12);
  constexpr std::uint32_t kTokens = 8;
  constexpr std::uint32_t kMaxStates = 4;
  const SamplingConfig generation = sampling(1.0, 0, 1.0, kTokens);
  auto hooks = std::make_shared<TestHooks>();
  auto adapter_hooks = std::make_shared<LlamaCppTestHooks>();
  Runtime runtime = take(branchforge::detail::create_llama_cpp_runtime_with_hooks(
                             config(kMaxStates), hooks, adapter_hooks),
                         "runtime with hooks");
  const Snapshot start = prefix_snapshot(runtime, prefix);
  // The root is released: start and the branches below own every slot.

  Branch reference = take(runtime.fork(start, kClone), "reference");
  const SampleResult expected =
      take(runtime.sample_and_advance(reference, generation), "reference");
  const StateView expected_view = view_of(runtime, reference, "reference");
  take(runtime.discard_or_keep(reference, BranchDecision::Discard), "discard");

  Branch branch = take(runtime.fork(start, kClone), "branch");
  const StateView before = view_of(runtime, branch, "branch");
  const Logits at_start = boundary(runtime, branch, "branch");
  const MemoryStats stats_before = runtime.memory_stats();
  const auto unchanged = [&](const std::string& context) {
    require(same_view(view_of(runtime, branch, context), before),
            context + ": branch view or stream changed");
    require_same(boundary(runtime, branch, context), at_start,
                 context + ": boundary logits changed");
    require(same_stats(runtime.memory_stats(), stats_before),
            context + ": memory_stats changed");
    require(take(runtime.inspect(start), context + ": inspect start")
                    .attention_tokens == prefix,
            context + ": snapshot changed");
  };
  for (std::uint32_t k = 1; k <= kTokens; ++k) {
    const std::string context = "injected failure after " + std::to_string(k);
    hooks->fail_next_advance_after_tokens(k);
    require_error(runtime.sample_and_advance(branch, generation),
                  ErrorCode::ResourceExhausted, context);
    unchanged(context);
  }
  for (std::uint32_t k = 1; k <= kTokens; ++k) {
    const std::string context = "chooser Fail at call " + std::to_string(k);
    adapter_hooks->fail_generation_at_choice.store(k);
    require_error(runtime.sample_and_advance(branch, generation),
                  ErrorCode::InternalFailure, context);
    require(adapter_hooks->fail_generation_at_choice.load() == 0,
            context + ": the failure was not reached");
    unchanged(context);
  }

  // Every scratch sequence was released: with all slots taken and every
  // state owning a sequence of its own, advances and generations still find
  // the one reserved scratch sequence.
  Branch second = take(runtime.fork(start), "second");
  Branch third = take(runtime.fork(start), "third");
  require_error(runtime.fork(start), ErrorCode::ResourceExhausted,
                "slot count after failures");
  advance(runtime, second, Tokens{5}, "second");
  advance(runtime, third, Tokens{6}, "third");
  const SampleResult retried =
      take(runtime.sample_and_advance(branch, generation), "retry");
  if (!g_unified) {
    require(retried.tokens == expected.tokens, "retry sampled other tokens");
    require_same(retried.logits, expected.logits, "retry");
    require(same_view(view_of(runtime, branch, "retry"), expected_view),
            "retry view");
  } else {
    require(retried.tokens.size() == kTokens, "retry after failures");
  }
  take(runtime.sample_and_advance(second, generation), "second generation");
  take(runtime.sample_and_advance(third, generation), "third generation");
  advance(runtime, branch, Tokens{7}, "advance after retry");
}

// Unified cache: 256 cells shared by all states. A generation that runs out
// of cells midway fails with the branch unchanged and succeeds once cells
// are free again.
void test_generation_cache_exhaustion() {
  if (!g_unified) {
    return;
  }
  constexpr std::uint32_t kMaxStates = 4;
  Runtime runtime = make_runtime(kMaxStates, 256);
  Snapshot root = take(runtime.root_snapshot(), "root");
  Branch filler = branch_with(runtime, root, {make_tokens(241, 200)});
  Branch branch = branch_with(runtime, root, {make_tokens(242, 20)});
  const StateView before = view_of(runtime, branch, "cache full");
  const Logits at_start = boundary(runtime, branch, "cache full");
  const MemoryStats stats_before = runtime.memory_stats();
  // More failures than the engine has sequences: each must release its
  // scratch sequence.
  for (std::uint32_t repeat = 0; repeat < kMaxStates + 4; ++repeat) {
    const std::string context =
        "generation with the cache full, attempt " + std::to_string(repeat);
    require_error(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 100)),
                  ErrorCode::ResourceExhausted, context);
    require(same_view(view_of(runtime, branch, context), before),
            context + ": changed the branch");
    require_same(boundary(runtime, branch, context), at_start,
                 context + ": changed the logits");
    require(same_stats(runtime.memory_stats(), stats_before),
            context + ": changed memory_stats");
  }
  // The cells of the failed generation were released: a 30-token one fits.
  const SampleResult small =
      take(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 30)),
           "generation that fits");
  require_history(runtime, branch,
                  concat({make_tokens(242, 20), small.tokens}), "after fit");
  take(runtime.discard_or_keep(filler, BranchDecision::Discard), "discard filler");
  const SampleResult big =
      take(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 100)),
           "generation after cells were freed");
  require(big.tokens.size() == 100 && big.position == 150,
          "generation after cells were freed");
  branch = Branch{};
  root.reset();
  require_all_sequences_free(runtime, kMaxStates, "after cache-full generations");
}

// Every way a generation can end, repeated more often than the engine has
// sequences (max_states + 1): a scratch sequence that is not released, or a
// replaced sequence that is not unreferenced, runs the engine out of ids.
void test_generation_releases_scratch_sequences() {
  constexpr std::uint32_t kMaxStates = 3;
  constexpr std::uint32_t kRepeats = 2 * (kMaxStates + 1) + 1;
  auto hooks = std::make_shared<TestHooks>();
  auto adapter_hooks = std::make_shared<LlamaCppTestHooks>();
  Runtime runtime = take(branchforge::detail::create_llama_cpp_runtime_with_hooks(
                             config(kMaxStates), hooks, adapter_hooks),
                         "runtime with hooks");
  {
    const Snapshot start = prefix_snapshot(runtime, make_tokens(261, 12));
    Branch branch = take(runtime.fork(start, kClone), "branch");
    const TokenId greedy =
        [&] {
          Branch probe = take(runtime.fork(start, kClone), "probe");
          return take(runtime.sample_and_advance(probe, sampling(0.0, 0, 1.0, 1)),
                      "probe")
              .tokens.at(0);
        }();
    const StateView before = view_of(runtime, branch, "branch");
    const Logits at_start = boundary(runtime, branch, "branch");
    const MemoryStats stats_before = runtime.memory_stats();
    const auto unchanged = [&](const std::string& context, std::uint64_t draws) {
      const StateView view = view_of(runtime, branch, context);
      require(same_model_view(view, before), context + ": branch moved");
      require(view.sampling.draws == before.sampling.draws + draws,
              context + ": unexpected draw count");
      require_same(boundary(runtime, branch, context), at_start,
                   context + ": boundary logits changed");
      require(same_stats(runtime.memory_stats(), stats_before),
              context + ": memory_stats changed");
    };

    // A stop at the first choice. Greedy choices do not depend on the
    // stream, so every call stops on the same token.
    std::uint64_t draws = 0;
    for (std::uint32_t repeat = 0; repeat < kRepeats; ++repeat) {
      const std::string context = "stop at first choice " + std::to_string(repeat);
      const SampleResult stopped = take(
          runtime.sample_and_advance(branch, sampling(0.0, 0, 1.0, 4, {greedy})),
          context);
      require(stopped.tokens.empty() && stopped.stop_token == greedy,
              context + ": expected the stop token first");
      unchanged(context, ++draws);
    }
    // max_tokens 0.
    for (std::uint32_t repeat = 0; repeat < kRepeats; ++repeat) {
      const std::string context = "max_tokens 0, " + std::to_string(repeat);
      take(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 0)), context);
      unchanged(context, draws);
    }
    // Chooser Fail before and after the first feed, an injected checkpoint
    // failure, and a cancelled checkpoint.
    for (std::uint32_t repeat = 0; repeat < kRepeats; ++repeat) {
      const std::string suffix = " " + std::to_string(repeat);
      adapter_hooks->fail_generation_at_choice.store(1 + repeat % 2);
      require_error(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 3)),
                    ErrorCode::InternalFailure, "chooser Fail" + suffix);
      require(adapter_hooks->fail_generation_at_choice.load() == 0,
              "chooser Fail" + suffix + ": not reached");
      unchanged("chooser Fail" + suffix, draws);
      hooks->fail_next_advance_after_tokens(1 + repeat % 2);
      require_error(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 3)),
                    ErrorCode::ResourceExhausted, "injected failure" + suffix);
      unchanged("injected failure" + suffix, draws);
      adapter_hooks->cancel_generation_after_tokens.store(1 + repeat % 2);
      require_error(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 3)),
                    ErrorCode::Cancelled, "cancelled" + suffix);
      require(adapter_hooks->cancel_generation_after_tokens.load() == 0,
              "cancelled" + suffix + ": not reached");
      unchanged("cancelled" + suffix, draws);
    }

    // Successful generations, each replacing the branch's sequence, while a
    // sibling keeps the snapshot's sequence shared. A replaced sequence that
    // stays referenced keeps engine state alive and its id taken.
    Branch sibling = take(runtime.fork(start), "sibling");
    std::uint64_t position = before.position;
    for (std::uint32_t repeat = 0; repeat < kRepeats; ++repeat) {
      const std::string context = "generation " + std::to_string(repeat);
      position = take(runtime.sample_and_advance(branch, sampling(1.0, 0, 1.0, 2)),
                      context)
                     .position;
      require(position == before.position + 2 * (repeat + 1),
              context + ": position");
    }
    require(same_model_view(view_of(runtime, sibling, "sibling"),
                            take(runtime.inspect(start), "start")),
            "sibling moved");
  }
  require_all_sequences_free(runtime, kMaxStates, "after repeated generations");
}

// max_tokens 0 does not use the engine: it completes while another branch's
// advance holds the engine lock.
void test_generation_of_zero_tokens_skips_the_engine() {
  const Tokens prefix = make_tokens(271, 10);
  const Tokens big = make_tokens(272, 600);
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, 4);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch busy = branch_with(runtime, root, {prefix});
  Branch idle = branch_with(runtime, root, {prefix});
  const Logits at_idle = boundary(runtime, idle, "idle");
  hooks->pause_next_async_after_tokens(512);
  Operation operation = take(runtime.advance_async(busy, big), "paused advance");
  hooks->wait_until_async_paused();
  auto zero = std::async(std::launch::async, [&] {
    return runtime.sample_and_advance(idle, sampling(1.0, 0, 1.0, 0));
  });
  const bool finished =
      zero.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
  hooks->resume_async();
  const auto result = zero.get();
  take(operation.wait(), "paused advance");
  require(finished, "max_tokens 0 waited for the engine");
  const SampleResult value = take(result, "max_tokens 0");
  require(value.position == prefix.size() && value.tokens.empty(),
          "max_tokens 0 moved the branch");
  require_same(value.logits, at_idle, "max_tokens 0 logits");
}

void test_generation_siblings_and_decisions() {
  const Tokens prefix = make_tokens(251, 12);
  const Tokens x = make_tokens(252, 3);
  const SamplingConfig config = sampling(0.8, 20, 0.9, 10);
  Runtime runtime = make_runtime(6);
  const auto baseline = runtime.memory_stats().engine_state_bytes;
  {
    const Snapshot start = prefix_snapshot(runtime, prefix);
    const StateView start_view = take(runtime.inspect(start), "start");
    Branch generating = take(runtime.fork(start), "generating");
    Branch sibling = take(runtime.fork(start), "sibling");
    const StateView sibling_view = view_of(runtime, sibling, "sibling");
    const Logits sibling_logits = boundary(runtime, sibling, "sibling");
    const SampleResult generated =
        take(runtime.sample_and_advance(generating, config), "generate");
    require(same_view(view_of(runtime, sibling, "sibling"), sibling_view),
            "generation changed a sibling");
    require_same(boundary(runtime, sibling, "sibling"), sibling_logits,
                 "generation changed a sibling's logits");
    require(same_view(take(runtime.inspect(start), "start"), start_view),
            "generation changed its snapshot");
    const Logits sibling_next = advance(runtime, sibling, x, "sibling advance");
    if (!g_unified) {
      require_same(sibling_next, replay({prefix, x})[1], "sibling after generation");
    }

    // KEEP after a generation keeps its boundary, stream and logits.
    const StateView generated_view = view_of(runtime, generating, "generated");
    const Snapshot kept = keep(runtime, generating);
    require(same_view(take(runtime.inspect(kept), "kept"), generated_view),
            "KEEP after generation changed the view");
    Branch child = take(runtime.fork(kept, kClone), "child of kept");
    require(same_view(view_of(runtime, child, "child"), generated_view),
            "Clone fork of the kept generation");
    require_same(boundary(runtime, child, "child"), generated.logits,
                 "kept generation logits");
    const Logits child_next = advance(runtime, child, x, "child advance");
    if (!g_unified) {
      Schedule schedule = one_token_schedule(prefix, generated.tokens);
      schedule.push_back(x);
      require_same(child_next, replay_last(schedule), "advance after kept generation");
    }

    // DISCARD after a generation releases its engine state.
    const auto before_fork = runtime.memory_stats().engine_state_bytes;
    Branch discarded = take(runtime.fork(start), "discarded");
    take(runtime.sample_and_advance(discarded, config), "generate to discard");
    require(runtime.memory_stats().engine_state_bytes > before_fork,
            "a generation must hold engine state");
    take(runtime.discard_or_keep(discarded, BranchDecision::Discard), "discard");
    require(runtime.memory_stats().engine_state_bytes == before_fork,
            "DISCARD after generation must release its engine state");
  }
  require(runtime.memory_stats().engine_state_bytes == baseline,
          "engine state not released after generations");
}

// Every state slot is in use and every state owns its own sequence; four
// threads interleave generations and advances on their own branches. In the
// per-sequence cache each branch then equals the same calls replayed through
// the public one-token loop in a fresh runtime.
void test_concurrent_generations() {
  constexpr std::size_t kThreads = 4;
  constexpr std::size_t kSteps = 8;
  const SamplingConfig config = sampling(1.0, 0, 1.0, 3);
  const auto seed_of = [](std::size_t index) {
    return ForkOptions{StreamMode::Seed, 500 + index};
  };
  // The root (which holds no sequence) and the four branches fill every slot.
  Runtime runtime = make_runtime(kThreads + 1);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  std::vector<Branch> branches;
  for (std::size_t index = 0; index < kThreads; ++index) {
    branches.push_back(take(runtime.fork(root, seed_of(index)), "fork"));
  }
  require_error(runtime.fork(root), ErrorCode::ResourceExhausted,
                "all slots in use");
  std::vector<Tokens> histories(kThreads);
  std::vector<Logits> last(kThreads);
  std::vector<std::string> failures(kThreads);
  std::vector<std::thread> threads;
  for (std::size_t index = 0; index < kThreads; ++index) {
    threads.emplace_back([&, index] {
      const Tokens fed = make_tokens(600 + index, kSteps + 1);
      auto first = runtime.advance(branches[index], Tokens{fed[0]});
      if (!first) {
        failures[index] = first.error().message;
        return;
      }
      histories[index].push_back(fed[0]);
      for (std::size_t step = 1; step <= kSteps; ++step) {
        auto generated = runtime.sample_and_advance(branches[index], config);
        if (!generated) {
          failures[index] = generated.error().message;
          return;
        }
        histories[index].insert(histories[index].end(),
                                generated.value().tokens.begin(),
                                generated.value().tokens.end());
        auto advanced = runtime.advance(branches[index], Tokens{fed[step]});
        if (!advanced) {
          failures[index] = advanced.error().message;
          return;
        }
        histories[index].push_back(fed[step]);
        last[index] = std::move(advanced.value().logits);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (std::size_t index = 0; index < kThreads; ++index) {
    require(failures[index].empty(),
            "concurrent generation failed: " + failures[index]);
    require_history(runtime, branches[index], histories[index],
                    "concurrent generation");
  }
  if (g_unified) {
    return;
  }
  Runtime fresh = make_runtime(2);
  for (std::size_t index = 0; index < kThreads; ++index) {
    const Snapshot fresh_root = take(fresh.root_snapshot(), "fresh root");
    Branch branch = take(fresh.fork(fresh_root, seed_of(index)), "fresh fork");
    SamplingStream stream = view_of(fresh, branch, "fresh").sampling;
    const Tokens fed = make_tokens(600 + index, kSteps + 1);
    advance(fresh, branch, Tokens{fed[0]}, "fresh first");
    Logits logits;
    for (std::size_t step = 1; step <= kSteps; ++step) {
      stream = public_loop(fresh, branch, stream, config).stream;
      logits = advance(fresh, branch, Tokens{fed[step]}, "fresh advance");
    }
    require_history(fresh, branch, histories[index], "concurrent oracle history");
    require_same(last[index], logits, "concurrent generation");
    require(same_stream(view_of(runtime, branches[index], "concurrent").sampling,
                        stream),
            "concurrent generation stream");
  }
}

}  // namespace

// Every state slot is in use and every state owns its own engine sequence
// (four advancing branches and one kept snapshot), so only the reserved
// scratch sequence is free. Concurrent advances on different branches must
// each find it free again: none may fail.
void test_concurrent_advances_with_all_slots_in_use() {
  constexpr std::size_t kThreads = 4;
  constexpr std::size_t kSteps = 40;
  Runtime runtime = make_runtime(kThreads + 1);
  std::vector<Branch> branches;
  std::vector<Schedule> schedules(kThreads);
  Snapshot kept;
  {
    Snapshot root = take(runtime.root_snapshot(), "root");
    for (std::size_t index = 0; index < kThreads; ++index) {
      branches.push_back(take(runtime.fork(root), "fork"));
    }
  }
  // Branch 0 becomes a kept snapshot with its own sequence, then continues
  // from a fork of it.
  schedules[0].push_back(Tokens{5});
  advance(runtime, branches[0], schedules[0][0], "first token");
  kept = keep(runtime, branches[0]);
  branches[0] = take(runtime.fork(kept), "fork of kept");
  require_error(runtime.root_snapshot(), ErrorCode::ResourceExhausted,
                "all slots in use");
  for (std::size_t index = 0; index < kThreads; ++index) {
    for (const TokenId token : make_tokens(300 + index, kSteps)) {
      schedules[index].push_back(Tokens{token});
    }
  }
  const std::size_t first_concurrent_call = 1;
  std::vector<std::string> failures(kThreads);
  std::vector<Logits> last(kThreads);
  std::vector<std::thread> threads;
  for (std::size_t index = 0; index < kThreads; ++index) {
    threads.emplace_back([&, index] {
      for (std::size_t step = index == 0 ? first_concurrent_call : 0;
           step < schedules[index].size(); ++step) {
        auto result = runtime.advance(branches[index], schedules[index][step]);
        if (!result) {
          failures[index] = result.error().message;
          return;
        }
        last[index] = std::move(result.value().logits);
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (std::size_t index = 0; index < kThreads; ++index) {
    require(failures[index].empty(),
            "concurrent advance failed: " + failures[index]);
    require_history(runtime, branches[index], concat(schedules[index]),
                    "concurrent branch");
    if (!g_unified) {
      require_same(last[index], replay_last(schedules[index]),
                   "concurrent branch");
    }
  }
}

// The largest accepted max_states for `context` (context - 1) works: every
// slot can be filled, every branch advances and generates, and KEEP and
// DISCARD recycle slots, with logits equal to a straight-line replay.
void test_largest_accepted_configuration(std::uint32_t context) {
  const std::uint32_t states = context - 1;
  const std::string where = "largest configuration (context_tokens " +
                            std::to_string(context) + ", max_states " +
                            std::to_string(states) + ")";
  Runtime runtime = make_runtime(states, context);
  const auto baseline = runtime.memory_stats().engine_state_bytes;
  {
    Snapshot root = take(runtime.root_snapshot(), where + ": root");
    std::vector<Branch> branches;
    for (std::uint32_t index = 1; index < states; ++index) {
      branches.push_back(take(runtime.fork(root), where + ": fork"));
    }
    require_error(runtime.fork(root), ErrorCode::ResourceExhausted,
                  where + ": every slot must be in use");

    // One token per branch, so even the unified cache (context_tokens cells
    // rounded up to 256) holds them all.
    const auto token_of = [](std::size_t index) {
      return static_cast<TokenId>(4 + index % 8);
    };
    for (std::size_t index = 0; index < branches.size(); ++index) {
      const Tokens tokens{token_of(index)};
      require_same(advance(runtime, branches[index], tokens, where + ": advance"),
                   replay({tokens}, context)[0], where + ": advance");
    }

    const SampleResult generated =
        take(runtime.sample_and_advance(branches[0], sampling(0.0, 0, 1.0, 1)),
             where + ": generation");
    require(generated.tokens.size() == 1 && generated.position == 2,
            where + ": generation must feed one token");
    const Schedule generated_schedule{Tokens{token_of(0)}, generated.tokens};
    require_same(generated.logits, replay(generated_schedule, context)[1],
                 where + ": generation");
    require_history(runtime, branches[0], concat(generated_schedule),
                    where + ": after generation");

    Snapshot kept = keep(runtime, branches[0]);
    require_error(runtime.fork(kept), ErrorCode::ResourceExhausted,
                  where + ": KEEP takes no new slot");
    take(runtime.discard_or_keep(branches[1], BranchDecision::Discard),
         where + ": discard");
    Branch reused = take(runtime.fork(kept), where + ": fork after discard");
    Schedule reused_schedule = generated_schedule;
    reused_schedule.push_back(Tokens{9});
    const Logits logits = advance(runtime, reused, Tokens{9}, where + ": reused");
    require_history(runtime, reused, concat(reused_schedule), where + ": reused");
    if (!g_unified) {
      // In the unified cache the new token can land in the cell the
      // discarded branch freed, out of position order; see the file comment.
      require_same(logits, replay(reused_schedule, context)[2],
                   where + ": reused slot");
    }
    root.reset();
  }
  require(runtime.memory_stats().engine_state_bytes == baseline,
          where + ": engine state must return to its baseline");
}

// --- Asynchronous generation (sample_and_advance_async). -------------------
//
// As for synchronous generations, results are compared bit for bit with the
// synchronous call only in the per-sequence cache; in the unified cache only
// structure and atomicity are checked. Atomicity (view, stream, boundary
// logits, memory_stats, scratch sequences) is checked exactly in both.

// Ends the process, naming the step, if a test stops making progress: a
// missing pause point makes wait_until_async_paused() block forever.
class StallGuard {
 public:
  StallGuard() : thread_([this] { watch(); }) {}
  StallGuard(const StallGuard&) = delete;
  StallGuard& operator=(const StallGuard&) = delete;
  ~StallGuard() {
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
    last_ = std::chrono::steady_clock::now();
  }

 private:
  static constexpr std::chrono::seconds kLimit{120};

  void watch() {
    std::unique_lock lock(mutex_);
    while (!stop_) {
      condition_.wait_for(lock, std::chrono::milliseconds(200));
      if (!stop_ && std::chrono::steady_clock::now() - last_ > kLimit) {
        std::cerr << "branchforge_llama_cpp_tests ("
                  << (g_unified ? "unified cache" : "per-sequence cache")
                  << "): no progress for " << kLimit.count()
                  << " s; stalled at: " << name_ << std::endl;
        std::_Exit(1);
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
  std::string name_ = "start";
  bool stop_ = false;
  std::thread thread_;
};

bool same_sample(const SampleResult& a, const SampleResult& b) {
  return a.position == b.position && a.tokens == b.tokens &&
         a.stop_token == b.stop_token && a.logits.size() == b.logits.size() &&
         (a.logits.empty() || same_bits(a.logits, b.logits));
}

// `generated` from `branch` equals the synchronous `expected` from a branch
// with the same start and stream: exactly in the per-sequence cache, by
// structure in the unified cache.
void require_generation_like(const Runtime& runtime,
                             const SampleResult& generated,
                             const Branch& branch,
                             const SampleResult& expected,
                             const StateView& expected_view,
                             const Tokens& prefix,
                             const StateView& start_view,
                             const std::string& context) {
  if (!g_unified) {
    require(same_sample(generated, expected),
            context + ": not bit-identical to the synchronous generation");
    require(same_view(view_of(runtime, branch, context), expected_view),
            context + ": view or stream differs from the synchronous generation");
    return;
  }
  const StateView view = view_of(runtime, branch, context);
  require(generated.position == prefix.size() + generated.tokens.size(),
          context + ": position");
  require(view.attention_tokens == concat({prefix, generated.tokens}),
          context + ": history");
  require(view.sampling.draws == start_view.sampling.draws +
                                     generated.tokens.size() +
                                     (generated.stop_token ? 1U : 0U),
          context + ": draws");
  require(generated.logits.size() == g_vocabulary, context + ": logits");
}

// Generation settings for the asynchronous tests: greedy, plain and
// filtered sampling, and a stop token that the plain generation of `start`
// samples in the middle (per-sequence cache only, where a rerun reproduces
// it).
std::vector<SamplingConfig> async_generation_configs(const Runtime& runtime,
                                                     const Snapshot& start,
                                                     std::uint32_t max_tokens) {
  std::vector<SamplingConfig> configs{sampling(0.0, 0, 1.0, max_tokens),
                                      sampling(1.0, 0, 1.0, max_tokens),
                                      sampling(0.8, 20, 0.9, max_tokens)};
  if (!g_unified) {
    Branch probe = take(runtime.fork(start, kClone), "stop probe");
    const Tokens run = take(runtime.sample_and_advance(probe, configs[1]),
                            "stop probe").tokens;
    for (std::size_t at = run.size() / 2; at > 0; --at) {
      if (std::find(run.begin(), run.begin() + static_cast<std::ptrdiff_t>(at),
                    run[at]) == run.begin() + static_cast<std::ptrdiff_t>(at)) {
        configs.push_back(sampling(1.0, 0, 1.0, max_tokens, Tokens{run[at]}));
        break;
      }
    }
  }
  return configs;
}

void test_async_generation_matches_sync() {
  StallGuard guard;
  const Tokens prefix = make_tokens(311, 12);
  constexpr std::uint32_t kTokens = 10;
  Runtime runtime = make_runtime(6);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  for (const SamplingConfig& generation :
       async_generation_configs(runtime, start, kTokens)) {
    const std::string context =
        "async generation, temperature " + std::to_string(generation.temperature) +
        ", stop tokens " + std::to_string(generation.stop_tokens.size());
    guard.step(context);
    Branch oracle = take(runtime.fork(start, kClone), context + ": oracle");
    const StateView start_view = view_of(runtime, oracle, context);
    const SampleResult expected =
        take(runtime.sample_and_advance(oracle, generation), context + ": sync");
    const StateView expected_view = view_of(runtime, oracle, context);
    take(runtime.discard_or_keep(oracle, BranchDecision::Discard), context);

    Branch branch = take(runtime.fork(start, kClone), context + ": fork");
    branchforge::SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, generation), context);
    const SampleResult generated = take(operation.wait(), context + ": wait");
    require(operation.status() == branchforge::OperationStatus::Succeeded,
            context + ": status");
    require_generation_like(runtime, generated, branch, expected, expected_view,
                            prefix, start_view, context);
    if (!generation.stop_tokens.empty()) {
      require(generated.stop_token == generation.stop_tokens.front(),
              context + ": the stop token was not reached");
    }
    require_same(boundary(runtime, branch, context), generated.logits,
                 context + ": boundary logits");
  }
}

// Cancellation before start, after each fed token, and after the commit.
// A cancelled generation leaves the branch, its stream, its logits,
// memory_stats and the engine's sequences as they were, and a retry
// reproduces the uninterrupted generation.
void test_async_generation_cancel() {
  StallGuard guard;
  const Tokens prefix = make_tokens(321, 12);
  constexpr std::uint32_t kTokens = 6;
  constexpr std::uint32_t kMaxStates = 4;
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, kMaxStates);
  {
    const Snapshot start = prefix_snapshot(runtime, prefix);
    std::vector<SamplingConfig> configs =
        async_generation_configs(runtime, start, kTokens);
    configs.erase(configs.begin() + 2);
    for (const SamplingConfig& generation : configs) {
      Branch oracle = take(runtime.fork(start, kClone), "oracle");
      const StateView start_view = view_of(runtime, oracle, "oracle");
      const SampleResult expected =
          take(runtime.sample_and_advance(oracle, generation), "oracle");
      const StateView expected_view = view_of(runtime, oracle, "oracle");
      take(runtime.discard_or_keep(oracle, BranchDecision::Discard), "oracle");
      const std::size_t fed = expected.tokens.size();

      enum class Point { BeforeStart, AfterTokens, AfterCommit };
      std::vector<std::pair<Point, std::size_t>> cases{{Point::BeforeStart, 0}};
      for (std::size_t count = 1; count <= fed; ++count) {
        cases.emplace_back(Point::AfterTokens, count);
      }
      cases.emplace_back(Point::AfterCommit, 0);
      for (const auto& [point, count] : cases) {
        const std::string context =
            "async generation cancel " +
            (point == Point::BeforeStart
                 ? std::string("before start")
                 : point == Point::AfterCommit
                       ? std::string("after commit")
                       : "after " + std::to_string(count) + " of " +
                             std::to_string(fed) + " tokens") +
            ", temperature " + std::to_string(generation.temperature) +
            ", stop tokens " + std::to_string(generation.stop_tokens.size());
        guard.step(context);
        Branch branch = take(runtime.fork(start, kClone), context + ": fork");
        const StateView before = view_of(runtime, branch, context);
        const Logits at_start = boundary(runtime, branch, context);
        const MemoryStats stats_before = runtime.memory_stats();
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
        branchforge::SampleOperation operation =
            take(runtime.sample_and_advance_async(branch, generation), context);
        hooks->wait_until_async_paused();
        require(operation.status() == branchforge::OperationStatus::Running,
                context + ": status while paused");
        require_busy(runtime, branch, context);
        require_error(runtime.sample_and_advance(branch, generation),
                      ErrorCode::Busy, context + ": sample_and_advance");
        require_error(runtime.sample_and_advance_async(branch, generation),
                      ErrorCode::Busy, context + ": sample_and_advance_async");
        operation.cancel();
        const auto result = operation.wait();
        operation.cancel();
        if (point == Point::AfterCommit) {
          require(result.has_value(),
                  context + ": a cancel after the commit must be ignored");
          require(operation.status() == branchforge::OperationStatus::Succeeded,
                  context + ": status");
          require_generation_like(runtime, result.value(), branch, expected,
                                  expected_view, prefix, start_view, context);
          continue;
        }
        require_error(result, ErrorCode::Cancelled, context);
        require(operation.status() == branchforge::OperationStatus::Cancelled,
                context + ": status");
        require(same_view(view_of(runtime, branch, context), before),
                context + ": view or stream changed by a cancelled generation");
        require_same(boundary(runtime, branch, context), at_start,
                     context + ": boundary logits changed");
        require(same_stats(runtime.memory_stats(), stats_before),
                context + ": memory_stats (engine state bytes) changed");
        branchforge::SampleOperation retry =
            take(runtime.sample_and_advance_async(branch, generation),
                 context + ": retry");
        require_generation_like(runtime, take(retry.wait(), context + ": retry"),
                                branch, expected, expected_view, prefix,
                                start_view, context + ": retry");
      }
    }
  }
  guard.step("async generation cancel: sequences");
  // Every scratch sequence of the cancelled generations was released.
  require_all_sequences_free(runtime, kMaxStates,
                             "after cancelled asynchronous generations");
}

// While a generation is paused inside the engine it holds the engine lock:
// a fork waits until the generation ends.
void test_async_generation_holds_the_engine_lock() {
  StallGuard guard;
  guard.step("engine lock during a paused generation");
  const Tokens prefix = make_tokens(331, 10);
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, 4);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  Branch branch = take(runtime.fork(start, kClone), "fork");
  hooks->pause_next_async_after_tokens(2);
  branchforge::SampleOperation operation =
      take(runtime.sample_and_advance_async(branch, sampling(1.0, 0, 1.0, 4)),
           "submit");
  hooks->wait_until_async_paused();
  auto fork = std::async(std::launch::async, [&] { return runtime.fork(start); });
  require(fork.wait_for(std::chrono::milliseconds(300)) ==
              std::future_status::timeout,
          "a fork completed while a generation held the engine lock");
  operation.cancel();
  require_error(operation.wait(), ErrorCode::Cancelled, "cancelled generation");
  take(fork.get(), "fork after the generation ended");
}

// Destroying the Runtime cancels a generation paused inside the engine and
// the operations queued behind it; branch and snapshot handles outlive it.
void test_async_generation_runtime_destroyed() {
  StallGuard guard;
  const Tokens prefix = make_tokens(341, 10);
  for (const bool move_assign : {false, true}) {
    const std::string context = move_assign
                                    ? "runtime move-assigned during a generation"
                                    : "runtime destroyed during a generation";
    guard.step(context);
    auto hooks = std::make_shared<TestHooks>();
    std::optional<Runtime> runtime(make_hooked_runtime(hooks, 6));
    const Snapshot start = prefix_snapshot(*runtime, prefix);
    Branch running = take(runtime->fork(start, kClone), context);
    Branch queued = take(runtime->fork(start, kClone), context);
    Branch queued_advance = take(runtime->fork(start, kClone), context);
    hooks->pause_next_async_after_tokens(3);
    const SamplingConfig generation = sampling(1.0, 0, 1.0, 8);
    branchforge::SampleOperation first =
        take(runtime->sample_and_advance_async(running, generation), context);
    hooks->wait_until_async_paused();
    branchforge::SampleOperation second =
        take(runtime->sample_and_advance_async(queued, generation), context);
    Operation third =
        take(runtime->advance_async(queued_advance, Tokens{5, 6}), context);
    if (move_assign) {
      *runtime = make_runtime(2);
    } else {
      runtime.reset();
    }
    require(first.status() == branchforge::OperationStatus::Cancelled &&
                second.status() == branchforge::OperationStatus::Cancelled &&
                third.status() == branchforge::OperationStatus::Cancelled,
            context + ": operations not cancelled by the time it returned");
    require_error(first.wait(), ErrorCode::Cancelled, context + ": running");
    require_error(second.wait(), ErrorCode::Cancelled, context + ": queued");
    require_error(third.wait(), ErrorCode::Cancelled, context + ": advance");
  }
}

// --- Repetition penalties. -------------------------------------------------
//
// The expectation for every penalized choice is computed by the test, not by
// the runtime's generation code: the test keeps each branch's whole token
// history itself (the tokens it advanced and the tokens the branch returned),
// penalizes the logits the branch returned with tests/penalty_oracle.hpp,
// and asks the sampling kernel for the choice with the branch's next draw.
// On this backend the runtime reads the window from the backend's state view
// (Backend::view), so these checks cover that path. A multi-token call is
// compared as the generation tests above do: bit for bit with the
// independently penalized one-token loop in the per-sequence cache, by
// structure and first choice in the unified cache. Every one-token call is
// checked exactly in both cache modes, since its logits are the branch's
// stored boundary logits.

// Choices checked against the independent expectation in the current cache
// mode, and how many of them the penalties changed (the kernel's choice on
// the unpenalized logits with the same draw differs).
std::size_t g_penalty_choices = 0;
std::size_t g_penalty_changed = 0;

SamplingConfig penalized(double temperature,
                         std::uint32_t max_tokens,
                         double repeat,
                         double frequency,
                         double presence,
                         std::uint32_t last_n) {
  SamplingConfig result = sampling(temperature, 0, 1.0, max_tokens);
  result.repeat_penalty = repeat;
  result.frequency_penalty = frequency;
  result.presence_penalty = presence;
  result.penalty_last_n = last_n;
  return result;
}

// The kernel's choice on `logits` penalized over `history` by the test's
// own arithmetic. Counted in the totals above when `counted`.
TokenId expected_choice(const Logits& logits,
                        const Tokens& history,
                        const SamplingConfig& config,
                        std::uint64_t r,
                        bool counted,
                        const std::string& context) {
  const branchforge_test::PenalizedChoice choice =
      branchforge_test::penalized_choice(logits, history, config, r);
  require(choice.ok, context + ": kernel rejected the logits");
  if (counted) {
    ++g_penalty_choices;
    g_penalty_changed += choice.changed();
  }
  return choice.token;
}

// The greedy choice on unpenalized logits.
TokenId greedy_token(const Logits& logits) {
  TokenId token = 0;
  require(sample_token(logits, sampling(0.0, 0, 1.0, 1), 0, token),
          "kernel rejected the logits");
  return token;
}

// The public one-token loop with the penalties applied by the test: logits
// from advance(branch, {}), the expected choice over `history` (the branch's
// whole history, kept by the caller) with the next draw of `stream`, then
// advance(branch, {token}) unless it is a stop token.
LoopResult penalized_loop(const Runtime& runtime,
                          Branch& branch,
                          Tokens history,
                          SamplingStream stream,
                          const SamplingConfig& config) {
  LoopResult out;
  AdvanceResult current =
      take(runtime.advance(branch, Tokens{}), "penalized loop logits");
  for (std::uint32_t step = 0; step < config.max_tokens; ++step) {
    const std::uint64_t r = draw_value(stream);
    ++stream.draws;
    const TokenId token = expected_choice(current.logits, history, config, r,
                                          false, "penalized loop");
    if (std::find(config.stop_tokens.begin(), config.stop_tokens.end(),
                  token) != config.stop_tokens.end()) {
      out.result.stop_token = token;
      break;
    }
    out.result.tokens.push_back(token);
    history.push_back(token);
    current = take(runtime.advance(branch, Tokens{token}), "penalized loop advance");
  }
  out.result.position = current.position;
  out.result.logits = std::move(current.logits);
  out.stream = stream;
  return out;
}

// Generates `count` tokens on `branch` with one call per token and checks
// every choice against the expectation over `history`, which is extended
// with the chosen tokens. Returns the result of the last call.
SampleResult one_token_calls(const Runtime& runtime,
                             Branch& branch,
                             Tokens& history,
                             const SamplingConfig& config,
                             std::uint32_t count,
                             const std::string& context) {
  SamplingConfig one = config;
  one.max_tokens = 1;
  SampleResult last;
  for (std::uint32_t step = 0; step < count; ++step) {
    const std::string where = context + " step " + std::to_string(step);
    const Logits logits = boundary(runtime, branch, where);
    const std::uint64_t r = draw_value(view_of(runtime, branch, where).sampling);
    const TokenId expected = expected_choice(logits, history, one, r, true, where);
    last = take(runtime.sample_and_advance(branch, one), where);
    require(last.tokens == Tokens{expected},
            where + ": token " +
                (last.tokens.empty() ? std::string("(none)")
                                     : std::to_string(last.tokens[0])) +
                " is not the kernel's choice " + std::to_string(expected) +
                " on the independently penalized logits");
    history.push_back(expected);
  }
  return last;
}

// Penalized generations of 12 tokens from a 12-token prefix: every one-token
// call is the kernel's choice on independently penalized logits; one call of
// 12 tokens equals the 12 one-token calls and the independently penalized
// public loop (per-sequence cache). Covers greedy decoding, repeat_penalty
// below 1, negative frequency and presence penalties, top-k, top-p and
// min-p, and windows larger and smaller than the history (a window of 8, 4
// or 1 slides during the call). Ends with the control that the penalties
// changed choices on this model.
void test_penalties_match_independent_choices() {
  g_penalty_choices = 0;
  g_penalty_changed = 0;
  const Tokens prefix = make_tokens(401, 12);
  constexpr std::uint32_t kTokens = 12;
  Runtime runtime = make_runtime(6, 256);
  const Snapshot start = prefix_snapshot(runtime, prefix);
  std::vector<SamplingConfig> configs{
      penalized(0.0, kTokens, 1.3, 0.4, 0.3, 64),
      penalized(1.0, kTokens, 0.8, -0.2, -0.3, 16),
      penalized(0.8, kTokens, 1.5, 0.5, 0.5, 8),
      penalized(0.0, kTokens, 1.0, 0.0, 2.0, 4),
      penalized(1.2, kTokens, 2.0, 1.0, 0.0, 1)};
  configs[2].top_k = 20;
  configs[2].top_p = 0.9;
  configs[2].min_p = 0.05;
  configs[4].top_p = 0.95;
  std::vector<std::size_t> changed(configs.size(), 0);
  for (std::size_t index = 0; index < configs.size(); ++index) {
    const SamplingConfig& config = configs[index];
    const std::string context = "penalty config " + std::to_string(index);
    Branch branch = take(runtime.fork(start, kClone), context + ": fork");
    const SamplingStream first_stream = view_of(runtime, branch, context).sampling;
    const std::size_t changed_before = g_penalty_changed;
    Tokens history = prefix;
    const SampleResult last =
        one_token_calls(runtime, branch, history, config, kTokens, context);
    changed[index] = g_penalty_changed - changed_before;
    require_history(runtime, branch, history, context);
    require(view_of(runtime, branch, context).sampling.draws ==
                first_stream.draws + kTokens,
            context + ": one draw per sampled token");
    const Tokens chosen(history.begin() + static_cast<std::ptrdiff_t>(prefix.size()),
                        history.end());

    Branch whole = take(runtime.fork(start, kClone), context + ": whole");
    const SampleResult generated =
        take(runtime.sample_and_advance(whole, config), context + ": whole");
    if (g_unified) {
      // The first choice reads the stored logits; later ones need not
      // reproduce the one-token calls.
      require(generated.tokens.size() == kTokens &&
                  generated.tokens.front() == chosen.front(),
              context + ": one call of 12, first choice");
      require_history(runtime, whole, concat({prefix, generated.tokens}),
                      context + ": whole");
      continue;
    }
    require(generated.tokens == chosen,
            context + ": one call of 12 differs from 12 calls of 1");
    require_same(last.logits, generated.logits, context + ": 12 calls of 1");
    Branch oracle = take(runtime.fork(start, kClone), context + ": oracle");
    require_same_generation(
        runtime, generated, whole,
        penalized_loop(runtime, oracle, prefix, first_stream, config), oracle,
        context);
  }

  // Control: the penalties change the greedy generation as a whole, not
  // only single choices.
  if (!g_unified) {
    SamplingConfig plain = configs[0];
    plain.penalty_last_n = 0;
    Branch with = take(runtime.fork(start, kClone), "control with penalties");
    Branch without = take(runtime.fork(start, kClone), "control without");
    require(take(runtime.sample_and_advance(with, configs[0]), "with").tokens !=
                take(runtime.sample_and_advance(without, plain), "without").tokens,
            "control: the penalties did not change the greedy generation");
  }
  std::cout << "penalties (" << (g_unified ? "unified" : "per-sequence")
            << " cache): " << g_penalty_choices
            << " one-token choices checked, the penalties changed "
            << g_penalty_changed << "; per configuration:";
  for (const std::size_t count : changed) {
    std::cout << ' ' << count << '/' << kTokens;
  }
  std::cout << '\n';
  require(changed[0] > 0,
          "control: the penalties never changed a greedy choice");
  require(g_penalty_changed * 4 >= g_penalty_choices,
          "control: the penalties changed fewer than a quarter of the choices");
}

// The window, with greedy decoding and a presence penalty of 256, which
// rules out every token in the window. A prefix is extended with its own
// greedy choices until the greedy choice g is a token already in the
// history; its last occurrence is d tokens from the end. On a kept snapshot
// of that history (every token fed by advance):
// - a fork with penalty_last_n d must avoid g, and one with d - 1 must
//   choose g (only the last n tokens count), as must penalty_last_n 0 and a
//   configuration whose penalties are all neutral;
// - two siblings that each advance one different token: on the first
//   sibling's logits the two histories give different choices, and each
//   sibling gets the choice of its own history;
// - with presence +256 or -256 over the last n tokens, every token of one
//   16-token call is outside, or inside, the n tokens before it (n 3, where
//   the window slides during the call, and n 64; both cache modes);
// - generations with penalties that are off equal the unpenalized ones.
void test_penalty_window() {
  Runtime runtime = make_runtime(6, 256);
  Tokens history = make_tokens(411, 10);
  Snapshot kept;
  Logits logits;
  TokenId g = 0;
  {
    const Snapshot root = take(runtime.root_snapshot(), "window root");
    Branch trunk = take(runtime.fork(root), "window trunk");
    logits = advance(runtime, trunk, history, "window prefix");
    bool found = false;
    for (int step = 0; step < 30 && !found; ++step) {
      g = greedy_token(logits);
      found = std::find(history.begin(), history.end(), g) != history.end();
      if (!found) {
        history.push_back(g);
        logits = advance(runtime, trunk, Tokens{g}, "window greedy");
      }
    }
    require(found, "control: the greedy run never returned to a token of its history");
    kept = keep(runtime, trunk);
  }
  const auto last = std::find(history.rbegin(), history.rend(), g);
  const auto d = static_cast<std::uint32_t>(last - history.rbegin() + 1);
  std::cout << "penalty window (" << (g_unified ? "unified" : "per-sequence")
            << " cache): history of " << history.size()
            << " tokens, greedy token " << g << " last at distance " << d
            << " from the end\n";
  const auto ban = [](std::uint32_t n) {
    return penalized(0.0, 1, 1.0, 0.0, 256.0, n);
  };
  const auto one_choice = [&](const SamplingConfig& config, const std::string& context) {
    Branch child = take(runtime.fork(kept, kClone), context);
    const std::uint64_t r = draw_value(view_of(runtime, child, context).sampling);
    const TokenId expected =
        expected_choice(logits, history, config, r, true, context);
    const SampleResult result = take(runtime.sample_and_advance(child, config), context);
    require(result.tokens == Tokens{expected},
            context + ": not the choice over the snapshot's history");
    return expected;
  };
  require(one_choice(ban(d), "window of " + std::to_string(d)) != g,
          "window: the inherited history did not rule out the repeated token");
  require(one_choice(ban(d - 1), "window of " + std::to_string(d - 1)) == g,
          "window: a token outside the last n counted");
  require(one_choice(ban(0), "penalty_last_n 0") == g,
          "window: penalty_last_n 0 changed the choice");
  require(one_choice(penalized(0.0, 1, 1.0, 1e-12, -1e-12, 64), "neutral") == g,
          "window: neutral penalties changed the choice");

  // Siblings: A advances a (the first token not in the history), B advances
  // b, A's best token outside the window. On A's logits, A's history rules
  // out a and B's history rules out b.
  TokenId a = 4;
  while (std::find(history.begin(), history.end(), a) != history.end()) {
    ++a;
  }
  const SamplingConfig wide = ban(64);
  Branch sibling_a = take(runtime.fork(kept, kClone), "sibling a");
  const Logits logits_a = advance(runtime, sibling_a, Tokens{a}, "sibling a");
  const Tokens history_a = concat({history, Tokens{a}});
  const TokenId b = expected_choice(logits_a, history_a, wide, 0, false, "sibling a");
  require(b != a, "sibling a: its own token was not ruled out");
  const Tokens history_b = concat({history, Tokens{b}});
  require(expected_choice(logits_a, history_b, wide, 0, false, "sibling b on a") != b,
          "control: the two histories give the same choice on the same logits");
  Branch sibling_b = take(runtime.fork(kept, kClone), "sibling b");
  const Logits logits_b = advance(runtime, sibling_b, Tokens{b}, "sibling b");
  SamplingConfig wide_two = wide;
  wide_two.max_tokens = 2;
  for (auto [branch, sibling_logits, sibling_history, name] :
       {std::tuple<Branch*, const Logits*, Tokens, std::string>{
            &sibling_a, &logits_a, history_a, "sibling a"},
        std::tuple<Branch*, const Logits*, Tokens, std::string>{
            &sibling_b, &logits_b, history_b, "sibling b"}}) {
    const TokenId first =
        expected_choice(*sibling_logits, sibling_history, wide_two, 0, true, name);
    const SampleResult result = take(runtime.sample_and_advance(*branch, wide_two), name);
    require(!result.tokens.empty() && result.tokens.front() == first,
            name + ": not the choice over its own history");
    if (name == "sibling a") {
      require(first == b, "sibling a: expected b");
    }
    require(std::find(sibling_history.begin(), sibling_history.end(),
                      result.tokens.back()) == sibling_history.end() &&
                result.tokens.back() != result.tokens.front(),
            name + ": the second token repeats a token of the window");
  }

  // The window during one call. With greedy decoding and a presence penalty
  // of +256 (or -256) over the last n tokens, every token of a 16-token call
  // must be outside (or inside) the n tokens before it: with n 3 the window
  // slides at every token, and with n 64 it holds the whole history and every
  // token of the call. These properties do not depend on exact logits, so
  // they are checked in both cache modes.
  for (const auto& [presence, n] :
       {std::pair<double, std::uint32_t>{256.0, 3},
        std::pair<double, std::uint32_t>{-256.0, 3},
        std::pair<double, std::uint32_t>{256.0, 64}}) {
    const std::string name = "window during a call, presence " +
                             std::to_string(static_cast<int>(presence)) +
                             ", last " + std::to_string(n);
    Branch branch = take(runtime.fork(kept, kClone), name);
    const SampleResult result = take(
        runtime.sample_and_advance(branch, penalized(0.0, 16, 1.0, 0.0, presence, n)),
        name);
    require(result.tokens.size() == 16, name + ": expected 16 tokens");
    Tokens all = history;
    for (const TokenId token : result.tokens) {
      const auto window_start =
          all.end() - static_cast<std::ptrdiff_t>(std::min<std::size_t>(n, all.size()));
      const bool in_window = std::find(window_start, all.end(), token) != all.end();
      require(in_window == (presence < 0),
              name + ": token " + std::to_string(token) +
                  (in_window ? " is" : " is not") + " one of the " +
                  std::to_string(n) + " tokens before it");
      all.push_back(token);
    }
  }

  // Penalties that are off give exactly the unpenalized generation:
  // penalty_last_n 0 with strong penalties, and neutral values with a window.
  const SamplingConfig plain = sampling(0.8, 20, 0.9, 10);
  SamplingConfig zero_window = plain;
  zero_window.repeat_penalty = 3.0;
  zero_window.presence_penalty = 5.0;
  zero_window.frequency_penalty = 2.0;
  zero_window.penalty_last_n = 0;
  SamplingConfig neutral = plain;
  neutral.frequency_penalty = 1e-12;
  neutral.presence_penalty = -1e-12;
  neutral.penalty_last_n = 1U << 20;
  Branch reference = take(runtime.fork(kept, kClone), "plain");
  const SampleResult expected = take(runtime.sample_and_advance(reference, plain), "plain");
  for (const auto& [off, name] :
       {std::pair<SamplingConfig, std::string>{zero_window, "penalty_last_n 0"},
        std::pair<SamplingConfig, std::string>{neutral, "neutral penalties"}}) {
    Branch branch = take(runtime.fork(kept, kClone), name);
    Tokens own = history;
    one_token_calls(runtime, branch, own, off, 1, name + ": one token");
    require(own.back() == expected.tokens.front(),
            name + ": first choice differs from the unpenalized one");
    if (g_unified) {
      continue;
    }
    Branch whole = take(runtime.fork(kept, kClone), name + ": whole");
    require(same_sample(take(runtime.sample_and_advance(whole, off), name), expected),
            name + ": not bit-identical to the unpenalized generation");
  }
}

// sample_and_advance_async with penalties equals the synchronous call; a
// cancel before start or after 1 or 3 of 6 tokens leaves the branch, its
// stream, its logits and memory_stats unchanged, and a retry gives the
// straight run. The straight run itself is checked against the
// independently penalized loop (per-sequence cache) or its first choice
// (unified cache).
void test_penalties_async_and_cancel() {
  StallGuard guard;
  const Tokens prefix = make_tokens(421, 12);
  constexpr std::uint32_t kTokens = 6;
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime = make_hooked_runtime(hooks, 4);
  {
    const Snapshot start = prefix_snapshot(runtime, prefix);
    SamplingConfig config = penalized(0.8, kTokens, 1.4, 0.3, 0.6, 8);
    config.top_k = 30;
    guard.step("penalized async: straight run");
    Branch straight = take(runtime.fork(start, kClone), "straight");
    const StateView start_view = view_of(runtime, straight, "straight");
    const Logits at_start = boundary(runtime, straight, "straight");
    const SampleResult expected =
        take(runtime.sample_and_advance(straight, config), "straight");
    const StateView expected_view = view_of(runtime, straight, "straight");
    take(runtime.discard_or_keep(straight, BranchDecision::Discard), "discard");
    require(expected.tokens.size() == kTokens, "straight: expected 6 tokens");
    if (g_unified) {
      require(expected.tokens.front() ==
                  expected_choice(at_start, prefix, config,
                                  draw_value(start_view.sampling), false,
                                  "straight"),
              "straight: first token is not the independent choice");
    } else {
      Branch oracle = take(runtime.fork(start, kClone), "oracle");
      require(penalized_loop(runtime, oracle, prefix, start_view.sampling, config)
                      .result.tokens == expected.tokens,
              "straight: differs from the independently penalized loop");
      take(runtime.discard_or_keep(oracle, BranchDecision::Discard), "discard");
    }

    Branch async = take(runtime.fork(start, kClone), "async");
    branchforge::SampleOperation operation =
        take(runtime.sample_and_advance_async(async, config), "async");
    require_generation_like(runtime, take(operation.wait(), "async wait"), async,
                            expected, expected_view, prefix, start_view,
                            "penalized async");
    if (g_unified) {
      require(view_of(runtime, async, "async").attention_tokens.at(prefix.size()) ==
                  expected.tokens.front(),
              "penalized async: first token");
    }
    take(runtime.discard_or_keep(async, BranchDecision::Discard), "discard");

    for (const std::size_t after : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) {
      const std::string context =
          "penalized async cancel " +
          (after == 0 ? std::string("before start")
                      : "after " + std::to_string(after) + " tokens");
      guard.step(context);
      Branch branch = take(runtime.fork(start, kClone), context);
      const StateView before = view_of(runtime, branch, context);
      const MemoryStats stats_before = runtime.memory_stats();
      if (after == 0) {
        hooks->pause_next_async_before_start();
      } else {
        hooks->pause_next_async_after_tokens(after);
      }
      branchforge::SampleOperation cancelled =
          take(runtime.sample_and_advance_async(branch, config), context);
      hooks->wait_until_async_paused();
      cancelled.cancel();
      require_error(cancelled.wait(), ErrorCode::Cancelled, context);
      require(same_view(view_of(runtime, branch, context), before),
              context + ": view or stream changed");
      require_same(boundary(runtime, branch, context), at_start,
                   context + ": boundary logits changed");
      require(same_stats(runtime.memory_stats(), stats_before),
              context + ": memory_stats changed");
      const SampleResult retry =
          take(runtime.sample_and_advance(branch, config), context + ": retry");
      require_generation_like(runtime, retry, branch, expected, expected_view,
                              prefix, start_view, context + ": retry");
      take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
    }
  }
  guard.step("penalized async: sequences");
  require_all_sequences_free(runtime, 4, "after cancelled penalized generations");
}

int main(int argc, char** argv) {
  const char* const usage =
      "usage: branchforge_llama_cpp_tests <model.gguf> "
      "[--cache=per-sequence|unified|both] [--threads N]\n";
  std::vector<bool> cache_modes{true, false};
  std::vector<std::string> arguments(argv + 1, argv + argc);
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string& argument = arguments[index];
    if (argument.rfind("--cache=", 0) == 0) {
      const std::string mode = argument.substr(8);
      if (mode == "both") {
        cache_modes = {true, false};
      } else if (mode == "unified") {
        cache_modes = {true};
      } else if (mode == "per-sequence") {
        cache_modes = {false};
      } else {
        std::cerr << usage;
        return 2;
      }
    } else if (argument == "--threads" || argument.rfind("--threads=", 0) == 0) {
      std::string value;
      if (argument == "--threads") {
        if (index + 1 == arguments.size()) {
          std::cerr << usage;
          return 2;
        }
        value = arguments[++index];
      } else {
        value = argument.substr(10);
      }
      char* end = nullptr;
      const long threads = std::strtol(value.c_str(), &end, 10);
      if (value.empty() || *end != '\0' || threads < 1 ||
          threads > GGML_MAX_N_THREADS) {
        std::cerr << usage;
        return 2;
      }
      g_threads = static_cast<int>(threads);
    } else if (g_model_path.empty() && argument.rfind("--", 0) != 0) {
      g_model_path = argument;
    } else {
      std::cerr << usage;
      return 2;
    }
  }
  if (g_model_path.empty()) {
    std::cerr << usage;
    return 2;
  }
  std::cout << "engine threads " << g_threads << '\n';
  llama_log_set(
      [](ggml_log_level level, const char* text, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) {
          std::cerr << text;
        }
      },
      nullptr);
  for (const bool unified : cache_modes) {
    g_unified = unified;
    const char* mode = unified ? "unified cache" : "per-sequence cache";
    try {
      Runtime probe = make_runtime(1);
      g_vocabulary = probe.config().vocabulary_size;
      require(g_vocabulary > 4, "test model vocabulary is too small");
      test_controls();
      test_siblings_advanced_in_alternation();
      test_depth_three_and_refork_of_retained_snapshot();
      test_keep_then_fork();
      test_sampling_streams();
      test_slot_reuse_after_discard();
      test_chunked_advance();
      for (const std::uint64_t seed : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U}) {
        test_randomized_lifecycle(seed);
      }
      test_invalid_token_and_position_limit();
      test_root_and_empty_advance();
      test_atomic_failure_and_retry();
      test_unified_cache_full_is_atomic();
      test_state_slot_exhaustion_and_recovery();
      test_engine_state_bytes();
      test_cross_runtime_and_handles();
      test_busy();
      test_concurrent_advances_with_all_slots_in_use();
      test_configuration_errors();
      test_state_limit_boundary();
      test_async_matches_sync();
      test_async_cancel_and_retry();
      test_async_failure_releases_everything();
      test_async_runtime_destroyed_with_operations();
      test_async_from_several_threads();
      test_generation_matches_one_token_loop();
      test_generation_stop_tokens_and_zero();
      test_generation_streams();
      test_generation_min_p();
      test_generation_atomicity();
      test_generation_cache_exhaustion();
      test_generation_releases_scratch_sequences();
      test_generation_of_zero_tokens_skips_the_engine();
      test_generation_siblings_and_decisions();
      test_concurrent_generations();
      test_largest_accepted_configuration(16);
      test_largest_accepted_configuration(256);
      test_async_generation_matches_sync();
      test_async_generation_cancel();
      test_async_generation_holds_the_engine_lock();
      test_async_generation_runtime_destroyed();
      test_penalties_match_independent_choices();
      test_penalty_window();
      test_penalties_async_and_cancel();
    } catch (const std::exception& exception) {
      std::cerr << "branchforge_llama_cpp_tests (" << mode
                << "): " << exception.what() << '\n';
      return 1;
    }
  }
  if (g_unified_checks > 0) {
    std::cout << "unified-cache randomized lifecycle: " << g_unified_exact
              << " of " << g_unified_checks
              << " advances bit-identical, max |diff| " << g_unified_worst
              << '\n';
  }
  std::cout << "branchforge_llama_cpp_tests: all checks passed (model vocabulary "
            << g_vocabulary << ", " << g_replays.size() << " reference replays)\n";
  return 0;
}
