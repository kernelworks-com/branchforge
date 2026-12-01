// Tests of the llama.cpp backend against a small random-weight LFM2 model
// (one convolution layer, one attention layer, vocabulary 128) generated at
// build time.
//
// Numerical contract under test: on one thread, a branched continuation gives
// bit-identical logits to the same tokens advanced in a separate, freshly
// created runtime with the same advance-call schedule. Nothing here checks
// other schedules, thread counts, machines or builds.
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

#include "branchforge/branchforge.hpp"
#include "branchforge/llama_cpp.hpp"
#include "llama_cpp_testing.hpp"
#include "test_support.hpp"

#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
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

using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::ErrorCode;
using branchforge::ForkOptions;
using branchforge::LlamaCppConfig;
using branchforge::Operation;
using branchforge::Runtime;
using branchforge::Snapshot;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;
using Logits = std::vector<float>;
// The token lists of successive advance calls, starting at the root.
using Schedule = std::vector<Tokens>;

constexpr std::uint32_t kContextTokens = 1024;

std::string g_model_path;
bool g_unified = true;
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
  result.threads = 1;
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
  LlamaCppConfig threads = config(2);
  threads.threads = 0;
  require_error(branchforge::create_llama_cpp_runtime(threads),
                ErrorCode::InvalidArgument, "threads 0");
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

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: branchforge_llama_cpp_tests <model.gguf>\n";
    return 2;
  }
  g_model_path = argv[1];
  llama_log_set(
      [](ggml_log_level level, const char* text, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) {
          std::cerr << text;
        }
      },
      nullptr);
  for (const bool unified : {true, false}) {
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
      test_async_matches_sync();
      test_async_cancel_and_retry();
      test_async_failure_releases_everything();
      test_async_runtime_destroyed_with_operations();
      test_async_from_several_threads();
    } catch (const std::exception& exception) {
      std::cerr << "branchforge_llama_cpp_tests (" << mode
                << "): " << exception.what() << '\n';
      return 1;
    }
  }
  std::cout << "unified-cache randomized lifecycle: " << g_unified_exact << " of "
            << g_unified_checks << " advances bit-identical, max |diff| "
            << g_unified_worst << '\n';
  std::cout << "branchforge_llama_cpp_tests: all checks passed (model vocabulary "
            << g_vocabulary << ", " << g_replays.size() << " reference replays)\n";
  return 0;
}
