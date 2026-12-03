// Tests of the public sampler: sampling streams at fork and KEEP, and
// Runtime::sample_and_advance on the reference model and through the backend
// interface.
//
// The internal kernel (src/sampler.hpp) serves as the oracle for "advance,
// sample one token from the returned logits, advance it" loops and for the
// expected Split streams. The golden constants of test_golden_fork_tree were
// produced once by this implementation and must hold unchanged on every
// compiler, architecture and storage mode; a mismatch is never fixed by
// regenerating them for one platform.

#include "branchforge/branchforge.hpp"

#include "allocation_tracker.hpp"
#include "backend.hpp"
#include "sampler.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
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
using branchforge::ForkOptions;
using branchforge::MemoryStats;
using branchforge::Operation;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::SampleResult;
using branchforge::SamplingConfig;
using branchforge::SamplingStream;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge::detail::draw_value;
using branchforge::detail::sample_token;
using branchforge::detail::split_stream;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::same_bits;
using branchforge_test::same_model_view;
using branchforge_test::same_stream;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;

const char* mode_name(StorageMode mode) {
  return mode == StorageMode::Shared ? "shared" : "eager";
}

Config make_config(StorageMode mode,
                   std::size_t window_tokens,
                   std::size_t page_tokens = 4) {
  Config config;
  config.storage_mode = mode;
  config.window_tokens = window_tokens;
  config.attention_page_tokens = page_tokens;
  return config;
}

Tokens pattern(std::size_t count, TokenId salt) {
  Tokens tokens(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens[index] = static_cast<TokenId>((index * 7U + salt * 5U + 1U) % 32U);
  }
  return tokens;
}

SamplingConfig sampling(double temperature,
                        std::uint32_t max_tokens,
                        std::uint32_t top_k = 0,
                        double top_p = 1.0,
                        Tokens stop_tokens = {}) {
  SamplingConfig config;
  config.temperature = temperature;
  config.max_tokens = max_tokens;
  config.top_k = top_k;
  config.top_p = top_p;
  config.stop_tokens = std::move(stop_tokens);
  return config;
}

ForkOptions split() { return ForkOptions{}; }
ForkOptions clone() { return ForkOptions{StreamMode::Clone, 0}; }
ForkOptions seeded(std::uint64_t seed) {
  return ForkOptions{StreamMode::Seed, seed};
}

StateView view(const Runtime& runtime, const Branch& branch) {
  return take(runtime.inspect(branch), "inspect branch");
}

StateView view(const Runtime& runtime, const Snapshot& snapshot) {
  return take(runtime.inspect(snapshot), "inspect snapshot");
}

SamplingStream stream(const Runtime& runtime, const Branch& branch) {
  return view(runtime, branch).sampling;
}

SamplingStream stream(const Runtime& runtime, const Snapshot& snapshot) {
  return view(runtime, snapshot).sampling;
}

std::vector<float> logits(const Runtime& runtime, Branch& branch) {
  return take(runtime.advance(branch, std::span<const TokenId>{}),
              "zero-token advance")
      .logits;
}

// Logits of a snapshot through a Clone probe, which leaves the snapshot's
// Split fork counter alone.
std::vector<float> logits(const Runtime& runtime, const Snapshot& snapshot) {
  Branch probe = take(runtime.fork(snapshot, clone()), "probe fork");
  auto result = logits(runtime, probe);
  take(runtime.discard_or_keep(probe, BranchDecision::Discard), "probe discard");
  return result;
}

Snapshot keep(const Runtime& runtime, Branch& branch) {
  auto kept = take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
  require(kept.has_value(), "KEEP returned no snapshot");
  return std::move(*kept);
}

void discard(const Runtime& runtime, Branch& branch) {
  take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
}

Snapshot snapshot_at(const Runtime& runtime, const Tokens& prefix) {
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root, clone()), "prefix fork");
  take(runtime.advance(branch, prefix), "prefix advance");
  return keep(runtime, branch);
}

SampleResult sample(const Runtime& runtime,
                    Branch& branch,
                    const SamplingConfig& config,
                    const std::string& context) {
  return take(runtime.sample_and_advance(branch, config), context);
}

bool same_stream_values(const SamplingStream& stream,
                        std::uint64_t seed,
                        std::uint64_t stream_id,
                        std::uint64_t draws) {
  return stream.seed == seed && stream.stream_id == stream_id &&
         stream.draws == draws;
}

bool same_sample(const SampleResult& left, const SampleResult& right) {
  return left.position == right.position && left.tokens == right.tokens &&
         left.stop_token == right.stop_token &&
         same_bits(left.logits, right.logits);
}

// Live storage figures; cumulative counters are allowed to move.
void require_same_live(const MemoryStats& before,
                       const MemoryStats& after,
                       const std::string& context) {
  require(before.live_attention_pages == after.live_attention_pages &&
              before.live_attention_bytes == after.live_attention_bytes &&
              before.live_recurrent_buffers == after.live_recurrent_buffers &&
              before.live_recurrent_bytes == after.live_recurrent_bytes &&
              before.live_window_buffers == after.live_window_buffers &&
              before.live_window_bytes == after.live_window_bytes &&
              before.shared_bytes == after.shared_bytes,
          context + ": live storage figures changed");
}

// The public-API loop that sample_and_advance must equal: logits from
// advance(branch, {}), one token from the kernel with the next draw of
// `stream`, then advance(branch, {token}) unless it is a stop token.
struct LoopResult {
  SampleResult result;
  SamplingStream stream;
};

LoopResult public_loop(const Runtime& runtime,
                       Branch& branch,
                       SamplingStream stream,
                       const SamplingConfig& config) {
  LoopResult out;
  AdvanceResult current =
      take(runtime.advance(branch, std::span<const TokenId>{}), "loop logits");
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
    const TokenId one[] = {token};
    current = take(runtime.advance(branch, one), "loop advance");
  }
  out.result.position = current.position;
  out.result.logits = current.logits;
  out.stream = stream;
  return out;
}

// Runs `test(mode, window)` in both storage modes with W = 0 and W = 3.
template <typename Test>
void for_modes_and_windows(const std::string& name, Test test) {
  for (const auto mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
    for (const std::size_t window : {std::size_t{0}, std::size_t{3}}) {
      try {
        test(mode, window);
      } catch (const std::exception& exception) {
        throw std::runtime_error(name + " (" + mode_name(mode) +
                                 ", window_tokens " + std::to_string(window) +
                                 "): " + exception.what());
      }
    }
  }
}

// --- Streams at fork and KEEP ---------------------------------------------

void test_fork_stream_modes(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const StateView root_view = view(runtime, root);
  require(same_stream_values(root_view.sampling, 0, 0, 0),
          "root stream is not (0, 0, 0)");
  const std::vector<float> root_logits = logits(runtime, root);

  // Forking the same snapshot twice gives Split indices 0 and 1.
  Branch first = take(runtime.fork(root), "first split");
  Branch second = take(runtime.fork(root, split()), "second split");
  const SamplingStream s0 = stream(runtime, first);
  const SamplingStream s1 = stream(runtime, second);
  require(same_stream(s0, split_stream(root_view.sampling, 0)),
          "first Split fork is not child 0");
  require(same_stream(s1, split_stream(root_view.sampling, 1)),
          "second Split fork is not child 1");
  require(s0.stream_id != s1.stream_id && s0.stream_id != 0,
          "Split children share a stream");
  require(s0.seed == 0 && s0.draws == 0 && s1.draws == 0,
          "Split child does not start at draw 0 of the parent seed");
  require(same_model_view(view(runtime, first), root_view),
          "Split fork changed the model state");

  // Every root snapshot handle of a runtime counts its Split forks together,
  // and so does a copy of a handle.
  const Snapshot other_root = take(runtime.root_snapshot(), "second root");
  require(same_view(view(runtime, other_root), root_view),
          "second root differs");
  Branch third = take(runtime.fork(other_root), "split of second root");
  require(same_stream(stream(runtime, third), split_stream(root_view.sampling, 2)),
          "second root handle restarted the Split index");
  const Snapshot copy = root;
  Branch fourth = take(runtime.fork(copy), "split of copied handle");
  require(same_stream(stream(runtime, fourth), split_stream(root_view.sampling, 3)),
          "copied handle has its own Split index");

  // Clone and Seed take no Split index.
  Branch cloned = take(runtime.fork(root, clone()), "clone");
  require(same_stream(stream(runtime, cloned), root_view.sampling),
          "Clone fork does not copy the stream");
  Branch seeded_branch = take(runtime.fork(root, seeded(0xABCDEF)), "seed");
  require(same_stream_values(stream(runtime, seeded_branch), 0xABCDEF, 0, 0),
          "Seed fork is not (seed, 0, 0)");
  Branch seed_zero = take(runtime.fork(root, seeded(0)), "seed 0");
  require(same_stream_values(stream(runtime, seed_zero), 0, 0, 0),
          "Seed fork with seed 0 is not (0, 0, 0)");

  // Rejected options take no index either.
  require_error(runtime.fork(root, ForkOptions{StreamMode::Split, 5}),
                ErrorCode::InvalidArgument, "Split with a seed");
  require_error(runtime.fork(root, ForkOptions{StreamMode::Clone, 5}),
                ErrorCode::InvalidArgument, "Clone with a seed");
  require_error(runtime.fork(root, ForkOptions{static_cast<StreamMode>(3), 0}),
                ErrorCode::InvalidArgument, "unknown stream mode");
  Branch fifth = take(runtime.fork(root), "fifth split");
  require(same_stream(stream(runtime, fifth), split_stream(root_view.sampling, 4)),
          "Clone, Seed or a rejected fork took a Split index");

  // The snapshot is unchanged by all of this.
  require(same_view(view(runtime, root), root_view) &&
              same_bits(logits(runtime, root), root_logits),
          "forks changed the root snapshot");
}

// The same sequence of forks in a new runtime gives the same streams.
void test_fork_streams_reproducible() {
  std::vector<std::uint64_t> ids[2];
  for (auto& run : ids) {
    Runtime runtime(make_config(StorageMode::Shared, 0));
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch prefix = take(runtime.fork(root), "prefix");
    take(runtime.advance(prefix, pattern(5, 1)), "prefix advance");
    const Snapshot kept = keep(runtime, prefix);
    for (int index = 0; index < 4; ++index) {
      Branch child = take(runtime.fork(kept), "child");
      run.push_back(stream(runtime, child).stream_id);
    }
  }
  require(ids[0] == ids[1], "Split streams differ between two runs");
  require(std::set<std::uint64_t>(ids[0].begin(), ids[0].end()).size() == 4,
          "Split children of one snapshot repeat a stream");
}

// KEEP stores the branch's stream and gives the snapshot a fresh Split
// counter; the Split derivation includes the parent's draws, so a snapshot
// kept from a Clone child after sampling does not reuse its parent's child
// streams.
void test_keep_restarts_counter(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot s1 = snapshot_at(runtime, pattern(6, 2));
  const SamplingStream s1_stream = stream(runtime, s1);

  Branch b = take(runtime.fork(s1, clone()), "clone of s1");
  sample(runtime, b, sampling(1.0, 3), "sample b");
  const StateView b_view = view(runtime, b);
  require(same_stream_values(b_view.sampling, s1_stream.seed,
                             s1_stream.stream_id, s1_stream.draws + 3),
          "sampling three tokens did not use three draws");
  const Snapshot s2 = keep(runtime, b);
  require(same_view(view(runtime, s2), b_view),
          "KEEP did not preserve the branch state and stream");

  Branch c1 = take(runtime.fork(s1), "split of s1");
  Branch c2 = take(runtime.fork(s2), "split of s2");
  require(same_stream(stream(runtime, c1), split_stream(s1_stream, 0)),
          "first Split of s1 is not child 0");
  require(same_stream(stream(runtime, c2), split_stream(b_view.sampling, 0)),
          "first Split of the kept snapshot is not child 0");
  require(stream(runtime, c1).stream_id != stream(runtime, c2).stream_id,
          "kept snapshot reused its parent's child stream");

  // A snapshot kept from a Split child has a counter of its own: forking it
  // neither advances nor follows the parent's counter.
  Branch d = take(runtime.fork(s1), "split d of s1");
  require(same_stream(stream(runtime, d), split_stream(s1_stream, 1)),
          "second Split of s1 is not child 1");
  const SamplingStream d_stream = stream(runtime, d);
  const Snapshot s3 = keep(runtime, d);
  Branch e = take(runtime.fork(s3), "split of s3");
  require(same_stream(stream(runtime, e), split_stream(d_stream, 0)),
          "snapshot kept from a Split child continued its parent's counter");
  Branch f = take(runtime.fork(s1), "third split of s1");
  require(same_stream(stream(runtime, f), split_stream(s1_stream, 2)),
          "forking a kept child advanced its parent's counter");
  Branch g = take(runtime.fork(s3), "second split of s3");
  require(same_stream(stream(runtime, g), split_stream(d_stream, 1)),
          "kept snapshot's counter did not advance");
}

// A fork that fails takes no Split index.
void test_failed_fork_takes_no_index() {
  Config config = make_config(StorageMode::EagerCopy, 0);
  config.recurrent_width = 4;
  // The root's recurrent buffer and one eager copy of it, but not two.
  config.max_live_state_bytes = 2 * 4 * sizeof(std::int64_t);
  auto hooks = std::make_shared<TestHooks>();
  config.test_hooks = hooks;
  Runtime runtime(config);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const SamplingStream root_stream = stream(runtime, root);

  Branch a = take(runtime.fork(root), "fork a");
  require(same_stream(stream(runtime, a), split_stream(root_stream, 0)),
          "first fork is not child 0");
  require_error(runtime.fork(root), ErrorCode::ResourceExhausted,
                "fork over budget");
  discard(runtime, a);
  hooks->force_next_branch_generation_for_testing(0);
  require_error(runtime.fork(root), ErrorCode::InvalidArgument,
                "fork with an invalid forced generation");
  Branch b = take(runtime.fork(root), "fork b");
  require(same_stream(stream(runtime, b), split_stream(root_stream, 1)),
          "a failed fork took a Split index");
}

// --- sample_and_advance on the reference model ------------------------------

// Split children of one snapshot sample differently; Clone children
// identically; Clone continues the stream of the branch a snapshot was kept
// from exactly.
void test_split_and_clone_samples(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(5, 3));
  const SamplingConfig config = sampling(1.0, 8);

  Branch a = take(runtime.fork(p), "split a");
  Branch b = take(runtime.fork(p), "split b");
  const SampleResult ra = sample(runtime, a, config, "sample a");
  const SampleResult rb = sample(runtime, b, config, "sample b");
  require(ra.tokens.size() == 8 && rb.tokens.size() == 8,
          "Split children sampled fewer tokens than requested");
  require(ra.tokens != rb.tokens, "Split children sampled the same tokens");

  Branch c = take(runtime.fork(p, clone()), "clone c");
  Branch d = take(runtime.fork(p, clone()), "clone d");
  const SampleResult rc = sample(runtime, c, config, "sample c");
  const SampleResult rd = sample(runtime, d, config, "sample d");
  require(same_sample(rc, rd) && same_view(view(runtime, c), view(runtime, d)),
          "Clone children differ");

  // Sample 3, KEEP, Clone, sample 5 equals sampling 8 in one call.
  Branch first = take(runtime.fork(p, seeded(41)), "seeded first");
  const SampleResult r3 = sample(runtime, first, sampling(1.0, 3), "sample 3");
  const Snapshot kept = keep(runtime, first);
  Branch rest = take(runtime.fork(kept, clone()), "clone of kept");
  const SampleResult r5 = sample(runtime, rest, sampling(1.0, 5), "sample 5");
  Branch straight = take(runtime.fork(p, seeded(41)), "seeded straight");
  const SampleResult r8 = sample(runtime, straight, sampling(1.0, 8), "sample 8");
  Tokens joined = r3.tokens;
  joined.insert(joined.end(), r5.tokens.begin(), r5.tokens.end());
  require(joined == r8.tokens && r5.position == r8.position &&
              same_bits(r5.logits, r8.logits),
          "Clone of a kept snapshot did not continue its stream");
  require(same_view(view(runtime, rest), view(runtime, straight)),
          "Clone continuation ended in a different state");
}

// One call of N tokens, N calls of one token and the public-API loop agree
// bit for bit, with and without a stop token, for several configurations.
void test_call_splitting(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window, 3));
  const Snapshot p = snapshot_at(runtime, pattern(4, 5));
  const std::vector<SamplingConfig> configs = {
      sampling(1.0, 9),         sampling(0.0, 9),
      sampling(0.7, 9, 5),      sampling(1.5, 9, 0, 0.8),
      sampling(0.9, 9, 3, 0.6), sampling(25.0, 9)};
  std::uint64_t seed = 100;
  for (std::size_t index = 0; index < configs.size(); ++index) {
    // The second pass, on the same stream, stops at the fifth token of the
    // first pass.
    ++seed;
    Tokens stop;
    for (int pass = 0; pass < 2; ++pass) {
      const std::string context = "config " + std::to_string(index) +
                                  (pass == 0 ? "" : " with stop");
      SamplingConfig config = configs[index];
      config.stop_tokens = stop;
      Branch whole = take(runtime.fork(p, seeded(seed)), "whole");
      Branch single = take(runtime.fork(p, seeded(seed)), "single");
      Branch loop = take(runtime.fork(p, seeded(seed)), "loop");

      const SampleResult r_whole = sample(runtime, whole, config, context);
      SamplingConfig one = config;
      one.max_tokens = 1;
      SampleResult r_single;
      for (std::uint32_t call = 0; call < config.max_tokens; ++call) {
        r_single = [&] {
          SampleResult step = sample(runtime, single, one, context + ": single");
          SampleResult joined = r_single;
          joined.tokens.insert(joined.tokens.end(), step.tokens.begin(),
                               step.tokens.end());
          joined.stop_token = step.stop_token;
          joined.position = step.position;
          joined.logits = std::move(step.logits);
          return joined;
        }();
        if (r_single.stop_token) {
          break;
        }
      }
      const LoopResult r_loop =
          public_loop(runtime, loop, stream(runtime, loop), config);

      require(same_sample(r_whole, r_single),
              context + ": N calls of one token differ from one call");
      require(same_sample(r_whole, r_loop.result),
              context + ": sample_and_advance differs from the public loop");
      require(same_view(view(runtime, whole), view(runtime, single)),
              context + ": states differ after one call and single calls");
      const StateView loop_view = view(runtime, loop);
      require(same_stream_values(loop_view.sampling, seed, 0, 0),
              context + ": advance used a draw");
      require(same_model_view(view(runtime, whole), loop_view) &&
                  same_stream(view(runtime, whole).sampling, r_loop.stream),
              context + ": state differs from the public loop");
      const std::uint64_t used =
          r_whole.tokens.size() + (r_whole.stop_token ? 1U : 0U);
      require(stream(runtime, whole).draws == used,
              context + ": draws differ from the sampled token count");
      if (pass == 0) {
        require(r_whole.tokens.size() == config.max_tokens &&
                    !r_whole.stop_token,
                context + ": unconstrained run stopped early");
        stop = {r_whole.tokens[4]};
      } else {
        require(r_whole.stop_token.has_value() &&
                    r_whole.tokens.size() <= 4 &&
                    *r_whole.stop_token == stop.front(),
                context + ": stop token did not end the call");
      }

      // Continuing after the call stays in step.
      const SamplingConfig more = sampling(1.0, 3);
      const SampleResult w2 = sample(runtime, whole, more, context + ": more");
      const SampleResult s2 = sample(runtime, single, more, context + ": more");
      const LoopResult l2 = public_loop(runtime, loop, r_loop.stream, more);
      require(same_sample(w2, s2) && same_sample(w2, l2.result),
              context + ": continuation differs");
    }
  }
}

// min-p through sample_and_advance: one call equals the public loop with the
// kernel oracle, min_p below 2^-32 equals min_p 0, min-p changes some
// generations, and the tokens of all generations, as an FNV-1a digest, equal
// a golden constant per window size. The constants were produced once by this
// implementation (see the file comment).
void test_min_p_generation(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window, 3));
  const Snapshot p = snapshot_at(runtime, pattern(4, 5));
  const auto with_min_p = [](SamplingConfig config, double min_p) {
    config.min_p = min_p;
    return config;
  };
  const std::vector<SamplingConfig> configs = {
      with_min_p(sampling(1.0, 12), 0.3),
      with_min_p(sampling(25.0, 12), 0.5),
      with_min_p(sampling(0.9, 12, 3, 0.6), 0.2),
      with_min_p(sampling(4.0, 12, 0, 0.95), 0.8),
      with_min_p(sampling(8.0, 12, 20), 1.0),
      with_min_p(sampling(0.0, 12), 1.0)};
  std::uint64_t digest = 0xcbf29ce484222325ULL;
  bool changed = false;
  for (std::size_t index = 0; index < configs.size(); ++index) {
    const std::string context = "min-p config " + std::to_string(index);
    const SamplingConfig& config = configs[index];
    const ForkOptions options = seeded(300 + index);
    Branch whole = take(runtime.fork(p, options), context);
    Branch loop = take(runtime.fork(p, options), context);
    Branch off = take(runtime.fork(p, options), context);
    Branch below = take(runtime.fork(p, options), context);
    const SampleResult r_whole = sample(runtime, whole, config, context);
    const LoopResult r_loop =
        public_loop(runtime, loop, stream(runtime, loop), config);
    require(same_sample(r_whole, r_loop.result),
            context + ": sample_and_advance differs from the public loop");
    const SampleResult r_off =
        sample(runtime, off, with_min_p(config, 0.0), context + " off");
    const SampleResult r_below = sample(
        runtime, below, with_min_p(config, 0x1p-33), context + " below");
    require(same_sample(r_off, r_below),
            context + ": min_p 2^-33 differs from min_p 0");
    changed = changed || !same_sample(r_whole, r_off);
    for (const TokenId token : r_whole.tokens) {
      for (int byte = 0; byte < 4; ++byte) {
        digest ^= (token >> (8 * byte)) & 0xFFU;
        digest *= 0x100000001b3ULL;
      }
    }
  }
  require(changed, "min-p changed no generation");
  const std::uint64_t expected =
      window == 0 ? 0x524357CB95FF3368ULL : 0x14D49DD2CB2BC27BULL;
  require(digest == expected,
          "min-p generation digest " + std::to_string(digest) +
              " differs from the golden");
}

// Stop tokens, greedy decoding and max_tokens 0.
void test_stop_greedy_and_zero(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(7, 6));
  Branch branch = take(runtime.fork(p), "fork");
  const StateView before = view(runtime, branch);
  const std::vector<float> before_logits = logits(runtime, branch);

  // max_tokens 0 draws nothing and returns the current logits.
  const SampleResult zero = sample(runtime, branch, sampling(1.0, 0), "zero");
  require(zero.position == before.position && zero.tokens.empty() &&
              !zero.stop_token && same_bits(zero.logits, before_logits),
          "max_tokens 0 did not return the current boundary");
  require(same_view(view(runtime, branch), before),
          "max_tokens 0 changed the branch");

  // Greedy: the maximum logit, lowest id on ties; it still uses a draw.
  TokenId argmax = 0;
  for (TokenId token = 1; token < before_logits.size(); ++token) {
    if (before_logits[token] > before_logits[argmax]) {
      argmax = token;
    }
  }
  const SampleResult greedy = sample(runtime, branch, sampling(0.0, 1), "greedy");
  require(greedy.tokens == Tokens{argmax}, "greedy did not pick the maximum");
  require(stream(runtime, branch).draws == before.sampling.draws + 1,
          "greedy choice used no draw");

  // A stop token is reported, not fed, and uses its draw.
  const StateView at_stop = view(runtime, branch);
  const std::vector<float> stop_logits = logits(runtime, branch);
  TokenId next = 0;
  for (TokenId token = 1; token < stop_logits.size(); ++token) {
    if (stop_logits[token] > stop_logits[next]) {
      next = token;
    }
  }
  const SampleResult stopped = sample(
      runtime, branch, sampling(0.0, 5, 0, 1.0, {31, next}), "first is stop");
  require(stopped.tokens.empty() && stopped.stop_token == next &&
              stopped.position == at_stop.position &&
              same_bits(stopped.logits, stop_logits),
          "stop token was fed or not reported");
  const StateView after_stop = view(runtime, branch);
  require(same_model_view(after_stop, at_stop),
          "stop token changed the model state");
  require(after_stop.sampling.draws == at_stop.sampling.draws + 1,
          "stop token used no draw");
}

// Injected failures after each token and a byte-budget failure mid-generation
// leave the branch, its stream, its logits and the live storage unchanged;
// a retry gives the identical result.
void test_failure_atomicity(StorageMode mode, std::size_t window) {
  auto hooks = std::make_shared<TestHooks>();
  Config config = make_config(mode, window, 2);
  config.test_hooks = hooks;
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(3, 7));
  const SamplingConfig generation = sampling(1.0, 6, 0, 0.95);

  // `rounds` earlier generations: 0 leaves the storage shared with p.
  for (const int rounds : {0, 1}) {
    Branch expected_branch = take(runtime.fork(p, seeded(9)), "expected");
    Branch branch = take(runtime.fork(p, seeded(9)), "branch");
    for (int round = 0; round < rounds; ++round) {
      sample(runtime, expected_branch, generation, "expected warm-up");
      sample(runtime, branch, generation, "warm-up");
    }
    const SampleResult expected =
        sample(runtime, expected_branch, generation, "expected");
    const StateView expected_view = view(runtime, expected_branch);
    for (std::size_t k = 1; k <= generation.max_tokens; ++k) {
      const std::string context = std::string(mode_name(mode)) + " rounds " +
                                  std::to_string(rounds) + " k " +
                                  std::to_string(k);
      const StateView before = view(runtime, branch);
      const std::vector<float> before_logits = logits(runtime, branch);
      const StateView snapshot_before = view(runtime, p);
      const MemoryStats stats = runtime.memory_stats();
      hooks->fail_next_advance_after_tokens(k);
      require_error(runtime.sample_and_advance(branch, generation),
                    ErrorCode::ResourceExhausted, context + ": injected");
      require(same_view(view(runtime, branch), before),
              context + ": failed generation changed the branch");
      require(same_bits(logits(runtime, branch), before_logits),
              context + ": failed generation changed the logits");
      require(same_view(view(runtime, p), snapshot_before),
              context + ": failed generation changed the snapshot");
      require_same_live(stats, runtime.memory_stats(), context);
    }
    const SampleResult retried = sample(runtime, branch, generation, "retry");
    require(same_sample(retried, expected) &&
                same_view(view(runtime, branch), expected_view),
            "retry after failures differs from an undisturbed generation");
  }
}

void test_budget_failure_mid_generation(StorageMode mode, std::size_t window) {
  const SamplingConfig generation = sampling(1.0, 30);
  // Measure the setup and the first token without a budget.
  std::uint64_t setup_bytes = 0;
  SampleResult first_token;
  {
    Runtime probe(make_config(mode, window, 2));
    const Snapshot p = snapshot_at(probe, pattern(3, 8));
    Branch branch = take(probe.fork(p, seeded(3)), "probe fork");
    const MemoryStats stats = probe.memory_stats();
    setup_bytes = stats.live_attention_bytes + stats.live_recurrent_bytes +
                  stats.live_window_bytes;
    first_token = sample(probe, branch, sampling(1.0, 1), "probe first");
  }
  // Room for the first token's copy-on-write (recurrent state, window and a
  // shared tail page in Shared mode) plus one page, but not for the 14 new
  // pages of thirty tokens.
  Config config = make_config(mode, window, 2);
  config.max_live_state_bytes =
      setup_bytes + 4 * sizeof(std::int64_t) +
      static_cast<std::uint64_t>(window) * sizeof(std::int64_t) +
      2 * 2 * sizeof(TokenId);
  require(14 * 2 * sizeof(TokenId) > config.max_live_state_bytes - setup_bytes,
          "budget test does not exhaust the budget");
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(3, 8));
  Branch branch = take(runtime.fork(p, seeded(3)), "fork");
  const StateView before = view(runtime, branch);
  const std::vector<float> before_logits = logits(runtime, branch);
  const MemoryStats stats = runtime.memory_stats();
  require_error(runtime.sample_and_advance(branch, generation),
                ErrorCode::ResourceExhausted, "generation over budget");
  require(same_view(view(runtime, branch), before) &&
              same_bits(logits(runtime, branch), before_logits),
          "budget failure changed the branch");
  require_same_live(stats, runtime.memory_stats(), "budget failure");
  const SampleResult retried =
      sample(runtime, branch, sampling(1.0, 1), "first token within budget");
  require(same_sample(retried, first_token),
          "generation after a budget failure did not start from the same draw");
}

// Whether allocation_tracker.cpp can observe allocations (set in main), and
// how many checks were skipped because it cannot.
bool g_tracking_available = true;
std::size_t g_tracking_skipped = 0;

// A generation allowed about 2^32 tokens that meets a stop token after a few
// allocates for the few: with one-token pages, sizing anything by max_tokens
// would need tens of gigabytes. It matches the same generation with a small
// max_tokens.
void test_large_max_tokens(StorageMode mode, std::size_t window) {
  Config config = make_config(mode, window, 1);
  config.max_position = std::uint64_t{1} << 40;
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(5, 11));
  // A seed whose fourth token does not occur among the first three.
  std::uint64_t seed = 1;
  Tokens probe;
  for (;; ++seed) {
    require(seed < 100, "no seed gives a clean stop");
    Branch branch = take(runtime.fork(p, seeded(seed)), "probe");
    probe = sample(runtime, branch, sampling(1.0, 4), "probe").tokens;
    if (std::find(probe.begin(), probe.begin() + 3, probe[3]) ==
        probe.begin() + 3) {
      break;
    }
  }
  const Tokens stop = {probe[3]};
  for (const std::uint32_t max_tokens :
       {std::numeric_limits<std::uint32_t>::max(),
        std::numeric_limits<std::uint32_t>::max() - 1U, 1U << 31}) {
    Branch small = take(runtime.fork(p, seeded(seed)), "small");
    const SampleResult expected =
        sample(runtime, small, sampling(1.0, 8, 0, 1.0, stop), "small");
    require(expected.tokens.size() == 3 && expected.stop_token == probe[3],
            "small generation did not stop after three tokens");
    Branch large = take(runtime.fork(p, seeded(seed)), "large");
    // An allocation sized by max_tokens may succeed as untouched virtual
    // memory, so the result alone would not reveal it; the tracker does.
    branchforge_test::start_allocation_tracking();
    const SampleResult got = sample(
        runtime, large, sampling(1.0, max_tokens, 0, 1.0, stop), "large");
    const std::size_t largest = branchforge_test::stop_allocation_tracking();
    if (g_tracking_available) {
      require(largest <= 64 * 1024,
              "a generation that fed three tokens made an allocation of " +
                  std::to_string(largest) + " bytes");
    } else {
      ++g_tracking_skipped;
    }
    require(same_sample(got, expected) &&
                same_view(view(runtime, large), view(runtime, small)),
            "large max_tokens changed the generation");
    // The branch continues normally afterwards.
    const Tokens next = pattern(window + 2, 4);
    require(same_bits(take(runtime.advance(large, next), "large next").logits,
                      take(runtime.advance(small, next), "small next").logits),
            "advance after a large max_tokens generation diverged");
  }
}

// The byte budget charges a generation for the tokens it fed, not for its
// max_tokens: a budget that fits the probe's state (exactly, in Shared mode)
// admits the same generation allowed 2^31 tokens, and the live figures
// match.
void test_budget_charges_fed_tokens(StorageMode mode, std::size_t window) {
  const auto setup = [&](std::uint64_t budget) {
    Config config = make_config(mode, window, 2);
    config.max_position = std::uint64_t{1} << 40;
    config.max_live_state_bytes = budget;
    return config;
  };
  std::uint64_t live_bytes = 0;
  MemoryStats probe_stats;
  SampleResult expected;
  Tokens stop;
  {
    Runtime probe(setup(0));
    const Snapshot p = snapshot_at(probe, pattern(3, 12));
    Branch branch = take(probe.fork(p, seeded(5)), "probe");
    const Tokens tokens = sample(probe, branch, sampling(1.0, 6), "probe").tokens;
    stop = {tokens[3]};
    discard(probe, branch);
    Branch stopped = take(probe.fork(p, seeded(5)), "stopped");
    expected = sample(probe, stopped, sampling(1.0, 6, 0, 1.0, stop), "stopped");
    probe_stats = probe.memory_stats();
    live_bytes = probe_stats.live_attention_bytes +
                 probe_stats.live_recurrent_bytes + probe_stats.live_window_bytes;
  }
  require(!expected.tokens.empty(), "budget probe fed no token");
  // EagerCopy's KEEP in snapshot_at briefly holds the root, the branch and
  // its copy; the root's bytes cover that peak. Shared mode needs no slack.
  const std::uint64_t root_bytes =
      (4 + static_cast<std::uint64_t>(window)) * sizeof(std::int64_t);
  Runtime runtime(
      setup(live_bytes + (mode == StorageMode::EagerCopy ? root_bytes : 0)));
  const Snapshot p = snapshot_at(runtime, pattern(3, 12));
  Branch branch = take(runtime.fork(p, seeded(5)), "branch");
  const SampleResult got = sample(
      runtime, branch, sampling(1.0, 1U << 31, 0, 1.0, stop), "within budget");
  require(same_sample(got, expected),
          "generation within the exact budget differs from the probe");
  require_same_live(probe_stats, runtime.memory_stats(), "exact budget");
}

// Busy in both directions between sample_and_advance and an asynchronous or
// blocked operation.
void test_busy() {
  auto hooks = std::make_shared<TestHooks>();
  Config config = make_config(StorageMode::Shared, 3);
  config.test_hooks = hooks;
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(4, 9));
  Branch branch = take(runtime.fork(p), "fork");

  // An outstanding advance_async makes sampling Busy.
  hooks->pause_next_async_before_start();
  const Tokens one = {5};
  Operation operation = take(runtime.advance_async(branch, one), "async");
  hooks->wait_until_async_paused();
  require_error(runtime.sample_and_advance(branch, sampling(1.0, 2)),
                ErrorCode::Busy, "sample while advance_async is pending");
  hooks->resume_async();
  take(operation.wait(), "async wait");
  hooks->pause_next_async_after_tokens(1);
  operation = take(runtime.advance_async(branch, one), "async 2");
  hooks->wait_until_async_paused();
  require_error(runtime.sample_and_advance(branch, sampling(1.0, 2)),
                ErrorCode::Busy, "sample during advance_async");
  hooks->resume_async();
  take(operation.wait(), "async 2 wait");
  const SamplingStream before = stream(runtime, branch);
  sample(runtime, branch, sampling(1.0, 2), "sample after async");
  require(stream(runtime, branch).draws == before.draws + 2,
          "sample after async used the wrong number of draws");

  // A sampling call in progress makes everything else Busy.
  hooks->block_next_advance();
  std::optional<Result<SampleResult>> blocked;
  std::thread sampler([&] {
    blocked.emplace(runtime.sample_and_advance(branch, sampling(1.0, 3)));
  });
  hooks->wait_until_advance_blocked();
  require_error(runtime.advance_async(branch, one), ErrorCode::Busy,
                "advance_async during sampling");
  require_error(runtime.advance(branch, one), ErrorCode::Busy,
                "advance during sampling");
  require_error(runtime.sample_and_advance(branch, sampling(1.0, 1)),
                ErrorCode::Busy, "sample during sampling");
  require_error(runtime.inspect(branch), ErrorCode::Busy,
                "inspect during sampling");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::Busy, "KEEP during sampling");
  hooks->release_advance();
  sampler.join();
  require(blocked.has_value() && blocked->has_value(),
          "blocked sampling call failed");
  require(stream(runtime, branch).draws == before.draws + 5,
          "blocked sampling call used the wrong number of draws");
}

// Every rejection row of sample_and_advance and fork.
void test_validation() {
  Config config = make_config(StorageMode::Shared, 0);
  config.max_position = 10;
  Runtime runtime(config);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  take(runtime.advance(branch, pattern(6, 1)), "advance");
  const StateView before = view(runtime, branch);
  const auto rejected = [&](const SamplingConfig& sampling_config,
                            ErrorCode code, const std::string& context) {
    require_error(runtime.sample_and_advance(branch, sampling_config), code,
                  context);
    require(same_view(view(runtime, branch), before),
            context + ": rejected call changed the branch");
  };
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  rejected(sampling(-1.0, 1), ErrorCode::InvalidArgument, "negative temperature");
  rejected(sampling(nan, 1), ErrorCode::InvalidArgument, "NaN temperature");
  rejected(sampling(inf, 1), ErrorCode::InvalidArgument, "infinite temperature");
  rejected(sampling(5e-309, 1), ErrorCode::InvalidArgument,
           "temperature with an infinite reciprocal");
  rejected(sampling(1.0, 1, 0, 0.0), ErrorCode::InvalidArgument, "top_p 0");
  rejected(sampling(1.0, 1, 0, 1.5), ErrorCode::InvalidArgument, "top_p 1.5");
  rejected(sampling(1.0, 1, 0, nan), ErrorCode::InvalidArgument, "top_p NaN");
  const auto bad_min_p = [&](SamplingConfig sampling_config, double min_p,
                             const std::string& context,
                             const std::string& named = "min_p") {
    sampling_config.min_p = min_p;
    const Result<SampleResult> result =
        runtime.sample_and_advance(branch, sampling_config);
    require_error(result, ErrorCode::InvalidArgument, context);
    require(result.error().message.find(named) != std::string::npos,
            context + ": message does not name " + named + ": " +
                result.error().message);
    require(same_view(view(runtime, branch), before),
            context + ": rejected call changed the branch");
  };
  bad_min_p(sampling(1.0, 1), nan, "min_p NaN");
  bad_min_p(sampling(1.0, 1), -1.0, "min_p -1");
  bad_min_p(sampling(1.0, 1), -std::numeric_limits<double>::denorm_min(),
            "min_p just below 0");
  bad_min_p(sampling(1.0, 1), 1.5, "min_p 1.5");
  bad_min_p(sampling(1.0, 1), std::nextafter(1.0, 2.0), "min_p nextafter(1, 2)");
  bad_min_p(sampling(1.0, 1), inf, "min_p inf");
  bad_min_p(sampling(0.0, 1), nan, "min_p NaN under greedy");
  bad_min_p(sampling(1.0, 0), nan, "min_p NaN with max_tokens 0");
  bad_min_p(sampling(1.0, 1, 0, 0.0), nan, "bad top_p and min_p", "top_p");
  bad_min_p(sampling(1.0, 1, 0, 1.0, {32}), nan,
            "bad min_p before a bad stop token");
  // -0, 0 and 1 are accepted.
  for (const double min_p : {-0.0, 0.0, 1.0}) {
    SamplingConfig edge_config = sampling(1.0, 1);
    edge_config.min_p = min_p;
    Branch accepted = take(runtime.fork(root), "min_p edge fork");
    take(runtime.advance(accepted, pattern(6, 1)), "min_p edge advance");
    sample(runtime, accepted, edge_config, "min_p edge value accepted");
  }
  rejected(sampling(1.0, 1, 0, 1.0, {32}), ErrorCode::InvalidToken,
           "stop token outside the vocabulary");
  rejected(sampling(1.0, 5), ErrorCode::PositionLimit,
           "max_tokens beyond max_position");
  rejected(sampling(1.0, 5, 0, 1.0, {0, 1, 2}), ErrorCode::PositionLimit,
           "PositionLimit even with stop tokens");
  // max_tokens up to the limit, and a stop token at the last id, are fine.
  Branch edge = take(runtime.fork(root), "edge fork");
  take(runtime.advance(edge, pattern(6, 1)), "edge advance");
  sample(runtime, edge, sampling(1.0, 4, 0, 1.0, {31}), "up to the limit");
  require(view(runtime, edge).position <= 10, "position beyond the limit");

  // Handle errors come first, as for advance.
  Branch empty;
  require_error(runtime.sample_and_advance(empty, sampling(-1.0, 1)),
                ErrorCode::InvalidHandle, "empty branch");
  Runtime other(make_config(StorageMode::Shared, 0));
  const Snapshot other_root = take(other.root_snapshot(), "other root");
  Branch foreign = take(other.fork(other_root), "foreign");
  require_error(runtime.sample_and_advance(foreign, sampling(1.0, 1)),
                ErrorCode::WrongRuntime, "branch of another runtime");
  require_error(runtime.fork(other_root, clone()), ErrorCode::WrongRuntime,
                "fork of another runtime's snapshot");
  require_error(runtime.fork(Snapshot{}, clone()), ErrorCode::InvalidHandle,
                "fork of an empty snapshot");
  Branch discarded = take(runtime.fork(root), "to discard");
  discard(runtime, discarded);
  require_error(runtime.sample_and_advance(discarded, sampling(1.0, 1)),
                ErrorCode::StaleHandle, "discarded branch");
  Branch kept = take(runtime.fork(root), "to keep");
  keep(runtime, kept);
  require_error(runtime.sample_and_advance(kept, sampling(1.0, 1)),
                ErrorCode::StaleHandle, "kept branch");
  Runtime moved = std::move(other);
  require_error(other.sample_and_advance(foreign, sampling(1.0, 1)),  // NOLINT
                ErrorCode::InvalidHandle, "moved-from runtime");
  require_error(other.fork(other_root, clone()),  // NOLINT
                ErrorCode::InvalidHandle, "fork on a moved-from runtime");

  // A vocabulary above 2^23 cannot be sampled.
  Config large = make_config(StorageMode::Shared, 0);
  large.vocabulary_size = (1U << 23) + 1U;
  Runtime large_runtime(large);
  const Snapshot large_root = take(large_runtime.root_snapshot(), "large root");
  Branch large_branch = take(large_runtime.fork(large_root), "large fork");
  require_error(large_runtime.sample_and_advance(large_branch, sampling(1.0, 1)),
                ErrorCode::InvalidArgument, "vocabulary above 2^23");
  // A bad min_p is reported before the vocabulary.
  SamplingConfig large_bad_min_p = sampling(1.0, 1);
  large_bad_min_p.min_p = -1.0;
  const Result<SampleResult> large_result =
      large_runtime.sample_and_advance(large_branch, large_bad_min_p);
  require_error(large_result, ErrorCode::InvalidArgument,
                "bad min_p and vocabulary above 2^23");
  require(large_result.error().message.find("min_p") != std::string::npos,
          "bad min_p and vocabulary above 2^23: message " +
              large_result.error().message);
}

// --- Early stop with the window ----------------------------------------------

// A stop after `a` fed tokens, in a call allowed `max_tokens`, on a ring still
// shared with the snapshot (first generation after a Shared fork) or private
// to the branch (second generation). The branch must match an uninterrupted
// public advance of the same tokens, leave the snapshot and a sibling
// unchanged, and continue correctly.
void window_stop_case(const Runtime& runtime,
                      const Snapshot& p,
                      std::size_t a,
                      std::uint32_t max_tokens,
                      bool private_ring,
                      const std::string& context) {
  const StateView p_view = view(runtime, p);
  const std::vector<float> p_logits = logits(runtime, p);
  const SamplingConfig warm_up = sampling(1.0, 2);
  const SamplingConfig probe_config =
      sampling(1.0, static_cast<std::uint32_t>(a + 1));

  // Choose a seed whose (a+1)-th token does not occur before it, so that it
  // stops the call after exactly `a` tokens.
  std::uint64_t seed = 1;
  Tokens warm_tokens;
  Tokens probe_tokens;
  for (;; ++seed) {
    require(seed < 200, context + ": no seed gives a clean stop");
    Branch probe = take(runtime.fork(p, seeded(seed)), "probe");
    warm_tokens.clear();
    if (private_ring) {
      warm_tokens = sample(runtime, probe, warm_up, "probe warm-up").tokens;
    }
    probe_tokens = sample(runtime, probe, probe_config, "probe").tokens;
    discard(runtime, probe);
    const TokenId last = probe_tokens.back();
    if (std::find(probe_tokens.begin(), probe_tokens.end() - 1, last) ==
        probe_tokens.end() - 1) {
      break;
    }
  }
  const Tokens fed(probe_tokens.begin(),
                   probe_tokens.begin() + static_cast<std::ptrdiff_t>(a));
  const TokenId stop = probe_tokens.back();

  Branch sibling = take(runtime.fork(p, clone()), "sibling");
  const StateView sibling_view = view(runtime, sibling);
  Branch branch = take(runtime.fork(p, seeded(seed)), "branch");
  if (private_ring) {
    sample(runtime, branch, warm_up, context + ": warm-up");
  }
  const SamplingStream before = stream(runtime, branch);
  const SampleResult result =
      sample(runtime, branch,
             sampling(1.0, max_tokens, 0, 1.0, {stop}), context + ": stop");
  require(result.tokens == fed && result.stop_token == stop,
          context + ": the call did not stop after the chosen token");
  require(result.position == p_view.position + warm_tokens.size() + a,
          context + ": wrong position after the stop");
  require(stream(runtime, branch).draws == before.draws + a + 1,
          context + ": wrong draw count after the stop");

  Branch oracle = take(runtime.fork(p, clone()), "oracle");
  take(runtime.advance(oracle, warm_tokens), "oracle warm-up");
  const AdvanceResult straight = take(runtime.advance(oracle, fed), "oracle");
  const StateView branch_view = view(runtime, branch);
  const StateView oracle_view = view(runtime, oracle);
  require(same_model_view(branch_view, oracle_view),
          context + ": state differs from an uninterrupted advance");
  require(branch_view.window_state == oracle_view.window_state,
          context + ": window differs from an uninterrupted advance");
  require(same_bits(result.logits, straight.logits) &&
              same_bits(logits(runtime, branch), straight.logits),
          context + ": logits differ from an uninterrupted advance");
  require(same_view(view(runtime, p), p_view) &&
              same_bits(logits(runtime, p), p_logits),
          context + ": snapshot changed");
  require(same_view(view(runtime, sibling), sibling_view),
          context + ": sibling changed");

  const std::size_t window = runtime.config().window_tokens;
  const Tokens next = pattern(window + 2, static_cast<TokenId>(a + 3));
  const AdvanceResult continued = take(runtime.advance(branch, next), "next");
  const AdvanceResult expected = take(runtime.advance(oracle, next), "next");
  require(same_bits(continued.logits, expected.logits) &&
              same_model_view(view(runtime, branch), view(runtime, oracle)),
          context + ": the following advance diverged");
  const AdvanceResult sibling_next = take(runtime.advance(sibling, next), "sib");
  Branch fresh = take(runtime.fork(p, clone()), "fresh");
  require(same_bits(sibling_next.logits,
                    take(runtime.advance(fresh, next), "fresh").logits),
          context + ": the sibling's next advance diverged");
}

std::size_t test_window_early_stop_grid() {
  constexpr std::size_t kPage = 3;
  std::size_t cases = 0;
  for (const auto mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
    for (const std::size_t w : {std::size_t{1}, std::size_t{3}, std::size_t{5}}) {
      Runtime runtime(make_config(mode, w, kPage));
      const std::set<std::size_t> prefixes = {0,     w - 1, w,        w + 1,
                                              2 * w - 1, 2 * w, 2 * w + 1};
      const std::set<std::size_t> fed_counts = {0, 1, w - 1, w, w + 1};
      for (const std::size_t prefix : prefixes) {
        const Snapshot p = snapshot_at(runtime, pattern(prefix, 4));
        for (const std::size_t a : fed_counts) {
          for (const std::size_t max_tokens : {a + 1, a + w + 2}) {
            for (const bool private_ring : {false, true}) {
              const std::string context =
                  std::string(mode_name(mode)) + " W " + std::to_string(w) +
                  " p " + std::to_string(prefix) + " a " + std::to_string(a) +
                  " max " + std::to_string(max_tokens) +
                  (private_ring ? " private ring" : " shared ring");
              window_stop_case(runtime, p, a,
                               static_cast<std::uint32_t>(max_tokens),
                               private_ring, context);
              ++cases;
            }
          }
        }
      }
    }
  }
  return cases;
}

// --- G4: golden fork tree -----------------------------------------------------

struct GoldenBranch {
  const char* name;
  std::uint64_t seed;
  std::uint64_t stream_id;
  Tokens tokens_w0;
  Tokens tokens_w3;
  std::optional<TokenId> stop_w0;
  std::optional<TokenId> stop_w3;
};

struct TreeBranch {
  std::string name;
  SamplingStream stream;
  SampleResult result;
};

// prompt -> KEEP P; Split children c0 (kept as Q) and c1 of P, a Clone and a
// Seed child of P; Split children d0 (kept as U) and d1 (greedy) of Q, e0 of
// U (depth three below P); a Clone child of Q that samples and is kept as V,
// and V's Split child f0; and a child of P that meets a stop token.
std::vector<TreeBranch> run_fork_tree(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  std::vector<TreeBranch> out;
  const auto run = [&](const std::string& name, Branch& branch,
                       const SamplingConfig& config) {
    TreeBranch record{name, stream(runtime, branch), {}};
    record.result = sample(runtime, branch, config, name);
    out.push_back(std::move(record));
  };
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch prompt = take(runtime.fork(root), "prompt");
  take(runtime.advance(prompt, Tokens{3, 1, 4, 1, 5, 9, 2}), "prompt advance");
  const Snapshot p = keep(runtime, prompt);

  Branch c0 = take(runtime.fork(p), "c0");
  run("c0", c0, sampling(1.0, 4));
  const Snapshot q = keep(runtime, c0);
  Branch c1 = take(runtime.fork(p), "c1");
  run("c1", c1, sampling(0.7, 4, 8));
  Branch clone_p = take(runtime.fork(p, clone()), "clone of p");
  run("clone_p", clone_p, sampling(1.0, 4));
  Branch seed_p = take(runtime.fork(p, seeded(0x5EED)), "seed of p");
  run("seed_p", seed_p, sampling(1.0, 4, 0, 0.9));

  Branch d0 = take(runtime.fork(q), "d0");
  run("d0", d0, sampling(1.3, 3));
  const Snapshot u = keep(runtime, d0);
  Branch d1 = take(runtime.fork(q), "d1");
  run("d1", d1, sampling(0.0, 3));
  Branch e0 = take(runtime.fork(u), "e0");
  run("e0", e0, sampling(1.0, 3));

  Branch clone_q = take(runtime.fork(q, clone()), "clone of q");
  run("clone_q", clone_q, sampling(1.0, 2));
  const Snapshot v = keep(runtime, clone_q);
  Branch f0 = take(runtime.fork(v), "f0");
  run("f0", f0, sampling(1.0, 2));

  Branch stop_p = take(runtime.fork(p), "stop of p");
  run("stop_p", stop_p, sampling(2.0, 6, 0, 1.0, {9, 24}));
  return out;
}

// {name, seed, stream_id, tokens with W = 0, tokens with W = 3, stop token
// with W = 0, stop token with W = 3}. The streams do not depend on W or the
// storage mode; the tokens depend on W only.
const GoldenBranch kGoldenTree[] = {
    {"c0", 0x0000000000000000ULL, 0x1467EBB6D29C78EDULL,
     {4, 20, 16, 1},
     {15, 7, 8, 20},
     std::nullopt, std::nullopt},
    {"c1", 0x0000000000000000ULL, 0xE14803C605F124BEULL,
     {29, 16, 27, 17},
     {24, 28, 22, 25},
     std::nullopt, std::nullopt},
    {"clone_p", 0x0000000000000000ULL, 0x8982A0976ABF51C0ULL,
     {4, 14, 27, 11},
     {10, 31, 23, 18},
     std::nullopt, std::nullopt},
    {"seed_p", 0x0000000000005EEDULL, 0x0000000000000000ULL,
     {4, 14, 27, 7},
     {18, 13, 17, 20},
     std::nullopt, std::nullopt},
    {"d0", 0x0000000000000000ULL, 0x28C8C381725FE40AULL,
     {20, 12, 5},
     {2, 21, 5},
     std::nullopt, std::nullopt},
    {"d1", 0x0000000000000000ULL, 0xCAD56CCAA01AB6B5ULL,
     {26, 15, 16},
     {30, 15, 27},
     std::nullopt, std::nullopt},
    {"e0", 0x0000000000000000ULL, 0xE2392843B9315B5EULL,
     {19, 13, 15},
     {14, 26, 11},
     std::nullopt, std::nullopt},
    {"clone_q", 0x0000000000000000ULL, 0x1467EBB6D29C78EDULL,
     {26, 15},
     {7, 14},
     std::nullopt, std::nullopt},
    {"f0", 0x0000000000000000ULL, 0x65A0F4FEA0EB9DDFULL,
     {16, 9},
     {28, 21},
     std::nullopt, std::nullopt},
    {"stop_p", 0x0000000000000000ULL, 0x3720C54E43A89D8CULL,
     {4, 4},
     {12, 13, 18},
     9, 24},
};

std::string tokens_text(const Tokens& tokens) {
  std::string text = "{";
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    text += (index == 0 ? "" : ", ") + std::to_string(tokens[index]);
  }
  return text + "}";
}

std::string hex(std::uint64_t value) {
  static const char digits[] = "0123456789ABCDEF";
  std::string text = "0x";
  for (int shift = 60; shift >= 0; shift -= 4) {
    text += digits[(value >> shift) & 0xFU];
  }
  return text + "ULL";
}

std::string stop_text(const std::optional<TokenId>& stop) {
  return stop ? std::to_string(*stop) : std::string("std::nullopt");
}

void print_golden_tree() {
  const auto w0 = run_fork_tree(StorageMode::Shared, 0);
  const auto w3 = run_fork_tree(StorageMode::Shared, 3);
  for (std::size_t index = 0; index < w0.size(); ++index) {
    std::cout << "    {\"" << w0[index].name << "\", "
              << hex(w0[index].stream.seed) << ", "
              << hex(w0[index].stream.stream_id) << ",\n     "
              << tokens_text(w0[index].result.tokens) << ",\n     "
              << tokens_text(w3[index].result.tokens) << ",\n     "
              << stop_text(w0[index].result.stop_token) << ", "
              << stop_text(w3[index].result.stop_token) << "},\n";
  }
}

void test_golden_fork_tree() {
  for (const auto mode : {StorageMode::Shared, StorageMode::EagerCopy}) {
    for (const std::size_t window : {std::size_t{0}, std::size_t{3}}) {
      const std::string context = std::string("G4 ") + mode_name(mode) +
                                  " window " + std::to_string(window);
      const auto tree = run_fork_tree(mode, window);
      require(tree.size() == std::size(kGoldenTree),
              context + ": tree size changed");
      for (std::size_t index = 0; index < tree.size(); ++index) {
        const TreeBranch& got = tree[index];
        const GoldenBranch& want = kGoldenTree[index];
        const std::string where = context + " " + want.name;
        require(got.name == want.name, where + ": branch order changed");
        require(got.stream.seed == want.seed &&
                    got.stream.stream_id == want.stream_id,
                where + ": stream " + hex(got.stream.seed) + " " +
                    hex(got.stream.stream_id) + " differs from the golden");
        const Tokens& tokens = window == 0 ? want.tokens_w0 : want.tokens_w3;
        const auto& stop = window == 0 ? want.stop_w0 : want.stop_w3;
        require(got.result.tokens == tokens && got.result.stop_token == stop,
                where + ": tokens " + tokens_text(got.result.tokens) +
                    " stop " + stop_text(got.result.stop_token) +
                    " differ from the golden");
      }
    }
  }
}

// --- Threads ------------------------------------------------------------------

// Several threads fork one snapshot with Split and sample concurrently. Every
// child gets a distinct index, so the streams are exactly the first N
// children of the snapshot in some order.
void test_concurrent_split_forks() {
  constexpr int kThreads = 4;
  constexpr int kForks = 25;
  Runtime runtime(make_config(StorageMode::Shared, 3, 2));
  const Snapshot p = snapshot_at(runtime, pattern(5, 2));
  const SamplingStream parent = stream(runtime, p);
  std::vector<std::vector<std::uint64_t>> ids(kThreads);
  std::vector<std::string> errors(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t] {
      try {
        for (int index = 0; index < kForks; ++index) {
          Branch branch = take(runtime.fork(p), "thread fork");
          ids[static_cast<std::size_t>(t)].push_back(
              stream(runtime, branch).stream_id);
          sample(runtime, branch, sampling(1.0, 3), "thread sample");
          if (index % 3 == 0) {
            Snapshot kept = keep(runtime, branch);
            Branch child = take(runtime.fork(kept), "thread child");
            sample(runtime, child, sampling(0.8, 2), "thread child sample");
          }
        }
      } catch (const std::exception& exception) {
        errors[static_cast<std::size_t>(t)] = exception.what();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& error : errors) {
    require(error.empty(), "thread failed: " + error);
  }
  std::set<std::uint64_t> seen;
  for (const auto& list : ids) {
    seen.insert(list.begin(), list.end());
  }
  std::set<std::uint64_t> expected;
  for (std::uint64_t k = 0; k < kThreads * kForks; ++k) {
    expected.insert(split_stream(parent, k).stream_id);
  }
  require(seen == expected,
          "concurrent Split forks repeated or skipped an index");
}

// --- Backend interface ----------------------------------------------------------

// A small deterministic backend. With `sampling` false it keeps the default
// has_logits and sample_and_advance of detail::Backend; with `nan_at` set its
// logits contain a NaN at that position.
class TestBackendState final : public branchforge::detail::BackendState {
 public:
  Tokens tokens;
};

class TestBackend final : public branchforge::detail::Backend {
 public:
  static constexpr std::uint32_t kVocabulary = 16;

  TestBackend(bool sampling, std::optional<std::size_t> nan_at)
      : sampling_(sampling), nan_at_(nan_at) {}

  Result<std::shared_ptr<branchforge::detail::BackendState>> make_root()
      override {
    return std::shared_ptr<branchforge::detail::BackendState>(
        std::make_shared<TestBackendState>());
  }

  Result<std::shared_ptr<branchforge::detail::BackendState>> fork(
      const branchforge::detail::BackendState& source) override {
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
      if (checkpoint && checkpoint(index + 1) !=
                            branchforge::detail::AdvanceCheck::Continue) {
        return branchforge::Error{ErrorCode::ResourceExhausted, "checkpoint"};
      }
    }
    state.tokens = std::move(staged);
    return AdvanceResult{state.tokens.size(), logits_of(state.tokens)};
  }

  bool has_logits(
      const branchforge::detail::BackendState& state) const override {
    if (!sampling_) {
      return Backend::has_logits(state);
    }
    return true;
  }

  Result<AdvanceResult> sample_and_advance(
      branchforge::detail::BackendState& state_ref,
      std::size_t max_tokens,
      const branchforge::detail::TokenChooser& chooser,
      const branchforge::detail::AdvanceCheckpoint& checkpoint) override {
    if (!sampling_) {
      return Backend::sample_and_advance(state_ref, max_tokens, chooser,
                                         checkpoint);
    }
    using Kind = branchforge::detail::TokenChoice::Kind;
    auto& state = static_cast<TestBackendState&>(state_ref);
    Tokens staged = state.tokens;
    for (std::size_t fed = 0; fed < max_tokens; ++fed) {
      const std::vector<float> logits = logits_of(staged);
      const branchforge::detail::TokenChoice choice = chooser(logits);
      if (choice.kind == Kind::Fail) {
        return branchforge::Error{ErrorCode::InternalFailure, "chooser failed"};
      }
      if (choice.kind == Kind::Stop) {
        break;
      }
      staged.push_back(choice.token);
      if (checkpoint &&
          checkpoint(fed + 1) != branchforge::detail::AdvanceCheck::Continue) {
        return branchforge::Error{ErrorCode::ResourceExhausted, "checkpoint"};
      }
    }
    state.tokens = std::move(staged);
    return AdvanceResult{state.tokens.size(), logits_of(state.tokens)};
  }

  StateView view(const branchforge::detail::BackendState& state_ref)
      const override {
    const auto& state = static_cast<const TestBackendState&>(state_ref);
    StateView out;
    out.position = state.tokens.size();
    out.attention_tokens = state.tokens;
    return out;
  }

  std::uint64_t engine_state_bytes() const override { return 0; }

 private:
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

  bool sampling_;
  std::optional<std::size_t> nan_at_;
};

Runtime backend_runtime(bool sampling_enabled,
                        std::optional<std::size_t> nan_at = std::nullopt,
                        std::shared_ptr<TestHooks> hooks = {}) {
  Config config;
  config.vocabulary_size = TestBackend::kVocabulary;
  config.test_hooks = std::move(hooks);
  return take(branchforge::detail::RuntimeFactory::create(
                  config, std::make_shared<TestBackend>(sampling_enabled, nan_at)),
              "backend runtime");
}

// Streams work on a backend runtime without any backend support for
// sampling, and the default backend virtuals reject sampling.
void test_backend_streams_and_defaults() {
  Runtime runtime = backend_runtime(false);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const StateView root_view = view(runtime, root);
  require(same_stream_values(root_view.sampling, 0, 0, 0),
          "backend root stream is not (0, 0, 0)");
  Branch a = take(runtime.fork(root), "split a");
  Branch b = take(runtime.fork(root), "split b");
  require(same_stream(stream(runtime, a), split_stream(root_view.sampling, 0)) &&
              same_stream(stream(runtime, b), split_stream(root_view.sampling, 1)),
          "backend Split streams are wrong");
  const Snapshot other_root = take(runtime.root_snapshot(), "other root");
  Branch c = take(runtime.fork(other_root), "split c");
  require(same_stream(stream(runtime, c), split_stream(root_view.sampling, 2)),
          "backend root handles do not share the Split counter");
  Branch cloned = take(runtime.fork(root, clone()), "clone");
  Branch seeded_branch = take(runtime.fork(root, seeded(12)), "seed");
  require(same_stream(stream(runtime, cloned), root_view.sampling) &&
              same_stream_values(stream(runtime, seeded_branch), 12, 0, 0),
          "backend Clone or Seed stream is wrong");
  require_error(runtime.fork(root, ForkOptions{StreamMode::Clone, 1}),
                ErrorCode::InvalidArgument, "backend Clone with a seed");
  take(runtime.advance(a, Tokens{1, 2}), "advance a");
  const SamplingStream a_stream = stream(runtime, a);
  const Snapshot kept = keep(runtime, a);
  require(same_stream(view(runtime, kept).sampling, a_stream),
          "backend KEEP lost the stream");
  Branch d = take(runtime.fork(kept), "split of kept");
  require(same_stream(stream(runtime, d), split_stream(a_stream, 0)),
          "backend kept snapshot did not restart its counter");
  require(same_view(view(runtime, root), root_view),
          "backend forks changed the root view");

  require_error(runtime.sample_and_advance(d, sampling(1.0, 1)),
                ErrorCode::InvalidArgument, "backend without logits");
  const auto zero = runtime.sample_and_advance(d, sampling(1.0, 0));
  require_error(zero, ErrorCode::InternalFailure,
                "backend without sampling support");
  require(stream(runtime, d).draws == 0 && view(runtime, d).position == 2,
          "rejected backend sampling changed the branch");
}

// Generation through Backend::sample_and_advance: the same choices as the
// public loop, all-or-nothing on a chooser failure (NaN logits, the
// InternalFailure path) and on an injected failure.
void test_backend_generation() {
  {
    Runtime runtime = backend_runtime(true);
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch whole = take(runtime.fork(root, seeded(4)), "whole");
    Branch loop = take(runtime.fork(root, seeded(4)), "loop");
    const SamplingConfig config = sampling(0.9, 7, 0, 1.0, {15});
    const SampleResult r_whole = sample(runtime, whole, config, "backend whole");
    const LoopResult r_loop =
        public_loop(runtime, loop, stream(runtime, loop), config);
    require(same_sample(r_whole, r_loop.result),
            "backend generation differs from the public loop");
    require(same_model_view(view(runtime, whole), view(runtime, loop)) &&
                same_stream(stream(runtime, whole), r_loop.stream),
            "backend generation ended in a different state");
    const SampleResult zero = sample(runtime, whole, sampling(1.0, 0), "zero");
    require(zero.tokens.empty() && same_bits(zero.logits, r_whole.logits),
            "backend max_tokens 0 did not return the current logits");
  }
  {
    // NaN logits at position 3: a generation from position 0 fails at its
    // fourth choice and leaves nothing behind.
    Runtime runtime = backend_runtime(true, 3);
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch branch = take(runtime.fork(root, seeded(4)), "nan");
    const StateView before = view(runtime, branch);
    require_error(runtime.sample_and_advance(branch, sampling(1.0, 6)),
                  ErrorCode::InternalFailure, "NaN logits");
    require(same_view(view(runtime, branch), before),
            "NaN failure changed the branch or its draws");
    const SampleResult ok = sample(runtime, branch, sampling(1.0, 3), "before NaN");
    require(ok.tokens.size() == 3 && stream(runtime, branch).draws == 3,
            "generation up to the NaN position failed");
  }
  {
    auto hooks = std::make_shared<TestHooks>();
    Runtime runtime = backend_runtime(true, std::nullopt, hooks);
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch expected_branch = take(runtime.fork(root, seeded(8)), "expected");
    const SampleResult expected =
        sample(runtime, expected_branch, sampling(1.0, 4), "expected");
    Branch branch = take(runtime.fork(root, seeded(8)), "branch");
    for (std::size_t k = 1; k <= 4; ++k) {
      const StateView before = view(runtime, branch);
      hooks->fail_next_advance_after_tokens(k);
      require_error(runtime.sample_and_advance(branch, sampling(1.0, 4)),
                    ErrorCode::ResourceExhausted, "backend injected failure");
      require(same_view(view(runtime, branch), before),
              "backend injected failure changed the branch");
    }
    require(same_sample(sample(runtime, branch, sampling(1.0, 4), "retry"),
                        expected),
            "backend retry differs");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--print-golden") {
    print_golden_tree();
    return 0;
  }
  std::size_t window_cases = 0;
  g_tracking_available = branchforge_test::allocation_tracking_available();
  if (!g_tracking_available && !branchforge_test::kThreadSanitizerBuild) {
    std::cerr << "branchforge_sampler_tests: allocation tracking does not work "
                 "in a build without ThreadSanitizer\n";
    return 1;
  }
  try {
    for_modes_and_windows("fork stream modes", test_fork_stream_modes);
    test_fork_streams_reproducible();
    for_modes_and_windows("KEEP restarts the counter", test_keep_restarts_counter);
    test_failed_fork_takes_no_index();
    for_modes_and_windows("Split and Clone samples", test_split_and_clone_samples);
    for_modes_and_windows("call splitting", test_call_splitting);
    for_modes_and_windows("min-p generation", test_min_p_generation);
    for_modes_and_windows("stop, greedy and zero", test_stop_greedy_and_zero);
    for_modes_and_windows("failure atomicity", test_failure_atomicity);
    for_modes_and_windows("budget failure", test_budget_failure_mid_generation);
    for_modes_and_windows("large max_tokens", test_large_max_tokens);
    for_modes_and_windows("budget charges fed tokens",
                          test_budget_charges_fed_tokens);
    test_busy();
    test_validation();
    window_cases = test_window_early_stop_grid();
    test_golden_fork_tree();
    test_concurrent_split_forks();
    test_backend_streams_and_defaults();
    test_backend_generation();
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_sampler_tests: " << exception.what() << '\n';
    return 1;
  }
  if (!g_tracking_available) {
    std::cout << "branchforge_sampler_tests: allocation tracking is not "
                 "available in this build; skipped "
              << g_tracking_skipped
              << " checks (largest allocation of a large max_tokens "
                 "generation)\n";
  }
  std::cout << "branchforge_sampler_tests: all "
            << (g_tracking_available ? "" : "other ")
            << "sampler checks passed (" << window_cases
            << " window early-stop cases)\n";
  return 0;
}
