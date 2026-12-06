// Tests of the repetition penalties (SamplingConfig::repeat_penalty,
// frequency_penalty, presence_penalty, penalty_last_n).
//
// The oracle here is written independently of src/: it scans a branch's whole
// history (from inspect) for its last n tokens, counts them, applies the rule
// of docs/REFERENCE.md literally, and samples the result with the frozen 0.4.0
// routine (or, for min-p, which that routine lacks, with the kernel). The
// golden constants were produced once by this implementation and must hold
// unchanged on every compiler, architecture and storage mode; a mismatch is
// never fixed by regenerating them for one platform. Run with --print to show
// the computed digests.

#include "branchforge/branchforge.hpp"

#include "allocation_tracker.hpp"
#include "backend.hpp"
#include "sampler.hpp"
#include "sampler_reference_0_4.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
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
using branchforge::Result;
using branchforge::Runtime;
using branchforge::SampleOperation;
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
using branchforge::detail::PenaltyRule;
using branchforge::detail::SamplingConfigError;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::same_bits;
using branchforge_test::same_model_view;
using branchforge_test::same_stream;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;

bool g_print = false;
bool g_tracking_available = true;
std::size_t g_tracking_skipped = 0;

std::string hex(std::uint64_t value) {
  static const char digits[] = "0123456789ABCDEF";
  std::string text = "0x";
  for (int shift = 60; shift >= 0; shift -= 4) {
    text += digits[(value >> shift) & 0xF];
  }
  return text + "ULL";
}

struct Fnv {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  void mix(std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
      hash ^= (value >> (8 * i)) & 0xFF;
      hash *= 0x100000001b3ULL;
    }
  }
};

// Checks a pinned digest, or prints it with --print.
void pinned(const std::string& name, std::uint64_t got, std::uint64_t want) {
  if (g_print) {
    std::cout << name << ": " << hex(got) << '\n';
    return;
  }
  require(got == want, name + " digest " + hex(got) + " differs from " +
                           hex(want));
}

float f32(std::uint32_t bits) { return std::bit_cast<float>(bits); }
std::uint32_t bits_of(float value) { return std::bit_cast<std::uint32_t>(value); }

// --- The oracle -----------------------------------------------------------------

constexpr double kFloatMax = 0x1.fffffep127;

// trunc(penalty * 2^32), written with std::trunc rather than a conversion.
std::int64_t units_of(double penalty) {
  return static_cast<std::int64_t>(std::trunc(std::ldexp(penalty, 32)));
}

// The rule for one logit, literally.
float literal_penalty(float logit,
                      std::uint64_t count,
                      const SamplingConfig& config) {
  if (count == 0 || !std::isfinite(logit)) {
    return logit;
  }
  double x = static_cast<double>(logit);
  if (x <= 0.0) {
    x = x * config.repeat_penalty;
  } else {
    x = x / config.repeat_penalty;
  }
  const float y = static_cast<float>(std::min(std::max(x, -kFloatMax), kFloatMax));
  const std::int64_t units =
      static_cast<std::int64_t>(count) * units_of(config.frequency_penalty) +
      units_of(config.presence_penalty);
  const double z = static_cast<double>(y) -
                   std::ldexp(static_cast<double>(units), -32);
  return static_cast<float>(std::min(std::max(z, -kFloatMax), kFloatMax));
}

// The logits after the penalties for a branch whose whole history is
// `history`: counts over the last penalty_last_n tokens, found by scanning.
std::vector<float> oracle_penalize(const std::vector<float>& logits,
                                   const Tokens& history,
                                   const SamplingConfig& config) {
  std::vector<std::uint64_t> counts(logits.size(), 0);
  const std::size_t n = config.penalty_last_n;
  const std::size_t start = history.size() > n ? history.size() - n : 0;
  for (std::size_t q = start; q < history.size(); ++q) {
    ++counts.at(history[q]);
  }
  std::vector<float> out(logits.size());
  for (std::size_t i = 0; i < logits.size(); ++i) {
    out[i] = literal_penalty(logits[i], counts[i], config);
  }
  return out;
}

// One token from penalized logits: the frozen 0.4.0 routine, or the kernel
// when min-p is on.
bool oracle_sample(const std::vector<float>& logits,
                   const SamplingConfig& config,
                   std::uint64_t r,
                   TokenId& token) {
  if (config.min_p == 0.0) {
    return branchforge::detail::reference_0_4::sample_token(logits, config, r,
                                                            token);
  }
  return branchforge::detail::sample_token(logits, config, r, token);
}

struct LoopResult {
  SampleResult result;
  SamplingStream stream;
};

// The public-API loop that sample_and_advance must equal: logits from
// advance(branch, {}), the branch's whole history from inspect, the oracle,
// then advance(branch, {token}) unless it is a stop token.
LoopResult oracle_loop(const Runtime& runtime,
                       Branch& branch,
                       SamplingStream stream,
                       const SamplingConfig& config) {
  LoopResult out;
  AdvanceResult current =
      take(runtime.advance(branch, std::span<const TokenId>{}), "loop logits");
  for (std::uint32_t step = 0; step < config.max_tokens; ++step) {
    const Tokens history =
        take(runtime.inspect(branch), "loop inspect").attention_tokens;
    const std::vector<float> penalized =
        oracle_penalize(current.logits, history, config);
    const std::uint64_t r = draw_value(stream);
    ++stream.draws;
    TokenId token = 0;
    require(oracle_sample(penalized, config, r, token),
            "oracle rejected the loop logits");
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

// --- Helpers ----------------------------------------------------------------------

const char* mode_name(StorageMode mode) {
  return mode == StorageMode::Shared ? "shared" : "eager";
}

Config make_config(StorageMode mode,
                   std::size_t window_tokens,
                   std::size_t page_tokens = 3) {
  Config config;
  config.storage_mode = mode;
  config.window_tokens = window_tokens;
  config.attention_page_tokens = page_tokens;
  return config;
}

Tokens pattern(std::size_t count, TokenId salt, std::uint32_t vocabulary = 32) {
  Tokens tokens(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens[index] = static_cast<TokenId>((index * 7U + salt * 5U + 1U) %
                                         vocabulary);
  }
  return tokens;
}

ForkOptions clone() { return ForkOptions{StreamMode::Clone, 0}; }
ForkOptions seeded(std::uint64_t seed) {
  return ForkOptions{StreamMode::Seed, seed};
}

StateView view(const Runtime& runtime, const Branch& branch) {
  return take(runtime.inspect(branch), "inspect branch");
}

SamplingStream stream(const Runtime& runtime, const Branch& branch) {
  return view(runtime, branch).sampling;
}

Snapshot keep(const Runtime& runtime, Branch& branch) {
  auto kept = take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
  require(kept.has_value(), "KEEP returned no snapshot");
  return std::move(*kept);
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

bool same_sample(const SampleResult& left, const SampleResult& right) {
  return left.position == right.position && left.tokens == right.tokens &&
         left.stop_token == right.stop_token &&
         same_bits(left.logits, right.logits);
}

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

SamplingConfig penalized(double temperature,
                         std::uint32_t max_tokens,
                         double repeat,
                         double frequency,
                         double presence,
                         std::uint32_t last_n) {
  SamplingConfig config;
  config.temperature = temperature;
  config.max_tokens = max_tokens;
  config.repeat_penalty = repeat;
  config.frequency_penalty = frequency;
  config.presence_penalty = presence;
  config.penalty_last_n = last_n;
  return config;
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

// --- Kernel-level rule ------------------------------------------------------------

// penalize_logit through the rule of a configuration.
float rule_penalty(float logit,
                   std::uint32_t count,
                   double repeat,
                   double frequency,
                   double presence) {
  SamplingConfig config;
  config.repeat_penalty = repeat;
  config.frequency_penalty = frequency;
  config.presence_penalty = presence;
  return branchforge::detail::penalize_logit(
      logit, count, branchforge::detail::penalty_rule(config));
}

void exact(float logit,
           std::uint32_t count,
           double repeat,
           double frequency,
           double presence,
           std::uint32_t expected_bits,
           const std::string& name) {
  const float got = rule_penalty(logit, count, repeat, frequency, presence);
  require(bits_of(got) == expected_bits,
          name + ": got bits " + hex(bits_of(got)) + ", expected " +
              hex(expected_bits));
  // The independent literal rule agrees.
  SamplingConfig config;
  config.repeat_penalty = repeat;
  config.frequency_penalty = frequency;
  config.presence_penalty = presence;
  const float literal = literal_penalty(logit, count, config);
  require(bits_of(literal) == expected_bits,
          name + ": the literal rule gives bits " + hex(bits_of(literal)));
}

void test_exact_values() {
  exact(2.0F, 1, 2.0, 0.0, 0.0, bits_of(1.0F), "2 / 2 = 1");
  exact(-1.0F, 1, 2.0, 0.0, 0.0, bits_of(-2.0F), "-1 * 2 = -2");
  exact(0.0F, 1, 2.0, 0.0, 0.0, 0x00000000U, "+0 stays +0");
  exact(-0.0F, 1, 2.0, 0.0, 0.0, 0x80000000U, "-0 stays -0");
  exact(-0.0F, 1, 0.5, 0.0, 0.0, 0x80000000U, "-0 * 0.5 stays -0");
  exact(0.0F, 2, 1.0, 0.25, 0.0, bits_of(-0.5F), "+0 - 2 * 0.25");
  // The repeat penalty applies once, presence once, frequency per count.
  exact(4.0F, 3, 1.0, 0.5, 0.25, bits_of(2.25F), "c=3 f=0.5 p=0.25: l - 1.75");
  exact(4.0F, 3, 2.0, 0.5, 0.25, bits_of(0.25F), "4 / 2 - 1.75");
  exact(-4.0F, 3, 2.0, 0.5, 0.25, bits_of(-9.75F), "-4 * 2 - 1.75");
  exact(4.0F, 0, 2.0, 0.5, 0.25, bits_of(4.0F), "count 0 is unchanged");
  // Negative penalties raise a repeated token.
  exact(4.0F, 2, 1.0, -0.5, -0.25, bits_of(5.25F), "boost: 4 + 2 * 0.5 + 0.25");
  exact(-3.0F, 1, 0.5, -1.0, -2.0, bits_of(1.5F), "boost: -3 * 0.5 + 3");
  // Below 2^-32 a frequency or presence penalty truncates to 0.
  exact(1.0F, 5, 1.0, 0x1p-33, -0x1p-33, bits_of(1.0F), "below 2^-32");
  // trunc, not round: 1.5 * 2^-32 counts as 2^-32 (3 * 2^-32 for c = 3),
  // so 2^-28 - 3 * 2^-32 = 13 * 2^-32; rounding would give 2 * 2^-32 per
  // token and 10 * 2^-32.
  exact(0x1p-28F, 3, 1.0, 0x1.8p-32, 0.0, bits_of(0x1.ap-29F),
        "trunc of 1.5 * 2^-32");
  exact(0x1p-28F, 1, 1.0, 0.0, -0x1.8p-32, bits_of(0x1.1p-28F),
        "trunc toward zero of -1.5 * 2^-32");

  // Rounding to float between the steps. -1 * (1 + 2^-30) rounds to -1 in
  // float; adding back 1 (presence -1) gives +0. A fused multiply-add of the
  // same operands would give -2^-30.
  const double rp = 1.0 + 0x1p-30;
  exact(-1.0F, 1, rp, 0.0, -1.0, 0x00000000U, "two-step rounding");
  const float fused = static_cast<float>(std::fma(-1.0, rp, 1.0));
  require(fused == -0x1p-30F,
          "the fused form of the two-step case is not -2^-30: the case no "
          "longer distinguishes them");
  // The same for a division: 3 / (1 + 2^-30) rounds to 3 in float.
  exact(3.0F, 1, rp, 0.0, 3.0, 0x00000000U, "two-step rounding, division");

  // c * frequency + presence above 2^53: (2^40 - 1) * 2^20 + 1 is not a
  // double; it rounds to 2^60 - 2^20, and the result to float.
  exact(0.0F, 1U << 20, 1.0, 256.0 - 0x1p-32, 0x1p-32, bits_of(-0x1p28F),
        "units above 2^53");
  exact(1e30F, 1U << 20, 1.0, 256.0, 256.0, bits_of(1e30F),
        "large logit, largest penalty");
  // Denormal logits.
  exact(f32(1), 1, 2.0, 0.0, 0.0, 0x00000000U,
        "smallest denormal / 2 rounds to even (+0)");
  exact(f32(3), 1, 2.0, 0.0, 0.0, 0x00000002U, "3 * 2^-149 / 2 rounds to even");
  exact(f32(0x80000001U), 1, 2.0, 0.0, 0.0, 0x80000002U,
        "negative denormal * 2");
  exact(f32(1), 1, 0.5, 0.0, 0.0, 0x00000002U, "denormal / 0.5");
  exact(f32(0x007FFFFFU), 1, 1.0, 0.0, 0x1p-32, bits_of(-0x1p-32F),
        "largest denormal - 2^-32");
  // The clamp at +-FLT_MAX.
  const float max = std::numeric_limits<float>::max();
  exact(-max, 1, 2.0, 0.0, 0.0, bits_of(-max), "-FLT_MAX * 2 clamps");
  exact(max, 1, 0x1p-8, 0.0, 0.0, bits_of(max), "FLT_MAX / 2^-8 clamps");
  exact(-max, 1, 0x1p8, 256.0, 256.0, bits_of(-max),
        "-FLT_MAX * 256 - penalty clamps");
  exact(max, 1, 1.0, -256.0, -256.0, bits_of(max), "FLT_MAX + 512 stays");
  // Non-finite logits are copied unchanged, bit for bit.
  for (const std::uint32_t special :
       {0xFF800000U, 0x7F800000U, 0x7FC00000U, 0xFFC00001U, 0x7F800001U}) {
    for (const std::uint32_t count : {0U, 1U, 7U}) {
      exact(f32(special), count, 2.0, 1.0, 1.0, special,
            "non-finite " + hex(special));
    }
  }

  // apply_penalties is penalize_logit per token.
  const std::vector<float> logits = {1.0F, -2.0F, 0.5F, f32(0xFF800000U)};
  const std::vector<std::uint32_t> counts = {0, 2, 1, 5};
  std::vector<float> out(4, 99.0F);
  SamplingConfig config = penalized(1.0, 1, 2.0, 0.5, 0.25, 64);
  branchforge::detail::apply_penalties(
      logits, counts, branchforge::detail::penalty_rule(config), out);
  require(same_bits(out, oracle_penalize(logits, Tokens{1, 1, 2, 3, 3, 3, 3, 3},
                                         config)),
          "apply_penalties differs from the literal rule");
}

void test_active_rule() {
  using branchforge::detail::penalties_active;
  SamplingConfig config;
  require(!penalties_active(config), "the default configuration is active");
  const auto active = [](double repeat, double frequency, double presence,
                         std::uint32_t last_n) {
    return penalties_active(
        penalized(1.0, 1, repeat, frequency, presence, last_n));
  };
  require(!active(1.0, 0.0, 0.0, 64), "neutral values are active");
  require(!active(1.0, 0x1p-33, -0x1p-33, 64), "values below 2^-32 are active");
  require(!active(1.0, -0.0, -0.0, 64), "-0 penalties are active");
  require(!active(2.0, 1.0, 1.0, 0), "penalty_last_n 0 is active");
  require(active(2.0, 0.0, 0.0, 1), "repeat_penalty 2 is inactive");
  require(active(1.0 + 0x1p-52, 0.0, 0.0, 1), "repeat_penalty 1 + eps is inactive");
  require(active(1.0, 0x1p-32, 0.0, 1), "frequency 2^-32 is inactive");
  require(active(1.0, 0.0, -0x1p-32, 1), "presence -2^-32 is inactive");
}

// Generated cases of the rule and of sampling penalized logits, reduced to
// digests. Inputs are bit patterns and exact constants only.
void test_kernel_digests() {
  const std::uint32_t specials[] = {
      0x00000000U, 0x80000000U, 0x00000001U, 0x807FFFFFU, 0x7F7FFFFFU,
      0xFF7FFFFFU, 0xFF800000U, 0x7F800000U, 0x7FC00000U, 0x3F800000U,
      0xBF800000U, 0x3F800001U, 0xBF7FFFFFU};
  const double repeats[] = {1.0,       2.0,          0.5,           0x1p-8,
                            0x1p8,     1.1,          1.3,           0.7,
                            1.0 + 0x1p-30, 1.0000001, 255.99, 0.0039063};
  const double additive[] = {0.0,  0.5,   -0.5,        1.75,  256.0, -256.0,
                             0x1p-32, -0x1p-32, 0.1, -0.3, 0x1.8p-32,
                             256.0 - 0x1p-32, 1e-10, 3.0};
  const std::uint32_t counts[] = {0, 1, 2, 3, 7, 64, 1000, 1U << 20};
  std::uint64_t state = 0x5EED;
  const auto next = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
  };
  Fnv rule_digest;
  for (int c = 0; c < 20000; ++c) {
    const std::uint64_t r = next();
    std::uint32_t bits = 0;
    switch (r % 4) {
      case 0:
        bits = specials[(r >> 3) % std::size(specials)];
        break;
      case 1:  // any bit pattern
        bits = static_cast<std::uint32_t>(next());
        break;
      case 2:  // magnitudes in [2^-7, 2^8)
        bits = static_cast<std::uint32_t>((((r >> 40) & 1) << 31) |
                                          ((120 + (r >> 8) % 15) << 23) |
                                          ((r >> 20) & 0x7FFFFF));
        break;
      default:  // integers from -20 to 20
        bits = bits_of(static_cast<float>(static_cast<int>((r >> 8) % 41) - 20));
        break;
    }
    const std::uint32_t count = counts[next() % std::size(counts)];
    const double repeat = repeats[next() % std::size(repeats)];
    const double frequency = additive[next() % std::size(additive)];
    const double presence = additive[next() % std::size(additive)];
    const float got = rule_penalty(f32(bits), count, repeat, frequency, presence);
    SamplingConfig config;
    config.repeat_penalty = repeat;
    config.frequency_penalty = frequency;
    config.presence_penalty = presence;
    const float literal = literal_penalty(f32(bits), count, config);
    require(bits_of(got) == bits_of(literal),
            "rule case " + std::to_string(c) + " differs from the literal rule");
    rule_digest.mix(bits_of(got));
  }
  pinned("kernel rule", rule_digest.hash, 0x95CE4F47FACD7DD3ULL);

  // Penalized sampling: vocabularies of 1 to 64, counts, every step of the
  // kernel. Tokens (or ~0 for a rejection) are digested.
  Fnv sample_digest;
  const double temperatures[] = {1.0, 0.0, 0.7, 2.5, 1e-6};
  const double top_ps[] = {1.0, 0.9, 0.5};
  const double min_ps[] = {0.0, 0.0, 0.1};
  for (int c = 0; c < 4000; ++c) {
    const std::size_t vocabulary = 1 + next() % 64;
    std::vector<float> logits(vocabulary);
    std::vector<std::uint32_t> token_counts(vocabulary);
    for (std::size_t i = 0; i < vocabulary; ++i) {
      const std::uint64_t r = next();
      if (r % 16 == 0) {
        // Finite specials only (the first six), so most cases sample.
        logits[i] = f32(specials[(r >> 4) % 6]);
      } else if (r % 16 == 1) {
        logits[i] = f32(0xFF800000U);
      } else {
        // Multiples of 2^-8 in [-7.8, 7.8]: exact.
        logits[i] =
            static_cast<float>(static_cast<int>((r >> 8) % 4001) - 2000) /
            256.0F;
      }
      token_counts[i] = static_cast<std::uint32_t>(next() % 3 == 0 ? next() % 5 : 0);
    }
    SamplingConfig config;
    config.temperature = temperatures[next() % std::size(temperatures)];
    config.top_k = next() % 4 == 0 ? static_cast<std::uint32_t>(next() % 8) : 0;
    config.top_p = top_ps[next() % std::size(top_ps)];
    config.min_p = min_ps[next() % std::size(min_ps)];
    config.repeat_penalty = repeats[next() % std::size(repeats)];
    config.frequency_penalty = additive[next() % std::size(additive)];
    config.presence_penalty = additive[next() % std::size(additive)];
    std::vector<float> out(vocabulary);
    branchforge::detail::apply_penalties(
        logits, token_counts, branchforge::detail::penalty_rule(config), out);
    TokenId token = 0;
    if (branchforge::detail::sample_token(out, config, next(), token)) {
      sample_digest.mix(token);
    } else {
      sample_digest.mix(~0ULL);
    }
  }
  pinned("kernel penalized sampling", sample_digest.hash, 0xA25B59277CA6505BULL);
}

// --- Validation -----------------------------------------------------------------------

void test_config_rules() {
  using E = SamplingConfigError;
  using branchforge::detail::check_sampling_config;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  struct Rule {
    const char* name;
    double repeat;
    double frequency;
    double presence;
    std::uint32_t last_n;
    E expected;
  };
  const Rule rules[] = {
      {"defaults", 1.0, 0.0, 0.0, 64, E::None},
      {"repeat 2^-8", 0x1p-8, 0.0, 0.0, 64, E::None},
      {"repeat 2^8", 0x1p8, 0.0, 0.0, 64, E::None},
      {"repeat below 2^-8", std::nextafter(0x1p-8, 0.0), 0.0, 0.0, 64,
       E::RepeatPenalty},
      {"repeat above 2^8", std::nextafter(0x1p8, 1e9), 0.0, 0.0, 64,
       E::RepeatPenalty},
      {"repeat 0", 0.0, 0.0, 0.0, 64, E::RepeatPenalty},
      {"repeat -1", -1.0, 0.0, 0.0, 64, E::RepeatPenalty},
      {"repeat NaN", nan, 0.0, 0.0, 64, E::RepeatPenalty},
      {"repeat inf", inf, 0.0, 0.0, 64, E::RepeatPenalty},
      {"frequency 256", 1.0, 256.0, 0.0, 64, E::None},
      {"frequency -256", 1.0, -256.0, 0.0, 64, E::None},
      {"frequency above 256", 1.0, std::nextafter(256.0, 1e9), 0.0, 64,
       E::FrequencyPenalty},
      {"frequency below -256", 1.0, std::nextafter(-256.0, -1e9), 0.0, 64,
       E::FrequencyPenalty},
      {"frequency NaN", 1.0, nan, 0.0, 64, E::FrequencyPenalty},
      {"frequency -inf", 1.0, -inf, 0.0, 64, E::FrequencyPenalty},
      {"presence 256", 1.0, 0.0, 256.0, 64, E::None},
      {"presence -256", 1.0, 0.0, -256.0, 64, E::None},
      {"presence above 256", 1.0, 0.0, std::nextafter(256.0, 1e9), 64,
       E::PresencePenalty},
      {"presence NaN", 1.0, 0.0, nan, 64, E::PresencePenalty},
      {"presence inf", 1.0, 0.0, inf, 64, E::PresencePenalty},
      {"last_n 2^20", 1.0, 0.0, 0.0, 1U << 20, E::None},
      {"last_n 2^20 + 1", 1.0, 0.0, 0.0, (1U << 20) + 1, E::PenaltyLastN},
      {"last_n max", 1.0, 0.0, 0.0, ~0U, E::PenaltyLastN},
      {"last_n 0", 1.0, 0.0, 0.0, 0, E::None},
      // Validated with penalty_last_n 0 too.
      {"repeat NaN, last_n 0", nan, 0.0, 0.0, 0, E::RepeatPenalty},
      {"frequency 300, last_n 0", 1.0, 300.0, 0.0, 0, E::FrequencyPenalty},
      {"presence NaN, last_n 0", 1.0, 0.0, nan, 0, E::PresencePenalty},
      // Order: repeat, frequency, presence, last_n.
      {"all bad", nan, nan, nan, ~0U, E::RepeatPenalty},
      {"frequency, presence, last_n bad", 1.0, nan, nan, ~0U,
       E::FrequencyPenalty},
      {"presence, last_n bad", 1.0, 0.0, nan, ~0U, E::PresencePenalty},
  };
  for (const Rule& rule : rules) {
    for (const double temperature : {1.0, 0.0}) {
      SamplingConfig config = penalized(temperature, 1, rule.repeat,
                                        rule.frequency, rule.presence,
                                        rule.last_n);
      const std::string name =
          std::string(rule.name) + (temperature == 0.0 ? " (greedy)" : "");
      require(check_sampling_config(config, 4) == rule.expected,
              name + ": wrong rule");
      // After the kernel's rules (min_p, vocabulary) and before stop tokens.
      config.stop_tokens = {4};
      require(check_sampling_config(config, 4) ==
                  (rule.expected == E::None ? E::StopToken : rule.expected),
              name + ": not before a bad stop token");
      config.stop_tokens.clear();
      config.min_p = nan;
      require(check_sampling_config(config, 4) == E::MinP,
              name + ": not after min_p");
      config.min_p = 0.0;
      require(check_sampling_config(config, (std::size_t{1} << 23) + 1) ==
                  E::Vocabulary,
              name + ": not after the vocabulary");
      // The kernel ignores the penalty members.
      const std::vector<float> logits = {0.0F, 1.0F, -1.0F, 0.5F};
      TokenId token = 9;
      require(branchforge::detail::sample_token(logits, config, 0, token),
              name + ": the kernel looked at the penalties");
    }
  }
}

void test_runtime_validation() {
  Config config = make_config(StorageMode::Shared, 0);
  config.max_position = 10;
  Runtime runtime(config);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  take(runtime.advance(branch, pattern(6, 1)), "advance");
  const StateView before = view(runtime, branch);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto rejected = [&](SamplingConfig sampling_config, ErrorCode code,
                            const std::string& named,
                            const std::string& context) {
    for (const std::uint32_t max_tokens : {1U, 0U}) {
      for (const double temperature : {1.0, 0.0}) {
        sampling_config.max_tokens = max_tokens;
        sampling_config.temperature = temperature;
        const Result<SampleResult> sync =
            runtime.sample_and_advance(branch, sampling_config);
        require_error(sync, code, context + " (sync)");
        require(sync.error().message.find(named) != std::string::npos,
                context + ": message does not name " + named + ": " +
                    sync.error().message);
        const Result<SampleOperation> async =
            runtime.sample_and_advance_async(branch, sampling_config);
        require_error(async, code, context + " (async)");
        require(async.error().message == sync.error().message,
                context + ": async message differs");
        require(same_view(view(runtime, branch), before),
                context + ": rejected call changed the branch");
      }
    }
  };
  const auto with = [](auto change) {
    SamplingConfig config;
    change(config);
    return config;
  };
  rejected(with([&](SamplingConfig& c) { c.repeat_penalty = nan; }),
           ErrorCode::InvalidArgument, "repeat_penalty", "repeat NaN");
  rejected(with([](SamplingConfig& c) { c.repeat_penalty = 0.0; }),
           ErrorCode::InvalidArgument, "repeat_penalty", "repeat 0");
  rejected(with([](SamplingConfig& c) { c.repeat_penalty = 300.0; }),
           ErrorCode::InvalidArgument, "repeat_penalty", "repeat 300");
  rejected(with([](SamplingConfig& c) { c.frequency_penalty = -257.0; }),
           ErrorCode::InvalidArgument, "frequency_penalty", "frequency -257");
  rejected(with([&](SamplingConfig& c) { c.presence_penalty = nan; }),
           ErrorCode::InvalidArgument, "presence_penalty", "presence NaN");
  rejected(with([](SamplingConfig& c) { c.penalty_last_n = (1U << 20) + 1; }),
           ErrorCode::InvalidArgument, "penalty_last_n", "last_n 2^20 + 1");
  rejected(with([&](SamplingConfig& c) {
             c.repeat_penalty = nan;
             c.penalty_last_n = 0;
           }),
           ErrorCode::InvalidArgument, "repeat_penalty", "repeat NaN, last_n 0");
  // Order against the other rules.
  rejected(with([&](SamplingConfig& c) {
             c.min_p = nan;
             c.repeat_penalty = nan;
           }),
           ErrorCode::InvalidArgument, "min_p", "min_p before repeat");
  rejected(with([&](SamplingConfig& c) {
             c.frequency_penalty = nan;
             c.presence_penalty = nan;
             c.penalty_last_n = ~0U;
           }),
           ErrorCode::InvalidArgument, "frequency_penalty",
           "frequency before presence and last_n");
  rejected(with([&](SamplingConfig& c) {
             c.presence_penalty = 1000.0;
             c.penalty_last_n = ~0U;
           }),
           ErrorCode::InvalidArgument, "presence_penalty",
           "presence before last_n");
  rejected(with([](SamplingConfig& c) {
             c.penalty_last_n = ~0U;
             c.stop_tokens = {32};
           }),
           ErrorCode::InvalidArgument, "penalty_last_n",
           "last_n before stop tokens");
  // The edge values are accepted.
  for (const auto& edge :
       {penalized(1.0, 1, 0x1p-8, -256.0, 256.0, 1U << 20),
        penalized(0.0, 1, 0x1p8, 256.0, -256.0, 0)}) {
    Branch accepted = take(runtime.fork(root), "edge fork");
    take(runtime.advance(accepted, pattern(6, 1)), "edge advance");
    sample(runtime, accepted, edge, "edge values accepted");
  }
}

// --- Runtime: inactive and neutral --------------------------------------------------

// With penalty_last_n 1, repeat 1, frequency 1 and presence -1 the penalties
// are in effect, but every count is 0 or 1 and 1 * 2^32 - 2^32 = 0, so every
// logit is copied unchanged. The tokens, logits and states must be identical
// to the same generation with the penalties off, in every kernel step.
void test_neutral_active(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(7, 3));
  const std::vector<SamplingConfig> base = {
      penalized(1.0, 12, 1.0, 0.0, 0.0, 64),
      penalized(0.0, 12, 1.0, 0.0, 0.0, 64),
      [] {
        SamplingConfig c = penalized(0.8, 12, 1.0, 0.0, 0.0, 64);
        c.top_k = 5;
        c.top_p = 0.7;
        return c;
      }(),
      [] {
        SamplingConfig c = penalized(2.0, 12, 1.0, 0.0, 0.0, 64);
        c.min_p = 0.2;
        c.stop_tokens = {3, 17};
        return c;
      }()};
  for (std::size_t index = 0; index < base.size(); ++index) {
    const std::string context = "neutral config " + std::to_string(index);
    SamplingConfig neutral = base[index];
    neutral.penalty_last_n = 1;
    neutral.frequency_penalty = 1.0;
    neutral.presence_penalty = -1.0;
    require(branchforge::detail::penalties_active(neutral) &&
                !branchforge::detail::penalties_active(base[index]),
            context + ": wrong activity");
    Branch off = take(runtime.fork(p, seeded(40 + index)), context);
    Branch on = take(runtime.fork(p, seeded(40 + index)), context);
    const SampleResult r_off = sample(runtime, off, base[index], context);
    const SampleResult r_on = sample(runtime, on, neutral, context);
    require(same_sample(r_off, r_on) &&
                same_view(view(runtime, off), view(runtime, on)),
            context + ": the neutral active path differs from the inactive one");
  }
}

// --- Runtime: against the oracle --------------------------------------------------------

// Randomized configurations on the reference model: one sample_and_advance
// call equals the oracle loop.
void test_randomized_oracle(StorageMode mode, std::size_t window) {
  std::uint64_t state = 77 + window + (mode == StorageMode::Shared ? 0 : 1000);
  const auto next = [&state] {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
  };
  const double repeats[] = {1.0, 1.3, 0.8, 2.0, 0x1p-8, 0x1p8, 1.1};
  const double additive[] = {0.0, 0.5, -0.5, 1.75, 3.0, -2.0, 0.1, 256.0};
  const std::uint32_t last_ns[] = {0, 1, 2, 3, 5, 8, 16, 64, 1U << 20};
  Runtime runtime(make_config(mode, window));
  for (int round = 0; round < 60; ++round) {
    const Snapshot p = snapshot_at(
        runtime, pattern(next() % 30, static_cast<TokenId>(next() % 32)));
    SamplingConfig config;
    config.temperature = next() % 5 == 0 ? 0.0 : 0.5 + 0.25 * (next() % 8);
    config.top_k = next() % 3 == 0 ? static_cast<std::uint32_t>(next() % 10) : 0;
    config.top_p = next() % 3 == 0 ? 0.8 : 1.0;
    config.min_p = next() % 4 == 0 ? 0.05 : 0.0;
    config.repeat_penalty = repeats[next() % std::size(repeats)];
    config.frequency_penalty = additive[next() % std::size(additive)];
    config.presence_penalty = additive[next() % std::size(additive)];
    config.penalty_last_n = last_ns[next() % std::size(last_ns)];
    config.max_tokens = static_cast<std::uint32_t>(1 + next() % 20);
    if (next() % 4 == 0) {
      config.stop_tokens = {static_cast<TokenId>(next() % 32)};
    }
    const std::string context = "round " + std::to_string(round);
    const std::uint64_t seed = next();
    Branch whole = take(runtime.fork(p, seeded(seed)), context);
    Branch loop = take(runtime.fork(p, seeded(seed)), context);
    const SampleResult r_whole = sample(runtime, whole, config, context);
    const LoopResult r_loop =
        oracle_loop(runtime, loop, stream(runtime, loop), config);
    require(same_sample(r_whole, r_loop.result),
            context + ": sample_and_advance differs from the oracle");
    require(same_model_view(view(runtime, whole), view(runtime, loop)) &&
                same_stream(stream(runtime, whole), r_loop.stream),
            context + ": state differs from the oracle");
  }
}

// One call of 6 tokens, 6 calls of 1 and the oracle loop agree, and so does
// the asynchronous call; continuing afterwards stays in step.
void test_call_splitting(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(9, 4));
  const std::vector<SamplingConfig> configs = {
      penalized(1.0, 6, 1.3, 0.5, 0.25, 8),
      penalized(0.0, 6, 1.0, 0.0, 3.0, 4),
      penalized(0.7, 6, 2.0, 1.0, -1.0, 64),
      penalized(1.5, 6, 0.8, -0.5, 1.75, 2)};
  int changed = 0;
  for (std::size_t index = 0; index < configs.size(); ++index) {
    const SamplingConfig& config = configs[index];
    const std::string context = "split config " + std::to_string(index);
    const ForkOptions options = seeded(500 + index);
    Branch whole = take(runtime.fork(p, options), context);
    Branch single = take(runtime.fork(p, options), context);
    Branch loop = take(runtime.fork(p, options), context);
    Branch async = take(runtime.fork(p, options), context);
    const SampleResult r_whole = sample(runtime, whole, config, context);
    SamplingConfig one = config;
    one.max_tokens = 1;
    SampleResult r_single;
    for (int call = 0; call < 6; ++call) {
      const SampleResult step = sample(runtime, single, one, context + " single");
      r_single.tokens.insert(r_single.tokens.end(), step.tokens.begin(),
                             step.tokens.end());
      r_single.position = step.position;
      r_single.logits = step.logits;
    }
    const LoopResult r_loop =
        oracle_loop(runtime, loop, stream(runtime, loop), config);
    const SampleOperation operation =
        take(runtime.sample_and_advance_async(async, config), context + " async");
    const SampleResult r_async = take(operation.wait(), context + " async wait");
    require(same_sample(r_whole, r_single),
            context + ": 6 calls of 1 differ from 1 call of 6");
    require(same_sample(r_whole, r_loop.result),
            context + ": 1 call of 6 differs from the oracle loop");
    require(same_sample(r_whole, r_async), context + ": async differs");
    require(same_view(view(runtime, whole), view(runtime, single)) &&
                same_view(view(runtime, whole), view(runtime, async)),
            context + ": states differ");
    // Whether the penalties changed something (against the same stream).
    Branch plain = take(runtime.fork(p, options), context);
    SamplingConfig off = config;
    off.penalty_last_n = 0;
    changed += same_sample(sample(runtime, plain, off, context + " off"),
                           r_whole)
                   ? 0
                   : 1;
  }
  require(changed >= 2, "the penalties changed fewer than two generations");
}

// A greedy generation with presence 256 never picks a token in the window
// while another one is available; tokens fed by advance count, and so do
// earlier calls' tokens.
void test_history_counts(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(5, 6));
  Branch branch = take(runtime.fork(p), "fork");
  const SamplingConfig avoid = penalized(0.0, 1, 1.0, 0.0, 256.0, 8);
  for (int round = 0; round < 12; ++round) {
    // A token fed by advance: the most likely token now.
    const std::vector<float> logits =
        take(runtime.advance(branch, std::span<const TokenId>{}), "logits").logits;
    const auto top = static_cast<TokenId>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    const TokenId fed[] = {top};
    take(runtime.advance(branch, fed), "advance top");
    const Tokens history = view(runtime, branch).attention_tokens;
    const SampleResult chosen = sample(runtime, branch, avoid, "avoid");
    const Tokens window_tokens(
        history.end() - static_cast<std::ptrdiff_t>(
                            std::min<std::size_t>(8, history.size())),
        history.end());
    require(std::find(window_tokens.begin(), window_tokens.end(),
                      chosen.tokens.front()) == window_tokens.end(),
            "greedy with presence 256 chose a token of the window");
  }
}

// The window boundary. For a branch whose newest token is at position q, the
// window of penalty_last_n = n holds positions q - n + 1 .. q: the token at
// q - n is out and the one at q - n + 1 is in. Found with greedy decoding and
// presence 256 on the argmax token A: n = q - a, with a the newest position
// of A, excludes A (greedy picks A); n = q - a + 1 includes it (it does not).
void test_window_edges(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  int cases = 0;
  for (TokenId salt = 0; salt < 64 && cases < 6; ++salt) {
    const Tokens prefix = pattern(20 + salt % 7, salt);
    const Snapshot p = snapshot_at(runtime, prefix);
    Branch probe = take(runtime.fork(p, clone()), "probe");
    const std::vector<float> logits =
        take(runtime.advance(probe, std::span<const TokenId>{}), "logits").logits;
    const auto top = static_cast<TokenId>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    const auto newest = std::find(prefix.rbegin(), prefix.rend(), top);
    if (newest == prefix.rend() || newest == prefix.rbegin()) {
      continue;
    }
    const auto a = static_cast<std::uint32_t>(prefix.rend() - newest - 1);
    const auto q = static_cast<std::uint32_t>(prefix.size() - 1);
    ++cases;
    for (const std::uint32_t n : {q - a, q - a + 1}) {
      Branch branch = take(runtime.fork(p, clone()), "edge");
      const SampleResult result =
          sample(runtime, branch, penalized(0.0, 1, 1.0, 0.0, 256.0, n), "edge");
      const bool in = n == q - a + 1;
      require((result.tokens.front() == top) != in,
              "window of " + std::to_string(n) + " at q " + std::to_string(q) +
                  (in ? " did not include" : " included") + " position " +
                  std::to_string(a));
    }
  }
  require(cases >= 3, "too few window edge cases");
}

// A stop token is reported, not fed, and not counted: the next call, whose
// window would otherwise hold it, picks it again.
void test_stop_not_counted(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(6, 9));
  Branch branch = take(runtime.fork(p), "fork");
  for (int round = 0; round < 6; ++round) {
    const std::vector<float> logits =
        take(runtime.advance(branch, std::span<const TokenId>{}), "logits").logits;
    const Tokens history = view(runtime, branch).attention_tokens;
    // The greedy choice under presence 256 over the last 3 tokens.
    SamplingConfig config = penalized(0.0, 4, 1.0, 0.0, 256.0, 3);
    const std::vector<float> penalized_logits =
        oracle_penalize(logits, history, config);
    const auto top = static_cast<TokenId>(
        std::max_element(penalized_logits.begin(), penalized_logits.end()) -
        penalized_logits.begin());
    config.stop_tokens = {top};
    const SampleResult stopped = sample(runtime, branch, config, "stop");
    require(stopped.tokens.empty() && stopped.stop_token == top,
            "the call did not stop at once");
    config.stop_tokens.clear();
    config.max_tokens = 1;
    const SampleResult again = sample(runtime, branch, config, "again");
    require(again.tokens == Tokens{top},
            "a stop token entered the next call's window");
  }
}

// Forked children see their parent's history: a Clone of a kept branch
// continues exactly as the uninterrupted branch, and a Split child equals the
// oracle over its whole history.
void test_forks_see_history(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(8, 2));
  const SamplingConfig config = penalized(1.0, 4, 1.5, 0.75, 0.5, 6);
  Branch straight = take(runtime.fork(p, seeded(31)), "straight");
  Branch first = take(runtime.fork(p, seeded(31)), "first");
  SamplingConfig eight = config;
  eight.max_tokens = 8;
  const SampleResult whole = sample(runtime, straight, eight, "straight");
  const SampleResult head = sample(runtime, first, config, "head");
  const Snapshot kept = keep(runtime, first);
  Branch cloned = take(runtime.fork(kept, clone()), "clone");
  const SampleResult tail = sample(runtime, cloned, config, "tail");
  Tokens joined = head.tokens;
  joined.insert(joined.end(), tail.tokens.begin(), tail.tokens.end());
  require(joined == whole.tokens && same_bits(tail.logits, whole.logits),
          "a Clone child did not continue the parent's penalized generation");

  for (int index = 0; index < 3; ++index) {
    Branch child = take(runtime.fork(kept), "split child");
    Branch loop = take(runtime.fork(kept, clone()), "loop child");
    const SamplingStream child_stream = stream(runtime, child);
    const SampleResult got = sample(runtime, child, eight, "split");
    const LoopResult expected = oracle_loop(runtime, loop, child_stream, eight);
    require(same_sample(got, expected.result),
            "a Split child differs from the oracle over its history");
  }
}

// Retrying after an injected failure, a budget failure or a cancellation
// gives the identical generation, and nothing is left behind.
void test_retries(StorageMode mode, std::size_t window) {
  auto hooks = std::make_shared<TestHooks>();
  Config config = make_config(mode, window, 2);
  config.test_hooks = hooks;
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(5, 7));
  const SamplingConfig generation = penalized(1.0, 6, 1.4, 0.6, 0.3, 5);
  Branch expected_branch = take(runtime.fork(p, seeded(9)), "expected");
  const SampleResult expected =
      sample(runtime, expected_branch, generation, "expected");
  const SampleResult expected_next =
      sample(runtime, expected_branch, generation, "expected next");
  Branch branch = take(runtime.fork(p, seeded(9)), "branch");
  for (std::size_t k = 1; k <= generation.max_tokens; ++k) {
    const std::string context = "k " + std::to_string(k);
    const StateView before = view(runtime, branch);
    const MemoryStats stats = runtime.memory_stats();
    hooks->fail_next_advance_after_tokens(k);
    require_error(runtime.sample_and_advance(branch, generation),
                  ErrorCode::ResourceExhausted, context + ": injected");
    require(same_view(view(runtime, branch), before),
            context + ": failed generation changed the branch");
    require_same_live(stats, runtime.memory_stats(), context);
    // Cancelled after k fed tokens.
    hooks->pause_next_async_after_tokens(k);
    SampleOperation operation =
        take(runtime.sample_and_advance_async(branch, generation), "async");
    hooks->wait_until_async_paused();
    operation.cancel();
    require_error(operation.wait(), ErrorCode::Cancelled, context + ": cancel");
    require(same_view(view(runtime, branch), before),
            context + ": cancelled generation changed the branch");
  }
  require(same_sample(sample(runtime, branch, generation, "retry"), expected),
          "retry after failures and cancellations differs");
  require(same_sample(sample(runtime, branch, generation, "next"), expected_next),
          "the generation after the retry differs");
}

// The tokens of penalized generations, digested per window size. Includes
// repeat penalties whose division or product is inexact.
void test_generation_digest(StorageMode mode, std::size_t window) {
  Runtime runtime(make_config(mode, window));
  const Snapshot p = snapshot_at(runtime, pattern(10, 8));
  const std::vector<SamplingConfig> configs = {
      penalized(1.0, 16, 1.1, 0.0, 0.0, 64),
      penalized(1.0, 16, 1.0 + 0x1p-30, 0.0, -1.0, 4),
      penalized(0.0, 16, 1.3, 0.2, 0.1, 16),
      penalized(0.6, 16, 0.7, -0.3, 0.9, 3),
      penalized(2.0, 16, 1.0, 1.75, 0.0, 1U << 20),
      [] {
        SamplingConfig c = penalized(1.2, 16, 1.25, 0.4, 0.4, 32);
        c.top_k = 6;
        c.top_p = 0.85;
        c.min_p = 0.1;
        return c;
      }()};
  Fnv digest;
  for (std::size_t index = 0; index < configs.size(); ++index) {
    Branch branch = take(runtime.fork(p, seeded(700 + index)), "digest fork");
    const SampleResult result = sample(runtime, branch, configs[index], "digest");
    for (const TokenId token : result.tokens) {
      digest.mix(token);
    }
    for (const float logit : result.logits) {
      digest.mix(bits_of(logit));
    }
  }
  pinned(std::string("sample_and_advance ") + mode_name(mode) + " w" +
             std::to_string(window),
         digest.hash, window == 0 ? 0x547AD378D9D8DDFBULL : 0x133F3CC60A4CE1E2ULL);
}

// --- Allocations ----------------------------------------------------------------------

// The number of allocations `call` makes: the smallest number after which an
// injected failure is not reached. `call` returns whether it succeeded; it
// must leave its target unchanged when it fails.
template <typename Call>
std::size_t count_allocations(Call call, const std::string& context) {
  for (std::size_t skip = 0; skip < 10000; ++skip) {
    branchforge_test::fail_allocations_after(skip);
    const bool ok = call();
    if (!branchforge_test::disarm_allocation_failure()) {
      require(ok, context + ": failed without an injected failure");
      return skip;
    }
    require(!ok, context + ": succeeded although an allocation failed");
  }
  throw std::runtime_error(context + ": too many allocations");
}

// The default configuration adds no allocation to a generation: it makes as
// many as the same generation with penalty_last_n 0, while an active one
// makes more. Then every allocation of an active generation fails in turn:
// each failure is ResourceExhausted and changes nothing, and the generation
// finally succeeds with the expected result.
void test_allocations() {
  if (!g_tracking_available) {
    g_tracking_skipped += 2;
    return;
  }
  Config config = make_config(StorageMode::Shared, 3);
  config.vocabulary_size = 4096;
  Runtime runtime(config);
  const Snapshot p = snapshot_at(runtime, pattern(40, 1, 4096));
  const auto allocations = [&](const SamplingConfig& sampling,
                               const std::string& context) {
    Branch branch = take(runtime.fork(p, seeded(3)), context);
    return count_allocations(
        [&] { return runtime.sample_and_advance(branch, sampling).has_value(); },
        context);
  };
  SamplingConfig defaults;
  defaults.max_tokens = 8;
  SamplingConfig off = defaults;
  off.penalty_last_n = 0;
  SamplingConfig active = defaults;
  active.repeat_penalty = 1.2;
  const std::size_t with_defaults = allocations(defaults, "defaults");
  const std::size_t with_off = allocations(off, "off");
  const std::size_t with_active = allocations(active, "active");
  require(with_defaults == with_off,
          "the default configuration made " + std::to_string(with_defaults) +
              " allocations, penalty_last_n 0 " + std::to_string(with_off));
  require(with_active > with_off, "an active generation made no allocation");

  // The sweep.
  Branch reference = take(runtime.fork(p, seeded(5)), "sweep reference");
  const SampleResult expected = sample(runtime, reference, active, "expected");
  Branch branch = take(runtime.fork(p, seeded(5)), "sweep");
  const StateView before = view(runtime, branch);
  const MemoryStats stats = runtime.memory_stats();
  for (std::size_t skip = 0;; ++skip) {
    require(skip < 10000, "allocation sweep did not end");
    branchforge_test::fail_allocations_after(skip);
    Result<SampleResult> result = runtime.sample_and_advance(branch, active);
    const bool failed = branchforge_test::disarm_allocation_failure();
    if (!failed) {
      require(same_sample(take(std::move(result), "sweep end"), expected),
              "the generation after the sweep differs");
      break;
    }
    require_error(result, ErrorCode::ResourceExhausted,
                  "allocation failure " + std::to_string(skip));
    require(same_view(view(runtime, branch), before),
            "allocation failure " + std::to_string(skip) +
                " changed the branch");
    require_same_live(stats, runtime.memory_stats(),
                      "allocation failure " + std::to_string(skip));
  }
}

// --- Backend interface --------------------------------------------------------------

// A deterministic backend whose history is visible only through view(), as
// for the llama.cpp backend.
class HistoryState final : public branchforge::detail::BackendState {
 public:
  Tokens tokens;
};

class HistoryBackend final : public branchforge::detail::Backend {
 public:
  static constexpr std::uint32_t kVocabulary = 24;

  Result<std::shared_ptr<branchforge::detail::BackendState>> make_root()
      override {
    return std::shared_ptr<branchforge::detail::BackendState>(
        std::make_shared<HistoryState>());
  }

  Result<std::shared_ptr<branchforge::detail::BackendState>> fork(
      const branchforge::detail::BackendState& source) override {
    auto state = std::make_shared<HistoryState>();
    state->tokens = static_cast<const HistoryState&>(source).tokens;
    return std::shared_ptr<branchforge::detail::BackendState>(state);
  }

  Result<AdvanceResult> advance(
      branchforge::detail::BackendState& state_ref,
      std::span<const TokenId> tokens,
      const branchforge::detail::AdvanceCheckpoint& checkpoint) override {
    auto& state = static_cast<HistoryState&>(state_ref);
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

  bool has_logits(const branchforge::detail::BackendState&) const override {
    return true;
  }

  Result<AdvanceResult> sample_and_advance(
      branchforge::detail::BackendState& state_ref,
      std::size_t max_tokens,
      const branchforge::detail::TokenChooser& chooser,
      const branchforge::detail::AdvanceCheckpoint& checkpoint) override {
    using Kind = branchforge::detail::TokenChoice::Kind;
    auto& state = static_cast<HistoryState&>(state_ref);
    Tokens staged = state.tokens;
    for (std::size_t fed = 0; fed < max_tokens; ++fed) {
      const branchforge::detail::TokenChoice choice = chooser(logits_of(staged));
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
    ++views;
    const auto& state = static_cast<const HistoryState&>(state_ref);
    StateView out;
    out.position = state.tokens.size();
    out.attention_tokens = state.tokens;
    return out;
  }

  std::uint64_t engine_state_bytes() const override { return 0; }

  mutable std::size_t views = 0;

 private:
  static std::vector<float> logits_of(const Tokens& tokens) {
    std::uint64_t mix = tokens.size() * 0x9E3779B97F4A7C15ULL;
    for (const TokenId token : tokens) {
      mix = (mix ^ (token + 1U)) * 0xBF58476D1CE4E5B9ULL;
    }
    std::vector<float> logits(kVocabulary);
    for (std::uint32_t token = 0; token < kVocabulary; ++token) {
      const std::uint64_t value = (mix ^ (token * 0x94D049BB133111EBULL)) >> 40;
      logits[token] = static_cast<float>(value % 1000U) / 100.0F - 5.0F;
    }
    // A masked token stays masked whatever the penalties.
    logits[7] = -std::numeric_limits<float>::infinity();
    return logits;
  }
};

// Penalties through Backend::sample_and_advance, with the history from
// Backend::view: one call equals the oracle loop and the single-token calls;
// tokens fed by advance count; the masked token is never chosen; the history
// is read only when the penalties are active.
void test_backend() {
  Config config;
  config.vocabulary_size = HistoryBackend::kVocabulary;
  auto backend = std::make_shared<HistoryBackend>();
  Runtime runtime = take(
      branchforge::detail::RuntimeFactory::create(config, backend), "backend");
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch trunk = take(runtime.fork(root, clone()), "trunk");
  take(runtime.advance(trunk, pattern(11, 3, 24)), "prompt");
  const Snapshot p = keep(runtime, trunk);
  for (const SamplingConfig& config_case :
       {penalized(1.0, 9, 1.5, 0.5, 0.5, 6), penalized(0.0, 9, 1.0, 0.0, 256.0, 4),
        penalized(0.8, 9, 0.5, -1.0, 2.0, 1U << 20)}) {
    Branch whole = take(runtime.fork(p, seeded(12)), "whole");
    Branch single = take(runtime.fork(p, seeded(12)), "single");
    Branch loop = take(runtime.fork(p, seeded(12)), "loop");
    const SampleResult r_whole = sample(runtime, whole, config_case, "whole");
    SamplingConfig one = config_case;
    one.max_tokens = 1;
    Tokens singles;
    for (int call = 0; call < 9; ++call) {
      const SampleResult step = sample(runtime, single, one, "single");
      singles.insert(singles.end(), step.tokens.begin(), step.tokens.end());
    }
    const LoopResult r_loop =
        oracle_loop(runtime, loop, stream(runtime, loop), config_case);
    require(same_sample(r_whole, r_loop.result),
            "backend generation differs from the oracle");
    require(singles == r_whole.tokens,
            "backend single-token calls differ from one call");
    require(std::find(r_whole.tokens.begin(), r_whole.tokens.end(), 7U) ==
                r_whole.tokens.end(),
            "a masked token was chosen");
  }
  // History reads: none while inactive, one per active call.
  Branch branch = take(runtime.fork(p), "views");
  const std::size_t views = backend->views;
  sample(runtime, branch, penalized(1.0, 5, 1.0, 0.0, 0.0, 64), "inactive");
  require(backend->views == views, "an inactive call read the history");
  sample(runtime, branch, penalized(1.0, 5, 1.2, 0.0, 0.0, 64), "active");
  require(backend->views == views + 1, "an active call did not read the history once");
  sample(runtime, branch, penalized(1.0, 0, 1.2, 0.0, 0.0, 64), "zero tokens");
  require(backend->views == views + 1, "a call of 0 tokens read the history");
}

// NaN logits still fail as before with penalties on, and a token whose logit
// is -inf is never chosen, even with a large negative penalty.
void test_non_finite_logits() {
  SamplingConfig config = penalized(1.0, 1, 0x1p-8, -256.0, -256.0, 64);
  const std::vector<float> masked = {0.0F, -std::numeric_limits<float>::infinity(),
                                     1.0F};
  const std::vector<std::uint32_t> counts = {0, 50, 0};
  std::vector<float> out(3);
  branchforge::detail::apply_penalties(
      masked, counts, branchforge::detail::penalty_rule(config), out);
  require(std::isinf(out[1]) && out[1] < 0, "a masked token was unmasked");
  for (std::uint64_t r : {0ULL, ~0ULL, 0x8000000000000000ULL}) {
    TokenId token = 9;
    require(branchforge::detail::sample_token(out, config, r, token) &&
                token != 1,
            "a masked token was chosen");
  }
  const std::vector<float> nan_logits = {
      0.0F, std::numeric_limits<float>::quiet_NaN(), 1.0F};
  branchforge::detail::apply_penalties(
      nan_logits, std::vector<std::uint32_t>{1, 1, 1},
      branchforge::detail::penalty_rule(config), out);
  TokenId token = 9;
  require(std::isnan(out[1]) &&
              !branchforge::detail::sample_token(out, config, 0, token) &&
              token == 9,
          "NaN logits did not fail with penalties on");
}

}  // namespace

int main(int argc, char** argv) {
  g_print = argc == 2 && std::string(argv[1]) == "--print";
  g_tracking_available = branchforge_test::allocation_tracking_available();
  if (!g_tracking_available && !branchforge_test::kThreadSanitizerBuild) {
    std::cerr << "branchforge_sampler_penalty_tests: allocation tracking does "
                 "not work in a build without ThreadSanitizer\n";
    return 1;
  }
  try {
    test_exact_values();
    test_active_rule();
    test_kernel_digests();
    test_config_rules();
    test_non_finite_logits();
    test_runtime_validation();
    for_modes_and_windows("neutral active path", test_neutral_active);
    for_modes_and_windows("randomized oracle", test_randomized_oracle);
    for_modes_and_windows("call splitting", test_call_splitting);
    for_modes_and_windows("history counts", test_history_counts);
    for_modes_and_windows("window edges", test_window_edges);
    for_modes_and_windows("stop token not counted", test_stop_not_counted);
    for_modes_and_windows("forks see history", test_forks_see_history);
    for_modes_and_windows("retries", test_retries);
    for_modes_and_windows("generation digest", test_generation_digest);
    test_allocations();
    test_backend();
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_sampler_penalty_tests: " << exception.what()
              << '\n';
    return 1;
  }
  if (g_print) {
    return 0;
  }
  if (!g_tracking_available) {
    std::cout << "branchforge_sampler_penalty_tests: allocation tracking is "
                 "not available in this build; skipped "
              << g_tracking_skipped << " checks\n";
  }
  std::cout << "branchforge_sampler_penalty_tests: all penalty checks passed\n";
  return 0;
}
