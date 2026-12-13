// Repetition penalties computed independently of src/, for the penalty tests
// on the reference model and the llama.cpp test and validation programs.
// Header-only.
//
// The caller keeps the branch's whole token history itself; the window is
// found by scanning its last penalty_last_n tokens, and the rule of
// docs/REFERENCE.md ("How a token is chosen") is applied literally with
// std::trunc, std::ldexp and std::min/std::max instead of the runtime's
// penalty_rule and penalize_logit. Only the final choice from the penalized
// logits is left to the caller (penalized_choice uses the sampling kernel).
#pragma once

#include "branchforge/branchforge.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace branchforge_test {

// trunc(penalty * 2^32), written with std::trunc rather than a conversion.
inline std::int64_t penalty_units(double penalty) {
  return static_cast<std::int64_t>(std::trunc(std::ldexp(penalty, 32)));
}

// The rule for one logit whose token occurs `count` times in the window,
// literally.
inline float literal_penalty(float logit,
                             std::uint64_t count,
                             const branchforge::SamplingConfig& config) {
  constexpr double kFloatMax = 0x1.fffffep127;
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
      static_cast<std::int64_t>(count) * penalty_units(config.frequency_penalty) +
      penalty_units(config.presence_penalty);
  const double z = static_cast<double>(y) -
                   std::ldexp(static_cast<double>(units), -32);
  return static_cast<float>(std::min(std::max(z, -kFloatMax), kFloatMax));
}

// The logits after the penalties for a branch whose whole history is
// `history`: counts over the last penalty_last_n tokens, found by scanning.
// With penalty_last_n 0 the window is empty and the logits are unchanged.
inline std::vector<float> oracle_penalize(
    std::span<const float> logits,
    std::span<const branchforge::TokenId> history,
    const branchforge::SamplingConfig& config) {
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

// One choice from `logits` (as the branch returned them) for a branch whose
// whole history is `history`, with the random value `r`: the kernel's choice
// on the independently penalized logits, and its choice on the unpenalized
// logits for comparison.
struct PenalizedChoice {
  bool ok = false;  // the kernel accepted both sets of logits
  branchforge::TokenId token = 0;
  branchforge::TokenId unpenalized = 0;
  // Whether the penalties changed the choice.
  [[nodiscard]] bool changed() const { return token != unpenalized; }
};

inline PenalizedChoice penalized_choice(
    std::span<const float> logits,
    std::span<const branchforge::TokenId> history,
    const branchforge::SamplingConfig& config,
    std::uint64_t r) {
  PenalizedChoice choice;
  const std::vector<float> penalized = oracle_penalize(logits, history, config);
  choice.ok =
      branchforge::detail::sample_token(penalized, config, r, choice.token) &&
      branchforge::detail::sample_token(logits, config, r, choice.unpenalized);
  return choice;
}

}  // namespace branchforge_test
