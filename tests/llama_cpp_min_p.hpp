// Effect of min-p on the tokens the sampling kernel can choose, for the
// llama.cpp test and validation programs. Header-only.
//
// This restates the kernel's documented filter rules (src/sampler.hpp) with
// a plain sort instead of the kernel's selection code, so it can say which
// tokens min-p removed; sample_token itself only returns the chosen token.
// The callers check that every token the kernel chooses is in the set
// computed here, which catches a disagreement between the two.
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

struct MinPEffect {
  // Tokens with a nonzero weight that temperature, top-k and top-p keep.
  std::size_t before_min_p = 0;
  // The same after min-p.
  std::size_t after_min_p = 0;
  // Whether `token` is among the tokens kept after min-p.
  bool token_kept = false;
};

// Requires finite logits (or -inf) and a valid configuration with a nonzero
// temperature; the callers only pass logits the kernel accepted.
inline MinPEffect min_p_effect(std::span<const float> logits,
                               const branchforge::SamplingConfig& config,
                               branchforge::TokenId token) {
  MinPEffect effect;
  std::vector<std::uint32_t> order;
  double lmax = -INFINITY;
  for (std::size_t id = 0; id < logits.size(); ++id) {
    if (std::isfinite(logits[id])) {
      order.push_back(static_cast<std::uint32_t>(id));
      lmax = std::max(lmax, static_cast<double>(logits[id]));
    }
  }
  // Logit descending, id ascending; -0 and +0 compare equal.
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
  });
  const double scale = 1.4426950408889634 / config.temperature;
  std::vector<std::uint64_t> weights;
  weights.reserve(order.size());
  for (const std::uint32_t id : order) {
    weights.push_back(branchforge::detail::weight_q40(
        (lmax - static_cast<double>(logits[id])) * scale));
  }
  std::size_t kept = order.size();
  if (config.top_k != 0 && config.top_k < kept) {
    kept = config.top_k;
  }
  if (config.top_p < 1.0) {
    std::uint64_t total = 0;
    for (std::size_t index = 0; index < kept; ++index) {
      total += weights[index];
    }
    // ceil(total * p32 / 2^32) without a 128-bit product: total < 2^63 and
    // p32 < 2^32, split at bit 32.
    const auto p32 = static_cast<std::uint64_t>(config.top_p * 4294967296.0);
    const std::uint64_t high = (total >> 32U) * p32;
    const std::uint64_t low = (total & 0xFFFFFFFFULL) * p32;
    std::uint64_t threshold = high + (low >> 32U);
    if ((low & 0xFFFFFFFFULL) != 0) {
      ++threshold;
    }
    std::uint64_t cumulative = 0;
    for (std::size_t index = 0; index < kept; ++index) {
      cumulative += weights[index];
      if (cumulative >= threshold) {
        kept = index + 1;
        break;
      }
    }
  }
  const std::uint64_t min_weight =
      static_cast<std::uint64_t>(config.min_p * 4294967296.0) << 8U;
  for (std::size_t index = 0; index < kept; ++index) {
    if (weights[index] == 0) {
      continue;
    }
    ++effect.before_min_p;
    if (weights[index] >= min_weight) {
      ++effect.after_min_p;
      if (order[index] == static_cast<std::uint32_t>(token)) {
        effect.token_kept = true;
      }
    }
  }
  return effect;
}

}  // namespace branchforge_test
