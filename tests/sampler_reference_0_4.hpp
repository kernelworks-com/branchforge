#pragma once

// The 0.4.0 sampling routine, frozen in tests/sampler_reference_0_4.cpp.

#include "sampler.hpp"

#include <cstdint>
#include <span>

namespace branchforge::detail::reference_0_4 {

bool sample_token(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  TokenId& out);

}  // namespace branchforge::detail::reference_0_4
