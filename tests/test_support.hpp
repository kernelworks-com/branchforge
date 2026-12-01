// Helpers shared by the test executables and the benchmark. Header-only; each
// translation unit brings the names it uses into scope with using-declarations.
#pragma once

#include "branchforge/branchforge.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace branchforge_test {

inline void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename T>
void require(const branchforge::Result<T>& result, const std::string& message) {
  require(result.has_value(), message);
}

// Returns the value of a successful result; throws with the error otherwise.
template <typename T>
T take(branchforge::Result<T> result, const std::string& context) {
  if (!result) {
    throw std::runtime_error(context + ": " +
                             branchforge::to_string(result.error().code) +
                             ": " + result.error().message);
  }
  return std::move(result).value();
}

template <typename T>
void require_error(const branchforge::Result<T>& result,
                   branchforge::ErrorCode expected,
                   const std::string& context) {
  require(!result, context + ": operation unexpectedly succeeded");
  require(result.error().code == expected,
          context + ": expected " + branchforge::to_string(expected) +
              ", got " + branchforge::to_string(result.error().code) + " (" +
              result.error().message + ")");
}

inline bool same_stream(const branchforge::SamplingStream& left,
                        const branchforge::SamplingStream& right) {
  return left.seed == right.seed && left.stream_id == right.stream_id &&
         left.draws == right.draws;
}

// Compares every StateView field except the sampling stream: the model
// state at a boundary. A branch has the model state of the snapshot it was
// forked from, but (by default) a stream of its own.
inline bool same_model_view(const branchforge::StateView& left,
                            const branchforge::StateView& right) {
  return left.position == right.position &&
         left.attention_tokens == right.attention_tokens &&
         left.recurrent_state == right.recurrent_state &&
         left.rng_state == right.rng_state &&
         left.window_state == right.window_state;
}

// Compares every StateView field.
inline bool same_view(const branchforge::StateView& left,
                      const branchforge::StateView& right) {
  return same_model_view(left, right) &&
         same_stream(left.sampling, right.sampling);
}

// Bit-for-bit equality of two logit vectors; two empty vectors are equal.
inline bool same_bits(const std::vector<float>& left,
                      const std::vector<float>& right) {
  return left.size() == right.size() &&
         (left.empty() ||
          std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) ==
              0);
}

}  // namespace branchforge_test
