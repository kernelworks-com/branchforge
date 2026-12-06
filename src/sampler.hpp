#pragma once

// Internal sampling kernel: counter-based random streams and a platform
// independent token sampler. Not installed and not part of the public API.
//
// Every result here is a pure function of its arguments. The kernel uses only
// integer arithmetic plus a few correctly rounded binary64 operations (one
// subtraction, one division, one multiplication and exact power-of-two
// scalings), with no product feeding an addition, so floating-point
// contraction cannot change a result. The repetition penalties add one
// multiplication or division, rounded to float before it is used, and one
// subtraction of an exactly scaled integer, which a fused multiply-add
// computes identically. All definitions live in sampler.cpp so
// that the flags of code including this header cannot alter them. The results
// assume the default floating-point environment: round to nearest, and no
// flush-to-zero or denormals-are-zero mode.

#include "branchforge/branchforge.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace branchforge::detail {

// The stream and configuration types are the public ones.
using branchforge::SamplingConfig;
using branchforge::SamplingStream;

// Largest vocabulary the kernel accepts (2^23).
inline constexpr std::size_t kMaxSamplingVocabulary = std::size_t{1} << 23;

// Philox4x32-10 counter words (c0..c3) and key words (k0, k1), returning the
// four output words. Exposed for the known-answer tests.
std::array<std::uint32_t, 4> philox4x32_10(
    std::array<std::uint32_t, 4> counter,
    std::array<std::uint32_t, 2> key) noexcept;

// Philox4x32-10 with key = (lo seed, hi seed) and counter =
// (lo index, (hi index & 0x3FFFFFFF) | domain << 30, lo stream, hi stream),
// returning word0 | word1 << 32. `domain` must be in [0, 3] and `index` below
// 2^62; higher bits are dropped.
//
// Domains: 0 = sampling draw, 1 = split anchor, 2 = split child.
std::uint64_t block64(std::uint64_t seed,
                      std::uint64_t stream,
                      std::uint32_t domain,
                      std::uint64_t index) noexcept;

// Random value for the next sampled token of `stream`.
std::uint64_t draw_value(const SamplingStream& stream) noexcept;

// Stream of the k-th Split child of `parent`:
//   a     = block64(seed, stream_id, 1, draws)
//   child = (seed, block64(seed, a, 2, k), 0)
// The parent's draw count enters the derivation, so the same k forked from
// different points of one stream yields different children.
SamplingStream split_stream(const SamplingStream& parent,
                            std::uint64_t k) noexcept;

// Which rule a sampling configuration breaks, in checking order.
enum class SamplingConfigError {
  None,
  // Temperature negative, NaN or infinite, or 1.4426950408889634 / T not
  // finite (a positive T this small would make every weight zero).
  Temperature,
  // top_p NaN or outside (0, 1].
  TopP,
  // min_p NaN or outside [0, 1] (-0 is accepted).
  MinP,
  // Vocabulary above kMaxSamplingVocabulary.
  Vocabulary,
  // repeat_penalty NaN or outside [2^-8, 2^8].
  RepeatPenalty,
  // frequency_penalty NaN or outside [-256, 256].
  FrequencyPenalty,
  // presence_penalty NaN or outside [-256, 256].
  PresencePenalty,
  // penalty_last_n above kMaxPenaltyLastN.
  PenaltyLastN,
  // A stop token not below the vocabulary size.
  StopToken,
};

// Largest penalty_last_n (2^20).
inline constexpr std::uint32_t kMaxPenaltyLastN = std::uint32_t{1} << 20;

// Checks the kernel's rules (temperature, top_p, min_p, vocabulary; the
// rules sample_token applies), then the repetition penalty rules, then the
// stop tokens. The penalty rules are checked whether or not the penalties
// are in effect; sample_token ignores the penalty members.
SamplingConfigError check_sampling_config(const SamplingConfig& config,
                                          std::size_t vocabulary) noexcept;
bool valid_sampling_config(const SamplingConfig& config,
                           std::size_t vocabulary) noexcept;

// --- Repetition penalties ----------------------------------------------------
//
// Applied by the runtime to a copy of the logits before sample_token, which
// itself never looks at the penalty members.

// The penalty rule of a valid configuration: repeat_penalty as it is, and
// frequency_penalty and presence_penalty in units of 2^-32, truncated toward
// zero: trunc(penalty * 2^32) (an exact scaling, then a truncating
// conversion; |penalty * 2^32| <= 2^40).
struct PenaltyRule {
  double repeat = 1.0;
  std::int64_t frequency_q32 = 0;
  std::int64_t presence_q32 = 0;
};

PenaltyRule penalty_rule(const SamplingConfig& config) noexcept;

// Whether a valid configuration changes any logit: penalty_last_n != 0 and
// not (repeat_penalty == 1 and both truncated penalties 0). When false the
// runtime passes the logits to sample_token unchanged and reads no history.
bool penalties_active(const SamplingConfig& config) noexcept;

// The penalized value of a logit whose token occurs `count` times in the
// window (count <= kMaxPenaltyLastN). Returns `logit` unchanged when count
// is 0 or the logit is not finite (by its bits: -inf, +inf, NaN). Otherwise,
// with rp = rule.repeat and every step correctly rounded:
//   x   = double(logit)
//   x   = x <= 0 ? x * rp : x / rp
//   y   = float(clamp(x, -FLT_MAX, FLT_MAX))
//   z   = double(y) - double(count * frequency_q32 + presence_q32) * 2^-32
//   out = float(clamp(z, -FLT_MAX, FLT_MAX))
// where count * frequency_q32 + presence_q32 is exact 64-bit integer
// arithmetic and the scaling by 2^-32 is exact. The rounding to float
// between the two steps is part of the definition, so no product here can be
// fused with the subtraction.
float penalize_logit(float logit,
                     std::uint32_t count,
                     const PenaltyRule& rule) noexcept;

// out[i] = penalize_logit(logits[i], counts[i], rule) for every i. The three
// spans must have the same size; `out` must not overlap `logits` partially.
void apply_penalties(std::span<const float> logits,
                     std::span<const std::uint32_t> counts,
                     const PenaltyRule& rule,
                     std::span<float> out) noexcept;

// Working memory of sample_token, kept between calls only to reuse its
// allocations. Every call overwrites whatever it reads, so the contents left
// by an earlier call (with any vocabulary or configuration, including one
// that threw) never affect a result. One scratch must not be used by two
// calls at the same time.
//
// Sizes for a vocabulary of V tokens: `weights` 8 * V bytes unless top-k is
// at most 4096 (and below the number of finite logits), when `candidates`
// holds 16 bytes per entry instead: k entries, or every finite logit when
// there are at most 1024 of them (at most 64 KiB). With top-p below 1,
// `histogram` takes 32 KiB and `bucket` 4 bytes per token of one histogram
// bucket, at most 4 * V bytes. So at most 12 * V bytes plus 96 KiB: 1.5 MiB
// plus 96 KiB at V = 131072.
struct SamplerScratch {
  struct Candidate {
    std::uint64_t order;
    std::uint64_t weight;
  };
  // Weights by token id; for top-k above 4096 first the finite tokens'
  // orders.
  std::vector<std::uint64_t> weights;
  // The ids of the tokens in the bucket that holds the top-p cut.
  std::vector<std::uint32_t> bucket;
  // The candidates of top-k up to 4096.
  std::vector<Candidate> candidates;
  std::vector<std::uint64_t> histogram;
};

// Samples one token from `logits` with the random value `r`.
//
// Returns false, leaving `out` unchanged, when a logit is NaN or +inf, when
// no logit is finite (including an empty span), or when the temperature,
// top_p, min_p or vocabulary rule of check_sampling_config fails for
// logits.size(). Callers validate the configuration first, so for them false
// means non-finite logits. -inf logits have weight zero. Stop tokens are
// ignored.
//
// Temperature 0 returns the maximum logit, lowest id on ties, and ignores
// top-k, top-p and min-p. Otherwise each token gets the integer weight of
// weight_q40((double(lmax) - double(logit)) * (1.4426950408889634 / T)),
// an approximation of 2^40 * exp((logit - lmax) / T); the maximum logit's
// weight is exactly 2^40. Tokens are ordered by (logit descending, id
// ascending), with -0 equal to +0. top-k keeps the first k tokens of that
// order; top-p then keeps the shortest prefix of the remaining order whose
// weight sum reaches ceil(total * trunc(top_p * 2^32) / 2^32), and at least
// one token; min-p then keeps, of those, the tokens whose weight is at least
// trunc(min_p * 2^32) * 2^8 (no filter when that is 0, that is for min_p
// below 2^-32). total is the weight sum of what the step before kept. The
// result is the first kept token, in ascending id, whose cumulative weight
// exceeds floor(r * total / 2^64), with total the kept weight sum.
//
// The result depends only on the arguments above, never on `scratch`, and is
// the same for both overloads; the first one uses a scratch of its own.
//
// May throw std::bad_alloc.
bool sample_token(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  TokenId& out);
bool sample_token(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  TokenId& out,
                  SamplerScratch& scratch);

// Weight of a token at scaled distance y below the maximum logit:
// 0 when y is not below 40 (including +inf), otherwise, with q = floor(y * 2^40), the Q62
// product of the four table entries for the 10-bit digits of q's fraction,
// shifted right by 22 + floor(q / 2^40). weight_q40(0) == 2^40. Exposed for
// the golden tests. y must not be NaN; a y with the sign bit set (only -0
// arises in the kernel) counts as 0.
std::uint64_t weight_q40(double y) noexcept;

// Entry `index` (0..1023) of exp2 table `table` (0..3), in Q62. Entry j of
// table m starts at 2^62 and, for each of j's ten bits from the most
// significant (b = 0) down that is set, is multiplied by
// round(2^62 * 2^(-2^-(10m+b+1))) with the product truncated to Q62. So it
// approximates 2^62 * 2^(-j / 2^(10m+10)). Exposed for the golden tests.
std::uint64_t exp2_table_entry(std::size_t table, std::size_t index) noexcept;

}  // namespace branchforge::detail
