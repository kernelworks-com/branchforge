// Frozen copy of src/sampler.cpp as released in 0.4.0 (tag v0.4.0), kept in
// the test tree only as the oracle of the differential kernel test. Apart
// from this comment, the only change is the namespace: everything is in
// branchforge::detail::reference_0_4 instead of branchforge::detail, so it
// links next to the library. Do not edit or reformat it; the library's
// kernel must keep returning exactly what this routine returns.
#include "sampler.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// The kernel classifies values by bit pattern and relies on IEEE semantics
// for the few floating-point operations it performs. Fast-math modes may drop
// infinities and NaNs or reassociate, which would change results.
#if defined(__FAST_MATH__)
#error "sampler.cpp must not be compiled with -ffast-math"
#elif defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "sampler.cpp must not be compiled with -ffinite-math-only"
#endif

namespace branchforge::detail::reference_0_4 {

namespace {

constexpr std::uint32_t lo32(std::uint64_t value) noexcept {
  return static_cast<std::uint32_t>(value);
}
constexpr std::uint32_t hi32(std::uint64_t value) noexcept {
  return static_cast<std::uint32_t>(value >> 32);
}

// floor(a * b / 2^64), portable (no 128-bit integer type).
constexpr std::uint64_t mulhi64(std::uint64_t a, std::uint64_t b) noexcept {
  const std::uint64_t a0 = lo32(a);
  const std::uint64_t a1 = hi32(a);
  const std::uint64_t b0 = lo32(b);
  const std::uint64_t b1 = hi32(b);
  const std::uint64_t p00 = a0 * b0;
  const std::uint64_t p01 = a0 * b1;
  const std::uint64_t p10 = a1 * b0;
  const std::uint64_t p11 = a1 * b1;
  const std::uint64_t mid = (p00 >> 32) + lo32(p01) + lo32(p10);
  return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// floor(a * b / 2^62) for a, b <= 2^62.
constexpr std::uint64_t mul_q62(std::uint64_t a, std::uint64_t b) noexcept {
  return (mulhi64(a, b) << 2) | ((a * b) >> 62);
}

// round(2^62 * 2^(-2^-k)) for k = 1..40, computed with 100-digit decimal
// arithmetic.
constexpr std::uint64_t kExp2NegPow2[40] = {
    0x2d413cccfe779921ULL, 0x35d13f32b5a75abdULL, 0x3ab031b9f7490e4cULL,
    0x3d495f454921b30bULL, 0x3ea0ecb6dc8a80cfULL, 0x3f4f83033d21b05dULL,
    0x3fa784571ee3e213ULL, 0x3fd3b2d65447b229ULL, 0x3fe9d59487236bb4ULL,
    0x3ff4e9d4703df843ULL, 0x3ffa74acbdf6c9d5ULL, 0x3ffd3a46ffc6e30fULL,
    0x3ffe9d1fa8010199ULL, 0x3fff4e8ede053ad5ULL, 0x3fffa747318376acULL,
    0x3fffd3a38961e6ffULL, 0x3fffe9d1c0d8fd14ULL, 0x3ffff4e8df7680c5ULL,
    0x3ffffa746f7dc0ecULL, 0x3ffffd3a37af8098ULL, 0x3ffffe9d1bd3e854ULL,
    0x3fffff4e8de8fe2cULL, 0x3fffffa746f44197ULL, 0x3fffffd3a37a116bULL,
    0x3fffffe9d1bd04deULL, 0x3ffffff4e8de8179ULL, 0x3ffffffa746f407fULL,
    0x3ffffffd3a37a030ULL, 0x3ffffffe9d1bd014ULL, 0x3fffffff4e8de809ULL,
    0x3fffffffa746f404ULL, 0x3fffffffd3a37a02ULL, 0x3fffffffe9d1bd01ULL,
    0x3ffffffff4e8de81ULL, 0x3ffffffffa746f40ULL, 0x3ffffffffd3a37a0ULL,
    0x3ffffffffe9d1bd0ULL, 0x3fffffffff4e8de8ULL, 0x3fffffffffa746f4ULL,
    0x3fffffffffd3a37aULL,
};

struct Exp2Tables {
  std::uint64_t entries[4][1024];
};

constexpr Exp2Tables make_exp2_tables() noexcept {
  Exp2Tables tables{};
  for (std::size_t m = 0; m < 4; ++m) {
    for (std::size_t j = 0; j < 1024; ++j) {
      std::uint64_t value = std::uint64_t{1} << 62;
      for (std::size_t b = 0; b < 10; ++b) {
        if (((j >> (9 - b)) & 1U) != 0) {
          value = mul_q62(value, kExp2NegPow2[m * 10 + b]);
        }
      }
      tables.entries[m][j] = value;
    }
  }
  return tables;
}

constexpr Exp2Tables kExp2Tables = make_exp2_tables();

constexpr std::uint64_t kDoubleSignBit = std::uint64_t{1} << 63;
constexpr std::uint64_t kDoubleExponentMask = 0x7FF0000000000000ULL;
constexpr std::uint64_t kDoubleMantissaMask = 0x000FFFFFFFFFFFFFULL;
// Bit pattern of 40.0; non-negative doubles order like their bit patterns.
constexpr std::uint64_t kDoubleForty = 0x4044000000000000ULL;
constexpr std::uint32_t kFloatSignBit = 0x80000000U;
constexpr std::uint32_t kFloatExponentMask = 0x7F800000U;
constexpr std::uint32_t kFloatMantissaMask = 0x007FFFFFU;

bool is_nan(double value) noexcept {
  const auto bits = std::bit_cast<std::uint64_t>(value);
  return (bits & kDoubleExponentMask) == kDoubleExponentMask &&
         (bits & kDoubleMantissaMask) != 0;
}

bool is_finite(double value) noexcept {
  return (std::bit_cast<std::uint64_t>(value) & kDoubleExponentMask) !=
         kDoubleExponentMask;
}

bool is_zero(double value) noexcept {
  return (std::bit_cast<std::uint64_t>(value) & ~kDoubleSignBit) == 0;
}

bool has_sign_bit(double value) noexcept {
  return (std::bit_cast<std::uint64_t>(value) & kDoubleSignBit) != 0;
}

// Key of a non-NaN float whose unsigned order is the numeric order, with -0
// and +0 mapped to the same key. -inf maps below every finite value.
std::uint32_t order_key(std::uint32_t bits) noexcept {
  if ((bits & ~kFloatSignBit) == 0) {
    return kFloatSignBit;
  }
  return (bits & kFloatSignBit) != 0 ? ~bits : (bits | kFloatSignBit);
}

// The Split and draw domains of block64.
constexpr std::uint32_t kDomainDraw = 0;
constexpr std::uint32_t kDomainSplitAnchor = 1;
constexpr std::uint32_t kDomainSplitChild = 2;

// log2(e), the factor that turns a natural-log distance into a base-2 one.
constexpr double kLog2E = 1.4426950408889634;

bool temperature_ok(double temperature) noexcept {
  if (is_zero(temperature)) {
    return true;
  }
  if (has_sign_bit(temperature) || !is_finite(temperature)) {
    return false;
  }
  return is_finite(kLog2E / temperature);
}

bool top_p_ok(double top_p) noexcept {
  return !is_nan(top_p) && top_p > 0.0 && top_p <= 1.0;
}

SamplingConfigError check_kernel_rules(const SamplingConfig& config,
                                       std::size_t vocabulary) noexcept {
  if (!temperature_ok(config.temperature)) {
    return SamplingConfigError::Temperature;
  }
  if (!top_p_ok(config.top_p)) {
    return SamplingConfigError::TopP;
  }
  if (vocabulary > kMaxSamplingVocabulary) {
    return SamplingConfigError::Vocabulary;
  }
  return SamplingConfigError::None;
}

// A candidate token: `order` sorts ascending as (logit descending, id
// ascending), and its low 32 bits are the token id.
struct Candidate {
  std::uint64_t order;
  std::uint64_t weight;
};

std::uint64_t candidate_order(std::uint32_t key, std::uint32_t id) noexcept {
  return (static_cast<std::uint64_t>(~key) << 32) | id;
}

TokenId candidate_id(const Candidate& candidate) noexcept {
  return static_cast<TokenId>(lo32(candidate.order));
}

bool by_order(const Candidate& a, const Candidate& b) noexcept {
  return a.order < b.order;
}

bool by_id(const Candidate& a, const Candidate& b) noexcept {
  return lo32(a.order) < lo32(b.order);
}

}  // namespace

std::array<std::uint32_t, 4> philox4x32_10(
    std::array<std::uint32_t, 4> counter,
    std::array<std::uint32_t, 2> key) noexcept {
  for (int round = 0; round < 10; ++round) {
    if (round != 0) {
      key[0] += 0x9E3779B9U;
      key[1] += 0xBB67AE85U;
    }
    const std::uint64_t product0 =
        static_cast<std::uint64_t>(0xD2511F53U) * counter[0];
    const std::uint64_t product1 =
        static_cast<std::uint64_t>(0xCD9E8D57U) * counter[2];
    counter = {hi32(product1) ^ counter[1] ^ key[0], lo32(product1),
               hi32(product0) ^ counter[3] ^ key[1], lo32(product0)};
  }
  return counter;
}

std::uint64_t block64(std::uint64_t seed,
                      std::uint64_t stream,
                      std::uint32_t domain,
                      std::uint64_t index) noexcept {
  const std::array<std::uint32_t, 4> words = philox4x32_10(
      {lo32(index), (hi32(index) & 0x3FFFFFFFU) | (domain << 30),
       lo32(stream), hi32(stream)},
      {lo32(seed), hi32(seed)});
  return static_cast<std::uint64_t>(words[0]) |
         (static_cast<std::uint64_t>(words[1]) << 32);
}

std::uint64_t draw_value(const SamplingStream& stream) noexcept {
  return block64(stream.seed, stream.stream_id, kDomainDraw, stream.draws);
}

SamplingStream split_stream(const SamplingStream& parent,
                            std::uint64_t k) noexcept {
  const std::uint64_t anchor = block64(parent.seed, parent.stream_id,
                                       kDomainSplitAnchor, parent.draws);
  return SamplingStream{parent.seed,
                        block64(parent.seed, anchor, kDomainSplitChild, k), 0};
}

SamplingConfigError check_sampling_config(const SamplingConfig& config,
                                          std::size_t vocabulary) noexcept {
  const SamplingConfigError error = check_kernel_rules(config, vocabulary);
  if (error != SamplingConfigError::None) {
    return error;
  }
  for (const TokenId token : config.stop_tokens) {
    if (token >= vocabulary) {
      return SamplingConfigError::StopToken;
    }
  }
  return SamplingConfigError::None;
}

bool valid_sampling_config(const SamplingConfig& config,
                           std::size_t vocabulary) noexcept {
  return check_sampling_config(config, vocabulary) ==
         SamplingConfigError::None;
}

std::uint64_t weight_q40(double y) noexcept {
  std::uint64_t q = 0;
  if (!has_sign_bit(y)) {
    if (std::bit_cast<std::uint64_t>(y) >= kDoubleForty) {
      return 0;
    }
    // y < 40, so y * 2^40 < 2^46 is exact and fits a signed 64-bit integer.
    q = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(y * 1099511627776.0));
  }
  std::uint64_t value = kExp2Tables.entries[0][(q >> 30) & 1023];
  value = mul_q62(value, kExp2Tables.entries[1][(q >> 20) & 1023]);
  value = mul_q62(value, kExp2Tables.entries[2][(q >> 10) & 1023]);
  value = mul_q62(value, kExp2Tables.entries[3][q & 1023]);
  return value >> (22 + (q >> 40));
}

std::uint64_t exp2_table_entry(std::size_t table, std::size_t index) noexcept {
  if (table >= 4 || index >= 1024) {
    return 0;
  }
  return kExp2Tables.entries[table][index];
}

bool sample_token(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  TokenId& out) {
  const std::size_t vocabulary = logits.size();
  if (check_kernel_rules(config, vocabulary) != SamplingConfigError::None) {
    return false;
  }

  // Classify every logit by bit pattern and find the first maximum.
  std::size_t best = vocabulary;
  std::uint32_t best_key = 0;  // every finite key is above 0
  std::size_t finite = 0;
  for (std::size_t i = 0; i < vocabulary; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
    if ((bits & kFloatExponentMask) == kFloatExponentMask) {
      if ((bits & kFloatMantissaMask) != 0 || (bits & kFloatSignBit) == 0) {
        return false;  // NaN or +inf
      }
      continue;  // -inf: weight zero
    }
    ++finite;
    const std::uint32_t key = order_key(bits);
    if (key > best_key) {
      best_key = key;
      best = i;
    }
  }
  if (best == vocabulary) {
    return false;  // no finite logit
  }
  if (is_zero(config.temperature)) {
    out = static_cast<TokenId>(best);
    return true;
  }

  const double lmax = static_cast<double>(logits[best]);
  const double scale = kLog2E / config.temperature;
  const auto weight_of = [&](std::size_t i) {
    const double distance = lmax - static_cast<double>(logits[i]);
    const double y = distance * scale;
    return weight_q40(y);
  };
  const auto is_finite_logit = [&](std::size_t i) {
    return (std::bit_cast<std::uint32_t>(logits[i]) & kFloatExponentMask) !=
           kFloatExponentMask;
  };

  // Zero-weight tokens can never be selected and never change a prefix sum,
  // so they are dropped as soon as their weight is known. Likewise top-k with
  // k at least the number of finite logits keeps every token that can have a
  // nonzero weight and is the same as no top-k.
  const bool use_top_k = config.top_k != 0 && config.top_k < finite;
  const bool use_top_p = config.top_p < 1.0;
  std::vector<Candidate> candidates;
  if (use_top_k) {
    candidates.reserve(finite);
    for (std::size_t i = 0; i < vocabulary; ++i) {
      if (is_finite_logit(i)) {
        candidates.push_back(Candidate{
            candidate_order(order_key(std::bit_cast<std::uint32_t>(logits[i])),
                            static_cast<std::uint32_t>(i)),
            0});
      }
    }
    // Orders are distinct, so the first k are the same set for any
    // selection algorithm.
    const auto kth = candidates.begin() + config.top_k;
    std::nth_element(candidates.begin(), kth, candidates.end(), by_order);
    candidates.erase(kth, candidates.end());
    std::size_t kept = 0;
    for (const Candidate& candidate : candidates) {
      const std::uint64_t weight = weight_of(candidate_id(candidate));
      if (weight != 0) {
        candidates[kept++] = Candidate{candidate.order, weight};
      }
    }
    candidates.resize(kept);
  } else {
    for (std::size_t i = 0; i < vocabulary; ++i) {
      if (!is_finite_logit(i)) {
        continue;
      }
      const std::uint64_t weight = weight_of(i);
      if (weight != 0) {
        candidates.push_back(Candidate{
            candidate_order(order_key(std::bit_cast<std::uint32_t>(logits[i])),
                            static_cast<std::uint32_t>(i)),
            weight});
      }
    }
  }

  if (use_top_p) {
    std::sort(candidates.begin(), candidates.end(), by_order);
    std::uint64_t total = 0;
    for (const Candidate& candidate : candidates) {
      total += candidate.weight;
    }
    // top_p is in (0, 1), so top_p * 2^32 is exact and below 2^32.
    const auto p32 = static_cast<std::uint64_t>(
        static_cast<std::int64_t>(config.top_p * 4294967296.0));
    // threshold = ceil(total * p32 / 2^32); total < 2^63, so the high part
    // of the product is below 2^31.
    const std::uint64_t product_hi = mulhi64(total, p32);
    const std::uint64_t product_lo = total * p32;
    std::uint64_t threshold = (product_hi << 32) | (product_lo >> 32);
    if (lo32(product_lo) != 0) {
      ++threshold;
    }
    std::size_t prefix = 0;
    std::uint64_t cumulative = 0;
    while (prefix < candidates.size() && cumulative < threshold) {
      cumulative += candidates[prefix].weight;
      ++prefix;
    }
    candidates.resize(prefix == 0 ? 1 : prefix);
  }
  if (use_top_k || use_top_p) {
    std::sort(candidates.begin(), candidates.end(), by_id);
  }

  // The maximum logit has weight exactly 2^40, so total >= 2^40 > target
  // and the loop always selects a token. Total <= 2^23 * 2^40.
  std::uint64_t total = 0;
  for (const Candidate& candidate : candidates) {
    total += candidate.weight;
  }
  const std::uint64_t target = mulhi64(r, total);
  std::uint64_t cumulative = 0;
  for (const Candidate& candidate : candidates) {
    cumulative += candidate.weight;
    if (cumulative > target) {
      out = candidate_id(candidate);
      return true;
    }
  }
  return false;  // unreachable
}

}  // namespace branchforge::detail::reference_0_4
