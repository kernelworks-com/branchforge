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

namespace branchforge::detail {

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

bool min_p_ok(double min_p) noexcept {
  return !is_nan(min_p) && min_p >= 0.0 && min_p <= 1.0;
}

bool repeat_penalty_ok(double penalty) noexcept {
  return !is_nan(penalty) && penalty >= 0x1p-8 && penalty <= 0x1p8;
}

// frequency_penalty and presence_penalty.
bool additive_penalty_ok(double penalty) noexcept {
  return !is_nan(penalty) && penalty >= -256.0 && penalty <= 256.0;
}

// trunc(penalty * 2^32) for a penalty in [-256, 256]: the scaling is exact
// and the product's magnitude at most 2^40, so the conversion truncates
// toward zero and fits.
std::int64_t penalty_q32(double penalty) noexcept {
  return static_cast<std::int64_t>(penalty * 4294967296.0);
}

SamplingConfigError check_kernel_rules(const SamplingConfig& config,
                                       std::size_t vocabulary) noexcept {
  if (!temperature_ok(config.temperature)) {
    return SamplingConfigError::Temperature;
  }
  if (!top_p_ok(config.top_p)) {
    return SamplingConfigError::TopP;
  }
  if (!min_p_ok(config.min_p)) {
    return SamplingConfigError::MinP;
  }
  if (vocabulary > kMaxSamplingVocabulary) {
    return SamplingConfigError::Vocabulary;
  }
  return SamplingConfigError::None;
}

// A candidate token: `order` sorts ascending as (logit descending, id
// ascending), and its low 32 bits are the token id. Two tokens never have the
// same order, so every sort, heap and selection below that compares orders
// (or ids) has a unique result, whatever the standard library does with equal
// keys.
using Candidate = SamplerScratch::Candidate;

std::uint64_t candidate_order(std::uint32_t key, std::uint32_t id) noexcept {
  return (static_cast<std::uint64_t>(~key) << 32) | id;
}

TokenId candidate_id(const Candidate& candidate) noexcept {
  return static_cast<TokenId>(lo32(candidate.order));
}

// Function objects rather than functions, so that the algorithms inline them.
constexpr auto by_order = [](const Candidate& a, const Candidate& b) noexcept {
  return a.order < b.order;
};

constexpr auto by_id = [](const Candidate& a, const Candidate& b) noexcept {
  return lo32(a.order) < lo32(b.order);
};

bool is_finite_bits(std::uint32_t bits) noexcept {
  return (bits & kFloatExponentMask) != kFloatExponentMask;
}

// The order of token `id` with logit bit pattern `bits` (not NaN).
std::uint64_t order_of(std::uint32_t bits, std::size_t id) noexcept {
  return candidate_order(order_key(bits), static_cast<std::uint32_t>(id));
}

// Top-k up to this k keeps its candidates in a short list, found with a
// bounded heap, or by selection among all finite logits when there are at
// most kSelectAllLimit of them (faster for small vocabularies).
constexpr std::size_t kHeapTopKLimit = 4096;
constexpr std::size_t kSelectAllLimit = 1024;

// The top-p cut histograms the top 12 bits of the order first, then refines
// the boundary bucket 8 bits at a time until few enough candidates remain to
// sort.
constexpr int kBucketBits = 12;
constexpr std::size_t kBuckets = std::size_t{1} << kBucketBits;
constexpr int kDigitBits = 8;
constexpr std::size_t kDigits = std::size_t{1} << kDigitBits;
constexpr std::size_t kSortLimit = 48;

std::size_t bucket_of(std::uint32_t bits) noexcept {
  // The top 12 bits of the order are the top 12 bits of ~key.
  return static_cast<std::size_t>(~order_key(bits) >> (32 - kBucketBits));
}

// ceil(total * trunc(top_p * 2^32) / 2^32) for top_p in (0, 1).
std::uint64_t top_p_threshold(std::uint64_t total, double top_p) noexcept {
  // top_p * 2^32 is exact and below 2^32.
  const auto p32 = static_cast<std::uint64_t>(
      static_cast<std::int64_t>(top_p * 4294967296.0));
  // total <= 2^23 * 2^40 = 2^63 (reached with 2^23 equal logits) and
  // p32 < 2^32, so the high part of the product is below 2^31 and the shift
  // below cannot overflow; the result is at most total.
  const std::uint64_t product_hi = mulhi64(total, p32);
  const std::uint64_t product_lo = total * p32;
  std::uint64_t threshold = (product_hi << 32) | (product_lo >> 32);
  if (lo32(product_lo) != 0) {
    ++threshold;
  }
  return threshold;
}

// trunc(min_p * 2^32) * 2^8 for min_p in [0, 1]: the smallest weight that
// min-p keeps, as a fraction of the maximum weight 2^40. Zero, which disables
// min-p, for min_p below 2^-32 (and for -0).
std::uint64_t min_p_weight(double min_p) noexcept {
  // min_p * 2^32 is exact and at most 2^32, the conversion as in
  // top_p_threshold.
  const auto m32 = static_cast<std::uint64_t>(
      static_cast<std::int64_t>(min_p * 4294967296.0));
  return m32 << 8;
}

// The kept set of top-p, as the largest kept order and the kept weight.
struct Cut {
  std::uint64_t order;
  std::uint64_t kept;
};

// Finds the cut among the tokens `ids`: every token with a nonzero weight
// whose order has the same bits above `shift + 8` as theirs. Every token
// ordered before all of them is kept, with weight sum `before` < threshold,
// and the cut lies among them. Reorders and shrinks `ids`.
Cut refine_cut(std::span<const float> logits,
               const std::vector<std::uint64_t>& weights,
               std::vector<std::uint32_t>& ids,
               std::uint64_t before,
               std::uint64_t threshold,
               int shift,
               std::vector<std::uint64_t>& histogram) {
  const auto order = [&logits](std::uint32_t id) {
    return order_of(std::bit_cast<std::uint32_t>(logits[id]), id);
  };
  // After the digit at shift 4 the remaining orders differ only in their low
  // four bits, so at most 16 remain and the loop ends.
  for (; ids.size() > kSortLimit && shift >= 0; shift -= kDigitBits) {
    std::fill_n(histogram.begin(), kDigits, std::uint64_t{0});
    for (const std::uint32_t id : ids) {
      histogram[(order(id) >> shift) & (kDigits - 1)] += weights[id];
    }
    // The digits' weights sum to at least threshold - before, so the scan
    // stops before kDigits.
    std::size_t digit = 0;
    while (before + histogram[digit] < threshold) {
      before += histogram[digit];
      ++digit;
    }
    std::size_t kept = 0;
    for (const std::uint32_t id : ids) {
      if (((order(id) >> shift) & (kDigits - 1)) == digit) {
        ids[kept++] = id;
      }
    }
    ids.resize(kept);
  }
  std::sort(ids.begin(), ids.end(),
            [&order](std::uint32_t a, std::uint32_t b) {
              return order(a) < order(b);
            });
  std::uint64_t cumulative = before;
  for (const std::uint32_t id : ids) {
    cumulative += weights[id];
    if (cumulative >= threshold) {
      return {order(id), cumulative};
    }
  }
  return {~std::uint64_t{0}, cumulative};  // unreachable
}

// Top-k with k at most kHeapTopKLimit and below the number of finite logits
// (`finite`): finds the k smallest orders, with a bounded max-heap unless
// there are few finite logits, then applies top-p and the selection to that
// short list as the 0.4.0 kernel did, with min-p (`min_weight`, 0 when off)
// between the two.
bool sample_small_top_k(std::span<const float> logits,
                        const SamplingConfig& config,
                        std::uint64_t r,
                        std::size_t finite,
                        double lmax,
                        double scale,
                        std::uint64_t min_weight,
                        TokenId& out,
                        std::vector<Candidate>& candidates) {
  const std::size_t k = config.top_k;
  candidates.clear();
  if (finite <= kSelectAllLimit) {
    // Few finite logits: collect them all and select the k smallest orders.
    candidates.reserve(finite);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
      if (is_finite_bits(bits)) {
        candidates.push_back(Candidate{order_of(bits, i), 0});
      }
    }
    const auto kth = candidates.begin() + k;
    std::nth_element(candidates.begin(), kth, candidates.end(), by_order);
    candidates.erase(kth, candidates.end());
  } else {
    candidates.reserve(k);
    for (std::size_t i = 0; i < logits.size(); ++i) {
      const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
      if (!is_finite_bits(bits)) {
        continue;
      }
      const std::uint64_t order = order_of(bits, i);
      if (candidates.size() < k) {
        candidates.push_back(Candidate{order, 0});
        std::push_heap(candidates.begin(), candidates.end(), by_order);
      } else if (order < candidates.front().order) {
        // The heap's front is its largest order; replace it.
        std::pop_heap(candidates.begin(), candidates.end(), by_order);
        candidates.back().order = order;
        std::push_heap(candidates.begin(), candidates.end(), by_order);
      }
    }
  }
  // Zero-weight tokens can never be selected and never change a prefix sum.
  std::size_t kept = 0;
  std::uint64_t total = 0;
  for (const Candidate& candidate : candidates) {
    const double distance =
        lmax - static_cast<double>(logits[candidate_id(candidate)]);
    const std::uint64_t weight = weight_q40(distance * scale);
    if (weight != 0) {
      candidates[kept++] = Candidate{candidate.order, weight};
      total += weight;
    }
  }
  candidates.resize(kept);

  if (config.top_p < 1.0) {
    std::sort(candidates.begin(), candidates.end(), by_order);
    const std::uint64_t threshold = top_p_threshold(total, config.top_p);
    std::size_t prefix = 0;
    total = 0;
    while (prefix < candidates.size() && total < threshold) {
      total += candidates[prefix].weight;
      ++prefix;
    }
    if (prefix == 0) {
      // threshold 0: only the first maximum.
      total = candidates.front().weight;
      prefix = 1;
    }
    candidates.resize(prefix);
  }
  if (min_weight != 0) {
    // min-p after top-p: drop the kept tokens lighter than min_weight and
    // sum the rest. The maximum (weight 2^40 >= min_weight) always stays.
    std::size_t heavy = 0;
    total = 0;
    for (const Candidate& candidate : candidates) {
      if (candidate.weight >= min_weight) {
        candidates[heavy++] = candidate;
        total += candidate.weight;
      }
    }
    candidates.resize(heavy);
  }
  std::sort(candidates.begin(), candidates.end(), by_id);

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

// Writes the weight of every token to weights[0, logits.size()), zero unless
// the logit is finite and, when kBounded, its order is at most `bound`; when
// kHistogram, adds each weight to the histogram bucket of its order. Returns
// the weight sum. The four instantiations keep the tests out of the loop.
template <bool kHistogram, bool kBounded>
std::uint64_t fill_weights(std::span<const float> logits,
                           double lmax,
                           double scale,
                           std::uint64_t bound,
                           std::vector<std::uint64_t>& weights,
                           std::vector<std::uint64_t>& histogram) noexcept {
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
    std::uint64_t weight = 0;
    if (is_finite_bits(bits) && (!kBounded || order_of(bits, i) <= bound)) {
      weight = weight_q40((lmax - static_cast<double>(logits[i])) * scale);
    }
    weights[i] = weight;
    total += weight;
    if (kHistogram) {
      histogram[bucket_of(bits)] += weight;
    }
  }
  return total;
}

// Everything else: weights by token id in one pass (only tokens ordered at
// or before `bound` get one), the top-p cut by histogram, min-p
// (`min_weight`, 0 when off) on the tokens top-p kept, and the selection by
// one scan in ascending id.
bool sample_by_id(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  double lmax,
                  double scale,
                  std::size_t best,
                  std::uint64_t bound,
                  std::uint64_t min_weight,
                  TokenId& out,
                  SamplerScratch& scratch) {
  const std::size_t vocabulary = logits.size();
  const bool use_top_p = config.top_p < 1.0;
  std::vector<std::uint64_t>& weights = scratch.weights;
  std::vector<std::uint64_t>& histogram = scratch.histogram;
  weights.resize(vocabulary);
  if (use_top_p) {
    histogram.assign(kBuckets, 0);
  }

  // Every entry of weights[0, vocabulary) and of the histogram is written
  // before it is read, so nothing from an earlier call survives.
  // No finite token has order ~0 (its key would be 0), so ~0 means no bound.
  const bool bounded = bound != ~std::uint64_t{0};
  std::uint64_t total = 0;
  if (use_top_p) {
    total = bounded ? fill_weights<true, true>(logits, lmax, scale, bound,
                                               weights, histogram)
                    : fill_weights<true, false>(logits, lmax, scale, bound,
                                                weights, histogram);
  } else {
    total = bounded ? fill_weights<false, true>(logits, lmax, scale, bound,
                                                weights, histogram)
                    : fill_weights<false, false>(logits, lmax, scale, bound,
                                                 weights, histogram);
  }

  std::uint64_t cut = ~std::uint64_t{0};
  if (use_top_p) {
    const std::uint64_t threshold = top_p_threshold(total, config.top_p);
    if (threshold == 0) {
      // Only the first maximum, which has the smallest order.
      cut = order_of(std::bit_cast<std::uint32_t>(logits[best]), best);
      total = weights[best];
    } else {
      // threshold <= total, the sum of all buckets, so the scan stops
      // before kBuckets.
      std::uint64_t before = 0;
      std::size_t bucket = 0;
      while (before + histogram[bucket] < threshold) {
        before += histogram[bucket];
        ++bucket;
      }
      std::vector<std::uint32_t>& ids = scratch.bucket;
      ids.clear();
      for (std::size_t i = 0; i < vocabulary; ++i) {
        if (weights[i] != 0 &&
            bucket_of(std::bit_cast<std::uint32_t>(logits[i])) == bucket) {
          ids.push_back(static_cast<std::uint32_t>(i));
        }
      }
      const Cut found =
          refine_cut(logits, weights, ids, before, threshold,
                     64 - kBucketBits - kDigitBits, histogram);
      cut = found.order;
      total = found.kept;
    }
  }

  if (min_weight != 0) {
    // min-p after top-p: the kept tokens are those top-p kept whose weight
    // is at least min_weight. The cut above was found with every weight, so
    // min-p cannot move it; only the total changes.
    total = 0;
    for (std::size_t i = 0; i < vocabulary; ++i) {
      const std::uint64_t weight = weights[i];
      if (weight >= min_weight &&
          (!use_top_p ||
           order_of(std::bit_cast<std::uint32_t>(logits[i]), i) <= cut)) {
        total += weight;
      }
    }
  }

  // The maximum logit has weight exactly 2^40 and is always kept (min_weight
  // is at most 2^40), so total >= 2^40 > target and the loop always selects
  // a token.
  const std::uint64_t target = mulhi64(r, total);
  std::uint64_t cumulative = 0;
  for (std::size_t i = 0; i < vocabulary; ++i) {
    const std::uint64_t weight = weights[i];
    if (weight == 0 || (min_weight != 0 && weight < min_weight) ||
        (use_top_p &&
         order_of(std::bit_cast<std::uint32_t>(logits[i]), i) > cut)) {
      continue;
    }
    cumulative += weight;
    if (cumulative > target) {
      out = static_cast<TokenId>(i);
      return true;
    }
  }
  return false;  // unreachable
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
  if (!repeat_penalty_ok(config.repeat_penalty)) {
    return SamplingConfigError::RepeatPenalty;
  }
  if (!additive_penalty_ok(config.frequency_penalty)) {
    return SamplingConfigError::FrequencyPenalty;
  }
  if (!additive_penalty_ok(config.presence_penalty)) {
    return SamplingConfigError::PresencePenalty;
  }
  if (config.penalty_last_n > kMaxPenaltyLastN) {
    return SamplingConfigError::PenaltyLastN;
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

PenaltyRule penalty_rule(const SamplingConfig& config) noexcept {
  return PenaltyRule{config.repeat_penalty,
                     penalty_q32(config.frequency_penalty),
                     penalty_q32(config.presence_penalty)};
}

bool penalties_active(const SamplingConfig& config) noexcept {
  if (config.penalty_last_n == 0) {
    return false;
  }
  const PenaltyRule rule = penalty_rule(config);
  return !(rule.repeat == 1.0 && rule.frequency_q32 == 0 &&
           rule.presence_q32 == 0);
}

float penalize_logit(float logit,
                     std::uint32_t count,
                     const PenaltyRule& rule) noexcept {
  if (count == 0 || !is_finite_bits(std::bit_cast<std::uint32_t>(logit))) {
    return logit;
  }
  constexpr double kFloatMax = 0x1.fffffep127;
  double x = static_cast<double>(logit);
  x = x <= 0.0 ? x * rule.repeat : x / rule.repeat;
  // Rounded to float before the subtraction: part of the definition, and
  // what keeps the product from being fused with the subtraction below.
  const float y = static_cast<float>(std::clamp(x, -kFloatMax, kFloatMax));
  // |count * frequency_q32| <= 2^20 * 2^40 and |presence_q32| <= 2^40, so
  // the sum fits. Its conversion to double may round (above 2^53); the
  // scaling by 2^-32 is exact, so a fused multiply-add gives the same z.
  const std::int64_t units =
      static_cast<std::int64_t>(count) * rule.frequency_q32 + rule.presence_q32;
  const double z =
      static_cast<double>(y) - static_cast<double>(units) * 0x1p-32;
  return static_cast<float>(std::clamp(z, -kFloatMax, kFloatMax));
}

void apply_penalties(std::span<const float> logits,
                     std::span<const std::uint32_t> counts,
                     const PenaltyRule& rule,
                     std::span<float> out) noexcept {
  const std::size_t size =
      std::min({logits.size(), counts.size(), out.size()});
  for (std::size_t i = 0; i < size; ++i) {
    out[i] = penalize_logit(logits[i], counts[i], rule);
  }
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
  SamplerScratch scratch;
  return sample_token(logits, config, r, out, scratch);
}

bool sample_token(std::span<const float> logits,
                  const SamplingConfig& config,
                  std::uint64_t r,
                  TokenId& out,
                  SamplerScratch& scratch) {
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
  const std::uint64_t min_weight = min_p_weight(config.min_p);

  // Top-k with k at least the number of finite logits keeps every token that
  // can have a nonzero weight and is the same as no top-k.
  if (config.top_k == 0 || config.top_k >= finite) {
    return sample_by_id(logits, config, r, lmax, scale, best,
                        ~std::uint64_t{0}, min_weight, out, scratch);
  }
  if (config.top_k <= kHeapTopKLimit) {
    return sample_small_top_k(logits, config, r, finite, lmax, scale,
                              min_weight, out, scratch.candidates);
  }
  // Large k: the kept tokens are the finite ones whose order is at most the
  // k-th smallest order, which is unique because orders are distinct. The
  // orders are gathered in the weights array, which sample_by_id then
  // overwrites.
  std::vector<std::uint64_t>& orders = scratch.weights;
  orders.resize(vocabulary);
  std::size_t count = 0;
  for (std::size_t i = 0; i < vocabulary; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(logits[i]);
    if (is_finite_bits(bits)) {
      orders[count++] = order_of(bits, i);
    }
  }
  const auto kth = orders.begin() + (config.top_k - 1);
  std::nth_element(orders.begin(), kth, orders.begin() + count);
  const std::uint64_t bound = *kth;
  return sample_by_id(logits, config, r, lmax, scale, best, bound, min_weight,
                      out, scratch);
}

}  // namespace branchforge::detail
