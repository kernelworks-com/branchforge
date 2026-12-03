// Randomized differential test of the internal sampling kernel against the
// frozen 0.4.0 routine (tests/sampler_reference_0_4.cpp). For every case both
// must accept or reject alike and choose the same token. Then min-p, which
// the 0.4.0 routine lacks, against a brute-force implementation of the rule
// and in passes where min-p must change nothing (see "min-p" below).
//
// Usage: branchforge_sampler_differential_tests [cases-per-seed [seed...]]
// Without arguments it runs a fixed number of cases for three fixed seeds;
// Debug builds run fewer cases. At least half of the random cases have a
// vocabulary of 3,000 to 140,000. Inputs are built from integers and bit
// patterns only, so every build sees the same cases.

#include "sampler.hpp"
#include "sampler_reference_0_4.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using branchforge::TokenId;
using branchforge::detail::SamplerScratch;
using branchforge::detail::SamplingConfig;

struct SplitMix {
  std::uint64_t state;
  std::uint64_t next() {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  std::uint64_t below(std::uint64_t n) { return next() % n; }
};

constexpr std::uint32_t kNegInf = 0xFF800000U;
constexpr std::uint32_t kPosInf = 0x7F800000U;
constexpr std::uint32_t kQuietNan = 0x7FC00000U;

std::uint32_t int_bits(std::int32_t value) {
  return std::bit_cast<std::uint32_t>(static_cast<float>(value));
}

// x * 2^-shift for |x| < 2^24 and small shift: exact.
std::uint32_t scaled_bits(std::int32_t x, int shift) {
  return std::bit_cast<std::uint32_t>(static_cast<float>(x) /
                                      static_cast<float>(1 << shift));
}

enum class Shape {
  Mixture,       // the golden digest's mix: NaN, +-inf, subnormals, ties
  Bell,          // sum of four uniforms, sd about 4.6
  Peaked,        // the same, sd about 18
  Flat,          // the same, sd about 0.07: nearly equal logits
  Cluster,       // equal high bits, random low 12 mantissa bits
  Ties,          // five distinct values
  Integers,      // 0 down to -11: exact power-of-two weights at T = log2(e)
  Specials,      // mostly -inf with subnormals, signed zeros, rare NaN or +inf
  Count,
};

std::uint32_t bell(SplitMix& rng, int shift) {
  std::int32_t sum = 0;
  for (int k = 0; k < 4; ++k) {
    sum += static_cast<std::int32_t>(rng.next() >> 48);
  }
  return scaled_bits(sum - 131070, shift);
}

std::uint32_t logit_bits(SplitMix& rng,
                         Shape shape,
                         const std::vector<std::uint32_t>& earlier,
                         std::uint32_t base) {
  const std::uint64_t r = rng.next();
  switch (shape) {
    case Shape::Mixture:
      switch (r >> 61) {
        case 0:
          return int_bits(static_cast<std::int32_t>((r >> 8) % 41) - 20);
        case 1:
          return static_cast<std::uint32_t>((r & 0x7FFFFF) |
                                            (((r >> 32) & 1) << 31));
        case 2:
          return static_cast<std::uint32_t>(((r >> 8) & 1) << 31);
        case 3:
          return kNegInf;
        case 4: {
          auto b = static_cast<std::uint32_t>(r);
          if ((b & 0x7F800000U) == 0x7F800000U) {
            b &= ~0x00800000U;
          }
          return b;
        }
        case 5:
          return static_cast<std::uint32_t>((((r >> 40) & 1) << 31) |
                                            ((120 + (r >> 8) % 15) << 23) |
                                            ((r >> 20) & 0x7FFFFF));
        case 6:
          return earlier.empty() ? 0 : earlier[(r >> 8) % earlier.size()];
        default:
          if ((r >> 8) % 4096 == 0) {
            return ((r >> 20) & 1) != 0 ? kQuietNan : kPosInf;
          }
          return int_bits(static_cast<std::int32_t>((r >> 8) % 7));
      }
    case Shape::Bell:
      return bell(rng, 13);
    case Shape::Peaked:
      return bell(rng, 11);
    case Shape::Flat:
      return bell(rng, 19);
    case Shape::Cluster:
      return (base & ~0xFFFU) | static_cast<std::uint32_t>(r & 0xFFF);
    case Shape::Ties:
      return int_bits(static_cast<std::int32_t>(r % 5) - 2);
    case Shape::Integers:
      return r % 64 == 0 ? kNegInf
                         : int_bits(-static_cast<std::int32_t>(r % 12));
    case Shape::Specials:
      switch (r % 16) {
        case 0:
          return static_cast<std::uint32_t>(((r >> 8) & 0x7FFFFF) |
                                            (((r >> 40) & 1) << 31));
        case 1:
          return static_cast<std::uint32_t>(((r >> 8) & 1) << 31);
        case 2:
          return 0x00000001U;
        default:
          if ((r >> 8) % 65536 == 0) {
            return ((r >> 30) & 1) != 0 ? kQuietNan : kPosInf;
          }
          return kNegInf;
      }
    case Shape::Count:
      break;
  }
  return 0;
}

constexpr std::uint64_t kTemperatures[] = {
    0x0000000000000000ULL,  // 0
    0x8000000000000000ULL,  // -0
    0x3EB0C6F7A0B5ED8DULL,  // 1e-6
    0x3FE6666666666666ULL,  // 0.7
    0x3FE999999999999AULL,  // 0.8
    0x3FF0000000000000ULL,  // 1
    0x3FF4CCCCCCCCCCCDULL,  // 1.3
    0x401C000000000000ULL,  // 7
    0x412E848000000000ULL,  // 1e6
    0x01A56E1FC2F8F359ULL,  // 1e-300
    0x0005C551D94AE0C0ULL,  // smallest valid
    0x0005C551D94AE0BFULL,  // largest invalid
    0x7FEFFFFFFFFFFFFFULL,  // largest double
    0x0010000000000000ULL,  // smallest normal (valid)
    0x0000000000000001ULL,  // smallest subnormal (invalid)
    0xBFF0000000000000ULL,  // -1
    0x7FF8000000000000ULL,  // NaN
    0x7FF0000000000000ULL,  // inf
};

double temperature_for(SplitMix& rng, Shape shape) {
  if (shape == Shape::Integers && rng.below(4) != 0) {
    // log2(e) / 2^j: scale 2^j, so weights stay exact powers of two.
    return std::bit_cast<double>(0x3FF71547652B82FEULL -
                                 (rng.below(3) << 52));
  }
  if (rng.below(3) == 0) {
    // Any positive double from about 2^-15 to 2^57.
    return std::bit_cast<double>(0x3F00000000000000ULL +
                                 rng.below(0x0480000000000000ULL));
  }
  return std::bit_cast<double>(
      kTemperatures[rng.below(std::size(kTemperatures))]);
}

double top_p_for(SplitMix& rng) {
  switch (rng.below(10)) {
    case 0:
    case 1:
      return 1.0;
    case 2:  // below 2^-32: threshold 0
      return std::bit_cast<double>(0x3DE0000000000000ULL +
                                   rng.below(0x0010000000000000ULL));
    case 3:  // within 1000 ulps below 1
      return std::bit_cast<double>(0x3FEFFFFFFFFFFFFFULL - rng.below(1000));
    case 4: {  // dyadic m / 2^j
      const unsigned j = 1 + static_cast<unsigned>(rng.below(16));
      const std::uint64_t m = 1 + rng.below((std::uint64_t{1} << j) - 1);
      return static_cast<double>(m) /
             static_cast<double>(std::uint64_t{1} << j);
    }
    case 5:  // 0.9, 0.5, or invalid
      switch (rng.below(5)) {
        case 0:
          return 0.9;
        case 1:
          return 0.5;
        case 2:
          return 0.0;
        case 3:
          return std::bit_cast<double>(0x3FF0000000000001ULL);
        default:
          return std::bit_cast<double>(0x7FF8000000000000ULL);
      }
    default:  // uniform in (0, 1)
      return static_cast<double>((rng.next() >> 11) + 1) * 0x1p-53;
  }
}

std::uint32_t top_k_for(SplitMix& rng, std::size_t vocabulary,
                        std::size_t finite) {
  switch (rng.below(12)) {
    case 0:
      return static_cast<std::uint32_t>(1 + rng.below(40));
    case 1:
      return static_cast<std::uint32_t>(1 + rng.below(4096));
    case 2:  // either side of the heap limit
      return static_cast<std::uint32_t>(4095 + rng.below(3));
    case 3:
      return static_cast<std::uint32_t>(4097 + rng.below(vocabulary + 1));
    case 4:  // around the number of finite logits
      return static_cast<std::uint32_t>(finite + rng.below(3)) -
             (finite > 0 ? 1U : 0U);
    case 5:
      return static_cast<std::uint32_t>(rng.below(vocabulary + 3));
    default:
      return 0;
  }
}

struct Totals {
  long cases = 0;
  long large = 0;
  long accepted = 0;
  long top_p_sampled = 0;
  long small_top_k = 0;
  long large_top_k = 0;
  long crafted = 0;
  long fresh_scratch = 0;
  long mismatches = 0;
};

class Runner {
 public:
  explicit Runner(Totals& totals) : totals_(totals) {}

  void run(const std::vector<float>& logits, const SamplingConfig& config,
           std::uint64_t r, const std::string& label) {
    TokenId expected = 0xDEADBEEFU;
    TokenId got = 0xDEADBEEFU;
    const bool expected_ok = branchforge::detail::reference_0_4::sample_token(
        logits, config, r, expected);
    const bool got_ok = branchforge::detail::sample_token(logits, config, r,
                                                          got, scratch_);
    bool same = expected_ok == got_ok && expected == got;
    // Every 32nd case also through the overload with its own scratch.
    if ((totals_.cases & 31) == 0) {
      TokenId fresh = 0xDEADBEEFU;
      const bool fresh_ok =
          branchforge::detail::sample_token(logits, config, r, fresh);
      same = same && fresh_ok == expected_ok && fresh == expected;
      ++totals_.fresh_scratch;
    }
    ++totals_.cases;
    if (logits.size() >= 3000 && logits.size() <= 140000) {
      ++totals_.large;
    }
    if (expected_ok) {
      ++totals_.accepted;
      if (config.temperature != 0.0 && config.top_p < 1.0) {
        ++totals_.top_p_sampled;
      }
    }
    if (!same) {
      if (++totals_.mismatches <= 20) {
        std::cerr << "MISMATCH " << label << ": vocabulary " << logits.size()
                  << " T " << config.temperature << " top_k " << config.top_k
                  << " top_p " << config.top_p << " r " << r << ": 0.4.0 "
                  << expected_ok << "/" << expected << ", kernel " << got_ok
                  << "/" << got << '\n';
      }
    }
  }

 private:
  Totals& totals_;
  // One scratch for every case, so stale contents from a different
  // vocabulary or configuration would show up as a mismatch.
  SamplerScratch scratch_;
};

void random_cases(std::uint64_t seed, long count, Totals& totals,
                  Runner& runner) {
  SplitMix rng{seed};
  std::vector<std::uint32_t> bits;
  std::vector<float> logits;
  for (long c = 0; c < count; ++c) {
    std::size_t vocabulary = 0;
    switch (rng.below(8)) {
      case 0:
      case 1:
      case 2:
      case 3:
        vocabulary = 3000 + rng.below(137001);
        break;
      case 4:
      case 5:
        vocabulary = 1 + rng.below(300);
        break;
      case 6:
        vocabulary = 1 + rng.below(9000);
        break;
      default: {
        constexpr std::size_t edges[] = {1, 2, 48, 49, 64, 4095, 4096, 4097};
        vocabulary = edges[rng.below(std::size(edges))];
        break;
      }
    }
    const auto shape = static_cast<Shape>(
        rng.below(static_cast<std::uint64_t>(Shape::Count)));
    const auto base = static_cast<std::uint32_t>(
        (rng.below(2) << 31) | ((100 + rng.below(35)) << 23));
    bits.clear();
    std::size_t finite = 0;
    for (std::size_t i = 0; i < vocabulary; ++i) {
      bits.push_back(logit_bits(rng, shape, bits, base));
      finite += (bits.back() & 0x7F800000U) != 0x7F800000U ? 1 : 0;
    }
    logits.resize(vocabulary);
    for (std::size_t i = 0; i < vocabulary; ++i) {
      logits[i] = std::bit_cast<float>(bits[i]);
    }
    SamplingConfig config;
    config.temperature = temperature_for(rng, shape);
    config.top_k = top_k_for(rng, vocabulary, finite);
    config.top_p = top_p_for(rng);
    if (config.top_k != 0 && config.top_k < finite) {
      ++(config.top_k <= 4096 ? totals.small_top_k : totals.large_top_k);
    }
    const std::uint64_t r = rng.below(16) == 0
                                ? (rng.below(2) != 0 ? ~std::uint64_t{0} : 0)
                                : rng.next();
    runner.run(logits, config, r,
               "seed " + std::to_string(seed) + " case " + std::to_string(c));
  }
}

// Logits 0, -1 and -2 (weights 2^40, 2^39, 2^38 at T = log2(e)) with counts
// a, b, c and 4a + 2b + c = 2^m, and top_p the exact share of the first one
// or two values: the cumulative weight meets the threshold exactly at a
// bucket edge. Values -5 and -6 inside one bucket pair, and logits spread
// across one bucket by their low mantissa bits, put the exact cut inside a
// bucket.
void crafted_cases(std::uint64_t seed, long count, Totals& totals,
                   Runner& runner) {
  SplitMix rng{seed ^ 0xC0FFEEULL};
  std::vector<std::uint32_t> bits;
  std::vector<float> logits;
  for (long c = 0; c < count; ++c) {
    const unsigned m = 8 + static_cast<unsigned>(rng.below(9));
    const std::uint64_t full = std::uint64_t{1} << m;
    const std::uint64_t a = 1 + rng.below(full / 8);
    const std::uint64_t b = rng.below((full - 4 * a) / 4 + 1);
    const std::uint64_t rest = full - 4 * a - 2 * b;
    bits.clear();
    bits.insert(bits.end(), a, int_bits(0));
    bits.insert(bits.end(), b, int_bits(-1));
    bits.insert(bits.end(), rest, int_bits(-2));
    // Zero-weight and -inf padding, which must not move the cut.
    const std::uint64_t padding = rng.below(full / 2 + 1);
    for (std::uint64_t i = 0; i < padding; ++i) {
      bits.push_back(rng.below(2) != 0 ? kNegInf : int_bits(-60));
    }
    for (std::size_t i = bits.size(); i > 1; --i) {
      std::swap(bits[i - 1], bits[rng.below(i)]);
    }
    logits.resize(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) {
      logits[i] = std::bit_cast<float>(bits[i]);
    }
    SamplingConfig config;
    config.temperature = 1.4426950408889634;
    std::uint64_t share = 4 * a;
    switch (rng.below(4)) {
      case 0:
        share = 4 * a + 2 * b;
        break;
      case 1:  // inside the -1 group
        share = 4 * a + 2 * rng.below(b + 1);
        break;
      case 2:  // inside the -2 group
        share = 4 * a + 2 * b + rng.below(rest + 1);
        break;
      default:
        break;
    }
    if (share == 0 || share >= full) {
      continue;
    }
    config.top_p = static_cast<double>(share) / static_cast<double>(full);
    const std::size_t weighted = a + b + rest;
    switch (rng.below(5)) {
      case 0:
      case 1:  // every weighted token; top-k is on if there is -60 padding
        config.top_k = static_cast<std::uint32_t>(weighted);
        break;
      case 2:
        config.top_k = static_cast<std::uint32_t>(weighted - rng.below(3));
        break;
      case 3:  // at least the number of finite logits: no top-k
        config.top_k = static_cast<std::uint32_t>(weighted + padding);
        break;
      default:
        break;
    }
    ++totals.crafted;
    runner.run(logits, config, rng.next(),
               "crafted seed " + std::to_string(seed) + " case " +
                   std::to_string(c));
  }
}

// --- min-p ---------------------------------------------------------------
//
// The 0.4.0 routine has no min-p, so min-p is checked three ways: against a
// brute-force implementation of the documented rule, against the 0.4.0
// routine where min-p must change nothing (min_p below 2^-32 or -0), and
// metamorphically (a threshold at or below every kept weight changes
// nothing). The passes use seeds of their own, so the cases above are the
// same as before min-p existed.

// floor(a * b / 2^64) by schoolbook multiplication of 32-bit halves.
std::uint64_t product_high(std::uint64_t a, std::uint64_t b) {
  constexpr std::uint64_t kLow = 0xFFFFFFFFULL;
  const std::uint64_t ll = (a & kLow) * (b & kLow);
  const std::uint64_t lh = (a & kLow) * (b >> 32);
  const std::uint64_t hl = (a >> 32) * (b & kLow);
  const std::uint64_t hh = (a >> 32) * (b >> 32);
  const std::uint64_t middle = (ll >> 32) + (lh & kLow) + (hl & kLow);
  return hh + (lh >> 32) + (hl >> 32) + (middle >> 32);
}

struct BruteForce {
  bool ok = false;
  TokenId token = 0;
  // Smallest nonzero weight top-k and top-p keep (0 for greedy).
  std::uint64_t lightest_kept = 0;
  // Whether min-p removed a token of nonzero weight.
  bool min_p_removed = false;
};

// The documented rule, step by step on the whole vocabulary: validate,
// weigh every finite token, sort by (logit descending, id ascending), cut to
// the top-k prefix, cut to the top-p prefix, drop weights below
// trunc(min_p * 2^32) * 2^8, then select in id order.
BruteForce brute_force(const std::vector<float>& logits,
                       const SamplingConfig& config, std::uint64_t r) {
  BruteForce result;
  const double t = config.temperature;
  const bool temperature_ok =
      t == 0.0 ||
      (t > 0.0 && std::isfinite(t) && std::isfinite(1.4426950408889634 / t));
  const bool top_p_ok = config.top_p > 0.0 && config.top_p <= 1.0;
  const bool min_p_ok = config.min_p >= 0.0 && config.min_p <= 1.0;
  if (!temperature_ok || !top_p_ok || !min_p_ok ||
      logits.size() > (std::size_t{1} << 23)) {
    return result;
  }
  std::vector<std::uint32_t> order;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float logit = logits[i];
    if (std::isnan(logit) || logit == std::numeric_limits<float>::infinity()) {
      return result;
    }
    if (std::isfinite(logit)) {
      order.push_back(static_cast<std::uint32_t>(i));
    }
  }
  if (order.empty()) {
    return result;
  }
  // -0 == +0 as floats, so they tie and the id decides.
  std::stable_sort(order.begin(), order.end(),
                   [&logits](std::uint32_t a, std::uint32_t b) {
                     return logits[a] > logits[b];
                   });
  result.ok = true;
  if (t == 0.0) {
    result.token = order.front();
    return result;
  }
  const double lmax = static_cast<double>(logits[order.front()]);
  const double scale = 1.4426950408889634 / t;
  std::vector<std::uint64_t> weight(logits.size(), 0);
  for (const std::uint32_t id : order) {
    weight[id] = branchforge::detail::weight_q40(
        (lmax - static_cast<double>(logits[id])) * scale);
  }
  if (config.top_k != 0 && config.top_k < order.size()) {
    order.resize(config.top_k);
  }
  std::uint64_t total = 0;
  for (const std::uint32_t id : order) {
    total += weight[id];
  }
  if (config.top_p < 1.0) {
    const auto p32 = static_cast<std::uint64_t>(config.top_p * 4294967296.0);
    // ceil(total * p32 / 2^32) with total = hi * 2^32 + lo.
    const std::uint64_t low = (total & 0xFFFFFFFFULL) * p32;
    const std::uint64_t threshold = (total >> 32) * p32 + (low >> 32) +
                                    ((low & 0xFFFFFFFFULL) != 0 ? 1 : 0);
    std::size_t prefix = 0;
    std::uint64_t sum = 0;
    while (prefix < order.size() && sum < threshold) {
      sum += weight[order[prefix]];
      ++prefix;
    }
    order.resize(prefix == 0 ? 1 : prefix);
  }
  for (const std::uint32_t id : order) {
    if (weight[id] != 0 &&
        (result.lightest_kept == 0 || weight[id] < result.lightest_kept)) {
      result.lightest_kept = weight[id];
    }
  }
  const auto m32 = static_cast<std::uint64_t>(config.min_p * 4294967296.0);
  const std::uint64_t floor_weight = m32 * 256;
  std::vector<std::uint32_t> kept;
  for (const std::uint32_t id : order) {
    if (weight[id] >= floor_weight) {
      kept.push_back(id);
    } else if (weight[id] != 0) {
      result.min_p_removed = true;
    }
  }
  std::sort(kept.begin(), kept.end());
  total = 0;
  for (const std::uint32_t id : kept) {
    total += weight[id];
  }
  const std::uint64_t target = product_high(r, total);
  std::uint64_t cumulative = 0;
  for (const std::uint32_t id : kept) {
    cumulative += weight[id];
    if (cumulative > target) {
      result.token = id;
      return result;
    }
  }
  result.ok = false;  // no token selected: never for a valid rule
  return result;
}

double min_p_for(SplitMix& rng) {
  switch (rng.below(9)) {
    case 0:  // 2^-j, j = 1..40
      return std::bit_cast<double>((1023 - (1 + rng.below(40))) << 52);
    case 1: {  // a multiple of 2^-32, or one ulp either side of one
      const std::uint64_t k = 1 + rng.below(std::uint64_t{1} << 32);
      const double base = static_cast<double>(k) * 0x1p-32;
      const std::uint64_t moved =
          std::bit_cast<std::uint64_t>(base) + rng.below(3) - 1;
      const double value = std::bit_cast<double>(moved);
      return value > 1.0 ? 1.0 : value;
    }
    case 2:
      return 1.0;
    case 3:  // below 2^-32: no filter
      return std::bit_cast<double>(rng.below(0x3DF0000000000000ULL));
    case 4: {
      constexpr double common[] = {0.01, 0.05, 0.1, 0.2, 0.5, 0.9};
      return common[rng.below(std::size(common))];
    }
    case 5:
      return rng.below(2) != 0 ? -0.0 : 0.0;
    case 6:  // uniform in (0, 1)
      return static_cast<double>((rng.next() >> 11) + 1) * 0x1p-53;
    default:  // log-uniform from 2^-40 to 1
      return std::bit_cast<double>(
          0x3D70000000000000ULL +
          rng.below(0x3FF0000000000000ULL - 0x3D70000000000000ULL));
  }
}

// Random logits of one of the shapes above (Shape::Count: any), as
// random_cases draws them but with vocabularies up to 33,000 to keep the
// brute force affordable. Returns the number of finite logits.
std::size_t random_logits(SplitMix& rng, std::vector<std::uint32_t>& bits,
                          std::vector<float>& logits,
                          Shape shape = Shape::Count) {
  std::size_t vocabulary = 0;
  switch (rng.below(4)) {
    case 0:
    case 1:
      vocabulary = 3000 + rng.below(30001);
      break;
    case 2:
      vocabulary = 1 + rng.below(300);
      break;
    default:
      vocabulary = 1 + rng.below(9000);
      break;
  }
  if (shape == Shape::Count) {
    shape = static_cast<Shape>(
        rng.below(static_cast<std::uint64_t>(Shape::Count)));
  }
  const auto base = static_cast<std::uint32_t>(
      (rng.below(2) << 31) | ((100 + rng.below(35)) << 23));
  bits.clear();
  std::size_t finite = 0;
  for (std::size_t i = 0; i < vocabulary; ++i) {
    bits.push_back(logit_bits(rng, shape, bits, base));
    finite += (bits.back() & 0x7F800000U) != 0x7F800000U ? 1 : 0;
  }
  logits.resize(vocabulary);
  for (std::size_t i = 0; i < vocabulary; ++i) {
    logits[i] = std::bit_cast<float>(bits[i]);
  }
  return finite;
}

std::uint64_t random_value(SplitMix& rng) {
  return rng.below(16) == 0 ? (rng.below(2) != 0 ? ~std::uint64_t{0} : 0)
                            : rng.next();
}

struct MinPTotals {
  long brute_force = 0;
  // Cases where min-p removed a weighted token, by kernel path (no top-k,
  // top-k up to 4096, larger top-k) and top-p off or on.
  long removed[3][2] = {};
  long below_resolution = 0;
  long metamorphic = 0;
  long metamorphic_active = 0;
  long mismatches = 0;
};

void min_p_mismatch(MinPTotals& totals, const std::string& label,
                    const std::vector<float>& logits,
                    const SamplingConfig& config, std::uint64_t r,
                    bool expected_ok, TokenId expected, bool got_ok,
                    TokenId got) {
  if (++totals.mismatches <= 20) {
    std::cerr << "MISMATCH " << label << ": vocabulary " << logits.size()
              << " T " << config.temperature << " top_k " << config.top_k
              << " top_p " << config.top_p << " min_p " << config.min_p
              << " r " << r << ": expected " << expected_ok << "/" << expected
              << ", kernel " << got_ok << "/" << got << '\n';
  }
}

// The kernel against brute_force. Each case picks a kernel path on purpose:
// no top-k, top-k up to 4096, or top-k above 4096 (when the logits allow).
// Every other case is aimed: integer logits at T = log2(e) (exact power-of-two
// weights) or a peaked bell at T = 1, top-p from 1/2 to 1 and min_p up to
// 1/2, so that top-p keeps tokens min-p then removes.
void min_p_brute_force_cases(std::uint64_t seed, long count,
                             MinPTotals& totals, SamplerScratch& scratch) {
  SplitMix rng{seed ^ 0x5EED0F313Bull};
  std::vector<std::uint32_t> bits;
  std::vector<float> logits;
  for (long c = 0; c < count; ++c) {
    const bool aimed = (c & 1) != 0;
    const bool integers = rng.below(2) != 0;
    const std::size_t finite =
        aimed ? random_logits(rng, bits, logits,
                              integers ? Shape::Integers : Shape::Peaked)
              : random_logits(rng, bits, logits);
    SamplingConfig config;
    if (aimed) {
      config.temperature = integers ? 1.4426950408889634 : 1.0;
    } else {
      config.temperature =
          rng.below(8) == 0 ? 0.0 : temperature_for(rng, Shape::Bell);
    }
    int path = static_cast<int>(rng.below(3));
    if (path == 2 && finite > 4098) {
      config.top_k = static_cast<std::uint32_t>(4097 + rng.below(finite - 4097));
    } else if (path >= 1 && finite > 1) {
      path = 1;
      const std::size_t limit = finite - 1 < 4096 ? finite - 1 : 4096;
      config.top_k = static_cast<std::uint32_t>(1 + rng.below(limit));
    } else {
      path = 0;
      config.top_k = rng.below(2) != 0
                         ? 0
                         : static_cast<std::uint32_t>(finite + rng.below(3));
    }
    const bool top_p_on = rng.below(2) != 0;
    if (aimed) {
      // top_p in [1/2, 1), min_p 2^-j (j = 1..8) or in (0, 1/2].
      config.top_p =
          top_p_on ? 0.5 + static_cast<double>(rng.next() >> 11) * 0x1p-54
                   : 1.0;
      config.min_p =
          rng.below(2) != 0
              ? std::bit_cast<double>((1023 - (1 + rng.below(8))) << 52)
              : static_cast<double>((rng.next() >> 11) + 1) * 0x1p-54;
    } else {
      config.top_p = top_p_on ? top_p_for(rng) : 1.0;
      config.min_p = min_p_for(rng);
    }
    const std::uint64_t r = random_value(rng);

    const BruteForce expected = brute_force(logits, config, r);
    TokenId got = 0xDEADBEEFU;
    const bool got_ok =
        branchforge::detail::sample_token(logits, config, r, got, scratch);
    ++totals.brute_force;
    if (expected.ok != got_ok || (got_ok && expected.token != got)) {
      min_p_mismatch(totals,
                     "min-p brute force seed " + std::to_string(seed) +
                         " case " + std::to_string(c),
                     logits, config, r, expected.ok, expected.token, got_ok,
                     got);
    }
    if (expected.ok && expected.min_p_removed) {
      ++totals.removed[path][config.top_p < 1.0 ? 1 : 0];
    }
  }
}

// min_p below 2^-32, or -0, must give the 0.4.0 routine's result.
void min_p_below_resolution_cases(std::uint64_t seed, long count,
                                  MinPTotals& totals,
                                  SamplerScratch& scratch) {
  SplitMix rng{seed ^ 0x7E57A11ull};
  std::vector<std::uint32_t> bits;
  std::vector<float> logits;
  for (long c = 0; c < count; ++c) {
    const std::size_t finite = random_logits(rng, bits, logits);
    SamplingConfig config;
    const auto shape = static_cast<Shape>(
        rng.below(static_cast<std::uint64_t>(Shape::Count)));
    config.temperature = temperature_for(rng, shape);
    config.top_k = top_k_for(rng, logits.size(), finite);
    config.top_p = top_p_for(rng);
    // (0, 2^-32): every positive double below 0x3DF0000000000000, or -0.
    config.min_p = rng.below(8) == 0
                       ? -0.0
                       : std::bit_cast<double>(
                             1 + rng.below(0x3DF0000000000000ULL - 1));
    const std::uint64_t r = random_value(rng);
    TokenId expected = 0xDEADBEEFU;
    TokenId got = 0xDEADBEEFU;
    const bool expected_ok = branchforge::detail::reference_0_4::sample_token(
        logits, config, r, expected);
    const bool got_ok =
        branchforge::detail::sample_token(logits, config, r, got, scratch);
    ++totals.below_resolution;
    if (expected_ok != got_ok || expected != got) {
      min_p_mismatch(totals,
                     "min-p below 2^-32 seed " + std::to_string(seed) +
                         " case " + std::to_string(c),
                     logits, config, r, expected_ok, expected, got_ok, got);
    }
  }
}

// With the threshold at or below every weight top-k and top-p keep, min-p
// removes nothing and the result equals the 0.4.0 routine's. The largest
// such min_p is trunc(lightest / 2^8) / 2^32.
void min_p_metamorphic_cases(std::uint64_t seed, long count,
                             MinPTotals& totals, SamplerScratch& scratch) {
  SplitMix rng{seed ^ 0x3E7A3011ull};
  std::vector<std::uint32_t> bits;
  std::vector<float> logits;
  for (long c = 0; c < count; ++c) {
    const std::size_t finite = random_logits(rng, bits, logits);
    SamplingConfig config;
    const auto shape = static_cast<Shape>(
        rng.below(static_cast<std::uint64_t>(Shape::Count)));
    config.temperature = temperature_for(rng, shape);
    config.top_k = top_k_for(rng, logits.size(), finite);
    config.top_p = top_p_for(rng);
    const std::uint64_t r = random_value(rng);
    const BruteForce plain = brute_force(logits, config, r);
    if (!plain.ok || plain.lightest_kept == 0) {
      continue;
    }
    const std::uint64_t m32 = plain.lightest_kept >> 8;
    config.min_p = static_cast<double>(m32) * 0x1p-32;
    TokenId expected = 0xDEADBEEFU;
    TokenId got = 0xDEADBEEFU;
    const bool expected_ok = branchforge::detail::reference_0_4::sample_token(
        logits, config, r, expected);
    const bool got_ok =
        branchforge::detail::sample_token(logits, config, r, got, scratch);
    ++totals.metamorphic;
    totals.metamorphic_active += m32 != 0 ? 1 : 0;
    if (expected_ok != got_ok || expected != got) {
      min_p_mismatch(totals,
                     "min-p metamorphic seed " + std::to_string(seed) +
                         " case " + std::to_string(c),
                     logits, config, r, expected_ok, expected, got_ok, got);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
#ifdef NDEBUG
  long count = 1000;
#else
  long count = 100;
#endif
  std::vector<std::uint64_t> seeds = {1, 20261202, 0xB4A1C4F06EULL};
  if (argc > 1) {
    count = std::atol(argv[1]);
  }
  if (argc > 2) {
    seeds.clear();
    for (int i = 2; i < argc; ++i) {
      seeds.push_back(std::strtoull(argv[i], nullptr, 10));
    }
  }
  Totals totals;
  MinPTotals min_p;
  try {
    Runner runner(totals);
    for (const std::uint64_t seed : seeds) {
      random_cases(seed, count, totals, runner);
      crafted_cases(seed, count, totals, runner);
    }
    SamplerScratch scratch;
    for (const std::uint64_t seed : seeds) {
      min_p_brute_force_cases(seed, count, min_p, scratch);
      min_p_below_resolution_cases(seed, count, min_p, scratch);
      min_p_metamorphic_cases(seed, count, min_p, scratch);
    }
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_sampler_differential_tests: " << exception.what()
              << '\n';
    return 1;
  }
  std::cout << "branchforge_sampler_differential_tests: " << totals.cases
            << " cases (" << totals.large << " with vocabulary 3000 to 140000, "
            << totals.crafted << " crafted exact boundaries, "
            << totals.small_top_k << " top-k up to 4096, " << totals.large_top_k
            << " top-k above 4096, " << totals.accepted << " accepted, "
            << totals.top_p_sampled << " sampled with top-p below 1, "
            << totals.fresh_scratch << " also with a fresh scratch), "
            << totals.mismatches << " mismatches\n";
  // Every kernel path must have met cases where min-p removed a token, with
  // top-p off and on; otherwise a path without the filter could pass.
  bool covered = true;
  for (const auto& path : min_p.removed) {
    covered = covered && path[0] > 0 && path[1] > 0;
  }
  std::cout << "branchforge_sampler_differential_tests: min-p "
            << min_p.brute_force << " cases against brute force (min-p "
            << "removed tokens with top-p off/on: no top-k "
            << min_p.removed[0][0] << "/" << min_p.removed[0][1]
            << ", top-k up to 4096 " << min_p.removed[1][0] << "/"
            << min_p.removed[1][1] << ", top-k above 4096 "
            << min_p.removed[2][0] << "/" << min_p.removed[2][1] << "), "
            << min_p.below_resolution << " below 2^-32 against 0.4.0, "
            << min_p.metamorphic << " metamorphic ("
            << min_p.metamorphic_active << " with a nonzero threshold), "
            << min_p.mismatches << " mismatches\n";
  if (!covered) {
    std::cerr << "min-p cases do not cover every kernel path\n";
  }
  return totals.mismatches == 0 && min_p.mismatches == 0 && covered ? 0 : 1;
}
