// Golden tests of the internal sampling kernel (src/sampler.hpp).
//
// Every expected value below is a hard-coded constant. They were produced
// once, outside this test, by an independent implementation of the kernel
// rules using exact integer arithmetic, and must hold unchanged on every
// compiler, architecture and optimisation level. A mismatch means the kernel
// or the platform's floating-point behaviour changed; it is never fixed by
// regenerating constants for one platform.
//
// Test inputs are built from integers and bit patterns only, so no
// floating-point arithmetic in this file can be contracted or reassociated
// differently between builds.

#include "sampler.hpp"
#include "sampler_reference_0_4.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace {

using branchforge::TokenId;
using branchforge::detail::block64;
using branchforge::detail::check_sampling_config;
using branchforge::detail::draw_value;
using branchforge::detail::exp2_table_entry;
using branchforge::detail::philox4x32_10;
using branchforge::detail::sample_token;
using branchforge::detail::SamplingConfig;
using branchforge::detail::SamplingConfigError;
using branchforge::detail::SamplingStream;
using branchforge::detail::split_stream;
using branchforge::detail::valid_sampling_config;
using branchforge::detail::weight_q40;

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::cerr << "FAILED: " << what << '\n';
  }
}

std::string hex(std::uint64_t value) {
  static const char digits[] = "0123456789ABCDEF";
  std::string text = "0x";
  for (int shift = 60; shift >= 0; shift -= 4) {
    text += digits[(value >> shift) & 0xF];
  }
  return text;
}

float f32(std::uint32_t bits) { return std::bit_cast<float>(bits); }
double f64(std::uint64_t bits) { return std::bit_cast<double>(bits); }

// Bit pattern of a small integer as a float (exact conversion).
std::uint32_t int_bits(int value) {
  return std::bit_cast<std::uint32_t>(static_cast<float>(value));
}

std::vector<float> logits_from(const std::vector<std::uint32_t>& bits) {
  std::vector<float> logits;
  logits.reserve(bits.size());
  for (const std::uint32_t b : bits) {
    logits.push_back(f32(b));
  }
  return logits;
}

SamplingConfig config_of(std::uint64_t temperature_bits,
                         std::uint32_t top_k,
                         std::uint64_t top_p_bits) {
  SamplingConfig config;
  config.temperature = f64(temperature_bits);
  config.top_k = top_k;
  config.top_p = f64(top_p_bits);
  return config;
}

struct Fnv {
  std::uint64_t hash = 1469598103934665603ULL;
  void mix(std::uint64_t value) {
    for (int i = 0; i < 8; ++i) {
      hash ^= (value >> (8 * i)) & 0xFF;
      hash *= 1099511628211ULL;
    }
  }
};

// Float bit patterns.
constexpr std::uint32_t kPosZero = 0x00000000U;
constexpr std::uint32_t kNegZero = 0x80000000U;
constexpr std::uint32_t kNegInf = 0xFF800000U;
constexpr std::uint32_t kPosInf = 0x7F800000U;
constexpr std::uint32_t kQuietNan = 0x7FC00000U;
constexpr std::uint32_t kSignallingNan = 0x7F800001U;
constexpr std::uint32_t kNegativeNan = 0xFFC00000U;

// Double bit patterns.
constexpr std::uint64_t kT0 = 0x0000000000000000ULL;          // 0
constexpr std::uint64_t kTNegZero = 0x8000000000000000ULL;    // -0
constexpr std::uint64_t kT1 = 0x3FF0000000000000ULL;          // 1
constexpr std::uint64_t kT1em6 = 0x3EB0C6F7A0B5ED8DULL;       // 1e-6
constexpr std::uint64_t kT07 = 0x3FE6666666666666ULL;         // 0.7
constexpr std::uint64_t kT1e6 = 0x412E848000000000ULL;        // 1e6
constexpr std::uint64_t kT1em300 = 0x01A56E1FC2F8F359ULL;     // 1e-300
constexpr std::uint64_t kT5em309 = 0x0003986B3C0CF469ULL;     // 5e-309
// Smallest T for which 1.4426950408889634 / T is finite, and its predecessor.
constexpr std::uint64_t kTMinValid = 0x0005C551D94AE0C0ULL;
constexpr std::uint64_t kTMaxInvalid = 0x0005C551D94AE0BFULL;
constexpr std::uint64_t kTDblMin = 0x0010000000000000ULL;
constexpr std::uint64_t kTDblMax = 0x7FEFFFFFFFFFFFFFULL;
constexpr std::uint64_t kNegOne = 0xBFF0000000000000ULL;
constexpr std::uint64_t kDoubleNan = 0x7FF8000000000000ULL;
constexpr std::uint64_t kDoubleInf = 0x7FF0000000000000ULL;
constexpr std::uint64_t kDoubleNegInf = 0xFFF0000000000000ULL;
constexpr std::uint64_t kP1 = 0x3FF0000000000000ULL;     // 1
constexpr std::uint64_t kP09 = 0x3FECCCCCCCCCCCCDULL;    // 0.9
constexpr std::uint64_t kP05 = 0x3FE0000000000000ULL;    // 0.5
constexpr std::uint64_t kPTiny = 0x3DE0000000000000ULL;  // 2^-33

// G1: Random123 known-answer vectors for Philox4x32-10, and block64.
void test_philox_known_answers() {
  struct Vector {
    std::array<std::uint32_t, 4> counter;
    std::array<std::uint32_t, 2> key;
    std::array<std::uint32_t, 4> expected;
  };
  const Vector vectors[] = {
      {{0, 0, 0, 0}, {0, 0}, {0x6627E8D5U, 0xE169C58DU, 0xBC57AC4CU, 0x9B00DBD8U}},
      {{0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU},
       {0xFFFFFFFFU, 0xFFFFFFFFU},
       {0x408F276DU, 0x41C83B0EU, 0xA20BC7C6U, 0x6D5451FDU}},
      {{0x243F6A88U, 0x85A308D3U, 0x13198A2EU, 0x03707344U},
       {0xA4093822U, 0x299F31D0U},
       {0xD16CFE09U, 0x94FDCCEBU, 0x5001E420U, 0x24126EA1U}},
  };
  for (const Vector& vector : vectors) {
    check(philox4x32_10(vector.counter, vector.key) == vector.expected,
          "Philox4x32-10 known-answer vector");
  }

  struct Block {
    std::uint64_t seed, stream;
    std::uint32_t domain;
    std::uint64_t index, expected;
  };
  const Block blocks[] = {
      {0, 0, 0, 0, 0xE169C58D6627E8D5ULL},
      {0, 0, 0, 1, 0x5CB200DBF8E4CCA4ULL},
      {0, 0, 1, 0, 0x3D9F282ED0A3F906ULL},
      {0, 0, 2, 0, 0x51408772A2B20CCFULL},
      {42, 7, 0, 3, 0x7E42D578945BCADAULL},
      {~0ULL, ~0ULL, 3, (1ULL << 62) - 1, 0x41C83B0E408F276DULL},
  };
  for (const Block& b : blocks) {
    const std::uint64_t got = block64(b.seed, b.stream, b.domain, b.index);
    check(got == b.expected, "block64 golden " + hex(got));
  }
  check(draw_value(SamplingStream{42, 7, 3}) == 0x7E42D578945BCADAULL,
        "draw_value uses domain 0 at index draws");
}

// G2: every table entry (as one digest) and spot weights.
void test_tables_and_weights() {
  Fnv digest;
  for (std::size_t table = 0; table < 4; ++table) {
    check(exp2_table_entry(table, 0) == (std::uint64_t{1} << 62),
          "table entry 0 is 1.0 in Q62");
    for (std::size_t index = 0; index < 1024; ++index) {
      const std::uint64_t entry = exp2_table_entry(table, index);
      digest.mix(entry);
      if (index != 0) {
        check(entry < exp2_table_entry(table, index - 1),
              "table entries strictly decrease");
      }
    }
  }
  check(digest.hash == 0x28737F92D2F65F5BULL,
        "exp2 table digest " + hex(digest.hash));

  struct Spot {
    std::uint64_t y_bits, weight;
  };
  const Spot spots[] = {
      {0x0000000000000000ULL, 0x0000010000000000ULL},  // 0
      {0x8000000000000000ULL, 0x0000010000000000ULL},  // -0
      {0x0000000000000001ULL, 0x0000010000000000ULL},  // smallest subnormal
      {0x3FF0000000000000ULL, 0x0000008000000000ULL},  // 1
      {0x3FE0000000000000ULL, 0x000000B504F333F9ULL},  // 0.5
      {0x3D70000000000000ULL, 0x000000FFFFFFFFFFULL},  // 2^-40
      {0x4043FFFFFFFFFFFFULL, 0x0000000000000001ULL},  // just below 40
      {0x4044000000000000ULL, 0x0000000000000000ULL},  // 40
      {0x4043800000000000ULL, 0x0000000000000002ULL},  // 39
      {0x7FF0000000000000ULL, 0x0000000000000000ULL},  // +inf
      {0x3FF71547652B82FEULL, 0x0000005E2D58D8B3ULL},  // log2(e)
      {0x401CDA993E7663BEULL, 0x00000001B993FE00ULL},  // 5 log2(e)
      {0x40091EB851EB851FULL, 0x0000001D0A659C92ULL},  // 3.14
  };
  for (const Spot& spot : spots) {
    const std::uint64_t got = weight_q40(f64(spot.y_bits));
    check(got == spot.weight,
          "weight_q40(" + hex(spot.y_bits) + ") = " + hex(got));
  }
}

// G3: expected token ids for fixed inputs and six random values each.
const std::uint64_t kRandomValues[6] = {
    0, 0x4000000000000000ULL, 0x8000000000000000ULL, 0xC000000000000000ULL,
    0xFFFFFFFFFFFFFFFFULL, 0x9E3779B97F4A7C15ULL};

struct SampleCase {
  const char* name;
  std::vector<std::uint32_t> logits;
  std::uint64_t temperature;
  std::uint32_t top_k;
  std::uint64_t top_p;
  TokenId expected[6];
};

const SampleCase kSampleCases[] = {
    {"greedy ties pick the lowest id",
     {0x00000000, 0x40400000, 0x00000000, 0x40400000},
     0x0000000000000000ULL, 0, 0x3FF0000000000000ULL, {1, 1, 1, 1, 1, 1}},
    {"T=1 ties",
     {0x00000000, 0x40400000, 0x00000000, 0x40400000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 1, 2, 3, 3, 3}},
    {"signed zeros greedy",
     {0x80000000, 0x00000000, 0x80000000},
     0x0000000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 0, 0, 0, 0, 0}},
    {"signed zeros sample",
     {0x80000000, 0x00000000, 0x80000000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 0, 1, 2, 2, 1}},
    {"negative-zero temperature is greedy",
     {0x3F800000, 0x41100000, 0x41100000, 0x40400000},
     0x8000000000000000ULL, 0, 0x3FF0000000000000ULL, {1, 1, 1, 1, 1, 1}},
    {"greedy ignores top-k and top-p",
     {0x3F800000, 0x41100000, 0x41100000, 0x40400000},
     0x0000000000000000ULL, 2, 0x3DE0000000000000ULL, {1, 1, 1, 1, 1, 1}},
    {"subnormals greedy",
     {0x00000001, 0x00000002, 0x80000001, 0x007FFFFF},
     0x0000000000000000ULL, 0, 0x3FF0000000000000ULL, {3, 3, 3, 3, 3, 3}},
    {"subnormals T=1e-6 are uniform",
     {0x00000001, 0x00000002, 0x80000001, 0x007FFFFF},
     0x3EB0C6F7A0B5ED8DULL, 0, 0x3FF0000000000000ULL, {0, 1, 2, 3, 3, 2}},
    {"subnormals T=DBL_MIN keep the max",
     {0x00000001, 0x00000002, 0x80000001, 0x007FFFFF},
     0x0010000000000000ULL, 0, 0x3FF0000000000000ULL, {3, 3, 3, 3, 3, 3}},
    {"subnormals at the smallest accepted T",
     {0x00000001, 0x00000002, 0x80000001, 0x00000002},
     0x0005C551D94AE0C0ULL, 0, 0x3FF0000000000000ULL, {1, 1, 3, 3, 3, 3}},
    {"-inf entries have weight zero",
     {0xFF800000, 0x3F800000, 0xFF800000, 0x3F800000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {1, 1, 3, 3, 3, 3}},
    {"-inf with huge T",
     {0xFF800000, 0xC2C80000, 0xFF800000, 0x42C80000},
     0x412E848000000000ULL, 0, 0x3FF0000000000000ULL, {1, 1, 3, 3, 3, 3}},
    {"huge range T=1e6",
     {0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x7F7FFFFF},
     0x412E848000000000ULL, 0, 0x3FF0000000000000ULL, {0, 0, 3, 3, 3, 3}},
    {"huge range T=DBL_MAX is uniform",
     {0x7F7FFFFF, 0xFF7FFFFF, 0x00000000, 0x7F7FFFFF},
     0x7FEFFFFFFFFFFFFFULL, 0, 0x3FF0000000000000ULL, {0, 1, 2, 3, 3, 2}},
    {"ramp T=1e-6",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x3EB0C6F7A0B5ED8DULL, 0, 0x3FF0000000000000ULL, {7, 7, 7, 7, 7, 7}},
    {"ramp T=0.7",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x3FE6666666666666ULL, 0, 0x3FF0000000000000ULL, {0, 7, 7, 7, 7, 7}},
    {"ramp T=1",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 6, 7, 7, 7, 7}},
    {"ramp T=1e6",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x412E848000000000ULL, 0, 0x3FF0000000000000ULL, {0, 2, 4, 6, 7, 4}},
    {"fine steps T=1",
     {0x3F800000, 0x3F800001, 0x3F800002, 0x3F000000, 0x3E800000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 1, 2, 3, 4, 2}},
    {"top-k 1 with ties",
     {0x40A00000, 0x40A00000, 0x40800000, 0x40800000, 0x40800000, 0x40400000},
     0x3FF0000000000000ULL, 1, 0x3FF0000000000000ULL, {0, 0, 0, 0, 0, 0}},
    {"top-k 2 with ties",
     {0x40A00000, 0x40A00000, 0x40800000, 0x40800000, 0x40800000, 0x40400000},
     0x3FF0000000000000ULL, 2, 0x3FF0000000000000ULL, {0, 0, 1, 1, 1, 1}},
    {"top-k 3 cuts a tie",
     {0x40800000, 0x40400000, 0x40800000, 0x40A00000, 0x40800000, 0x40400000},
     0x3FF0000000000000ULL, 3, 0x3FF0000000000000ULL, {0, 2, 3, 3, 3, 3}},
    {"top-k 3 cuts a tie, huge T",
     {0x40800000, 0x40400000, 0x40800000, 0x40A00000, 0x40800000, 0x40400000},
     0x412E848000000000ULL, 3, 0x3FF0000000000000ULL, {0, 0, 2, 3, 3, 2}},
    {"top-k larger than finite count",
     {0xFF800000, 0x40000000, 0xFF800000, 0x3F800000},
     0x3FF0000000000000ULL, 3, 0x3FF0000000000000ULL, {1, 1, 1, 3, 3, 1}},
    {"top-p exact half of four ties",
     {0x40000000, 0x40000000, 0x40000000, 0x40000000},
     0x3FF0000000000000ULL, 0, 0x3FE0000000000000ULL, {0, 0, 1, 1, 1, 1}},
    {"top-p 0.9 of four ties",
     {0x40000000, 0x40000000, 0x40000000, 0x40000000},
     0x3FF0000000000000ULL, 0, 0x3FECCCCCCCCCCCCDULL, {0, 1, 2, 3, 3, 2}},
    {"top-p 0.9 ramp",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x3FF0000000000000ULL, 0, 0x3FECCCCCCCCCCCCDULL, {5, 6, 7, 7, 7, 7}},
    {"top-p 0.5 ramp T=1e6",
     {0x41000000, 0x40E00000, 0x40C00000, 0x40A00000, 0x40800000, 0x40400000,
      0x40000000, 0x3F800000},
     0x412E848000000000ULL, 0, 0x3FE0000000000000ULL, {0, 0, 1, 2, 3, 2}},
    {"top-p below 2^-32 keeps one token",
     {0x40000000, 0x40000000, 0x40000000, 0x40000000},
     0x3FF0000000000000ULL, 0, 0x3DE0000000000000ULL, {0, 0, 0, 0, 0, 0}},
    // The next two top_p values make total * trunc(top_p * 2^32) have nonzero
    // low 32 bits while floor(total * trunc(top_p * 2^32) / 2^32) equals a
    // prefix sum exactly (2^40 for A, the first two weights for B). Rounding
    // the threshold up keeps one more token than rounding it down would.
    {"top-p ceil threshold A",
     {0x40400000, 0xC0C00000, 0xC0400000, 0xC0000000},
     0x3FF0000000000000ULL, 0, 0x3FEFB431A1200000ULL, {0, 0, 0, 0, 3, 0}},
    {"top-p ceil threshold B",
     {0x40000000, 0xC0C00000, 0xBF800000, 0xC0A00000},
     0x3FF0000000000000ULL, 0, 0x3FEFF64725600000ULL, {0, 0, 0, 0, 3, 0}},
    // top_p * 2^32 has a fraction of 0.75 here; truncating it, rather than
    // rounding to nearest, keeps one token fewer.
    {"top-p truncates p A",
     {0x00000000, 0x00000000, 0x00000000},
     0x3FF0000000000000ULL, 0, 0x3FE5555555580000ULL, {0, 0, 1, 1, 1, 1}},
    {"top-p truncates p B",
     {0x00000000, 0x00000000, 0x3F800000},
     0x3FF0000000000000ULL, 0, 0x3FE937C656B80000ULL, {0, 0, 2, 2, 2, 2}},
    {"top-k 3 then top-p 0.5",
     {0x3F800000, 0x40800000, 0x40000000, 0x40800000, 0x40400000, 0x00000000},
     0x3FF0000000000000ULL, 3, 0x3FE0000000000000ULL, {1, 1, 3, 3, 3, 3}},
    {"top-k 4 then top-p 0.9, huge T",
     {0x3F800000, 0x40800000, 0x40000000, 0x40800000, 0x40400000, 0x00000000},
     0x412E848000000000ULL, 4, 0x3FECCCCCCCCCCCCDULL, {1, 1, 3, 3, 4, 3}},
    // top-k first keeps ids 7 and 6 (half of the four kept weights); top-p
    // over all eight first would keep four tokens before top-k.
    {"top-k 4 then top-p 0.5, huge T",
     {0x3F800000, 0x40000000, 0x40400000, 0x40800000, 0x40A00000, 0x40C00000,
      0x40E00000, 0x41000000},
     0x412E848000000000ULL, 4, 0x3FE0000000000000ULL, {6, 6, 7, 7, 7, 7}},
    {"selection boundary",
     {0x3F800000, 0x3F800000},
     0x3FF0000000000000ULL, 0, 0x3FF0000000000000ULL, {0, 0, 1, 1, 1, 1}},
    {"tiny valid T splits a tie",
     {0x3F800000, 0x40400000, 0x40400000, 0xC0000000},
     0x01A56E1FC2F8F359ULL, 0, 0x3FF0000000000000ULL, {1, 1, 2, 2, 2, 2}},
    {"single token",
     {0xC0E00000},
     0x3FE6666666666666ULL, 5, 0x3FE0000000000000ULL, {0, 0, 0, 0, 0, 0}},
};

void test_sample_table() {
  for (const SampleCase& c : kSampleCases) {
    const std::vector<float> logits = logits_from(c.logits);
    const SamplingConfig config = config_of(c.temperature, c.top_k, c.top_p);
    check(valid_sampling_config(config, logits.size()),
          std::string(c.name) + ": config valid");
    for (std::size_t i = 0; i < 6; ++i) {
      TokenId token = 9999;
      const bool ok = sample_token(logits, config, kRandomValues[i], token);
      check(ok && token == c.expected[i],
            std::string(c.name) + ": r#" + std::to_string(i) + " gave " +
                (ok ? std::to_string(token) : std::string("rejection")) +
                ", expected " + std::to_string(c.expected[i]));
    }
  }
}

void test_rejections() {
  struct Rejection {
    const char* name;
    std::vector<std::uint32_t> logits;
    std::uint64_t temperature;
    std::uint64_t top_p;
  };
  const Rejection rejections[] = {
      {"quiet NaN", {int_bits(0), kQuietNan}, kT1, kP1},
      {"signalling NaN", {int_bits(0), kSignallingNan}, kT1, kP1},
      {"negative NaN under greedy", {kNegativeNan, int_bits(0)}, kT0, kP1},
      {"+inf", {int_bits(0), kPosInf}, kT1, kP1},
      {"+inf under greedy", {kPosInf, int_bits(0)}, kT0, kP1},
      {"all -inf", {kNegInf, kNegInf}, kT1, kP1},
      {"all -inf under greedy", {kNegInf}, kT0, kP1},
      {"empty", {}, kT1, kP1},
      // Finding 1: a positive T this small used to collapse every weight to
      // zero and silently return the lowest-id maximum.
      {"tiny T", {int_bits(1), int_bits(3), int_bits(3), int_bits(-2)}, kT5em309,
       kP1},
      {"largest rejected T",
       {int_bits(1), int_bits(3), int_bits(3), int_bits(-2)}, kTMaxInvalid, kP1},
      {"negative T", {int_bits(1), int_bits(2)}, kNegOne, kP1},
      {"top-p zero", {int_bits(1), int_bits(2)}, kT1, 0},
  };
  for (const Rejection& r : rejections) {
    const std::vector<float> logits = logits_from(r.logits);
    const SamplingConfig config = config_of(r.temperature, 0, r.top_p);
    for (const std::uint64_t value : kRandomValues) {
      TokenId token = 777;
      const bool ok = sample_token(logits, config, value, token);
      check(!ok && token == 777, std::string(r.name) + ": rejected, out unchanged");
    }
  }
  // The finding 1 case: rejected by validation, while a slightly larger T
  // still splits the tie between ids 1 and 2.
  SamplingConfig tiny = config_of(kT5em309, 0, kP1);
  check(check_sampling_config(tiny, 4) == SamplingConfigError::Temperature,
        "T=5e-309 is rejected by validation");
}

void test_config_rules() {
  struct Rule {
    std::uint64_t temperature;
    std::uint64_t top_p;
    std::size_t vocabulary;
    std::vector<TokenId> stop_tokens;
    SamplingConfigError expected;
  };
  using E = SamplingConfigError;
  const Rule rules[] = {
      {kT1, kP1, 4, {}, E::None},
      {kTNegZero, kP1, 4, {}, E::None},
      {kTMinValid, kP1, 4, {}, E::None},
      {kTMaxInvalid, kP1, 4, {}, E::Temperature},
      {kT5em309, kP1, 4, {}, E::Temperature},
      {0x0000000000000001ULL, kP1, 4, {}, E::Temperature},
      {kNegOne, kP1, 4, {}, E::Temperature},
      {0x8000000000000001ULL, kP1, 4, {}, E::Temperature},
      {kDoubleInf, kP1, 4, {}, E::Temperature},
      {kDoubleNegInf, kP1, 4, {}, E::Temperature},
      {kDoubleNan, kP1, 4, {}, E::Temperature},
      {kTDblMax, kP1, 4, {}, E::None},
      {kTDblMin, kP1, 4, {}, E::None},
      {kT1, 0, 4, {}, E::TopP},
      {kT1, 0x8000000000000000ULL, 4, {}, E::TopP},
      {kT1, 0x3FF0000000000001ULL, 4, {}, E::TopP},
      {kT1, kDoubleNan, 4, {}, E::TopP},
      {kT1, kDoubleInf, 4, {}, E::TopP},
      {kT1, 0x0000000000000001ULL, 4, {}, E::None},
      {kT1, kP1, std::size_t{1} << 23, {}, E::None},
      {kT1, kP1, (std::size_t{1} << 23) + 1, {}, E::Vocabulary},
      {kT1, kP1, 4, {3}, E::None},
      {kT1, kP1, 4, {0, 4}, E::StopToken},
      // Checking order: temperature, top_p, vocabulary, stop tokens.
      {kNegOne, 0, (std::size_t{1} << 23) + 1, {9}, E::Temperature},
      {kT1, 0, (std::size_t{1} << 23) + 1, {9}, E::TopP},
      {kT1, kP1, (std::size_t{1} << 23) + 1, {9}, E::Vocabulary},
  };
  for (std::size_t i = 0; i < std::size(rules); ++i) {
    const Rule& rule = rules[i];
    SamplingConfig config = config_of(rule.temperature, 0, rule.top_p);
    config.stop_tokens = rule.stop_tokens;
    const SamplingConfigError got = check_sampling_config(config, rule.vocabulary);
    check(got == rule.expected,
          "config rule #" + std::to_string(i) + " gave " +
              std::to_string(static_cast<int>(got)));
    check(valid_sampling_config(config, rule.vocabulary) ==
              (rule.expected == E::None),
          "valid_sampling_config agrees with rule #" + std::to_string(i));
  }
}

void test_vocabulary_limit() {
  const std::size_t limit = std::size_t{1} << 23;
  std::vector<float> logits(limit, f32(kNegInf));
  logits.front() = f32(kPosZero);
  logits.back() = f32(kNegZero);
  TokenId token = 0;
  check(sample_token(logits, config_of(kT1, 0, kP1), ~0ULL, token) &&
            token == limit - 1,
        "largest token id is reachable at the vocabulary limit");
  check(sample_token(logits, config_of(kT1, 0, kP1), 0, token) && token == 0,
        "first token at the vocabulary limit");
  check(sample_token(logits, config_of(kT0, 0, kP1), ~0ULL, token) && token == 0,
        "greedy tie at the vocabulary limit picks the lowest id");
  check(sample_token(logits, config_of(kT1, 1, kP1), ~0ULL, token) && token == 0,
        "top-k 1 tie at the vocabulary limit picks the lowest id");
  logits.push_back(f32(kPosZero));
  token = 5;
  check(!sample_token(logits, config_of(kT1, 0, kP1), 0, token) && token == 5,
        "vocabulary above 2^23 is rejected");
}

// A wide sweep: 4000 generated cases (random bit patterns, subnormals, signed
// zeros, -inf, ties, occasional NaN/+inf, every temperature class including
// invalid ones, top-k and top-p), reduced to one digest.
struct Lcg {
  std::uint64_t state;
  std::uint64_t next() {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state;
  }
};

void test_generated_digest() {
  const std::uint64_t temperatures[] = {
      kT0, kTNegZero, kT1em6, kT07, kT1, kT1,
      0x3FF4CCCCCCCCCCCDULL,  // 1.3
      0x401C000000000000ULL,  // 7
      kT1e6, kT1em300, kTMinValid, kTMaxInvalid, kTDblMax, kNegOne, kDoubleNan,
      kTDblMin};
  const std::uint64_t top_ps[] = {
      kP1, kP1, kP1, kP09, kP05, kPTiny,
      0x3FB999999999999AULL,  // 0.1
      0x3FEFFFFFFFFFFFFFULL,  // largest double below 1
      0,                      // invalid
      0x3FF0000000000001ULL,  // invalid
  };
  Lcg rng{2026};
  Fnv digest;
  int accepted = 0;
  std::vector<std::uint32_t> bits;
  for (int c = 0; c < 4000; ++c) {
    const std::size_t vocabulary = 1 + rng.next() % 48;
    bits.clear();
    for (std::size_t i = 0; i < vocabulary; ++i) {
      const std::uint64_t r = rng.next();
      std::uint32_t b = 0;
      switch (r >> 61) {
        case 0:
          b = int_bits(static_cast<int>((r >> 8) % 41) - 20);
          break;
        case 1:  // subnormal or zero, either sign
          b = static_cast<std::uint32_t>((r & 0x7FFFFF) | (((r >> 32) & 1) << 31));
          break;
        case 2:
          b = static_cast<std::uint32_t>(((r >> 8) & 1) << 31);
          break;
        case 3:
          b = kNegInf;
          break;
        case 4:  // any finite bit pattern
          b = static_cast<std::uint32_t>(r);
          if ((b & 0x7F800000U) == 0x7F800000U) {
            b &= ~0x00800000U;
          }
          break;
        case 5:  // magnitudes in [2^-7, 2^8)
          b = static_cast<std::uint32_t>((((r >> 40) & 1) << 31) |
                                         ((120 + (r >> 8) % 15) << 23) |
                                         ((r >> 20) & 0x7FFFFF));
          break;
        case 6:  // tie with an earlier logit
          b = bits.empty() ? kPosZero : bits[(r >> 8) % bits.size()];
          break;
        default:
          if ((r >> 8) % 16 == 0) {
            b = ((r >> 12) & 1) != 0 ? kQuietNan : kPosInf;
          } else {
            b = int_bits(static_cast<int>((r >> 8) % 7));
          }
          break;
      }
      bits.push_back(b);
    }
    const std::uint64_t temperature =
        temperatures[rng.next() % std::size(temperatures)];
    const std::uint32_t top_k =
        rng.next() % 4 == 0 ? static_cast<std::uint32_t>(rng.next() % 10) : 0;
    const std::uint64_t top_p = top_ps[rng.next() % std::size(top_ps)];
    const std::uint64_t r = rng.next();
    const std::vector<float> logits = logits_from(bits);
    TokenId token = 0;
    if (sample_token(logits, config_of(temperature, top_k, top_p), r, token)) {
      ++accepted;
      digest.mix(token);
    } else {
      digest.mix(~0ULL);
    }
  }
  check(accepted == 2546, "generated cases accepted: " + std::to_string(accepted));
  check(digest.hash == 0x1E7E5BB9AE484B67ULL,
        "generated case digest " + hex(digest.hash));
}

void test_split_stream() {
  struct Golden {
    SamplingStream parent;
    std::uint64_t k;
    std::uint64_t child;
  };
  const Golden goldens[] = {
      {{0, 0, 0}, 0, 0x8982A0976ABF51C0ULL},
      {{0, 0, 0}, 1, 0xE2999DBD91BA4EB8ULL},
      {{0, 0, 1}, 0, 0xCD1B0A28820C3B5BULL},
      {{7, 0x0123456789ABCDEFULL, 5}, 3, 0xC810AD6B02CD89A8ULL},
      {{~0ULL, ~0ULL, (1ULL << 62) - 1}, ~0ULL, 0xE601E44DA6EBACE4ULL},
  };
  for (const Golden& g : goldens) {
    const SamplingStream child = split_stream(g.parent, g.k);
    check(child.seed == g.parent.seed && child.stream_id == g.child &&
              child.draws == 0,
          "split_stream golden " + hex(child.stream_id));
    const SamplingStream again = split_stream(g.parent, g.k);
    check(again.seed == child.seed && again.stream_id == child.stream_id &&
              again.draws == child.draws,
          "split_stream is reproducible");
  }

  // Children of one parent with different k all differ from each other and
  // from the parent.
  const SamplingStream parent{11, 22, 33};
  std::set<std::uint64_t> ids{parent.stream_id};
  for (std::uint64_t k = 0; k < 4096; ++k) {
    ids.insert(split_stream(parent, k).stream_id);
  }
  check(ids.size() == 4097, "4096 split children are distinct");

  // Finding 4: fork child 0 of S1, then sample three tokens from S1 and keep
  // it as S2 (KEEP restarts the fork index at 0). S2's child 0 must not reuse
  // the stream of S1's child 0.
  const SamplingStream s1 = split_stream(SamplingStream{}, 0);
  const SamplingStream s2{s1.seed, s1.stream_id, 3};
  const SamplingStream from_s1 = split_stream(s1, 0);
  const SamplingStream from_s2 = split_stream(s2, 0);
  check(from_s1.stream_id != from_s2.stream_id,
        "the parent's draw count changes the child stream");
  check(draw_value(from_s1) != draw_value(from_s2),
        "children forked at different draws get different values");

  // The seed is carried, and different seeds give different children.
  check(split_stream(SamplingStream{1, 0, 0}, 0).stream_id !=
            split_stream(SamplingStream{2, 0, 0}, 0).stream_id,
        "the seed enters the derivation");
}

// Exact top-p boundaries at vocabularies of 64 to 2^23, where the kernel finds
// the cut with a histogram over the order and refines the bucket that holds
// it. Integer logits at T = log2(e) have weight exactly 2^(40 - distance), so
// every threshold below is an exact cumulative weight and every expected
// token follows from integer arithmetic. U = 2^40 is the weight of the
// maximum. Each case runs through a scratch shared by all cases, which sees
// vocabularies in the order 5000, 10000, 64, 2^23, 64, and except at 2^23
// also through the overload with its own scratch and through the frozen
// 0.4.0 routine, which must agree (at 2^23 the routine is run once).
constexpr std::uint64_t kTLog2E = 0x3FF71547652B82FEULL;  // 1.4426950408889634
constexpr std::uint64_t kPOneUlpBelowOne = 0x3FEFFFFFFFFFFFFFULL;
constexpr std::uint64_t kP0375 = 0x3FD8000000000000ULL;
constexpr std::uint64_t kP025 = 0x3FD0000000000000ULL;
constexpr std::uint64_t kP0625 = 0x3FE4000000000000ULL;
constexpr std::uint64_t kP075 = 0x3FE8000000000000ULL;

branchforge::detail::SamplerScratch shared_scratch;

struct Draw {
  std::uint64_t r;
  TokenId expected;
};

// Which routines a case runs through; the cases at vocabulary 2^23 skip some
// to keep sanitizer builds fast.
enum class Runs { All, Scratch, ScratchAndReference };

void expect_tokens(const std::vector<float>& logits,
                   const SamplingConfig& config,
                   std::initializer_list<Draw> draws,
                   const std::string& what,
                   Runs runs = Runs::All) {
  for (const Draw& draw : draws) {
    const std::string label = what + " r=" + hex(draw.r);
    TokenId token = ~TokenId{0};
    if (runs == Runs::All) {
      check(sample_token(logits, config, draw.r, token) &&
                token == draw.expected,
            label + " gave " + std::to_string(token) + ", expected " +
                std::to_string(draw.expected));
    }
    token = ~TokenId{0};
    check(sample_token(logits, config, draw.r, token, shared_scratch) &&
              token == draw.expected,
          label + " with a reused scratch gave " + std::to_string(token) +
              ", expected " + std::to_string(draw.expected));
    if (runs != Runs::Scratch) {
      token = ~TokenId{0};
      check(branchforge::detail::reference_0_4::sample_token(logits, config,
                                                             draw.r, token) &&
                token == draw.expected,
            label + " 0.4.0 routine gave " + std::to_string(token));
    }
  }
}

// Vocabulary 64. Logit 0 at id 37; -1 at ids 5, 50; -2 at ids 1, 20, 33, 60;
// -3 at ids 2, 9, 14, 27, 41, 44, 55, 63. Each group weighs U, total 4U. The
// other ids are -inf (multiples of 3) or -45 (finite, weight 0).
std::vector<float> boundary_logits_64() {
  std::vector<std::uint32_t> bits(64);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    bits[i] = i % 3 == 0 ? kNegInf : int_bits(-45);
  }
  bits[37] = int_bits(0);
  for (const std::size_t i : {5, 50}) bits[i] = int_bits(-1);
  for (const std::size_t i : {1, 20, 33, 60}) bits[i] = int_bits(-2);
  for (const std::size_t i : {2, 9, 14, 27, 41, 44, 55, 63}) {
    bits[i] = int_bits(-3);
  }
  return logits_from(bits);
}

void test_exact_boundaries_64() {
  const std::vector<float> logits = boundary_logits_64();
  // top-p 1/2: threshold 2U is reached exactly by the last token of the -1
  // bucket (37, 5, 50 in order). Kept by id: 5 (U/2), 37 (U), 50 (U/2);
  // target = r * 2U / 2^64 = r >> 23.
  expect_tokens(logits, config_of(kTLog2E, 0, kP05),
                {{0, 5}, {1ULL << 62, 37}, {(3ULL << 62) - 1, 37},
                 {3ULL << 62, 50}, {~0ULL, 50}},
                "64: top-p 1/2 at a bucket edge");
  // top-p 3/8: threshold 1.5U is reached inside the -1 bucket by id 5. Kept
  // 5 (U/2), 37 (U); target = floor(3r / 2^25), U/2 from r = ceil(2^64 / 3).
  expect_tokens(logits, config_of(kTLog2E, 0, kP0375),
                {{0, 5}, {0x5555555555555555ULL, 5},
                 {0x5555555555555556ULL, 37}, {~0ULL, 37}},
                "64: top-p 3/8 inside a bucket");
  // top-p 3/4: threshold 3U ends the -2 bucket. Cumulative by id: 1 U/4,
  // 5 3U/4, 20 U, 33 5U/4, 37 9U/4, 50 11U/4, 60 3U; target 9U/4 from
  // r = 3 * 2^62.
  expect_tokens(logits, config_of(kTLog2E, 0, kP075),
                {{0, 1}, {(3ULL << 62) - 1, 37}, {3ULL << 62, 50}, {~0ULL, 60}},
                "64: top-p 3/4 at a bucket edge");
  // top-p 2^-33: threshold 0 keeps only the maximum.
  expect_tokens(logits, config_of(kTLog2E, 0, kPTiny), {{0, 37}, {~0ULL, 37}},
                "64: top-p below 2^-32");
  // top-p one ulp below 1: threshold 4U - 2^10 needs every weighted token.
  expect_tokens(logits, config_of(kTLog2E, 0, kPOneUlpBelowOne),
                {{0, 1}, {~0ULL, 63}}, "64: top-p one ulp below 1");
  // top-k 3 keeps 37, 5, 50 (total 2U); with top-p 1/2 only 37.
  expect_tokens(logits, config_of(kTLog2E, 3, kP1),
                {{0, 5}, {3ULL << 62, 50}}, "64: top-k 3");
  expect_tokens(logits, config_of(kTLog2E, 3, kP05), {{0, 37}, {~0ULL, 37}},
                "64: top-k 3, top-p 1/2");
}

// Vocabulary 5000. Logit 0 at id 4999 (U); -7 at ids 0..383 (2^33 each, 3U);
// -9 at ids 2900..4947 (2^31 each, 4U); total 8U. The rest is -inf (even ids
// below 1000) or -50 (finite, weight 0): 4692 finite logits. The -7 and -9
// groups each fill one histogram bucket with far more than 48 tokens, so the
// cut inside them is found by refinement on the id digits.
void test_exact_boundaries_5000() {
  std::vector<std::uint32_t> bits(5000);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    if (i < 384) {
      bits[i] = int_bits(-7);
    } else if (i >= 2900 && i < 4948) {
      bits[i] = int_bits(-9);
    } else {
      bits[i] = i < 1000 && i % 2 == 0 ? kNegInf : int_bits(-50);
    }
  }
  bits[4999] = int_bits(0);
  const std::vector<float> logits = logits_from(bits);

  // top-p 1/4: threshold 2U = 4999 plus ids 0..127. target = r >> 23.
  expect_tokens(logits, config_of(kTLog2E, 0, kP025),
                {{0, 0}, {1ULL << 56, 1}, {(1ULL << 63) - 1, 127},
                 {1ULL << 63, 4999}, {~0ULL, 4999}},
                "5000: top-p 1/4 inside the -7 bucket");
  // top-p 1/2: threshold 4U ends the -7 bucket. target = r >> 22.
  const std::initializer_list<Draw> half = {{0, 0},
                                            {1ULL << 62, 128},
                                            {(3ULL << 62) - 1, 383},
                                            {3ULL << 62, 4999},
                                            {~0ULL, 4999}};
  expect_tokens(logits, config_of(kTLog2E, 0, kP05), half,
                "5000: top-p 1/2 at a bucket edge");
  // top-p 5/8: threshold 5U = 4999, 0..383 and 2900..3411; target =
  // floor(5r / 2^24). 4U from r = ceil(2^66 / 5); 3U + 100 * 2^31 from
  // r = 0xA39999999999999A selects id 3000.
  expect_tokens(logits, config_of(kTLog2E, 0, kP0625),
                {{0, 0}, {0xA399999999999999ULL, 2999},
                 {0xA39999999999999AULL, 3000}, {0xCCCCCCCCCCCCCCCCULL, 3411},
                 {0xCCCCCCCCCCCCCCCDULL, 4999}},
                "5000: top-p 5/8 inside the -9 bucket");
  // top-k 129 keeps 4999 and 0..127 (2U); top-p 3/4 then keeps 4999 and
  // 0..63 (1.5U), target = floor(3r / 2^25).
  expect_tokens(logits, config_of(kTLog2E, 129, kP075),
                {{0, 0}, {0x5555555555555555ULL, 63},
                 {0x5555555555555556ULL, 4999}},
                "5000: top-k 129, top-p 3/4");
  // top-k 4500 (above the heap limit, below 4692) keeps every weighted
  // token, as does top-k 4692; both equal no top-k.
  expect_tokens(logits, config_of(kTLog2E, 4500, kP05), half,
                "5000: top-k 4500, top-p 1/2");
  expect_tokens(logits, config_of(kTLog2E, 4692, kP05), half,
                "5000: top-k 4692, top-p 1/2");
  expect_tokens(logits, config_of(kTLog2E, 4500, kP1),
                {{0, 0}, {~0ULL, 4999}}, "5000: top-k 4500");
}

// Vocabulary 10000: logit 0 at id 0 (U), -10 at every other id (2^30 each).
// Top-k 1025 keeps ids 0..1024 (2U); top-k 4097 keeps 0..4096 (5U).
void test_exact_top_k_bounds() {
  std::vector<std::uint32_t> bits(10000, int_bits(-10));
  bits[0] = int_bits(0);
  const std::vector<float> logits = logits_from(bits);
  expect_tokens(logits, config_of(kTLog2E, 1025, kP1),
                {{0, 0}, {(1ULL << 63) - 1, 0}, {1ULL << 63, 1}, {~0ULL, 1024}},
                "10000: top-k 1025");
  // target = floor(5r / 2^24): 4U from ceil(2^66 / 5) passes id 3072.
  expect_tokens(logits, config_of(kTLog2E, 4097, kP1),
                {{0, 0}, {0xCCCCCCCCCCCCCCCCULL, 3072},
                 {0xCCCCCCCCCCCCCCCDULL, 3073}, {~0ULL, 4096}},
                "10000: top-k 4097");
  // top-p 1/2 of 5U keeps 0..1536 (2.5U).
  expect_tokens(logits, config_of(kTLog2E, 4097, kP05),
                {{0, 0}, {~0ULL, 1536}}, "10000: top-k 4097, top-p 1/2");
}

// 2^23 equal logits: every weight is U, so the total is 2^63 exactly, the
// largest the kernel can meet. threshold = ceil(2^63 * p32 / 2^32) must not
// overflow, and every token falls into one histogram bucket. With all tokens
// kept the token is r >> 41; with the first 2^22 kept it is r >> 42. The
// cases are few because each costs seconds in sanitizer builds.
void test_total_of_two_to_the_63() {
  const std::vector<float> logits(std::size_t{1} << 23, f32(kPosZero));
  expect_tokens(logits, config_of(kT1, 0, kP1),
                {{0x0123456789ABCDEFULL, 0x91A2}}, "2^23: all kept",
                Runs::Scratch);
  expect_tokens(logits, config_of(kT1, 0, kP05),
                {{0x0123456789ABCDEFULL, 0x48D1}}, "2^23: top-p 1/2",
                Runs::ScratchAndReference);
  // p32 = 2^32 - 1: threshold 2^63 - 2^31 still needs every token.
  expect_tokens(logits, config_of(kT1, 0, kPOneUlpBelowOne),
                {{~0ULL, (1U << 23) - 1}}, "2^23: top-p one ulp below 1",
                Runs::Scratch);
}

void test_exact_boundaries() {
  test_exact_boundaries_5000();
  test_exact_top_k_bounds();
  test_exact_boundaries_64();
  test_total_of_two_to_the_63();
  // Smaller again after the largest vocabulary.
  test_exact_boundaries_64();
}

// Sampled frequencies over a fixed stream track softmax. Expected counts are
// round(N * softmax) for logits {0, 1, 2, 3, -1} at T = 1, and the tolerance
// is six standard deviations; the stream is fixed, so the outcome never
// varies between runs.
void test_frequencies_track_softmax() {
  const std::vector<float> logits =
      logits_from({int_bits(0), int_bits(1), int_bits(2), int_bits(3), int_bits(-1)});
  const SamplingConfig config = config_of(kT1, 0, kP1);
  const long expected[5] = {3168, 8613, 23412, 63641, 1166};
  const long tolerance[5] = {333, 533, 804, 913, 204};
  long counts[5] = {};
  SamplingStream stream{42, 7, 0};
  for (int i = 0; i < 100000; ++i) {
    TokenId token = 0;
    if (!sample_token(logits, config, draw_value(stream), token) || token >= 5) {
      check(false, "statistics: sampling failed");
      return;
    }
    ++counts[token];
    ++stream.draws;
  }
  for (int t = 0; t < 5; ++t) {
    const long deviation =
        counts[t] > expected[t] ? counts[t] - expected[t] : expected[t] - counts[t];
    check(deviation <= tolerance[t],
          "token " + std::to_string(t) + " sampled " + std::to_string(counts[t]) +
              " times, softmax expects " + std::to_string(expected[t]));
  }
}

// --- min-p -------------------------------------------------------------------
//
// min-p keeps a token iff its weight is at least trunc(min_p * 2^32) * 2^8,
// applied after top-k and top-p. U = 2^40 is the weight of the maximum.

SamplingConfig min_p_config(std::uint64_t temperature_bits,
                            std::uint32_t top_k,
                            std::uint64_t top_p_bits,
                            double min_p) {
  SamplingConfig config = config_of(temperature_bits, top_k, top_p_bits);
  config.min_p = min_p;
  return config;
}

// 2^-j as a double.
double two_to_minus(int j) {
  return f64(static_cast<std::uint64_t>(1023 - j) << 52);
}

// Every min_p value of validation, and the checking order.
void test_min_p_rules() {
  using E = SamplingConfigError;
  struct Rule {
    const char* name;
    std::uint64_t temperature;
    std::uint64_t top_p;
    std::uint64_t min_p;
    std::size_t vocabulary;
    E expected;
  };
  const std::size_t too_large = (std::size_t{1} << 23) + 1;
  const Rule rules[] = {
      {"min_p 0", kT1, kP1, 0, 4, E::None},
      {"min_p -0", kT1, kP1, 0x8000000000000000ULL, 4, E::None},
      {"min_p 1", kT1, kP1, 0x3FF0000000000000ULL, 4, E::None},
      {"min_p 0.5", kT1, kP1, 0x3FE0000000000000ULL, 4, E::None},
      {"min_p smallest subnormal", kT1, kP1, 1, 4, E::None},
      {"min_p NaN", kT1, kP1, kDoubleNan, 4, E::MinP},
      {"min_p negative NaN", kT1, kP1, 0xFFF8000000000000ULL, 4, E::MinP},
      {"min_p -1", kT1, kP1, kNegOne, 4, E::MinP},
      {"min_p -smallest subnormal", kT1, kP1, 0x8000000000000001ULL, 4,
       E::MinP},
      {"min_p 1.5", kT1, kP1, 0x3FF8000000000000ULL, 4, E::MinP},
      {"min_p nextafter(1, 2)", kT1, kP1, 0x3FF0000000000001ULL, 4, E::MinP},
      {"min_p +inf", kT1, kP1, kDoubleInf, 4, E::MinP},
      {"min_p -inf", kT1, kP1, kDoubleNegInf, 4, E::MinP},
      // Validated under greedy too, like top_p.
      {"min_p NaN at T=0", kT0, kP1, kDoubleNan, 4, E::MinP},
      {"min_p 2 at T=-0", kTNegZero, kP1, 0x4000000000000000ULL, 4, E::MinP},
      // Order: temperature, top_p, min_p, vocabulary, stop tokens.
      {"bad T and min_p", kNegOne, kP1, kDoubleNan, 4, E::Temperature},
      {"bad top_p and min_p", kT1, 0, kDoubleNan, 4, E::TopP},
      {"bad top_p and min_p, both above 1", kT1, 0x3FF0000000000001ULL,
       0x3FF0000000000001ULL, 4, E::TopP},
      {"bad min_p and vocabulary", kT1, kP1, kNegOne, too_large, E::MinP},
      {"good min_p, bad vocabulary", kT1, kP1, 0x3FE0000000000000ULL,
       too_large, E::Vocabulary},
  };
  for (const Rule& rule : rules) {
    SamplingConfig config =
        min_p_config(rule.temperature, 0, rule.top_p, f64(rule.min_p));
    const E got = check_sampling_config(config, rule.vocabulary);
    check(got == rule.expected,
          std::string(rule.name) + ": rule gave " +
              std::to_string(static_cast<int>(got)));
    // Bad min_p before a bad stop token.
    config.stop_tokens = {static_cast<TokenId>(rule.vocabulary)};
    const E with_stop = check_sampling_config(config, rule.vocabulary);
    check(with_stop == (rule.expected == E::None ? E::StopToken : rule.expected),
          std::string(rule.name) + ": with a bad stop token gave " +
              std::to_string(static_cast<int>(with_stop)));
    // sample_token rejects what validation rejects, leaving `out` alone.
    if (rule.vocabulary == 4) {
      const std::vector<float> logits =
          logits_from({int_bits(0), int_bits(1), int_bits(1), int_bits(-1)});
      config.stop_tokens.clear();
      TokenId token = 777;
      const bool ok = sample_token(logits, config, 0, token);
      check(ok == (rule.expected == E::None) && (ok || token == 777),
            std::string(rule.name) + ": sample_token agrees with validation");
    }
  }
}

// Integer logits at T = log2(e) have weight exactly 2^(40 - distance); with
// the maximum at 2^-40 instead of 0, a logit -j is at distance j + 2^-40 and
// weighs exactly 2^(40 - j) - 1 (checked here). min_p = 2^-j has threshold
// 2^(40 - j): it keeps the first and drops the second, for j = 1..32. Logits
// {max, -j} and 4098 tokens at -60 (weight 0) with r = ~0 select id 1 when
// it is kept, id 0 otherwise; top-k 0, 2 and 4097 run the three paths.
void test_min_p_powers_of_two() {
  const std::uint32_t tiny = 0x2B800000U;  // 2^-40 as a float
  for (int j = 1; j <= 32; ++j) {
    const std::uint64_t exact = std::uint64_t{1} << (40 - j);
    check(weight_q40(static_cast<double>(j)) == exact,
          "weight at distance " + std::to_string(j));
    check(weight_q40(static_cast<double>(j) + 0x1p-40) == exact - 1,
          "weight at distance " + std::to_string(j) + " + 2^-40");
    std::vector<std::uint32_t> bits(4100, int_bits(-60));
    bits[0] = int_bits(0);
    bits[1] = int_bits(-j);
    const std::vector<float> keeps = logits_from(bits);
    bits[0] = tiny;
    const std::vector<float> drops = logits_from(bits);
    const std::string name = "min_p 2^-" + std::to_string(j);
    for (const std::uint32_t top_k : {0U, 2U, 4097U}) {
      const std::string label = name + " top_k " + std::to_string(top_k);
      const SamplingConfig config =
          min_p_config(kTLog2E, top_k, kP1, two_to_minus(j));
      expect_tokens(keeps, config, {{~0ULL, 1}, {0, 0}},
                    label + " keeps weight 2^(40-j)", Runs::Scratch);
      expect_tokens(drops, config, {{~0ULL, 0}, {0, 0}},
                    label + " drops weight 2^(40-j) - 1", Runs::Scratch);
      // One ulp above 2^-j truncates to the same threshold; one ulp below
      // truncates to 2^(40-j) - 2^8, which keeps 2^(40-j) - 1.
      const double above = f64(std::bit_cast<std::uint64_t>(two_to_minus(j)) + 1);
      const double below = f64(std::bit_cast<std::uint64_t>(two_to_minus(j)) - 1);
      expect_tokens(keeps, min_p_config(kTLog2E, top_k, kP1, above),
                    {{~0ULL, 1}}, label + " +1 ulp keeps 2^(40-j)",
                    Runs::Scratch);
      expect_tokens(drops, min_p_config(kTLog2E, top_k, kP1, above),
                    {{~0ULL, 0}}, label + " +1 ulp drops 2^(40-j) - 1",
                    Runs::Scratch);
      expect_tokens(drops, min_p_config(kTLog2E, top_k, kP1, below),
                    {{~0ULL, 1}}, label + " -1 ulp keeps 2^(40-j) - 1",
                    Runs::Scratch);
    }
  }
  // Threshold weight 2^8 * k for min_p = k * 2^-32: with k = 2^24 + 1 the
  // threshold 2^32 + 2^8 lies between the weights 2^32 (logit -8) and
  // 2^33 (logit -7).
  const double k_value = static_cast<double>((1U << 24) + 1) * 0x1p-32;
  expect_tokens(logits_from({int_bits(0), int_bits(-7), int_bits(-8)}),
                min_p_config(kTLog2E, 0, kP1, k_value),
                {{~0ULL, 1}, {0, 0}},
                "min_p (2^24 + 1) * 2^-32 keeps 2^33, drops 2^32",
                Runs::Scratch);

  // Below 2^-32 nothing is removed: logit -39 weighs 2 and is kept with
  // min_p 2^-33 or -0, dropped with min_p 2^-32 (threshold 2^8). Logits
  // {0, -39}: r = ~0 selects id 1 iff it is kept.
  const std::vector<float> light = logits_from({int_bits(0), int_bits(-39)});
  check(weight_q40(39.0) == 2, "weight at distance 39");
  for (const double no_op : {two_to_minus(33), -0.0, 0.0, f64(1),
                             f64(0x3DEFFFFFFFFFFFFFULL)}) {
    expect_tokens(light, min_p_config(kTLog2E, 0, kP1, no_op), {{~0ULL, 1}},
                  "min_p below 2^-32 is a no-op");
  }
  expect_tokens(light, min_p_config(kTLog2E, 0, kP1, two_to_minus(32)),
                {{~0ULL, 0}}, "min_p 2^-32 drops weight 2", Runs::Scratch);
}

// min_p = 1 keeps exactly the tokens of weight 2^40: the tied maxima and any
// token less than 2^-40 below them (at scale 1). Ids: 0 at -1 (dropped),
// 1 and 2 at 0, 3 at -2^-41 (y = 2^-41, weight 2^40, kept), 4 at -2^-40
// (weight 2^40 - 1, dropped). Total 3U; target = floor(3r / 2^24).
void test_min_p_one() {
  const std::vector<float> logits =
      logits_from({int_bits(-1), int_bits(0), int_bits(0), 0xAB000000U,
                   0xAB800000U});
  check(weight_q40(0x1p-41) == (std::uint64_t{1} << 40),
        "weight at distance 2^-41");
  for (const std::uint32_t top_k : {0U, 4U}) {
    const std::string label = "min_p 1 top_k " + std::to_string(top_k);
    expect_tokens(logits, min_p_config(kTLog2E, top_k, kP1, 1.0),
                  {{0, 1},
                   {0x5555555555555555ULL, 1},
                   {0x5555555555555556ULL, 2},
                   {0xAAAAAAAAAAAAAAAAULL, 2},
                   {0xAAAAAAAAAAAAAAABULL, 3},
                   {~0ULL, 3}},
                  label, Runs::Scratch);
  }
  // top-k 2 leaves the two tied maxima. top-p 1/4 of the total 4.5U - 1
  // keeps ids 1 and 2.
  expect_tokens(logits, min_p_config(kTLog2E, 2, kP1, 1.0),
                {{0, 1}, {~0ULL, 2}}, "min_p 1 after top-k 2", Runs::Scratch);
  expect_tokens(logits, min_p_config(kTLog2E, 0, kP025, 1.0),
                {{0, 1}, {~0ULL, 2}}, "min_p 1 after top-p 1/4",
                Runs::Scratch);
}

// Order and total. Logit 0 at id 0 (U), -1 at id 1 (U/2), and 64 tokens at
// -6 (U/64 each, U in all) at ids 2..65; total 2.5U. With top-p 5/8 the
// threshold is 2.5U * 5/8 = 1.5625U: top-p keeps ids 0 to 5, and min_p 1/32
// (threshold U/32) then removes ids 2 to 5, so r = ~0 selects id 1 (id 5
// without min-p). Applying min-p first would leave a total of 1.5U, a top-p
// threshold of 0.9375U and only id 0. The kept total is 1.5U, so
// target = floor(1.5U * r / 2^64) selects id 1 from r = 2^65 / 3 (rounded
// up); a total left at 2.5U would select no token for r = ~0. Without top-p,
// min_p 1/32 keeps the same two tokens. The padding at -50 (weight 0) adds
// 5000 finite logits so that the same cases run with no top-k, top-k 66 (up
// to 4096) and top-k 4097.
void test_min_p_order_and_total() {
  std::vector<std::uint32_t> bits(66, int_bits(-6));
  bits[0] = int_bits(0);
  bits[1] = int_bits(-1);
  bits.insert(bits.end(), 5000, int_bits(-50));
  const std::vector<float> logits = logits_from(bits);
  const double one_32 = two_to_minus(5);
  for (const std::uint32_t top_k : {0U, 66U, 4097U}) {
    const std::string label = "order top_k " + std::to_string(top_k);
    expect_tokens(logits, min_p_config(kTLog2E, top_k, kP0625, one_32),
                  {{0, 0}, {0xAAAAAAAAAAAAAAAAULL, 0},
                   {0xAAAAAAAAAAAAAAABULL, 1}, {~0ULL, 1}},
                  label + ": top-p then min-p", Runs::Scratch);
    expect_tokens(logits, min_p_config(kTLog2E, top_k, kP1, one_32),
                  {{0, 0}, {0xAAAAAAAAAAAAAAAAULL, 0},
                   {0xAAAAAAAAAAAAAAABULL, 1}, {~0ULL, 1}},
                  label + ": min-p alone recomputes the total", Runs::Scratch);
    // Without min-p top-p keeps ids 0, 1 and the four -6 tokens up to id 5.
    expect_tokens(logits, min_p_config(kTLog2E, top_k, kP0625, 0.0),
                  {{~0ULL, 5}}, label + ": top-p alone", Runs::Scratch);
    // min_p 1/128 keeps the -6 tokens (U/64 >= U/128).
    expect_tokens(logits, min_p_config(kTLog2E, top_k, kP1, two_to_minus(7)),
                  {{~0ULL, 65}}, label + ": min_p 1/128 keeps all",
                  Runs::Scratch);
  }
}

// Temperature 0 ignores min-p: the lowest-id maximum whatever min_p and r.
void test_min_p_greedy() {
  const std::vector<float> logits =
      logits_from({int_bits(1), int_bits(3), int_bits(3), int_bits(2)});
  for (const double min_p : {0.0, two_to_minus(32), 0.5, 1.0}) {
    for (const std::uint64_t temperature : {kT0, kTNegZero}) {
      for (const std::uint32_t top_k : {0U, 2U}) {
        expect_tokens(logits, min_p_config(temperature, top_k, kP05, min_p),
                      {{0, 1}, {0x8000000000000000ULL, 1}, {~0ULL, 1}},
                      "greedy ignores min_p", Runs::Scratch);
      }
    }
  }
}

// A sweep like test_generated_digest with min_p on, reduced to one digest.
// Its constant was computed by the brute-force implementation of the rule in
// tests/sampler_differential_tests.cpp (copied into a separate program), not
// by the kernel. Vocabularies of 4200 to 6000 every 64th case reach top-k
// above 4096.
void test_min_p_digest() {
  const std::uint64_t temperatures[] = {
      kT0, kT1em6, kT07, kT1, kT1, kTLog2E, kTLog2E,
      0x401C000000000000ULL,  // 7
      kT1e6, kTMinValid, kNegOne};
  const std::uint64_t top_ps[] = {kP1, kP1, kP09, kP05, kPTiny, kP075,
                                  kPOneUlpBelowOne, 0};
  const std::uint64_t min_ps[] = {
      0x3FA999999999999AULL,  // 0.05
      0x3FB999999999999AULL,  // 0.1
      0x3FE0000000000000ULL,  // 0.5
      0x3FF0000000000000ULL,  // 1
      0x3DF0000000000000ULL,  // 2^-32
      0x3DE0000000000000ULL,  // 2^-33
      0x3F50000000000000ULL,  // 2^-10
      0x3F50000000000001ULL,  // 2^-10 + 1 ulp
      0x3F4FFFFFFFFFFFFFULL,  // 2^-10 - 1 ulp
      0x8000000000000000ULL,  // -0
      0x3FF0000000000001ULL,  // invalid
      kDoubleNan,             // invalid
  };
  // The high bits of the LCG: its low bits have short periods.
  const auto pick = [](Lcg& lcg) { return lcg.next() >> 24; };
  Lcg rng{20261203};
  Fnv digest;
  int accepted = 0;
  std::vector<std::uint32_t> bits;
  for (int c = 0; c < 4000; ++c) {
    const bool large = c % 64 == 0;
    const std::size_t vocabulary =
        large ? 4200 + pick(rng) % 1801 : 1 + pick(rng) % 300;
    bits.clear();
    for (std::size_t i = 0; i < vocabulary; ++i) {
      const std::uint64_t r = rng.next();
      std::uint32_t b = 0;
      switch (r >> 62) {
        case 0:  // integers 0 to -15
          b = int_bits(-static_cast<int>((r >> 8) % 16));
          break;
        case 1:  // magnitudes in [2^-7, 2^8)
          b = static_cast<std::uint32_t>((((r >> 40) & 1) << 31) |
                                         ((120 + (r >> 8) % 15) << 23) |
                                         ((r >> 20) & 0x7FFFFF));
          break;
        case 2:  // tie with an earlier logit
          b = bits.empty() ? kPosZero : bits[(r >> 8) % bits.size()];
          break;
        default:
          b = (r >> 8) % 8 == 0 ? kNegInf
                                : int_bits(static_cast<int>((r >> 12) % 7) - 3);
          break;
      }
      bits.push_back(b);
    }
    const std::uint64_t temperature =
        temperatures[pick(rng) % std::size(temperatures)];
    std::uint32_t top_k = 0;
    switch (pick(rng) % 4) {
      case 0:
        top_k = static_cast<std::uint32_t>(1 + pick(rng) % 12);
        break;
      case 1:
        top_k = static_cast<std::uint32_t>(
            large ? 4097 + pick(rng) % 100 : 1 + pick(rng) % vocabulary);
        break;
      default:
        break;
    }
    const std::uint64_t top_p = top_ps[pick(rng) % std::size(top_ps)];
    const double min_p = f64(min_ps[pick(rng) % std::size(min_ps)]);
    const std::uint64_t r = rng.next();
    const std::vector<float> logits = logits_from(bits);
    TokenId token = 0;
    if (sample_token(logits, min_p_config(temperature, top_k, top_p, min_p), r,
                     token, shared_scratch)) {
      ++accepted;
      digest.mix(token);
    } else {
      digest.mix(~0ULL);
    }
  }
  check(accepted == 2622,
        "min-p generated cases accepted: " + std::to_string(accepted));
  check(digest.hash == 0x8F923A178EDF6532ULL,
        "min-p generated case digest " + hex(digest.hash));
}

void test_min_p() {
  test_min_p_rules();
  test_min_p_powers_of_two();
  test_min_p_one();
  test_min_p_order_and_total();
  test_min_p_greedy();
  test_min_p_digest();
}

}  // namespace

int main() {
  try {
    test_philox_known_answers();
    test_tables_and_weights();
    test_sample_table();
    test_rejections();
    test_config_rules();
    test_vocabulary_limit();
    test_generated_digest();
    test_split_stream();
    test_frequencies_track_softmax();
    test_exact_boundaries();
    test_min_p();
  } catch (const std::exception& exception) {
    std::cerr << "branchforge_sampler_kernel_tests: " << exception.what() << '\n';
    return 1;
  }
  if (failures != 0) {
    std::cerr << "branchforge_sampler_kernel_tests: " << failures << " failures\n";
    return 1;
  }
  std::cout << "branchforge_sampler_kernel_tests: all kernel checks passed\n";
  return 0;
}
