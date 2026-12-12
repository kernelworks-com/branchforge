// Fork versus replay on a GGUF model through the llama.cpp backend.
//
// Usage: branchforge_llama_cpp_benchmark <model.gguf> [--prompt P[,P...]]
//            [--continuations N[,N...]] [--tokens T] [--threads N]
//            [--context N] [--reps N] [--arm ARM] [--markdown FILE]
//
// For every cell (P prompt tokens, N continuations of T generated tokens
// each) it times four ways of doing the same logical work, N continuations
// from one P-token prompt, with per-sequence caches only:
//   fork        Branchforge: advance the prompt once, KEEP it, then fork the
//               snapshot N times, generate T tokens on each fork, DISCARD.
//   replay      Branchforge without sharing: N times a fresh branch from the
//               root snapshot, advance the prompt, generate the same T tokens
//               (same seeded stream), DISCARD.
//   raw-replay  plain llama.cpp, one sequence: N times decode the prompt and
//               then the recorded T tokens one per call, clear the sequence.
//   raw-fork    plain llama.cpp: decode the prompt once into sequence 0, then
//               N times copy it to sequence 1, decode the recorded T tokens
//               one per call, remove sequence 1.
// fork / raw-fork is Branchforge's overhead over the same engine work;
// replay / fork is what sharing the prompt saves. --arm runs one arm alone,
// so that peak memory can be measured per arm; a raw arm run without the
// fork arm decodes tokens re-sampled from raw llama.cpp logits with the same
// streams. See docs/LLAMA_CPP.md.
//
// The fork and replay arms must give the same tokens and bit-identical final
// logits for every continuation, and every timed repetition of an arm must
// reproduce its untimed warm-up; otherwise the program exits with status 1
// (2 for bad usage or a model that cannot be loaded). Whether the raw arms'
// logits equal Branchforge's is reported, never a failure.

#include "branchforge/branchforge.hpp"
#include "branchforge/llama_cpp.hpp"
#include "llama_cpp_tools.hpp"
#include "sampler.hpp"
#include "test_support.hpp"

#include <build-info.h>
#include <llama.h>

#include <sys/utsname.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef BRANCHFORGE_BENCHMARK_BUILD_TYPE
#define BRANCHFORGE_BENCHMARK_BUILD_TYPE "unknown"
#endif

namespace {

using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::ForkOptions;
using branchforge::LlamaCppConfig;
using branchforge::Runtime;
using branchforge::SampleResult;
using branchforge::SamplingConfig;
using branchforge::SamplingStream;
using branchforge::Snapshot;
using branchforge::StreamMode;
using branchforge::TokenId;
using branchforge::detail::draw_value;
using branchforge::detail::sample_token;
using branchforge_llama_tools::Logits;
using branchforge_llama_tools::RawEngine;
using branchforge_llama_tools::Tokens;
using branchforge_test::require;
using branchforge_test::same_bits;
using branchforge_test::take;
using Clock = std::chrono::steady_clock;

// Fixed prompt text, repeated as often as needed and cut to P tokens. Plain
// prose so that any English tokenizer splits it into ordinary tokens; its
// content does not matter.
constexpr const char* kText =
    "The harbour town woke slowly. Fishing boats came back before sunrise, "
    "and the market filled with the smell of salt, bread and coffee. A "
    "teacher walked her class along the sea wall and asked each child to "
    "count the gulls, the ropes and the painted doors. One boy counted the "
    "clouds instead, because they kept changing shape. By noon the wind had "
    "turned, the ferry was late, and the old lighthouse keeper explained to "
    "anyone who would listen why the tides follow the moon. In the evening "
    "the town gathered in the square to hear the band, and somebody asked "
    "what the next day would bring.";

// Live states the Branchforge arms need at most: the kept prompt snapshot
// and one branch (fork arm; the root snapshot is released before the prompt
// is advanced), or the root snapshot and one branch (replay arm). The
// adapter adds one engine sequence for the scratch copy of an advance.
constexpr std::uint32_t kMaxStates = 2;

// Continuation i samples with the stream (kSeedBase + i, 0, 0) in both
// Branchforge arms; the raw arms decode the tokens it produced.
constexpr std::uint64_t kSeedBase = 1000;

enum Arm : std::size_t { kFork, kReplay, kRawReplay, kRawFork, kArmCount };
constexpr std::array<const char*, kArmCount> kArmNames = {
    "fork", "replay", "raw-replay", "raw-fork"};

struct Options {
  std::string model;
  std::vector<std::uint32_t> prompts{512};
  std::vector<std::uint32_t> continuations{8};
  std::uint32_t tokens = 32;
  int threads = 1;
  std::uint32_t context = 0;  // 0: chosen from the largest P + T
  std::uint32_t reps = 5;
  std::array<bool, kArmCount> arms{true, true, true, true};
  std::string markdown;
};

Options g_options;
llama_model* g_model = nullptr;  // tokenizer and metadata; weights for raw arms
bool g_weights_loaded = false;
int g_failures = 0;

// Temperature 1 over the whole vocabulary, no stop tokens and no penalties,
// so every generation runs to T tokens.
SamplingConfig generation_config(std::uint32_t max_tokens) {
  SamplingConfig config;
  config.temperature = 1.0;
  config.top_k = 0;
  config.top_p = 1.0;
  config.min_p = 0.0;
  config.max_tokens = max_tokens;
  return config;
}

ForkOptions seeded(std::size_t continuation) {
  return ForkOptions{StreamMode::Seed, kSeedBase + continuation};
}

double elapsed_ms(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

std::string fixed(double value, int digits) {
  if (std::isnan(value)) {
    return "n/a";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(digits) << value;
  return out.str();
}

// The prompt: the fixed text tokenized with the model's BOS handling (as the
// validation program does), repeated until it has at least `count` tokens and
// cut to exactly `count`.
Tokens build_prompt(std::uint32_t count) {
  std::string text = kText;
  Tokens tokens = branchforge_llama_tools::tokenize(g_model, text, true);
  while (tokens.size() < count) {
    text += ' ';
    text += kText;
    tokens = branchforge_llama_tools::tokenize(g_model, text, true);
  }
  tokens.resize(count);
  return tokens;
}

// --- The four arms. -------------------------------------------------------

// What one continuation ended with.
struct Output {
  Tokens tokens;   // the T generated or decoded tokens
  Logits logits;   // after the last of them
  Tokens history;  // whole token history; collected only when inspecting
};
using Outputs = std::vector<Output>;

// One run of an arm. prompt_ms is the prompt advance alone, for the arms
// that advance the prompt once (NaN otherwise).
struct RunTime {
  double total_ms = 0.0;
  double prompt_ms = std::numeric_limits<double>::quiet_NaN();
};

struct Cell {
  std::uint32_t prompt = 0;
  std::uint32_t continuations = 0;
  std::uint32_t tokens = 0;
};

// Arm 1. Timed from the prompt advance to the release of the kept snapshot.
// When `inspect` is set (the untimed warm-up) it also records each
// continuation's history and the largest engine_state_bytes seen while the
// kept snapshot and one generated branch are live.
Outputs run_fork(const Runtime& runtime, const Cell& cell, const Tokens& prompt,
                 bool inspect, RunTime& time, std::uint64_t& peak_engine_bytes) {
  const SamplingConfig config = generation_config(cell.tokens);
  Outputs outputs(cell.continuations);
  std::optional<Branch> trunk;
  {
    const Snapshot root = take(runtime.root_snapshot(), "fork arm: root");
    trunk.emplace(take(runtime.fork(root), "fork arm: trunk"));
  }
  const Clock::time_point start = Clock::now();
  take(runtime.advance(*trunk, prompt), "fork arm: prompt advance");
  const Clock::time_point advanced = Clock::now();
  std::optional<Snapshot> kept =
      take(runtime.discard_or_keep(*trunk, BranchDecision::Keep), "fork arm: KEEP");
  require(kept.has_value(), "fork arm: KEEP returned no snapshot");
  for (std::uint32_t index = 0; index < cell.continuations; ++index) {
    Branch branch = take(runtime.fork(*kept, seeded(index)), "fork arm: fork");
    SampleResult result =
        take(runtime.sample_and_advance(branch, config), "fork arm: generation");
    if (inspect) {
      outputs[index].history =
          take(runtime.inspect(branch), "fork arm: inspect").attention_tokens;
      peak_engine_bytes = std::max(peak_engine_bytes,
                                   runtime.memory_stats().engine_state_bytes);
    }
    take(runtime.discard_or_keep(branch, BranchDecision::Discard),
         "fork arm: DISCARD");
    outputs[index].tokens = std::move(result.tokens);
    outputs[index].logits = std::move(result.logits);
  }
  kept.reset();
  const Clock::time_point stop = Clock::now();
  time.total_ms = elapsed_ms(start, stop);
  time.prompt_ms = elapsed_ms(start, advanced);
  return outputs;
}

// Arm 2. Timed from the first fork of the root snapshot to the last DISCARD.
Outputs run_replay(const Runtime& runtime, const Cell& cell,
                   const Tokens& prompt, bool inspect, RunTime& time) {
  const SamplingConfig config = generation_config(cell.tokens);
  Outputs outputs(cell.continuations);
  const Snapshot root = take(runtime.root_snapshot(), "replay arm: root");
  const Clock::time_point start = Clock::now();
  for (std::uint32_t index = 0; index < cell.continuations; ++index) {
    // advance draws nothing from the stream, so the generation starts at
    // draw 0 of the same stream as the fork arm's continuation.
    Branch branch = take(runtime.fork(root, seeded(index)), "replay arm: fork");
    take(runtime.advance(branch, prompt), "replay arm: prompt advance");
    SampleResult result =
        take(runtime.sample_and_advance(branch, config), "replay arm: generation");
    if (inspect) {
      outputs[index].history =
          take(runtime.inspect(branch), "replay arm: inspect").attention_tokens;
    }
    take(runtime.discard_or_keep(branch, BranchDecision::Discard),
         "replay arm: DISCARD");
    outputs[index].tokens = std::move(result.tokens);
    outputs[index].logits = std::move(result.logits);
  }
  time.total_ms = elapsed_ms(start, Clock::now());
  return outputs;
}

// Arm 3. One sequence, no copies; the sequence is cleared after each
// continuation, inside the timed part.
Outputs run_raw_replay(RawEngine& raw, const Tokens& prompt,
                       const std::vector<Tokens>& tokens, RunTime& time) {
  Outputs outputs(tokens.size());
  const Clock::time_point start = Clock::now();
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    Logits logits = raw.decode(0, prompt, 0);
    for (std::size_t k = 0; k < tokens[index].size(); ++k) {
      logits = raw.decode(0, std::span<const TokenId>(&tokens[index][k], 1),
                          prompt.size() + k);
    }
    raw.remove(0);
    outputs[index].logits = std::move(logits);
  }
  time.total_ms = elapsed_ms(start, Clock::now());
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    outputs[index].tokens = tokens[index];
  }
  return outputs;
}

// Arm 4. The prompt once in sequence 0, a whole-sequence copy to sequence 1
// per continuation; both sequences are removed inside the timed part.
Outputs run_raw_fork(RawEngine& raw, const Tokens& prompt,
                     const std::vector<Tokens>& tokens, RunTime& time) {
  Outputs outputs(tokens.size());
  const Clock::time_point start = Clock::now();
  raw.decode(0, prompt, 0);
  const Clock::time_point advanced = Clock::now();
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    raw.copy(0, 1);
    Logits logits;
    for (std::size_t k = 0; k < tokens[index].size(); ++k) {
      logits = raw.decode(1, std::span<const TokenId>(&tokens[index][k], 1),
                          prompt.size() + k);
    }
    raw.remove(1);
    outputs[index].logits = std::move(logits);
  }
  raw.remove(0);
  const Clock::time_point stop = Clock::now();
  time.total_ms = elapsed_ms(start, stop);
  time.prompt_ms = elapsed_ms(start, advanced);
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    outputs[index].tokens = tokens[index];
  }
  return outputs;
}

// Tokens for the raw arms when the fork arm does not run in this process:
// sampled from raw llama.cpp logits with the sampling kernel and the same
// streams, decoding one token per call (untimed). They equal the fork arm's
// tokens exactly when the raw logits equal Branchforge's.
std::vector<Tokens> record_raw_tokens(RawEngine& raw, const Cell& cell,
                                      const Tokens& prompt) {
  const SamplingConfig config = generation_config(cell.tokens);
  std::vector<Tokens> tokens(cell.continuations);
  for (std::uint32_t index = 0; index < cell.continuations; ++index) {
    SamplingStream stream{kSeedBase + index, 0, 0};
    Logits logits = raw.decode(0, prompt, 0);
    for (std::uint32_t k = 0; k < cell.tokens; ++k) {
      const std::uint64_t r = draw_value(stream);
      ++stream.draws;
      TokenId token = 0;
      require(sample_token(logits, config, r, token),
              "the sampling kernel rejected raw llama.cpp logits");
      tokens[index].push_back(token);
      logits = raw.decode(0, std::span<const TokenId>(&token, 1), prompt.size() + k);
    }
    raw.remove(0);
  }
  return tokens;
}

// Branchforge: fork of the kept prompt snapshot plus a one-token generation
// (one sequence copy, one choice, one decode). Median over the repetitions
// after one untimed run.
double time_fork_first_token(const Runtime& runtime, const Tokens& prompt) {
  std::optional<Snapshot> kept;
  {
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch trunk = take(runtime.fork(root), "fork");
    take(runtime.advance(trunk, prompt), "prompt advance");
    kept = take(runtime.discard_or_keep(trunk, BranchDecision::Keep), "KEEP");
  }
  const SamplingConfig config = generation_config(1);
  std::vector<double> samples;
  for (std::uint32_t rep = 0; rep <= g_options.reps; ++rep) {
    const Clock::time_point start = Clock::now();
    Branch branch = take(runtime.fork(*kept, seeded(0)), "fork");
    take(runtime.sample_and_advance(branch, config), "one-token generation");
    const Clock::time_point stop = Clock::now();
    take(runtime.discard_or_keep(branch, BranchDecision::Discard), "DISCARD");
    if (rep > 0) {
      samples.push_back(elapsed_ms(start, stop));
    }
  }
  return branchforge_llama_tools::median(samples);
}

// Raw llama.cpp: copy of the prompt's sequence plus one one-token decode.
double time_raw_copy_first_token(RawEngine& raw, const Tokens& prompt,
                                 TokenId token) {
  raw.decode(0, prompt, 0);
  std::vector<double> samples;
  for (std::uint32_t rep = 0; rep <= g_options.reps; ++rep) {
    const Clock::time_point start = Clock::now();
    raw.copy(0, 1);
    raw.decode(1, std::span<const TokenId>(&token, 1), prompt.size());
    const Clock::time_point stop = Clock::now();
    raw.remove(1);
    if (rep > 0) {
      samples.push_back(elapsed_ms(start, stop));
    }
  }
  raw.remove(0);
  return branchforge_llama_tools::median(samples);
}

// --- One cell. -------------------------------------------------------------

struct Stats {
  double median = std::numeric_limits<double>::quiet_NaN();
  double min = std::numeric_limits<double>::quiet_NaN();
  double max = std::numeric_limits<double>::quiet_NaN();
};

Stats summarize(const std::vector<double>& samples) {
  Stats stats;
  if (!samples.empty()) {
    stats.median = branchforge_llama_tools::median(samples);
    stats.min = *std::min_element(samples.begin(), samples.end());
    stats.max = *std::max_element(samples.begin(), samples.end());
  }
  return stats;
}

struct Row {
  Cell cell;
  std::array<Stats, kArmCount> arms;
  double fork_prompt_ms = std::numeric_limits<double>::quiet_NaN();
  double raw_prompt_ms = std::numeric_limits<double>::quiet_NaN();
  double fork_first_ms = std::numeric_limits<double>::quiet_NaN();
  double raw_first_ms = std::numeric_limits<double>::quiet_NaN();
  std::uint64_t peak_engine_bytes = 0;
};

double ratio(double numerator, double denominator) {
  return numerator / denominator;  // NaN when either side did not run
}

bool same_outputs(const Output& a, const Output& b) {
  return a.tokens == b.tokens && same_bits(a.logits, b.logits);
}

void check(bool ok, const std::string& message) {
  if (!ok) {
    ++g_failures;
    std::cout << "FAIL " << message << '\n';
  }
}

struct Engines {
  std::optional<Runtime> runtime;
  std::unique_ptr<RawEngine> raw_replay;
  std::unique_ptr<RawEngine> raw_fork;
};

Row run_cell(Engines& engines, const Cell& cell, const Tokens& prompt) {
  const auto& arms = g_options.arms;
  const std::string where = "P " + std::to_string(cell.prompt) + " N " +
                            std::to_string(cell.continuations) + " T " +
                            std::to_string(cell.tokens);
  Row row;
  row.cell = cell;
  std::array<Outputs, kArmCount> reference;
  std::vector<Tokens> tokens;  // what the raw arms decode
  std::string token_source;
  RunTime time;

  std::cout << "cell " << where << ", threads " << g_options.threads
            << ", context_tokens " << g_options.context << '\n';
  // Untimed warm-up of every arm, which also gives the reference outputs.
  if (arms[kFork]) {
    reference[kFork] = run_fork(*engines.runtime, cell, prompt, true, time,
                                row.peak_engine_bytes);
    for (const Output& output : reference[kFork]) {
      tokens.push_back(output.tokens);
    }
    token_source = "sampled by the fork arm";
  }
  if (arms[kReplay]) {
    reference[kReplay] = run_replay(*engines.runtime, cell, prompt, true, time);
  }
  const bool raw_arms = arms[kRawReplay] || arms[kRawFork];
  if (raw_arms) {
    // Without the fork arm the raw arms decode re-sampled tokens. With it,
    // the re-sampling still runs once and is compared, so that the tokens a
    // raw-only run decodes are checked against the fork arm's.
    RawEngine& raw = arms[kRawReplay] ? *engines.raw_replay : *engines.raw_fork;
    std::vector<Tokens> resampled = record_raw_tokens(raw, cell, prompt);
    if (arms[kFork]) {
      std::size_t same = 0;
      for (std::size_t index = 0; index < cell.continuations; ++index) {
        same += resampled[index] == tokens[index];
      }
      std::cout << "REPORT-ONLY " << where
                << ": re-sampling from raw llama.cpp logits (what a raw-only "
                   "run decodes) gave the fork arm's tokens in "
                << same << " of " << cell.continuations << " continuations\n";
    } else {
      tokens = std::move(resampled);
      token_source =
          "re-sampled by the kernel from raw llama.cpp logits with the same "
          "streams (the fork arm did not run)";
    }
  }
  if (arms[kRawReplay]) {
    reference[kRawReplay] = run_raw_replay(*engines.raw_replay, prompt, tokens, time);
  }
  if (arms[kRawFork]) {
    reference[kRawFork] = run_raw_fork(*engines.raw_fork, prompt, tokens, time);
  }

  // Checks on the warm-up outputs.
  Tokens expected_history;
  for (const Arm arm : {kFork, kReplay}) {
    if (!arms[arm]) {
      continue;
    }
    for (std::size_t index = 0; index < reference[arm].size(); ++index) {
      const Output& output = reference[arm][index];
      expected_history = prompt;
      expected_history.insert(expected_history.end(), output.tokens.begin(),
                              output.tokens.end());
      check(output.tokens.size() == cell.tokens,
            where + ": " + kArmNames[arm] + " continuation " +
                std::to_string(index) + " generated " +
                std::to_string(output.tokens.size()) + " tokens, not T");
      check(output.history == expected_history,
            where + ": " + kArmNames[arm] + " continuation " +
                std::to_string(index) +
                ": token history is not the prompt followed by its tokens");
    }
  }
  if (arms[kFork] && arms[kReplay]) {
    std::size_t equal = 0;
    for (std::size_t index = 0; index < cell.continuations; ++index) {
      const Output& fork = reference[kFork][index];
      const Output& replay = reference[kReplay][index];
      const bool same_tokens = fork.tokens == replay.tokens;
      const bool same_history = fork.history == replay.history;
      const bool same_logits = same_bits(fork.logits, replay.logits);
      equal += same_tokens && same_history && same_logits;
      check(same_tokens && same_history && same_logits,
            where + ": continuation " + std::to_string(index) +
                ": fork and replay differ in" + (same_tokens ? "" : " tokens") +
                (same_history ? "" : " history") +
                (same_logits ? "" : " final logits"));
    }
    std::cout << (equal == cell.continuations ? "PASS " : "FAIL ") << where
              << ": fork vs replay, " << equal << " of " << cell.continuations
              << " continuations with equal tokens and histories and "
                 "bit-identical final logits\n";
  } else {
    std::cout << "NOTE " << where
              << ": fork vs replay not compared (both arms must run)\n";
  }
  for (const Arm arm : {kRawReplay, kRawFork}) {
    if (!arms[arm]) {
      continue;
    }
    if (!arms[kFork]) {
      std::cout << "REPORT-ONLY " << where << ": " << kArmNames[arm]
                << " final logits not compared (the fork arm did not run)\n";
      continue;
    }
    std::size_t identical = 0;
    for (std::size_t index = 0; index < cell.continuations; ++index) {
      identical += same_bits(reference[arm][index].logits,
                             reference[kFork][index].logits);
    }
    std::cout << "REPORT-ONLY " << where << ": " << kArmNames[arm]
              << " final logits bit-identical to the fork arm's in " << identical
              << " of " << cell.continuations << " continuations\n";
  }

  // Timed repetitions. The arm order rotates from one repetition to the
  // next so that slow drift does not favour one arm.
  std::vector<Arm> order;
  for (std::size_t arm = 0; arm < kArmCount; ++arm) {
    if (arms[arm]) {
      order.push_back(static_cast<Arm>(arm));
    }
  }
  std::array<std::vector<double>, kArmCount> totals;
  std::vector<double> fork_prompt;
  std::vector<double> raw_prompt;
  std::array<std::size_t, kArmCount> differing{};
  for (std::uint32_t rep = 0; rep < g_options.reps; ++rep) {
    for (std::size_t step = 0; step < order.size(); ++step) {
      const Arm arm = order[(rep + step) % order.size()];
      Outputs outputs;
      std::uint64_t unused = 0;
      switch (arm) {
        case kFork:
          outputs = run_fork(*engines.runtime, cell, prompt, false, time, unused);
          fork_prompt.push_back(time.prompt_ms);
          break;
        case kReplay:
          outputs = run_replay(*engines.runtime, cell, prompt, false, time);
          break;
        case kRawReplay:
          outputs = run_raw_replay(*engines.raw_replay, prompt, tokens, time);
          break;
        case kRawFork:
          outputs = run_raw_fork(*engines.raw_fork, prompt, tokens, time);
          raw_prompt.push_back(time.prompt_ms);
          break;
        case kArmCount:
          break;
      }
      totals[arm].push_back(time.total_ms);
      for (std::size_t index = 0; index < outputs.size(); ++index) {
        if (!same_outputs(outputs[index], reference[arm][index])) {
          ++differing[arm];
          break;
        }
      }
    }
  }
  for (const Arm arm : order) {
    row.arms[arm] = summarize(totals[arm]);
    const std::string line = where + ": " + kArmNames[arm] + " repetitions " +
                             "reproducing the warm-up: " +
                             std::to_string(g_options.reps - differing[arm]) +
                             " of " + std::to_string(g_options.reps);
    if (arm == kFork || arm == kReplay) {
      check(differing[arm] == 0, line);
    } else if (differing[arm] != 0) {
      std::cout << "REPORT-ONLY " << line << '\n';
    }
  }
  row.fork_prompt_ms = summarize(fork_prompt).median;
  row.raw_prompt_ms = summarize(raw_prompt).median;
  if (arms[kFork]) {
    row.fork_first_ms = time_fork_first_token(*engines.runtime, prompt);
  }
  if (arms[kRawFork]) {
    row.raw_first_ms =
        time_raw_copy_first_token(*engines.raw_fork, prompt, tokens[0][0]);
  }

  if (raw_arms) {
    std::cout << "  raw arms decode the tokens " << token_source << '\n';
  }
  for (const Arm arm : order) {
    const Stats& stats = row.arms[arm];
    std::cout << "  " << std::left << std::setw(10) << kArmNames[arm]
              << std::right << " median " << std::setw(10)
              << fixed(stats.median, 2) << " ms   min " << fixed(stats.min, 2)
              << "   max " << fixed(stats.max, 2) << '\n';
  }
  const auto ratio_line = [&](Arm top, Arm bottom) {
    if (arms[top] && arms[bottom]) {
      std::cout << "  " << kArmNames[top] << '/' << kArmNames[bottom] << ' '
                << fixed(ratio(row.arms[top].median, row.arms[bottom].median), 3)
                << '\n';
    }
  };
  ratio_line(kReplay, kFork);
  ratio_line(kFork, kRawFork);
  ratio_line(kRawReplay, kRawFork);
  if (arms[kFork]) {
    std::cout << "  fork arm, prompt advance alone (median): "
              << fixed(row.fork_prompt_ms, 2) << " ms\n"
              << "  fork of the kept snapshot + one-token generation (median): "
              << fixed(row.fork_first_ms, 3) << " ms\n"
              << "  engine_state_bytes at the fork arm's peak (kept snapshot + "
                 "one generated branch): "
              << row.peak_engine_bytes << '\n';
  }
  if (arms[kRawFork]) {
    std::cout << "  raw-fork arm, prompt decode alone (median): "
              << fixed(row.raw_prompt_ms, 2) << " ms\n"
              << "  raw sequence copy + one-token decode (median): "
              << fixed(row.raw_first_ms, 3) << " ms\n";
  }
  std::cout.flush();
  return row;
}

// --- Header, Markdown and options. ----------------------------------------

std::string cpu_name() {
#ifdef __APPLE__
  char buffer[256] = {};
  std::size_t size = sizeof(buffer) - 1;
  if (sysctlbyname("machdep.cpu.brand_string", buffer, &size, nullptr, 0) == 0) {
    return buffer;
  }
#else
  std::ifstream in("/proc/cpuinfo");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("model name", 0) == 0) {
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos && colon + 2 <= line.size()) {
        return line.substr(colon + 2);
      }
    }
  }
#endif
  return "(unknown)";
}

std::string operating_system() {
  utsname name{};
  if (uname(&name) != 0) {
    return "(unknown)";
  }
  // The host name (nodename) is deliberately left out.
  return std::string(name.sysname) + " " + name.release + " " + name.machine;
}

std::string compiler() {
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("gcc ") + __VERSION__;
#else
  return "unknown";
#endif
}

std::string arm_list() {
  std::string list;
  for (std::size_t arm = 0; arm < kArmCount; ++arm) {
    if (g_options.arms[arm]) {
      list += (list.empty() ? "" : ", ") + std::string(kArmNames[arm]);
    }
  }
  return list;
}

std::string header(bool context_given, std::uintmax_t file_bytes) {
  // With only the vocabulary loaded, llama.cpp reports neither the file type
  // nor the training context, so they are read from the metadata instead.
  const std::string architecture =
      branchforge_llama_tools::meta(g_model, "general.architecture");
  std::string file_type = "general.file_type " +
                          branchforge_llama_tools::meta(g_model, "general.file_type");
  if (g_weights_loaded) {
    char description[256] = {};
    llama_model_desc(g_model, description, sizeof(description));
    file_type = description;
  }
  bool optimized = false;
#if defined(__OPTIMIZE__)
  optimized = true;
#endif
  bool assertions = true;
#if defined(NDEBUG)
  assertions = false;
#endif
  std::ostringstream out;
  out << "branchforge_llama_cpp_benchmark\n"
      << "model: " << std::filesystem::path(g_options.model).filename().string()
      << ", " << file_bytes << " bytes\n"
      << "  general.architecture " << architecture << ", general.name "
      << branchforge_llama_tools::meta(g_model, "general.name")
      << ", general.size_label "
      << branchforge_llama_tools::meta(g_model, "general.size_label")
      << ", file type: " << file_type << '\n'
      << "  vocabulary " << llama_vocab_n_tokens(llama_model_get_vocab(g_model))
      << ", training context "
      << branchforge_llama_tools::meta(
             g_model, (architecture + ".context_length").c_str());
  if (g_weights_loaded) {
    out << ", parameters " << llama_model_n_params(g_model) << ", tensor bytes "
        << llama_model_size(g_model);
  }
  out << '\n'
      << "llama.cpp: build " << llama_build_number() << ", commit "
      << llama_commit() << "; " << llama_print_system_info() << '\n'
      << "machine: " << cpu_name() << ", "
      << std::thread::hardware_concurrency() << " logical CPUs, "
      << operating_system() << '\n'
      << "compiler: " << compiler() << "; build type "
      << BRANCHFORGE_BENCHMARK_BUILD_TYPE
      << " (optimized=" << (optimized ? "yes" : "no")
      << ", NDEBUG=" << (assertions ? "no" : "yes") << ")\n";
  if (!optimized || assertions) {
    out << "WARNING: not an optimized Release build; timings are not "
           "representative.\n";
  }
  const std::uint32_t context = g_options.context;
  out << "run: arms " << arm_list() << "; threads " << g_options.threads
      << "; T " << g_options.tokens << "; " << g_options.reps
      << " timed repetitions per arm and cell after 1 untimed warm-up\n"
      << "  context_tokens " << context
      << (context_given ? " (--context)"
                        : " (smallest power of two >= 256 that holds the "
                          "largest P + T)")
      << ", per-sequence caches\n"
      << "  Branchforge arms: max_states " << kMaxStates << ", "
      << kMaxStates + 1 << " engine sequences, "
      << static_cast<std::uint64_t>(context) * (kMaxStates + 1)
      << " cache cells; raw-replay: 1 sequence, " << context
      << " cells; raw-fork: 2 sequences, " << 2ULL * context << " cells\n"
      << "  sampling: temperature 1, no top-k, top-p, min-p, penalties or "
         "stop tokens; continuation i uses the seeded stream ("
      << kSeedBase << " + i, 0, 0)\n"
      << "  prompt: fixed English text (" << std::string(kText).size()
      << " characters per repetition) tokenized by the model with its BOS "
         "handling, repeated and cut to P tokens\n";
  return out.str();
}

void write_markdown(const std::string& path, const std::string& header_text,
                    const std::vector<Row>& rows, double peak_mib) {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("cannot open Markdown file " + path);
  }
  out << "Header printed by the run:\n\n```text\n" << header_text << "```\n\n"
      << "Wall time of one cell (all N continuations), median of "
      << g_options.reps << " repetitions, in milliseconds.\n\n"
      << "| P | N | T | threads | context | fork | replay | raw replay | "
         "raw fork | replay/fork | fork/raw fork |\n"
      << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const Row& row : rows) {
    out << "| " << row.cell.prompt << " | " << row.cell.continuations << " | "
        << row.cell.tokens << " | " << g_options.threads << " | "
        << g_options.context;
    for (const Stats& stats : row.arms) {
      out << " | " << fixed(stats.median, 1);
    }
    out << " | " << fixed(ratio(row.arms[kReplay].median, row.arms[kFork].median), 2)
        << " | " << fixed(ratio(row.arms[kFork].median, row.arms[kRawFork].median), 2)
        << " |\n";
  }
  out << "\nSpread (min-max, ms) and parts (medians): prompt advance alone in "
         "the fork and raw-fork arms; fork of the kept snapshot plus a "
         "one-token generation, and a raw sequence copy plus a one-token "
         "decode; engine_state_bytes with the kept snapshot and one branch "
         "live.\n\n"
      << "| P | N | fork | replay | raw replay | raw fork | prompt, fork | "
         "prompt, raw fork | copy + 1 token, Branchforge | copy + 1 token, raw "
         "| engine_state_bytes |\n"
      << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";
  for (const Row& row : rows) {
    out << "| " << row.cell.prompt << " | " << row.cell.continuations;
    for (const Stats& stats : row.arms) {
      out << " | "
          << (std::isnan(stats.median)
                  ? std::string("n/a")
                  : fixed(stats.min, 1) + "-" + fixed(stats.max, 1));
    }
    out << " | " << fixed(row.fork_prompt_ms, 1) << " | "
        << fixed(row.raw_prompt_ms, 1) << " | " << fixed(row.fork_first_ms, 2)
        << " | " << fixed(row.raw_first_ms, 2) << " | "
        << (g_options.arms[kFork] ? std::to_string(row.peak_engine_bytes)
                                  : std::string("n/a"))
        << " |\n";
  }
  out << "\nPeak resident size of the process at exit: " << fixed(peak_mib, 1)
      << " MiB (arms in this process: " << arm_list() << ").\n";
  if (!out) {
    throw std::runtime_error("failed writing Markdown file " + path);
  }
}

bool parse_count(const std::string& text, long low, long high, long& out) {
  char* end = nullptr;
  out = std::strtol(text.c_str(), &end, 10);
  return !text.empty() && *end == '\0' && out >= low && out <= high;
}

bool parse_list(const std::string& text, long low, long high,
                std::vector<std::uint32_t>& out) {
  out.clear();
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = text.find(',', start);
    long value = 0;
    if (!parse_count(text.substr(start, comma - start), low, high, value)) {
      return false;
    }
    out.push_back(static_cast<std::uint32_t>(value));
    if (comma == std::string::npos) {
      return true;
    }
    start = comma + 1;
  }
}

bool parse_arm(const std::string& text) {
  if (text == "all") {
    g_options.arms.fill(true);
    return true;
  }
  for (std::size_t arm = 0; arm < kArmCount; ++arm) {
    if (text == kArmNames[arm]) {
      g_options.arms.fill(false);
      g_options.arms[arm] = true;
      return true;
    }
  }
  return false;
}

bool parse(int argc, char** argv) {
  std::vector<std::string> arguments(argv + 1, argv + argc);
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string& name = arguments[index];
    if (name.rfind("--", 0) != 0) {
      if (!g_options.model.empty()) {
        return false;
      }
      g_options.model = name;
      continue;
    }
    if (index + 1 == arguments.size()) {
      return false;
    }
    long value = 0;
    const std::string& text = arguments[++index];
    if (name == "--prompt" && parse_list(text, 1, 1 << 20, g_options.prompts)) {
    } else if (name == "--continuations" &&
               parse_list(text, 1, 4096, g_options.continuations)) {
    } else if (name == "--tokens" && parse_count(text, 1, 4096, value)) {
      g_options.tokens = static_cast<std::uint32_t>(value);
    } else if (name == "--threads" && parse_count(text, 1, GGML_MAX_N_THREADS, value)) {
      g_options.threads = static_cast<int>(value);
    } else if (name == "--context" && parse_count(text, 64, 1 << 20, value)) {
      g_options.context = static_cast<std::uint32_t>(value);
    } else if (name == "--reps" && parse_count(text, 1, 1000, value)) {
      g_options.reps = static_cast<std::uint32_t>(value);
    } else if (name == "--arm" && parse_arm(text)) {
    } else if (name == "--markdown" && !text.empty()) {
      g_options.markdown = text;
    } else {
      return false;
    }
  }
  return !g_options.model.empty();
}

void usage() {
  std::cerr
      << "usage: branchforge_llama_cpp_benchmark <model.gguf> [--prompt P[,P...]]\n"
         "           [--continuations N[,N...]] [--tokens T] [--threads N]\n"
         "           [--context N] [--reps N]\n"
         "           [--arm fork|replay|raw-replay|raw-fork|all] [--markdown FILE]\n"
         "defaults: --prompt 512 --continuations 8 --tokens 32 --threads 1\n"
         "          --reps 5 --arm all; --context: the smallest power of two\n"
         "          >= 256 that holds the largest P + T\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (!parse(argc, argv)) {
    usage();
    return 2;
  }
  const std::uint32_t largest_prompt =
      *std::max_element(g_options.prompts.begin(), g_options.prompts.end());
  const std::uint64_t needed =
      static_cast<std::uint64_t>(largest_prompt) + g_options.tokens;
  const bool context_given = g_options.context != 0;
  if (!context_given) {
    std::uint64_t context = 256;
    while (context < needed) {
      context *= 2;
    }
    if (context > (1U << 20)) {
      std::cerr << "the largest P + T (" << needed << ") is too large\n";
      return 2;
    }
    g_options.context = static_cast<std::uint32_t>(context);
  } else if (g_options.context < needed) {
    std::cerr << "--context " << g_options.context
              << " is smaller than the largest P + T (" << needed << ")\n";
    return 2;
  }

  llama_log_set(
      [](ggml_log_level level, const char* text, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) {
          std::cerr << text;
        }
      },
      nullptr);
  llama_backend_init();
  const auto& arms = g_options.arms;
  // The raw arms compute with this model; the Branchforge runtime loads its
  // own copy. When no raw arm runs, only the vocabulary is loaded here, so
  // that the peak resident size of a Branchforge-only run does not include
  // a second set of weights.
  g_weights_loaded = arms[kRawReplay] || arms[kRawFork];
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  model_params.vocab_only = !g_weights_loaded;
  g_model = llama_model_load_from_file(g_options.model.c_str(), model_params);
  if (g_model == nullptr) {
    std::cerr << "unable to load " << g_options.model << '\n';
    return 2;
  }
  std::error_code size_error;
  const std::uintmax_t file_bytes =
      std::filesystem::file_size(g_options.model, size_error);

  int status = 0;
  try {
    const std::string header_text =
        header(context_given, size_error ? 0 : file_bytes);
    std::cout << header_text << std::flush;

    Engines engines;
    if (arms[kFork] || arms[kReplay]) {
      LlamaCppConfig config;
      config.model_path = g_options.model;
      config.context_tokens = g_options.context;
      config.max_states = kMaxStates;
      config.threads = g_options.threads;
      config.unified_cache = false;
      engines.runtime.emplace(
          take(branchforge::create_llama_cpp_runtime(config), "runtime"));
    }
    if (arms[kRawReplay]) {
      engines.raw_replay = std::make_unique<RawEngine>(
          g_model, g_options.context, 1, g_options.threads);
    }
    if (arms[kRawFork]) {
      engines.raw_fork = std::make_unique<RawEngine>(
          g_model, g_options.context, 2, g_options.threads);
    }

    std::vector<Row> rows;
    for (const std::uint32_t prompt_tokens : g_options.prompts) {
      const Tokens prompt = build_prompt(prompt_tokens);
      for (const std::uint32_t continuations : g_options.continuations) {
        rows.push_back(run_cell(engines, Cell{prompt_tokens, continuations,
                                              g_options.tokens},
                                prompt));
      }
    }
    engines.runtime.reset();
    engines.raw_replay.reset();
    engines.raw_fork.reset();

    const double peak = branchforge_llama_tools::peak_resident_mib();
    std::cout << "peak resident size at exit: " << fixed(peak, 1)
              << " MiB (arms in this process: " << arm_list() << ")\n";
    if (!g_options.markdown.empty()) {
      write_markdown(g_options.markdown, header_text, rows, peak);
      std::cout << "markdown: " << g_options.markdown << '\n';
    }
    status = g_failures == 0 ? 0 : 1;
    std::cout << (status == 0 ? "RESULT: all checks passed\n"
                              : "RESULT: " + std::to_string(g_failures) +
                                    " check(s) failed\n");
  } catch (const std::exception& error) {
    std::cerr << "branchforge_llama_cpp_benchmark: " << error.what() << '\n';
    status = 1;
  }
  llama_model_free(g_model);
  return status;
}
