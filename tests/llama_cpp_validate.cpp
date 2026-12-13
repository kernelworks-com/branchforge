// Validation of the llama.cpp backend on a real model file.
//
// Usage: branchforge_llama_cpp_validate <model.gguf> [--threads N]
//            [--context N] [--tokens N] [--siblings N] [--reps N]
//
// Runs the numerical-contract checks of docs/LLAMA_CPP.md on a model the
// user supplies, with per-sequence caches only (the default configuration),
// on a fixed English prompt tokenized by the model's own tokenizer. Prints one
// PASS or FAIL line per check, with counts and the largest logit difference,
// and exits with status 1 if any contract check failed (2 for bad usage or a
// model that cannot be loaded).
//
// Contract checks (bit-for-bit, on the --threads count throughout):
//   1. N siblings forked from one kept prompt snapshot, advanced and
//      generated differently in alternation, each against a fresh runtime
//      replaying the same call schedule (logits, token history, and each
//      sampled token against the kernel's choice on the replayed logits).
//   2. sample_and_advance of T tokens equals T calls of one token and the
//      public one-token loop on a fresh runtime.
//   3. sample_and_advance_async equals the synchronous call; a cancel before
//      start and in the middle leaves the branch unchanged and a retry equals
//      the straight run; advance_async equals advance.
//   4. Sampling with top-k, top-p and several min_p values: every chosen
//      token is the kernel's choice on the logits the branch returns.
//   5. engine_state_bytes returns to its baseline once everything is
//      released (run last, after check 6).
//   6. Repetition penalties, with several settings: every chosen token is
//      the kernel's choice on the returned logits penalized by the program
//      itself over the branch's history (tests/penalty_oracle.hpp).
// REPORT-ONLY lines are measurements, never failures: chunked versus one-call
// advance, thread count 1 versus N, timings next to raw llama.cpp calls on
// the same schedule in the same process, and peak resident memory.

#include "branchforge/branchforge.hpp"
#include "branchforge/llama_cpp.hpp"
#include "llama_cpp_min_p.hpp"
#include "llama_cpp_testing.hpp"
#include "llama_cpp_tools.hpp"
#include "penalty_oracle.hpp"
#include "sampler.hpp"
#include "test_support.hpp"

#include <build-info.h>
#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using branchforge::AdvanceResult;
using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::ErrorCode;
using branchforge::ForkOptions;
using branchforge::LlamaCppConfig;
using branchforge::MemoryStats;
using branchforge::OperationStatus;
using branchforge::Runtime;
using branchforge::SampleResult;
using branchforge::SamplingConfig;
using branchforge::SamplingStream;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StreamMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge::detail::draw_value;
using branchforge::detail::sample_token;
using branchforge_llama_tools::peak_resident_mib;
using branchforge_llama_tools::RawEngine;
using branchforge_test::require;
using branchforge_test::same_bits;
using branchforge_test::same_view;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;
using Logits = std::vector<float>;

// Fixed prompt. Plain prose so that any English tokenizer splits it into
// ordinary tokens; its content does not matter.
constexpr const char* kPrompt =
    "The harbour town woke slowly. Fishing boats came back before sunrise, "
    "and the market filled with the smell of salt, bread and coffee. A "
    "teacher walked her class along the sea wall and asked each child to "
    "count the gulls, the ropes and the painted doors. One boy counted the "
    "clouds instead, because they kept changing shape. By noon the wind had "
    "turned, the ferry was late, and the old lighthouse keeper explained to "
    "anyone who would listen why the tides follow the moon. In the evening "
    "the town gathered in the square to hear the band, and somebody asked "
    "what the next day would bring.";

// Distinct continuations for the siblings of check 1.
const std::vector<std::string> kContinuations = {
    " The answer came from the baker, who said",
    " Nobody expected the storm that night, and",
    " The teacher wrote a short story about",
    " Later that week a stranger arrived with",
    " The lighthouse keeper smiled and replied that",
    " In the morning the children went down to",
    " A letter from the city announced that",
    " The band played one more song while",
};

struct Options {
  std::string model;
  int threads = 1;
  std::uint32_t context = 1024;
  std::uint32_t tokens = 32;
  std::uint32_t siblings = 4;
  std::uint32_t reps = 5;
};

Options g_options;
std::uint32_t g_vocabulary = 0;
llama_model* g_model = nullptr;  // the raw model: tokenizer, metadata, timings
int g_failures = 0;

// --- Comparison bookkeeping. --------------------------------------------

std::size_t argmax(const Logits& logits) {
  return static_cast<std::size_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

double max_abs_diff(const Logits& a, const Logits& b) {
  if (a.size() != b.size()) {
    return INFINITY;
  }
  double worst = 0.0;
  for (std::size_t index = 0; index < a.size(); ++index) {
    worst = std::max(worst, std::fabs(static_cast<double>(a[index]) -
                                      static_cast<double>(b[index])));
  }
  return worst;
}

struct Tally {
  std::size_t compared = 0;
  std::size_t identical = 0;
  std::size_t argmax_changed = 0;
  double worst = 0.0;
  std::size_t other = 0;      // other checks (tokens, histories, views)
  std::size_t other_failed = 0;
  std::vector<std::string> notes;

  void logits(const Logits& actual, const Logits& expected,
              const std::string& context) {
    ++compared;
    if (!actual.empty() && same_bits(actual, expected)) {
      ++identical;
      return;
    }
    const double diff = max_abs_diff(actual, expected);
    worst = std::max(worst, diff);
    const bool changed = actual.size() != expected.size() || actual.empty() ||
                         argmax(actual) != argmax(expected);
    argmax_changed += changed;
    note(context + ": logits differ, max |diff| " + format(diff) +
         (changed ? ", argmax changed" : ", argmax unchanged"));
  }

  void check(bool ok, const std::string& context) {
    ++other;
    if (!ok) {
      ++other_failed;
      note(context);
    }
  }

  void note(const std::string& text) {
    if (notes.size() < 8) {
      notes.push_back(text);
    }
  }

  [[nodiscard]] bool passed() const {
    return compared == identical && other_failed == 0;
  }

  static std::string format(double value) {
    std::ostringstream out;
    out << std::setprecision(6) << value;
    return out.str();
  }

  [[nodiscard]] std::string summary() const {
    std::ostringstream out;
    out << compared << " logit vectors compared, " << identical
        << " bit-identical, max |diff| " << format(worst) << ", argmax changed "
        << argmax_changed << "; " << other << " other checks, " << other_failed
        << " failed";
    return out.str();
  }
};

void report(const std::string& name, const Tally& tally,
            const std::string& extra = {}) {
  const bool ok = tally.passed();
  g_failures += ok ? 0 : 1;
  std::cout << (ok ? "PASS " : "FAIL ") << name << ": " << tally.summary();
  if (!extra.empty()) {
    std::cout << "; " << extra;
  }
  std::cout << '\n';
  for (const std::string& line : tally.notes) {
    std::cout << "     " << line << '\n';
  }
}

void report_exception(const std::string& name, const std::exception& error) {
  ++g_failures;
  std::cout << "FAIL " << name << ": stopped by an error: " << error.what()
            << '\n';
}

// --- Runtimes and helpers. ----------------------------------------------

LlamaCppConfig runtime_config(std::uint32_t max_states, int threads) {
  LlamaCppConfig config;
  config.model_path = g_options.model;
  config.context_tokens = g_options.context;
  config.max_states = max_states;
  config.threads = threads;
  config.unified_cache = false;
  return config;
}

Runtime fresh_runtime(int threads = g_options.threads) {
  return take(branchforge::create_llama_cpp_runtime(runtime_config(2, threads)),
              "fresh runtime");
}

Tokens tokenize(const std::string& text, bool add_special) {
  return branchforge_llama_tools::tokenize(g_model, text, add_special);
}

Logits advance(const Runtime& runtime, Branch& branch, const Tokens& tokens,
               const std::string& context) {
  return take(runtime.advance(branch, tokens), context).logits;
}

Logits boundary(const Runtime& runtime, Branch& branch) {
  return take(runtime.advance(branch, Tokens{}), "boundary logits").logits;
}

StateView view_of(const Runtime& runtime, const Branch& branch) {
  return take(runtime.inspect(branch), "inspect");
}

void discard(const Runtime& runtime, Branch& branch) {
  take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
}

SamplingConfig sampling(double temperature, std::uint32_t top_k, double top_p,
                        double min_p, std::uint32_t max_tokens) {
  SamplingConfig config;
  config.temperature = temperature;
  config.top_k = top_k;
  config.top_p = top_p;
  config.min_p = min_p;
  config.max_tokens = max_tokens;
  return config;
}

std::string describe(const SamplingConfig& config) {
  std::ostringstream out;
  out << "T " << config.temperature << " top_k " << config.top_k << " top_p "
      << config.top_p << " min_p " << config.min_p;
  return out.str();
}

bool same_sample(const SampleResult& a, const SampleResult& b) {
  return a.position == b.position && a.tokens == b.tokens &&
         a.stop_token == b.stop_token && same_bits(a.logits, b.logits);
}

// Re-chooses `tokens` from `logits` (the logits before the first token) with
// the kernel and the draws of `stream`, feeding each token with a one-token
// advance on `branch`. Records every choice in `tally` and returns the logits
// after the last token.
Logits rechoose(const Runtime& runtime, Branch& branch, Logits logits,
                SamplingStream stream, const SamplingConfig& config,
                const Tokens& tokens, Tally& tally, const std::string& context) {
  for (std::size_t step = 0; step < tokens.size(); ++step) {
    const std::uint64_t r = draw_value(stream);
    ++stream.draws;
    TokenId choice = 0;
    const bool ok = sample_token(logits, config, r, choice);
    tally.check(ok && choice == tokens[step],
                context + " step " + std::to_string(step) +
                    ": the kernel chooses " +
                    (ok ? std::to_string(choice) : std::string("nothing")) +
                    " on these logits, the branch sampled " +
                    std::to_string(tokens[step]));
    logits = advance(runtime, branch, Tokens{tokens[step]}, context);
  }
  return logits;
}

// --- 1. N-way branching. -------------------------------------------------

struct Call {
  bool generate = false;
  Tokens tokens;  // advance: the input; generate: the sampled tokens
  SamplingConfig config;
  SamplingStream stream;  // before a generation
  Logits logits;          // returned by the call
};

void check_branching(const Runtime& runtime, const Snapshot& kept,
                     const Tokens& prompt, const Logits& prompt_logits) {
  const std::uint32_t count = g_options.siblings;
  const std::uint32_t generate_tokens = std::max<std::uint32_t>(1, g_options.tokens / 4);
  const std::vector<SamplingConfig> configs{
      sampling(0.0, 0, 1.0, 0.0, generate_tokens),
      sampling(1.0, 0, 1.0, 0.0, generate_tokens),
      sampling(0.8, 40, 0.95, 0.05, generate_tokens),
      sampling(1.2, 0, 0.9, 0.1, generate_tokens)};
  std::vector<Branch> siblings;
  std::vector<std::vector<Call>> calls(count);
  for (std::uint32_t index = 0; index < count; ++index) {
    siblings.push_back(take(runtime.fork(kept), "fork sibling"));
  }
  // Three rounds in alternation across the siblings: even siblings advance
  // first and generate second, odd ones the other way round, and every one
  // advances a second text at the end.
  for (int round = 0; round < 3; ++round) {
    for (std::uint32_t index = 0; index < count; ++index) {
      Call call;
      call.generate = round < 2 && (index % 2 == 0) == (round == 1);
      const std::string text =
          kContinuations[(index + static_cast<std::uint32_t>(round) * 3) %
                         kContinuations.size()] +
          (index >= kContinuations.size() ? " " + std::to_string(index) : "");
      if (call.generate) {
        call.config = configs[index % configs.size()];
        call.stream = view_of(runtime, siblings[index]).sampling;
        SampleResult result = take(
            runtime.sample_and_advance(siblings[index], call.config),
            "sibling generation");
        call.tokens = std::move(result.tokens);
        call.logits = std::move(result.logits);
      } else {
        call.tokens = tokenize(text, false);
        call.logits = advance(runtime, siblings[index], call.tokens, "sibling");
      }
      calls[index].push_back(std::move(call));
    }
  }

  Tally tally;
  std::size_t sampled = 0;
  std::size_t distinct_pairs = 0;
  for (std::uint32_t index = 0; index < count; ++index) {
    const std::string context = "sibling " + std::to_string(index);
    Runtime fresh = fresh_runtime();
    const Snapshot root = take(fresh.root_snapshot(), "fresh root");
    Branch replay = take(fresh.fork(root), "fresh fork");
    Logits logits = advance(fresh, replay, prompt, "fresh prompt");
    tally.logits(logits, prompt_logits, context + " prompt");
    Tokens history = prompt;
    for (std::size_t number = 0; number < calls[index].size(); ++number) {
      const Call& call = calls[index][number];
      const std::string where = context + " call " + std::to_string(number);
      if (call.generate) {
        logits = rechoose(fresh, replay, logits, call.stream, call.config,
                          call.tokens, tally, where);
        sampled += call.tokens.size();
      } else {
        logits = advance(fresh, replay, call.tokens, where);
      }
      tally.logits(call.logits, logits, where);
      history.insert(history.end(), call.tokens.begin(), call.tokens.end());
    }
    const StateView view = view_of(runtime, siblings[index]);
    tally.check(view.attention_tokens == history &&
                    view_of(fresh, replay).attention_tokens == history,
                context + ": token history differs from the replay");
    if (index > 0) {
      distinct_pairs +=
          !same_bits(calls[index].back().logits, calls[index - 1].back().logits);
    }
  }
  // The kept snapshot is still at its own boundary.
  Branch again = take(runtime.fork(kept), "re-fork");
  tally.logits(boundary(runtime, again), prompt_logits, "re-fork of the kept snapshot");
  tally.check(view_of(runtime, again).attention_tokens == prompt,
              "re-fork of the kept snapshot: history changed");
  // Control: the comparisons could not pass by accident.
  tally.check(count < 2 || distinct_pairs == count - 1,
              "control: neighbouring siblings ended with identical logits");
  report("1 n-way branching", tally,
         std::to_string(count) + " siblings x 3 calls in alternation, " +
             std::to_string(sampled) +
             " sampled tokens re-chosen by the kernel on the replay's logits");
}

// --- 2. One call of T tokens, T calls of one, and the public loop. -------

void check_generation_schedules(const Runtime& runtime, const Snapshot& kept,
                                const Tokens& prompt) {
  const std::uint32_t count = g_options.tokens;
  Tally tally;
  std::uint64_t seed = 1001;
  for (const SamplingConfig& base :
       {sampling(0.0, 0, 1.0, 0.0, count), sampling(1.0, 0, 1.0, 0.0, count),
        sampling(0.8, 40, 0.95, 0.05, count)}) {
    const std::string context = describe(base);
    const ForkOptions options{StreamMode::Seed, seed++};
    Branch whole = take(runtime.fork(kept, options), "fork whole");
    const SamplingStream stream = view_of(runtime, whole).sampling;
    const SampleResult generated =
        take(runtime.sample_and_advance(whole, base), "T tokens");
    tally.check(generated.tokens.size() == count,
                context + ": fewer than T tokens");

    Branch ones = take(runtime.fork(kept, options), "fork ones");
    SamplingConfig one = base;
    one.max_tokens = 1;
    Tokens one_by_one;
    Logits last;
    for (std::uint32_t step = 0; step < count; ++step) {
      SampleResult result = take(runtime.sample_and_advance(ones, one), "one token");
      one_by_one.insert(one_by_one.end(), result.tokens.begin(), result.tokens.end());
      last = std::move(result.logits);
    }
    tally.check(one_by_one == generated.tokens,
                context + ": T calls of one token sampled other tokens");
    tally.logits(last, generated.logits, context + ": T calls of one");
    tally.check(same_view(view_of(runtime, ones), view_of(runtime, whole)),
                context + ": T calls of one leave another view or stream");

    // The public one-token loop on a fresh runtime.
    Runtime fresh = fresh_runtime();
    const Snapshot root = take(fresh.root_snapshot(), "fresh root");
    Branch loop = take(fresh.fork(root), "fresh fork");
    Logits logits = advance(fresh, loop, prompt, "fresh prompt");
    SamplingStream draws = stream;
    Tokens looped;
    for (std::uint32_t step = 0; step < count; ++step) {
      const std::uint64_t r = draw_value(draws);
      ++draws.draws;
      TokenId token = 0;
      if (!sample_token(logits, base, r, token)) {
        tally.check(false, context + ": kernel rejected the loop's logits");
        break;
      }
      looped.push_back(token);
      logits = advance(fresh, loop, Tokens{token}, "loop");
    }
    tally.check(looped == generated.tokens,
                context + ": the public loop on a fresh runtime sampled other tokens");
    tally.logits(logits, generated.logits, context + ": public loop, fresh runtime");
    tally.check(view_of(fresh, loop).attention_tokens ==
                    view_of(runtime, whole).attention_tokens,
                context + ": history differs from the public loop");
    tally.check(view_of(runtime, whole).sampling.draws == stream.draws + count,
                context + ": one draw per token");
    discard(runtime, whole);
    discard(runtime, ones);
  }
  report("2 generation schedules", tally,
         "T = " + std::to_string(count) + ", 3 sampling settings");
}

// --- 3. Asynchronous generation, cancellation and retry. -----------------

void check_async(const Runtime& runtime, TestHooks& hooks, const Snapshot& kept) {
  const std::uint32_t count = g_options.tokens;
  Tally tally;
  std::uint64_t seed = 2001;
  for (const SamplingConfig& config :
       {sampling(1.0, 0, 1.0, 0.0, count), sampling(0.8, 40, 0.95, 0.05, count)}) {
    const std::string context = describe(config);
    const ForkOptions options{StreamMode::Seed, seed++};
    Branch sync = take(runtime.fork(kept, options), "fork sync");
    const SampleResult expected =
        take(runtime.sample_and_advance(sync, config), "sync");
    const StateView expected_view = view_of(runtime, sync);
    discard(runtime, sync);

    Branch async = take(runtime.fork(kept, options), "fork async");
    branchforge::SampleOperation operation =
        take(runtime.sample_and_advance_async(async, config), "async");
    const SampleResult got = take(operation.wait(), "async wait");
    tally.check(operation.status() == OperationStatus::Succeeded,
                context + ": async status");
    tally.check(same_sample(got, expected),
                context + ": async result differs from the synchronous call");
    tally.logits(got.logits, expected.logits, context + ": async");
    tally.check(same_view(view_of(runtime, async), expected_view),
                context + ": async view differs");
    discard(runtime, async);

    for (const std::size_t after : {std::size_t{0}, std::size_t{count / 2 + 1}}) {
      const std::string where =
          context + (after == 0 ? ": cancel before start"
                                : ": cancel after " + std::to_string(after) +
                                      " tokens");
      Branch branch = take(runtime.fork(kept, options), "fork cancel");
      const StateView before = view_of(runtime, branch);
      const Logits at_start = boundary(runtime, branch);
      const MemoryStats stats = runtime.memory_stats();
      if (after == 0) {
        hooks.pause_next_async_before_start();
      } else {
        hooks.pause_next_async_after_tokens(after);
      }
      branchforge::SampleOperation cancelled =
          take(runtime.sample_and_advance_async(branch, config), "submit");
      hooks.wait_until_async_paused();
      cancelled.cancel();
      const auto result = cancelled.wait();
      tally.check(!result && result.error().code == ErrorCode::Cancelled &&
                      cancelled.status() == OperationStatus::Cancelled,
                  where + ": not cancelled");
      tally.check(same_view(view_of(runtime, branch), before),
                  where + ": view or stream changed");
      tally.logits(boundary(runtime, branch), at_start,
                   where + ": boundary logits");
      tally.check(runtime.memory_stats().engine_state_bytes ==
                      stats.engine_state_bytes,
                  where + ": engine_state_bytes changed");
      branchforge::SampleOperation retry =
          take(runtime.sample_and_advance_async(branch, config), "retry");
      const SampleResult again = take(retry.wait(), "retry wait");
      tally.check(same_sample(again, expected), where + ": retry differs");
      tally.logits(again.logits, expected.logits, where + ": retry");
      tally.check(same_view(view_of(runtime, branch), expected_view),
                  where + ": retry view differs");
      discard(runtime, branch);
    }
  }
  // advance_async equals advance.
  const Tokens text = tokenize(kContinuations[0], false);
  Branch sync = take(runtime.fork(kept), "fork advance");
  const Logits expected = advance(runtime, sync, text, "advance");
  Branch async = take(runtime.fork(kept), "fork advance_async");
  branchforge::Operation operation =
      take(runtime.advance_async(async, text), "advance_async");
  tally.logits(take(operation.wait(), "advance_async wait").logits, expected,
               "advance_async");
  report("3 async and cancellation", tally,
         "2 sampling settings, cancel before start and after " +
             std::to_string(count / 2 + 1) + " of " + std::to_string(count) +
             " tokens, then retry");
}

// --- 4. Filters on real logits. ------------------------------------------

void check_filters(const Runtime& runtime, const Snapshot& kept,
                   const Logits& prompt_logits) {
  const std::uint32_t count = g_options.tokens;
  Tally tally;
  std::ostringstream detail;
  std::uint64_t seed = 3001;
  std::size_t choices = 0;
  for (const auto& [temperature, top_k, top_p] :
       std::vector<std::tuple<double, std::uint32_t, double>>{
           {1.0, 0, 1.0}, {0.8, 40, 0.95}, {1.5, 0, 0.9}}) {
    for (const double min_p : {0.0, 0.02, 0.05, 0.1, 0.2, 0.5}) {
      const SamplingConfig config =
          sampling(temperature, top_k, top_p, min_p, count);
      const std::string context = describe(config);
      Branch branch =
          take(runtime.fork(kept, ForkOptions{StreamMode::Seed, seed++}), "fork");
      SamplingStream stream = view_of(runtime, branch).sampling;
      const SampleResult generated =
          take(runtime.sample_and_advance(branch, config), "generate");
      Branch replay = take(runtime.fork(kept), "fork replay");
      Logits logits = prompt_logits;
      std::size_t filtered = 0;
      std::size_t removed = 0;
      std::size_t changed = 0;
      SamplingConfig without = config;
      without.min_p = 0.0;
      for (std::size_t step = 0; step < generated.tokens.size(); ++step) {
        const TokenId token = generated.tokens[step];
        const std::uint64_t r = draw_value(stream);
        ++stream.draws;
        TokenId choice = 0;
        const bool ok = sample_token(logits, config, r, choice);
        tally.check(ok && choice == token,
                    context + " step " + std::to_string(step) +
                        ": not the kernel's choice on the returned logits");
        const branchforge_test::MinPEffect effect =
            branchforge_test::min_p_effect(logits, config, token);
        tally.check(effect.token_kept,
                    context + " step " + std::to_string(step) +
                        ": chosen token outside the computed kept set");
        filtered += effect.after_min_p < effect.before_min_p;
        removed += effect.before_min_p - effect.after_min_p;
        TokenId unfiltered = 0;
        if (sample_token(logits, without, r, unfiltered)) {
          changed += unfiltered != token;
        }
        ++choices;
        logits = advance(runtime, replay, Tokens{token}, "replay");
      }
      tally.logits(logits, generated.logits, context + ": final logits");
      if (min_p > 0.0) {
        detail << "\n     " << context << ": min-p removed tokens at "
               << filtered << "/" << generated.tokens.size() << " steps ("
               << removed << " tokens), changed the choice at " << changed
               << " steps";
      }
      discard(runtime, branch);
      discard(runtime, replay);
    }
  }
  report("4 top-k/top-p/min-p choices", tally,
         std::to_string(choices) + " choices re-checked with the kernel" +
             detail.str());
}

// --- 6. Repetition penalties on real logits. ----------------------------

// One generation of T tokens per setting. The program keeps the branch's
// history itself (the prompt, then each generated token), penalizes the
// logits of a one-token replay on a fork of the kept prompt with its own
// arithmetic, and checks each token against the kernel's choice on them with
// the branch's draws. It also counts the steps at which the penalties changed
// the choice, against the kernel's choice on the unpenalized logits with the
// same draw. The prompt is longer than every window here except the largest,
// so the windows slide.
void check_penalties(const Runtime& runtime, const Snapshot& kept,
                     const Tokens& prompt, const Logits& prompt_logits) {
  const std::uint32_t count = g_options.tokens;
  Tally tally;
  std::ostringstream detail;
  std::uint64_t seed = 4001;
  std::size_t choices = 0;
  for (const auto& [base, repeat, frequency, presence, last_n] :
       std::vector<std::tuple<SamplingConfig, double, double, double, std::uint32_t>>{
           {sampling(0.0, 0, 1.0, 0.0, count), 1.1, 0.0, 0.0, 64},
           {sampling(0.0, 0, 1.0, 0.0, count), 1.0, 0.5, 1.0, 16},
           {sampling(1.0, 0, 1.0, 0.0, count), 0.9, -0.5, -0.5, 32},
           {sampling(0.8, 40, 0.95, 0.05, count), 1.3, 0.3, 0.3, 64},
           {sampling(1.0, 0, 1.0, 0.0, count), 1.2, 0.2, 0.2, 1024}}) {
    SamplingConfig config = base;
    config.repeat_penalty = repeat;
    config.frequency_penalty = frequency;
    config.presence_penalty = presence;
    config.penalty_last_n = last_n;
    std::ostringstream name;
    name << describe(config) << " repeat " << repeat << " frequency "
         << frequency << " presence " << presence << " last_n " << last_n;
    const std::string context = name.str();
    Branch branch =
        take(runtime.fork(kept, ForkOptions{StreamMode::Seed, seed++}), "fork");
    SamplingStream stream = view_of(runtime, branch).sampling;
    const SampleResult generated =
        take(runtime.sample_and_advance(branch, config), "generate");
    tally.check(generated.tokens.size() == count,
                context + ": fewer than T tokens");
    Branch replay = take(runtime.fork(kept), "fork replay");
    Logits logits = prompt_logits;
    Tokens history = prompt;
    std::size_t changed = 0;
    for (std::size_t step = 0; step < generated.tokens.size(); ++step) {
      const TokenId token = generated.tokens[step];
      const std::uint64_t r = draw_value(stream);
      ++stream.draws;
      const branchforge_test::PenalizedChoice choice =
          branchforge_test::penalized_choice(logits, history, config, r);
      tally.check(choice.ok && choice.token == token,
                  context + " step " + std::to_string(step) +
                      ": the kernel chooses " +
                      (choice.ok ? std::to_string(choice.token)
                                 : std::string("nothing")) +
                      " on the penalized logits, the branch sampled " +
                      std::to_string(token));
      changed += choice.ok && choice.changed();
      ++choices;
      history.push_back(token);
      logits = advance(runtime, replay, Tokens{token}, "replay");
    }
    tally.logits(logits, generated.logits, context + ": final logits");
    tally.check(view_of(runtime, branch).attention_tokens == history,
                context + ": history differs");
    detail << "\n     " << context << ": the penalties changed the choice at "
           << changed << "/" << generated.tokens.size() << " steps";
    discard(runtime, branch);
    discard(runtime, replay);
  }
  report("6 repetition penalties", tally,
         std::to_string(choices) +
             " choices re-checked with the kernel on independently "
             "penalized logits" +
             detail.str());
}

// --- Report-only measurements. -------------------------------------------

std::string compare_line(const Logits& a, const Logits& b) {
  if (same_bits(a, b)) {
    return "bit-identical";
  }
  return "max |diff| " + Tally::format(max_abs_diff(a, b)) +
         (argmax(a) != argmax(b) ? ", argmax changed" : ", argmax unchanged");
}

void report_chunking(const Tokens& prompt) {
  Runtime runtime = fresh_runtime();
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch whole = take(runtime.fork(root), "fork");
  const Logits one_call = advance(runtime, whole, prompt, "one call");
  discard(runtime, whole);
  Branch chunked = take(runtime.fork(root), "fork");
  Logits logits;
  for (std::size_t start = 0; start < prompt.size(); start += 16) {
    const std::size_t end = std::min(prompt.size(), start + 16);
    logits = advance(runtime, chunked,
                     Tokens(prompt.begin() + static_cast<std::ptrdiff_t>(start),
                            prompt.begin() + static_cast<std::ptrdiff_t>(end)),
                     "chunk");
  }
  std::cout << "REPORT-ONLY chunked advance: prompt in calls of 16 tokens vs "
               "one call: "
            << compare_line(logits, one_call) << '\n';
}

void report_threads(const Tokens& prompt, const Tokens& continuation) {
  if (g_options.threads == 1) {
    std::cout << "REPORT-ONLY threads: skipped (--threads 1; run with N > 1 "
                 "to compare)\n";
    return;
  }
  std::vector<Logits> results[2];
  for (const int threads : {1, g_options.threads}) {
    Runtime runtime = fresh_runtime(threads);
    const Snapshot root = take(runtime.root_snapshot(), "root");
    Branch branch = take(runtime.fork(root), "fork");
    auto& out = results[threads == 1 ? 0 : 1];
    out.push_back(advance(runtime, branch, prompt, "prompt"));
    for (const TokenId token : continuation) {
      out.push_back(advance(runtime, branch, Tokens{token}, "token"));
    }
  }
  std::size_t identical = 0;
  std::size_t changed = 0;
  double worst = 0.0;
  for (std::size_t index = 0; index < results[0].size(); ++index) {
    identical += same_bits(results[0][index], results[1][index]);
    worst = std::max(worst, max_abs_diff(results[0][index], results[1][index]));
    changed += argmax(results[0][index]) != argmax(results[1][index]);
  }
  std::cout << "REPORT-ONLY threads 1 vs " << g_options.threads
            << ": prompt then " << continuation.size()
            << " one-token advances: " << identical << " of "
            << results[0].size() << " logit vectors bit-identical, max |diff| "
            << Tally::format(worst) << ", argmax changed " << changed << '\n';
}

// Runs `body` once untimed, then `reps` times, with `setup` and `teardown`
// outside the timed part; returns the median in milliseconds.
double time_median(const std::function<void()>& setup,
                   const std::function<void()>& body,
                   const std::function<void()>& teardown) {
  std::vector<double> samples;
  for (std::uint32_t rep = 0; rep <= g_options.reps; ++rep) {
    setup();
    const auto start = std::chrono::steady_clock::now();
    body();
    const auto stop = std::chrono::steady_clock::now();
    teardown();
    if (rep > 0) {
      samples.push_back(
          std::chrono::duration<double, std::milli>(stop - start).count());
    }
  }
  return branchforge_llama_tools::median(samples);
}

void timing_line(const std::string& name, double branchforge_ms, double raw_ms) {
  std::cout << "REPORT-ONLY timing " << name << ": Branchforge "
            << std::fixed << std::setprecision(2) << branchforge_ms
            << " ms, raw llama.cpp " << raw_ms << " ms, ratio "
            << std::setprecision(3) << branchforge_ms / raw_ms
            << std::defaultfloat << std::setprecision(6) << '\n';
}

void report_timings(const Tokens& prompt, const Tokens& continuation) {
  Runtime runtime = take(branchforge::create_llama_cpp_runtime(
                             runtime_config(4, g_options.threads)),
                         "timing runtime");
  // Raw llama.cpp on the same model file: two per-sequence caches of
  // `context` cells, the same thread count and settings as the adapter.
  RawEngine raw(g_model, g_options.context, 2, g_options.threads);
  const Snapshot root = take(runtime.root_snapshot(), "root");

  // Prompt advance from the root.
  std::optional<Branch> branch;
  Logits branchforge_logits;
  const double prompt_bf = time_median(
      [&] { branch = take(runtime.fork(root), "fork"); },
      [&] { branchforge_logits = advance(runtime, *branch, prompt, "prompt"); },
      [&] { branch.reset(); });
  Logits raw_logits;
  const double prompt_raw = time_median(
      [&] { raw.remove(0); }, [&] { raw_logits = raw.decode(0, prompt, 0); },
      [] {});
  timing_line("prompt advance (" + std::to_string(prompt.size()) + " tokens)",
              prompt_bf, prompt_raw);
  std::cout << "REPORT-ONLY raw llama.cpp vs Branchforge prompt logits: "
            << compare_line(raw_logits, branchforge_logits) << '\n';

  // Raw sequence 0 now holds the prompt; a kept snapshot holds it for
  // Branchforge.
  Branch trunk = take(runtime.fork(root), "fork");
  advance(runtime, trunk, prompt, "prompt");
  const Snapshot kept = take(runtime.discard_or_keep(trunk, BranchDecision::Keep),
                             "keep")
                            .value();

  // T-token generation: one sequence copy and T one-token decodes in both.
  const SamplingConfig config = sampling(1.0, 0, 1.0, 0.0, g_options.tokens);
  Tokens generated;
  const double generation_bf = time_median(
      [&] {
        branch = take(runtime.fork(kept, ForkOptions{StreamMode::Seed, 7}), "fork");
      },
      [&] {
        generated = take(runtime.sample_and_advance(*branch, config), "generate")
                        .tokens;
      },
      [&] { branch.reset(); });
  const double generation_raw = time_median(
      [] {},
      [&] {
        raw.copy(0, 1);
        for (std::size_t k = 0; k < generated.size(); ++k) {
          raw.decode(1, Tokens{generated[k]}, prompt.size() + k);
        }
      },
      [&] { raw.remove(1); });
  timing_line("generation of " + std::to_string(generated.size()) +
                  " tokens (Branchforge samples, raw decodes the same tokens)",
              generation_bf, generation_raw);

  // Fork of the kept snapshot plus a first advance of one token.
  const Tokens first{continuation.front()};
  const double fork_bf = time_median(
      [] {},
      [&] {
        branch = take(runtime.fork(kept), "fork");
        advance(runtime, *branch, first, "first advance");
      },
      [&] { branch.reset(); });
  const double fork_raw = time_median(
      [] {},
      [&] {
        raw.copy(0, 1);
        raw.decode(1, first, prompt.size());
      },
      [&] { raw.remove(1); });
  timing_line("fork + first one-token advance", fork_bf, fork_raw);
}

std::string meta(const char* key) {
  return branchforge_llama_tools::meta(g_model, key);
}

bool parse_count(const std::string& text, long low, long high, long& out) {
  char* end = nullptr;
  out = std::strtol(text.c_str(), &end, 10);
  return !text.empty() && *end == '\0' && out >= low && out <= high;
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
    if (name == "--threads" && parse_count(text, 1, GGML_MAX_N_THREADS, value)) {
      g_options.threads = static_cast<int>(value);
    } else if (name == "--context" && parse_count(text, 64, 1 << 20, value)) {
      g_options.context = static_cast<std::uint32_t>(value);
    } else if (name == "--tokens" && parse_count(text, 2, 4096, value)) {
      g_options.tokens = static_cast<std::uint32_t>(value);
    } else if (name == "--siblings" && parse_count(text, 2, 64, value)) {
      g_options.siblings = static_cast<std::uint32_t>(value);
    } else if (name == "--reps" && parse_count(text, 1, 1000, value)) {
      g_options.reps = static_cast<std::uint32_t>(value);
    } else {
      return false;
    }
  }
  return !g_options.model.empty();
}

}  // namespace

int main(int argc, char** argv) {
  if (!parse(argc, argv)) {
    std::cerr << "usage: branchforge_llama_cpp_validate <model.gguf> "
                 "[--threads N] [--context N] [--tokens N] [--siblings N] "
                 "[--reps N]\n";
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
  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = 0;
  g_model = llama_model_load_from_file(g_options.model.c_str(), model_params);
  if (g_model == nullptr) {
    std::cerr << "unable to load " << g_options.model << '\n';
    return 2;
  }
  g_vocabulary = static_cast<std::uint32_t>(
      llama_vocab_n_tokens(llama_model_get_vocab(g_model)));
  char description[256] = {};
  llama_model_desc(g_model, description, sizeof(description));

  int status = 0;
  try {
    const Tokens prompt = tokenize(kPrompt, true);
    const Tokens continuation = tokenize(kContinuations[1], false);
    const std::size_t needed =
        prompt.size() + std::max<std::size_t>(g_options.tokens, 3 * 16) + 64;
    std::cout << "model: " << g_options.model << '\n'
              << "  general.architecture " << meta("general.architecture")
              << ", general.name " << meta("general.name")
              << ", general.size_label " << meta("general.size_label")
              << ", file type: " << description << '\n'
              << "  parameters " << llama_model_n_params(g_model)
              << ", tensor bytes " << llama_model_size(g_model)
              << ", vocabulary " << g_vocabulary << ", training context "
              << llama_model_n_ctx_train(g_model) << '\n'
              << "llama.cpp: build " << llama_build_number() << ", commit "
              << llama_commit() << "; " << llama_print_system_info() << '\n'
              << "compiler: " << __VERSION__ << '\n'
              << "run: threads " << g_options.threads << ", context_tokens "
              << g_options.context << ", T " << g_options.tokens
              << ", siblings " << g_options.siblings << ", timing reps "
              << g_options.reps << ", per-sequence caches\n"
              << "prompt: " << std::string(kPrompt).size() << " characters, "
              << prompt.size() << " tokens\n";
    if (needed > g_options.context) {
      std::cerr << "context_tokens " << g_options.context << " is too small: "
                << "the prompt and generations need about " << needed << '\n';
      return 2;
    }

    auto hooks = std::make_shared<TestHooks>();
    std::optional<Runtime> runtime(take(
        branchforge::detail::create_llama_cpp_runtime_with_hooks(
            runtime_config(g_options.siblings + 3, g_options.threads), hooks),
        "runtime"));
    const std::uint64_t baseline = runtime->memory_stats().engine_state_bytes;
    std::optional<Snapshot> kept;
    Logits prompt_logits;
    {
      Snapshot root = take(runtime->root_snapshot(), "root");
      Branch trunk = take(runtime->fork(root), "fork trunk");
      prompt_logits = advance(*runtime, trunk, prompt, "prompt");
      kept = take(runtime->discard_or_keep(trunk, BranchDecision::Keep), "keep");
    }
    const auto run = [](const std::string& name, const std::function<void()>& body) {
      try {
        body();
      } catch (const std::exception& error) {
        report_exception(name, error);
      }
    };
    run("1 n-way branching",
        [&] { check_branching(*runtime, *kept, prompt, prompt_logits); });
    run("2 generation schedules",
        [&] { check_generation_schedules(*runtime, *kept, prompt); });
    run("3 async and cancellation", [&] { check_async(*runtime, *hooks, *kept); });
    run("4 top-k/top-p/min-p choices",
        [&] { check_filters(*runtime, *kept, prompt_logits); });
    // Check 6 runs before check 5, which releases the kept prompt.
    run("6 repetition penalties",
        [&] { check_penalties(*runtime, *kept, prompt, prompt_logits); });
    run("5 engine_state_bytes", [&] {
      const std::uint64_t live = runtime->memory_stats().engine_state_bytes;
      kept.reset();
      const std::uint64_t after = runtime->memory_stats().engine_state_bytes;
      Tally tally;
      tally.check(after == baseline,
                  "engine_state_bytes " + std::to_string(after) +
                      " after release, baseline " + std::to_string(baseline));
      report("5 engine_state_bytes", tally,
             "baseline " + std::to_string(baseline) + ", with the kept prompt " +
                 std::to_string(live) + ", after release " + std::to_string(after));
    });
    runtime.reset();
    std::cout << "REPORT-ONLY peak resident memory after the contract checks: "
              << std::fixed << std::setprecision(1) << peak_resident_mib()
              << " MiB" << std::defaultfloat << std::setprecision(6) << '\n';

    // Measurements only: an error here is printed but is not a check failure.
    const auto measure = [](const std::string& name,
                            const std::function<void()>& body) {
      try {
        body();
      } catch (const std::exception& error) {
        std::cout << "REPORT-ONLY " << name << ": not measured: " << error.what()
                  << '\n';
      }
    };
    measure("chunked advance", [&] { report_chunking(prompt); });
    measure("threads", [&] { report_threads(prompt, continuation); });
    measure("timing", [&] { report_timings(prompt, continuation); });
    std::cout << "REPORT-ONLY peak resident memory at the end (includes the raw "
                 "llama.cpp context): "
              << std::fixed << std::setprecision(1) << peak_resident_mib()
              << " MiB" << std::defaultfloat << std::setprecision(6) << '\n';
    status = g_failures == 0 ? 0 : 1;
    std::cout << (status == 0 ? "RESULT: all contract checks passed\n"
                              : "RESULT: " + std::to_string(g_failures) +
                                    " contract check(s) failed\n");
  } catch (const std::exception& error) {
    std::cerr << "branchforge_llama_cpp_validate: " << error.what() << '\n';
    status = 1;
  }
  llama_model_free(g_model);
  return status;
}
