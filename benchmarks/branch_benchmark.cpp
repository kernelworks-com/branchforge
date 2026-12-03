// CPU benchmark of the reference runtime's storage and lifecycle cost.
//
// The same branching workload runs in StorageMode::EagerCopy and
// StorageMode::Shared: build a prefix snapshot of P tokens, fork N siblings,
// advance each sibling by T tokens one token at a time, KEEP the first half,
// DISCARD the second half, then release every snapshot. A second, smaller
// grid runs the same workload with the reference model's sliding window on
// (Config::window_tokens) next to the same cases with it off. The backend is
// the deterministic toy model, so the numbers describe the runtime's
// bookkeeping and copying, not the cost of any real model. See
// docs/BENCHMARKS.md.

#include "branchforge/branchforge.hpp"
#include "branchforge/version.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifndef BRANCHFORGE_BENCHMARK_BUILD_TYPE
#define BRANCHFORGE_BENCHMARK_BUILD_TYPE "unknown"
#endif

namespace {

using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::Config;
using branchforge::MemoryStats;
using branchforge::Runtime;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::TokenId;
using branchforge_test::same_view;
using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kVocabulary = 32;

struct Case {
  std::size_t prefix = 0;
  std::size_t siblings = 0;
  std::size_t tokens = 0;
  std::size_t page_tokens = 0;
  std::size_t recurrent_width = 0;
  // Config::window_tokens; 0 turns the sliding window off.
  std::size_t window = 0;
};

// One measured run of the workload in one storage mode. Times are in
// nanoseconds; per-operation figures are the phase time divided by the number
// of operations in that phase.
struct Sample {
  double prefix_ns = 0;
  double fork_ns = 0;
  double first_advance_ns = 0;
  double steady_ns_per_token = std::numeric_limits<double>::quiet_NaN();
  double keep_ns = 0;
  double discard_ns = 0;
  double release_ns = 0;
  double total_ns = 0;
  std::uint64_t peak_live_bytes = 0;
  std::uint64_t fork_copied = 0;
  std::uint64_t keep_copied = 0;
  std::uint64_t mutation_copied = 0;
  // live_window_bytes after step 2 (every sibling forked, none advanced) and
  // after every sibling's first advance.
  std::uint64_t window_after_fork = 0;
  std::uint64_t window_after_first = 0;
};

// Final state of the siblings used for the cross-mode equality check.
struct Observed {
  StateView kept_view;
  std::vector<float> kept_logits;
  StateView discarded_view;
  std::vector<float> discarded_logits;
};

[[noreturn]] void fail(const std::string& message) {
  std::cout.flush();
  std::cerr << "branchforge_benchmark: " << message << '\n';
  std::exit(1);
}

template <typename T>
T expect(branchforge::Result<T> result, const char* what) {
  if (!result) {
    fail(std::string(what) + " failed: " +
         branchforge::to_string(result.error().code) + ": " +
         result.error().message);
  }
  return std::move(result).value();
}

const char* mode_name(StorageMode mode) {
  return mode == StorageMode::EagerCopy ? "eager" : "shared";
}

std::string describe(const Case& c) {
  std::ostringstream out;
  out << "P=" << c.prefix << " N=" << c.siblings << " T=" << c.tokens
      << " page=" << c.page_tokens << " width=" << c.recurrent_width
      << " window=" << c.window;
  return out.str();
}

TokenId prefix_token(std::size_t index) {
  return static_cast<TokenId>((index * 5 + 3) % kVocabulary);
}

TokenId sibling_token(std::size_t sibling, std::size_t step) {
  return static_cast<TokenId>((sibling * 7 + step * 11 + 1) % kVocabulary);
}

double elapsed_ns(Clock::time_point start, Clock::time_point end) {
  return static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
}

std::uint64_t live_bytes(const Runtime& runtime) {
  const MemoryStats stats = runtime.memory_stats();
  return stats.live_attention_bytes + stats.live_recurrent_bytes;
}

Sample run_once(const Case& c, StorageMode mode, Observed& observed) {
  Config config;
  config.vocabulary_size = kVocabulary;
  config.recurrent_width = c.recurrent_width;
  config.attention_page_tokens = c.page_tokens;
  config.window_tokens = c.window;
  config.storage_mode = mode;
  Runtime runtime = expect(Runtime::create(config), "Runtime::create");

  std::vector<TokenId> prefix_tokens(c.prefix);
  for (std::size_t i = 0; i < c.prefix; ++i) {
    prefix_tokens[i] = prefix_token(i);
  }
  std::vector<Branch> branches(c.siblings);
  std::vector<Snapshot> kept;
  kept.reserve(c.siblings);
  const std::size_t keep_count = c.siblings / 2;
  const std::size_t first = 0;
  const std::size_t last = c.siblings - 1;
  Sample sample;
  double total = 0;
  // Returns the time since `start` and adds it to the workload total.
  const auto phase_ns = [&total](Clock::time_point start) {
    const double ns = elapsed_ns(start, Clock::now());
    total += ns;
    return ns;
  };

  // Phase timings exclude the memory_stats() and inspect() calls made
  // between phases.
  auto start = Clock::now();
  Snapshot prefix;
  {
    Snapshot root = expect(runtime.root_snapshot(), "root_snapshot");
    Branch builder = expect(runtime.fork(root), "fork(root)");
    (void)expect(runtime.advance(builder, prefix_tokens), "advance(prefix)");
    auto snapshot = expect(runtime.discard_or_keep(builder, BranchDecision::Keep),
                           "keep(prefix)");
    prefix = std::move(*snapshot);
  }
  sample.prefix_ns = phase_ns(start);
  const MemoryStats base = runtime.memory_stats();
  std::uint64_t peak = base.live_attention_bytes + base.live_recurrent_bytes;

  start = Clock::now();
  for (std::size_t i = 0; i < c.siblings; ++i) {
    branches[i] = expect(runtime.fork(prefix), "fork");
  }
  sample.fork_ns = phase_ns(start) / static_cast<double>(c.siblings);
  peak = std::max(peak, live_bytes(runtime));
  sample.window_after_fork = runtime.memory_stats().live_window_bytes;

  start = Clock::now();
  for (std::size_t i = 0; i < c.siblings; ++i) {
    const TokenId token = sibling_token(i, 0);
    auto result = expect(runtime.advance(branches[i], std::span(&token, 1)),
                         "first advance");
    if (i == first) {
      observed.kept_logits = std::move(result.logits);
    } else if (i == last) {
      observed.discarded_logits = std::move(result.logits);
    }
  }
  sample.first_advance_ns = phase_ns(start) / static_cast<double>(c.siblings);
  peak = std::max(peak, live_bytes(runtime));
  sample.window_after_first = runtime.memory_stats().live_window_bytes;

  if (c.tokens > 1) {
    start = Clock::now();
    for (std::size_t step = 1; step < c.tokens; ++step) {
      for (std::size_t i = 0; i < c.siblings; ++i) {
        const TokenId token = sibling_token(i, step);
        auto result = expect(runtime.advance(branches[i], std::span(&token, 1)),
                             "advance");
        if (step + 1 == c.tokens) {
          if (i == first) {
            observed.kept_logits = std::move(result.logits);
          } else if (i == last) {
            observed.discarded_logits = std::move(result.logits);
          }
        }
      }
    }
    sample.steady_ns_per_token =
        phase_ns(start) /
        static_cast<double>(c.siblings * (c.tokens - 1));
    peak = std::max(peak, live_bytes(runtime));
  }
  observed.kept_view = expect(runtime.inspect(branches[first]), "inspect");
  observed.discarded_view = expect(runtime.inspect(branches[last]), "inspect");

  start = Clock::now();
  for (std::size_t i = 0; i < keep_count; ++i) {
    auto snapshot = expect(
        runtime.discard_or_keep(branches[i], BranchDecision::Keep), "keep");
    kept.push_back(std::move(*snapshot));
  }
  sample.keep_ns = keep_count == 0
                       ? 0.0
                       : phase_ns(start) / static_cast<double>(keep_count);
  if (keep_count != 0 &&
      !same_view(expect(runtime.inspect(kept.front()), "inspect(kept)"),
                 observed.kept_view)) {
    fail("kept snapshot differs from its branch for " + describe(c));
  }

  // DISCARD clears the branch's storage inside the call: in this synchronous
  // runtime the logical discard and the physical free happen together.
  start = Clock::now();
  for (std::size_t i = keep_count; i < c.siblings; ++i) {
    (void)expect(runtime.discard_or_keep(branches[i], BranchDecision::Discard),
                 "discard");
  }
  sample.discard_ns =
      phase_ns(start) / static_cast<double>(c.siblings - keep_count);

  start = Clock::now();
  kept.clear();
  prefix.reset();
  branches.clear();
  sample.release_ns = phase_ns(start);

  const MemoryStats after = runtime.memory_stats();
  if (after.live_attention_pages != 0 || after.live_recurrent_buffers != 0 ||
      after.live_window_buffers != 0 || after.live_window_bytes != 0) {
    fail("state still live after releasing everything for " + describe(c));
  }
  // One ring of W entries per distinct state. After the prefix is built only
  // the prefix snapshot holds one. Shared fork shares it and each sibling's
  // first advance copies it; EagerCopy fork copies it for every sibling.
  const std::uint64_t ring =
      static_cast<std::uint64_t>(c.window) * sizeof(std::int64_t);
  const std::uint64_t states = c.siblings + 1U;
  if (sample.window_after_fork !=
          (mode == StorageMode::Shared ? ring : states * ring) ||
      sample.window_after_first != states * ring) {
    fail("live window bytes differ from one ring per distinct state for " +
         describe(c));
  }
  sample.total_ns = total;
  sample.peak_live_bytes = peak;
  sample.fork_copied = after.fork_copied_bytes - base.fork_copied_bytes;
  sample.keep_copied = after.keep_copied_bytes - base.keep_copied_bytes;
  sample.mutation_copied = after.mutation_copied_bytes - base.mutation_copied_bytes;
  return sample;
}

void check_same(const Observed& reference, const Observed& got, const Case& c,
                StorageMode mode) {
  if (!same_view(reference.kept_view, got.kept_view) ||
      reference.kept_logits != got.kept_logits ||
      !same_view(reference.discarded_view, got.discarded_view) ||
      reference.discarded_logits != got.discarded_logits) {
    fail(std::string("final state or logits differ between storage modes (") +
         mode_name(mode) + " run) for " + describe(c));
  }
}

struct Summary {
  double median = 0;
  double p10 = 0;
  double p90 = 0;
  double min = 0;
  double max = 0;
};

// Percentiles use linear interpolation between sorted samples.
Summary summarize(std::vector<double> values) {
  Summary s;
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](double v) { return std::isnan(v); }),
               values.end());
  if (values.empty()) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, nan, nan, nan};
  }
  std::sort(values.begin(), values.end());
  const auto at = [&](double q) {
    const double pos = q * static_cast<double>(values.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    return values[lo] + (values[hi] - values[lo]) * (pos - static_cast<double>(lo));
  };
  s.median = at(0.5);
  s.p10 = at(0.1);
  s.p90 = at(0.9);
  s.min = values.front();
  s.max = values.back();
  return s;
}

struct Metric {
  const char* name;
  const char* unit;
  double scale;  // divisor applied to nanoseconds
  double Sample::*field;
};

constexpr Metric kMetrics[] = {
    {"fork", "us/op", 1e3, &Sample::fork_ns},
    {"first_advance", "us/op", 1e3, &Sample::first_advance_ns},
    {"steady_advance", "us/token", 1e3, &Sample::steady_ns_per_token},
    {"keep", "us/op", 1e3, &Sample::keep_ns},
    {"discard", "us/op", 1e3, &Sample::discard_ns},
    {"release", "us", 1e3, &Sample::release_ns},
    {"prefix_build", "ms", 1e6, &Sample::prefix_ns},
    {"total", "ms", 1e6, &Sample::total_ns},
};

struct Row {
  Case c;
  StorageMode mode;
  std::vector<Summary> metrics;  // in kMetrics order, already scaled
  Sample bytes;                  // deterministic byte counts
};

Row make_row(const Case& c, StorageMode mode, const std::vector<Sample>& samples) {
  Row row{c, mode, {}, samples.front()};
  for (const Metric& metric : kMetrics) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const Sample& sample : samples) {
      values.push_back((sample.*metric.field) / metric.scale);
    }
    row.metrics.push_back(summarize(std::move(values)));
  }
  for (const Sample& sample : samples) {
    if (sample.peak_live_bytes != row.bytes.peak_live_bytes ||
        sample.fork_copied != row.bytes.fork_copied ||
        sample.keep_copied != row.bytes.keep_copied ||
        sample.mutation_copied != row.bytes.mutation_copied ||
        sample.window_after_fork != row.bytes.window_after_fork ||
        sample.window_after_first != row.bytes.window_after_first) {
      fail("byte counts changed between repetitions for " + describe(c));
    }
  }
  return row;
}

std::string fixed(double value, int precision) {
  if (std::isnan(value)) {
    return "n/a";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(precision) << value;
  return out.str();
}

// Three significant digits, at most six decimals.
int precision_for(double value) {
  const double magnitude = std::fabs(value);
  if (magnitude == 0 || !std::isfinite(magnitude)) {
    return 0;
  }
  const int digits = 2 - static_cast<int>(std::floor(std::log10(magnitude)));
  return std::clamp(digits, 0, 6);
}

std::string cell(const Summary& s) {
  if (std::isnan(s.median)) {
    return "n/a";
  }
  const int p = precision_for(s.median);
  return fixed(s.median, p) + " [" + fixed(s.p10, p) + "-" + fixed(s.p90, p) + "]";
}

void print_header(std::ostream& out, std::size_t main_cases,
                  std::size_t window_cases, int reps, bool quick) {
  out << "branchforge_benchmark " << BRANCHFORGE_VERSION_STRING << '\n';
#if defined(__clang__)
  out << "compiler: clang " << __clang_version__ << '\n';
#elif defined(__GNUC__)
  out << "compiler: gcc " << __VERSION__ << '\n';
#elif defined(_MSC_VER)
  out << "compiler: msvc " << _MSC_VER << '\n';
#else
  out << "compiler: unknown\n";
#endif
  out << "build type: " << BRANCHFORGE_BENCHMARK_BUILD_TYPE;
  bool optimized = false;
#if defined(__OPTIMIZE__)
  optimized = true;
#endif
  bool assertions = true;
#if defined(NDEBUG)
  assertions = false;
#endif
  bool sanitized = false;
#if defined(__SANITIZE_ADDRESS__)
  sanitized = true;
#endif
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
  sanitized = true;
#endif
#endif
  out << " (optimized=" << (optimized ? "yes" : "no")
            << ", NDEBUG=" << (assertions ? "no" : "yes")
            << ", sanitizers=" << (sanitized ? "yes" : "no") << ")\n";
  if (!optimized || assertions || sanitized) {
    out << "WARNING: this is not an optimized Release build without "
                 "sanitizers; timings are not representative.\n";
  }
  const char* const mode = quick ? "quick (smoke test)" : "full";
  if (main_cases != 0) {
    out << "mode: " << mode << ", " << main_cases
              << " cases, 1 warmup run per mode per case, " << reps
              << " measured repetitions per mode, modes interleaved\n";
  } else {
    out << "mode: " << mode << ", window cases only\n";
  }
  if (window_cases != 0) {
    out << "window cases: " << window_cases
              << ", same workload with window_tokens W set, 1 warmup run per "
                 "mode per case, "
              << reps << " measured repetitions per mode, modes interleaved\n";
  }
  out << "model: deterministic toy backend, vocabulary " << kVocabulary
            << "; single thread; std::chrono::steady_clock\n";
  out << "workload: prefix of P tokens -> fork N siblings -> advance each "
               "by T tokens, one token per call -> KEEP first N/2, DISCARD the "
               "rest -> release all\n";
  out << "cells: median [p10-p90] over repetitions; per-op values are "
               "phase time / operations in the phase\n";
  out << "discard: logical discard and physical free happen in the same "
               "synchronous call, so one number covers both\n";
  out << "bytes: live = attention pages + recurrent buffers at phase "
               "boundaries; copied = memory_stats() deltas after the prefix "
               "is built\n";
  if (window_cases != 0) {
    out << "window bytes: live_window_bytes after all N forks and after "
                 "all N first advances; copied counters include window rings\n";
  }
  out << '\n';
}

void print_table(const std::vector<Row>& rows) {
  std::cout << "Latency (median [p10-p90])\n";
  std::printf("%-6s %-3s %-3s %-4s %-5s %-6s | "
              "%-25s %-25s %-25s %-25s %-25s %-25s %-25s %-25s | %s\n",
              "P", "N", "T", "page", "width", "mode", "fork us/op",
              "first_adv us/op", "steady_adv us/token", "keep us/op",
              "discard us/op", "release us", "prefix_build ms", "total ms",
              "total S/E");
  double eager_total = std::numeric_limits<double>::quiet_NaN();
  for (const Row& row : rows) {
    std::string ratio = "";
    if (row.mode == StorageMode::EagerCopy) {
      eager_total = row.metrics[7].median;
    } else {
      ratio = fixed(row.metrics[7].median / eager_total, 2);
    }
    std::printf("%-6zu %-3zu %-3zu %-4zu %-5zu %-6s | "
                "%-25s %-25s %-25s %-25s %-25s %-25s %-25s %-25s | %s\n",
                row.c.prefix, row.c.siblings, row.c.tokens, row.c.page_tokens,
                row.c.recurrent_width, mode_name(row.mode),
                cell(row.metrics[0]).c_str(), cell(row.metrics[1]).c_str(),
                cell(row.metrics[2]).c_str(), cell(row.metrics[3]).c_str(),
                cell(row.metrics[4]).c_str(), cell(row.metrics[5]).c_str(),
                cell(row.metrics[6]).c_str(), cell(row.metrics[7]).c_str(),
                ratio.c_str());
  }
  std::cout << "\nBytes (identical in every repetition)\n";
  std::printf("%-6s %-3s %-3s %-4s %-5s %-6s | %12s %12s %12s %12s\n", "P", "N",
              "T", "page", "width", "mode", "peak_live", "fork_copied",
              "keep_copied", "mut_copied");
  for (const Row& row : rows) {
    std::printf("%-6zu %-3zu %-3zu %-4zu %-5zu %-6s | "
                "%12llu %12llu %12llu %12llu\n",
                row.c.prefix, row.c.siblings, row.c.tokens, row.c.page_tokens,
                row.c.recurrent_width, mode_name(row.mode),
                static_cast<unsigned long long>(row.bytes.peak_live_bytes),
                static_cast<unsigned long long>(row.bytes.fork_copied),
                static_cast<unsigned long long>(row.bytes.keep_copied),
                static_cast<unsigned long long>(row.bytes.mutation_copied));
  }
  std::cout.flush();
}

// Steady advance median of `row` divided by that of the row with the window
// off and every other parameter and the mode equal; empty for a row with the
// window off or when there is no such row.
std::string steady_vs_off(const std::vector<Row>& rows, const Row& row) {
  if (row.c.window == 0) {
    return "";
  }
  for (const Row& off : rows) {
    if (off.c.window == 0 && off.mode == row.mode &&
        off.c.prefix == row.c.prefix && off.c.siblings == row.c.siblings &&
        off.c.tokens == row.c.tokens && off.c.page_tokens == row.c.page_tokens &&
        off.c.recurrent_width == row.c.recurrent_width) {
      return fixed(row.metrics[2].median / off.metrics[2].median, 2);
    }
  }
  return "";
}

// Window cases: the latency table gains the window size W and the steady
// advance ratio against the same case with the window off; the byte table
// gains live window bytes after the forks and after the first advances.
void print_window_tables(const std::vector<Row>& rows) {
  std::cout << "\nWindow latency (median [p10-p90])\n";
  std::printf("%-6s %-3s %-3s %-4s %-5s %-6s %-6s | "
              "%-25s %-25s %-25s %-25s %-25s %-25s %-25s %-25s | %-9s %s\n",
              "P", "N", "T", "page", "width", "window", "mode", "fork us/op",
              "first_adv us/op", "steady_adv us/token", "keep us/op",
              "discard us/op", "release us", "prefix_build ms", "total ms",
              "total S/E", "steady W/off");
  double eager_total = std::numeric_limits<double>::quiet_NaN();
  for (const Row& row : rows) {
    std::string ratio = "";
    if (row.mode == StorageMode::EagerCopy) {
      eager_total = row.metrics[7].median;
    } else {
      ratio = fixed(row.metrics[7].median / eager_total, 2);
    }
    std::printf("%-6zu %-3zu %-3zu %-4zu %-5zu %-6zu %-6s | "
                "%-25s %-25s %-25s %-25s %-25s %-25s %-25s %-25s | %-9s %s\n",
                row.c.prefix, row.c.siblings, row.c.tokens, row.c.page_tokens,
                row.c.recurrent_width, row.c.window, mode_name(row.mode),
                cell(row.metrics[0]).c_str(), cell(row.metrics[1]).c_str(),
                cell(row.metrics[2]).c_str(), cell(row.metrics[3]).c_str(),
                cell(row.metrics[4]).c_str(), cell(row.metrics[5]).c_str(),
                cell(row.metrics[6]).c_str(), cell(row.metrics[7]).c_str(),
                ratio.c_str(), steady_vs_off(rows, row).c_str());
  }
  std::cout << "\nWindow bytes (identical in every repetition)\n";
  std::printf("%-6s %-3s %-3s %-4s %-5s %-6s %-6s | %12s %12s %12s %12s %12s "
              "%12s\n",
              "P", "N", "T", "page", "width", "window", "mode", "peak_live",
              "win_fork", "win_first", "fork_copied", "keep_copied",
              "mut_copied");
  for (const Row& row : rows) {
    std::printf("%-6zu %-3zu %-3zu %-4zu %-5zu %-6zu %-6s | "
                "%12llu %12llu %12llu %12llu %12llu %12llu\n",
                row.c.prefix, row.c.siblings, row.c.tokens, row.c.page_tokens,
                row.c.recurrent_width, row.c.window, mode_name(row.mode),
                static_cast<unsigned long long>(row.bytes.peak_live_bytes),
                static_cast<unsigned long long>(row.bytes.window_after_fork),
                static_cast<unsigned long long>(row.bytes.window_after_first),
                static_cast<unsigned long long>(row.bytes.fork_copied),
                static_cast<unsigned long long>(row.bytes.keep_copied),
                static_cast<unsigned long long>(row.bytes.mutation_copied));
  }
  std::cout.flush();
}

// The window tables in the Markdown form used by docs/BENCHMARKS.md, one
// latency and one byte table per (recurrent_width, attention_page_tokens).
void write_window_markdown(const std::string& path, const std::string& header,
                           const std::string& check, const std::vector<Row>& rows,
                           int reps) {
  std::ofstream out(path);
  if (!out) {
    fail("cannot open Markdown file " + path);
  }
  out << "Header printed by the run:\n\n```text\n" << header << "...\n"
      << check << "```\n\n";
  out << "All latency cells are median [p10-p90] over " << reps
      << " repetitions.\n";
  std::vector<std::pair<std::size_t, std::size_t>> groups;
  for (const Row& row : rows) {
    const std::pair<std::size_t, std::size_t> group{row.c.recurrent_width,
                                                    row.c.page_tokens};
    if (std::find(groups.begin(), groups.end(), group) == groups.end()) {
      groups.push_back(group);
    }
  }
  for (const auto& [width, page] : groups) {
    out << "\n#### Window rows: recurrent_width " << width
        << ", attention_page_tokens " << page << "\n\n";
    out << "| P | N | T | W | mode | fork µs/op | first advance µs/op | steady "
           "advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | "
           "prefix build ms | total ms | total S/E | steady W/off |\n";
    out << "|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|---:|\n";
    double eager_total = std::numeric_limits<double>::quiet_NaN();
    for (const Row& row : rows) {
      if (row.c.recurrent_width != width || row.c.page_tokens != page) {
        continue;
      }
      std::string ratio = "";
      if (row.mode == StorageMode::EagerCopy) {
        eager_total = row.metrics[7].median;
      } else {
        ratio = fixed(row.metrics[7].median / eager_total, 2);
      }
      out << "| " << row.c.prefix << " | " << row.c.siblings << " | "
          << row.c.tokens << " | " << row.c.window << " | "
          << mode_name(row.mode);
      for (const Summary& s : row.metrics) {
        out << " | " << cell(s);
      }
      out << " | " << ratio << " | " << steady_vs_off(rows, row) << " |\n";
    }
    out << "\n| P | N | T | W | mode | peak live bytes | window bytes after "
           "fork | window bytes after first advance | fork copied | KEEP "
           "copied | mutation copied |\n";
    out << "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|\n";
    for (const Row& row : rows) {
      if (row.c.recurrent_width != width || row.c.page_tokens != page) {
        continue;
      }
      out << "| " << row.c.prefix << " | " << row.c.siblings << " | "
          << row.c.tokens << " | " << row.c.window << " | "
          << mode_name(row.mode) << " | " << row.bytes.peak_live_bytes << " | "
          << row.bytes.window_after_fork << " | "
          << row.bytes.window_after_first << " | " << row.bytes.fork_copied
          << " | " << row.bytes.keep_copied << " | "
          << row.bytes.mutation_copied << " |\n";
    }
  }
  if (!out) {
    fail("failed writing Markdown file " + path);
  }
}

void write_csv(const std::string& path, const std::vector<Row>& rows, int reps) {
  std::ofstream out(path);
  if (!out) {
    fail("cannot open CSV file " + path);
  }
  // Columns after mutation_copied_bytes were added with the window cases;
  // earlier columns keep their positions.
  out << "prefix,siblings,tokens,page_tokens,recurrent_width,mode,reps";
  for (const Metric& metric : kMetrics) {
    for (const char* stat : {"median", "p10", "p90", "min", "max"}) {
      out << ',' << metric.name << '_' << stat << '_' << metric.unit;
    }
  }
  out << ",peak_live_bytes,fork_copied_bytes,keep_copied_bytes,mutation_copied_bytes"
         ",window_tokens,window_bytes_after_fork,window_bytes_after_first_advance\n";
  out.precision(9);
  for (const Row& row : rows) {
    out << row.c.prefix << ',' << row.c.siblings << ',' << row.c.tokens << ','
        << row.c.page_tokens << ',' << row.c.recurrent_width << ','
        << mode_name(row.mode) << ',' << reps;
    for (const Summary& s : row.metrics) {
      for (double v : {s.median, s.p10, s.p90, s.min, s.max}) {
        out << ',';
        if (!std::isnan(v)) {
          out << v;
        }
      }
    }
    out << ',' << row.bytes.peak_live_bytes << ',' << row.bytes.fork_copied << ','
        << row.bytes.keep_copied << ',' << row.bytes.mutation_copied << ','
        << row.c.window << ',' << row.bytes.window_after_fork << ','
        << row.bytes.window_after_first << '\n';
  }
  if (!out) {
    fail("failed writing CSV file " + path);
  }
}

std::vector<Case> full_grid() {
  std::vector<Case> cases;
  for (std::size_t width : {4U, 4096U}) {
    for (std::size_t page : {16U, 256U}) {
      for (std::size_t prefix : {256U, 4096U, 65536U}) {
        for (std::size_t siblings : {4U, 64U}) {
          for (std::size_t tokens : {1U, 64U}) {
            cases.push_back({prefix, siblings, tokens, page, width, 0});
          }
        }
      }
    }
  }
  return cases;
}

std::vector<Case> quick_grid() {
  // Small enough for a sanitizer Debug build. The first case has a partially
  // filled prefix tail page, so Shared mode exercises tail copy-on-write.
  return {{70, 4, 8, 16, 4, 0}, {64, 3, 1, 16, 64, 0}, {32, 2, 3, 4, 8, 0}};
}

// The same workload with the sliding window off and on at one prefix length,
// so that each window size has a window-off row with equal parameters. P is
// 4096 because building a prefix costs the sum of min(p + 1, W) window
// entries over its positions; at W = 65536 the ring is therefore only partly
// filled (4096 + T of 65536 entries).
std::vector<Case> window_grid() {
  std::vector<Case> cases;
  for (std::size_t siblings : {4U, 64U}) {
    for (std::size_t window : {0U, 256U, 4096U, 65536U}) {
      cases.push_back({4096, siblings, 64, 16, 4, window});
    }
  }
  return cases;
}

std::vector<Case> quick_window_grid() {
  // P = 70 > W = 16, so the ring wraps while the prefix is built and again
  // while the siblings advance; W = 64 > P = 32 leaves it partly filled.
  return {{70, 4, 8, 16, 4, 0}, {70, 4, 8, 16, 4, 16}, {32, 2, 3, 4, 8, 64}};
}

void usage(std::ostream& out) {
  out << "usage: branchforge_benchmark [--quick] [--window-only] [--reps N]\n"
         "                             [--csv FILE] [--markdown FILE]\n"
         "  --quick          tiny grids and 3 repetitions (smoke test)\n"
         "  --window-only    run only the sliding-window cases\n"
         "  --reps N         measured repetitions per mode and case (default 15)\n"
         "  --csv FILE       also write per-case summaries as CSV\n"
         "  --markdown FILE  also write the window tables as Markdown\n";
}

// Runs every case: one unmeasured warmup run per mode, then `reps` measured
// runs per mode, and checks every run against the EagerCopy warmup.
std::vector<Row> run_cases(const std::vector<Case>& cases, int reps) {
  std::vector<Row> rows;
  for (const Case& c : cases) {
    Observed reference;
    Observed observed;
    // Warmup: one unmeasured run per mode. The EagerCopy warmup provides the
    // reference that every later run of both modes must reproduce exactly.
    (void)run_once(c, StorageMode::EagerCopy, reference);
    (void)run_once(c, StorageMode::Shared, observed);
    check_same(reference, observed, c, StorageMode::Shared);

    std::vector<Sample> eager;
    std::vector<Sample> shared;
    for (int r = 0; r < reps; ++r) {
      // Alternate the order so slow drift does not favor one mode.
      for (int k = 0; k < 2; ++k) {
        const bool eager_now = (r % 2 == 0) == (k == 0);
        const StorageMode mode =
            eager_now ? StorageMode::EagerCopy : StorageMode::Shared;
        Sample sample = run_once(c, mode, observed);
        check_same(reference, observed, c, mode);
        (eager_now ? eager : shared).push_back(sample);
      }
    }
    rows.push_back(make_row(c, StorageMode::EagerCopy, eager));
    rows.push_back(make_row(c, StorageMode::Shared, shared));
  }
  return rows;
}

}  // namespace

int main(int argc, char** argv) {
  bool quick = false;
  bool window_only = false;
  std::optional<int> reps_option;
  std::string csv_path;
  std::string markdown_path;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--quick") {
      quick = true;
    } else if (arg == "--window-only") {
      window_only = true;
    } else if (arg == "--reps" && i + 1 < argc) {
      char* end = nullptr;
      const long value = std::strtol(argv[++i], &end, 10);
      if (end == argv[i] || *end != '\0' || value < 1 || value > 100000) {
        std::cerr << "--reps needs an integer from 1 to 100000\n";
        return 2;
      }
      reps_option = static_cast<int>(value);
    } else if (arg == "--csv" && i + 1 < argc) {
      csv_path = argv[++i];
    } else if (arg == "--markdown" && i + 1 < argc) {
      markdown_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(std::cout);
      return 0;
    } else {
      usage(std::cerr);
      return 2;
    }
  }
  const int reps = reps_option.value_or(quick ? 3 : 15);
  std::vector<Case> cases;
  if (!window_only) {
    cases = quick ? quick_grid() : full_grid();
  }
  const std::vector<Case> window_cases =
      quick ? quick_window_grid() : window_grid();
  std::ostringstream header;
  print_header(header, cases.size(), window_cases.size(), reps, quick);
  std::cout << header.str();

  const std::vector<Row> rows = run_cases(cases, reps);
  if (!rows.empty()) {
    print_table(rows);
  }
  const std::vector<Row> window_rows = run_cases(window_cases, reps);
  print_window_tables(window_rows);
  if (!rows.empty()) {
    std::cout << "\ncross-mode check: final StateView and logits of one kept "
                 "and one discarded sibling were identical in both modes for "
                 "all "
              << cases.size() << " cases\n";
  }
  std::ostringstream check;
  check << "window check: the same cross-mode check, plus live window bytes "
           "of one ring per distinct state, held for all "
        << window_cases.size() << " window cases\n";
  std::cout << check.str();
  if (!csv_path.empty()) {
    std::vector<Row> all = rows;
    all.insert(all.end(), window_rows.begin(), window_rows.end());
    write_csv(csv_path, all, reps);
    std::cout << "csv: " << csv_path << '\n';
  }
  if (!markdown_path.empty()) {
    std::string header_text = header.str();
    // Drop the blank line that separates the header from the tables.
    while (header_text.size() >= 2 &&
           header_text.compare(header_text.size() - 2, 2, "\n\n") == 0) {
      header_text.pop_back();
    }
    write_window_markdown(markdown_path, header_text, check.str(), window_rows,
                          reps);
    std::cout << "markdown: " << markdown_path << '\n';
  }
  return 0;
}
