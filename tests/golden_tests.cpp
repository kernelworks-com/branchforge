// Golden pins of the reference model's observable behaviour as released in
// 0.3.0. A fixed script of root, fork, advance, KEEP, DISCARD, injected
// failures and asynchronous advances runs in both storage modes and two page
// sizes. Every StateView, every logit vector and every MemoryStats value it
// produces is folded into 64-bit FNV-1a digests that must equal the
// hard-coded constants below on every compiler and architecture.
//
// The constants are never regenerated per platform. A mismatch means the
// reference model, the storage accounting or the commit path changed
// behaviour. Run with --print to show the computed digests.

#include "branchforge/branchforge.hpp"
#include "test_support.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using branchforge::AdvanceResult;
using branchforge::Branch;
using branchforge::BranchDecision;
using branchforge::Config;
using branchforge::ErrorCode;
using branchforge::MemoryStats;
using branchforge::Operation;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::TestHooks;
using branchforge::TokenId;
using branchforge_test::require;
using branchforge_test::require_error;
using branchforge_test::take;

using Tokens = std::vector<TokenId>;

// 64-bit FNV-1a over the little-endian bytes of each value, so the digest
// does not depend on the host byte order.
class Digest {
 public:
  void add(std::uint64_t value) noexcept {
    for (int byte = 0; byte < 8; ++byte) {
      hash_ ^= (value >> (8 * byte)) & 0xffU;
      hash_ *= 0x100000001b3ULL;
    }
  }

  [[nodiscard]] std::uint64_t value() const noexcept { return hash_; }

 private:
  std::uint64_t hash_ = 0xcbf29ce484222325ULL;
};

std::uint32_t float_bits(float value) noexcept {
  std::uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// Separate digests show which kind of observable output changed. Views and
// logits do not depend on the storage mode or page size, so those two digests
// are the same in every case; the storage figures differ.
struct Digests {
  Digest views;
  Digest logits;
  Digest stats;
  // Sliding-window outputs: window_state and the window storage figures.
  Digest window;
};

void add_view(Digests& digests, const StateView& view) {
  Digest& d = digests.views;
  d.add(view.position);
  d.add(view.attention_tokens.size());
  for (const TokenId token : view.attention_tokens) {
    d.add(token);
  }
  d.add(view.recurrent_state.size());
  for (const std::int64_t value : view.recurrent_state) {
    d.add(static_cast<std::uint64_t>(value));
  }
  d.add(view.rng_state);
  digests.window.add(view.window_state.size());
  for (const std::int64_t value : view.window_state) {
    digests.window.add(static_cast<std::uint64_t>(value));
  }
}

void add_result(Digests& digests, const AdvanceResult& result) {
  Digest& d = digests.logits;
  d.add(result.position);
  d.add(result.logits.size());
  for (const float logit : result.logits) {
    d.add(float_bits(logit));
  }
}

void add_stats(Digests& digests, const MemoryStats& stats) {
  Digest& d = digests.stats;
  d.add(stats.live_attention_pages);
  d.add(stats.live_attention_bytes);
  d.add(stats.live_recurrent_buffers);
  d.add(stats.live_recurrent_bytes);
  d.add(stats.shared_bytes);
  d.add(stats.fork_copied_bytes);
  d.add(stats.keep_copied_bytes);
  d.add(stats.mutation_copied_bytes);
  d.add(stats.allocations);
  d.add(stats.frees);
  d.add(stats.engine_state_bytes);
  digests.window.add(stats.live_window_buffers);
  digests.window.add(stats.live_window_bytes);
}

// Token IDs built from integers only.
Tokens tokens(std::size_t count, std::uint32_t salt) {
  Tokens result(count);
  for (std::size_t index = 0; index < count; ++index) {
    result[index] =
        static_cast<TokenId>((index * 7U + salt * 13U + 3U) % 32U);
  }
  return result;
}

struct Script {
  explicit Script(Config config)
      : runtime(take(Runtime::create(std::move(config)), "create runtime")) {}

  void record(const Branch& branch) {
    add_view(digests, take(runtime.inspect(branch), "inspect branch"));
    add_stats(digests, runtime.memory_stats());
  }

  void record(const Snapshot& snapshot) {
    add_view(digests, take(runtime.inspect(snapshot), "inspect snapshot"));
    add_stats(digests, runtime.memory_stats());
  }

  void advance(Branch& branch, const Tokens& ids, const std::string& context) {
    add_result(digests, take(runtime.advance(branch, ids), context));
    record(branch);
  }

  Snapshot keep(Branch& branch, const std::string& context) {
    auto kept = take(runtime.discard_or_keep(branch, BranchDecision::Keep),
                     context);
    require(kept.has_value(), context + ": KEEP returned no snapshot");
    record(*kept);
    return std::move(*kept);
  }

  void discard(Branch& branch, const std::string& context) {
    take(runtime.discard_or_keep(branch, BranchDecision::Discard), context);
    add_stats(digests, runtime.memory_stats());
  }

  Branch fork(const Snapshot& snapshot, const std::string& context) {
    Branch branch = take(runtime.fork(snapshot), context);
    record(branch);
    return branch;
  }

  Runtime runtime;
  Digests digests;
};

// Config::window_tokens for run_script; 0 for the 0.3.0 pins.
std::size_t script_window_tokens = 0;

Digests run_script(StorageMode mode, std::size_t page_tokens) {
  auto hooks = std::make_shared<TestHooks>();
  Config config;
  config.storage_mode = mode;
  config.test_hooks = hooks;
  if (page_tokens != 0) {
    config.attention_page_tokens = page_tokens;
  }
  config.window_tokens = script_window_tokens;
  Script s(config);

  Snapshot root = take(s.runtime.root_snapshot(), "root snapshot");
  s.record(root);

  // Root logits, then a prefix long enough to cross page boundaries for both
  // page sizes, advanced in calls that start mid-page.
  Branch trunk = s.fork(root, "fork trunk");
  s.advance(trunk, {}, "trunk zero-token advance");
  s.advance(trunk, tokens(5, 1), "trunk advance 5");
  s.advance(trunk, tokens(14, 2), "trunk advance 14");
  s.advance(trunk, tokens(1, 3), "trunk advance 1");
  Snapshot prefix = s.keep(trunk, "keep trunk");

  // Siblings of a snapshot whose tail page is partially filled.
  Branch left = s.fork(prefix, "fork left");
  Branch right = s.fork(prefix, "fork right");
  s.advance(left, tokens(1, 4), "left advance 1");
  s.advance(left, tokens(3, 5), "left advance 3");
  s.advance(right, tokens(19, 6), "right advance 19");
  s.advance(right, {}, "right zero-token advance");

  // A failure injected after two applied tokens leaves the branch unchanged.
  hooks->fail_next_advance_after_tokens(2);
  require_error(s.runtime.advance(left, tokens(4, 7)),
                ErrorCode::ResourceExhausted, "left injected failure");
  s.record(left);
  s.advance(left, tokens(4, 7), "left retry");

  s.discard(left, "discard left");
  Snapshot right_kept = s.keep(right, "keep right");

  // Re-fork the prefix after one of its children was discarded.
  Branch again = s.fork(prefix, "re-fork prefix");
  s.advance(again, tokens(2, 8), "re-fork advance 2");

  // A failed KEEP leaves the branch usable.
  hooks->fail_next_keep();
  require_error(s.runtime.discard_or_keep(again, BranchDecision::Keep),
                ErrorCode::ResourceExhausted, "injected KEEP failure");
  s.record(again);
  s.advance(again, tokens(17, 9), "re-fork advance 17");

  // Asynchronous advances: one cancelled after two staged tokens, one that
  // completes.
  Branch deep = s.fork(right_kept, "fork deep");
  hooks->pause_next_async_after_tokens(2);
  Operation cancelled =
      take(s.runtime.advance_async(deep, tokens(6, 10)), "async cancel");
  hooks->wait_until_async_paused();
  cancelled.cancel();
  require_error(cancelled.wait(), ErrorCode::Cancelled, "async cancelled");
  s.record(deep);
  Operation completed =
      take(s.runtime.advance_async(deep, tokens(6, 10)), "async advance");
  add_result(s.digests, take(completed.wait(), "async wait"));
  s.record(deep);

  Snapshot deep_kept = s.keep(deep, "keep deep");
  Branch tip = s.fork(deep_kept, "fork tip");
  s.advance(tip, tokens(33, 11), "tip advance 33");
  s.discard(again, "discard again");
  s.discard(tip, "discard tip");

  // Release everything; the final stats pin the cumulative counters.
  root.reset();
  prefix.reset();
  right_kept.reset();
  deep_kept.reset();
  add_stats(s.digests, s.runtime.memory_stats());
  return s.digests;
}

struct Expected {
  const char* name;
  StorageMode mode;
  std::size_t page_tokens;  // 0 keeps the default
  std::uint64_t views;
  std::uint64_t logits;
  std::uint64_t stats;
};

constexpr std::array<Expected, 4> kExpected{{
    {"shared/default", StorageMode::Shared, 0, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0xe78dd8f85ebe03f3ULL},
    {"eager/default", StorageMode::EagerCopy, 0, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0x7f76225b50e5cedcULL},
    {"shared/page3", StorageMode::Shared, 3, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0x228000b90a9774d8ULL},
    {"eager/page3", StorageMode::EagerCopy, 3, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0x36441f32f61296b0ULL},
}};

// The same script with a sliding window. W = 3 with four-token pages makes
// window wraps and page boundaries interleave. The W = 0 rows pin the window
// digest of the 0.3.0 script: an empty window_state everywhere and no window
// storage. Views, logits and stats of the W = 0 rows equal the 0.3.0 pins.
struct WindowExpected {
  const char* name;
  StorageMode mode;
  std::size_t page_tokens;
  std::size_t window_tokens;
  std::uint64_t views;
  std::uint64_t logits;
  std::uint64_t stats;
  std::uint64_t window;
};

constexpr std::array<WindowExpected, 4> kWindowExpected{{
    {"shared/default/w0", StorageMode::Shared, 0, 0, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0xe78dd8f85ebe03f3ULL, 0x1bb112837a4c48e5ULL},
    {"eager/default/w0", StorageMode::EagerCopy, 0, 0, 0x2cd4dc35634e1e0bULL,
     0xc6f3d0979d9dafc0ULL, 0x7f76225b50e5cedcULL, 0x1bb112837a4c48e5ULL},
    {"shared/page4/w3", StorageMode::Shared, 4, 3, 0xeb0caede4752db2aULL,
     0x2ef585724907a1ceULL, 0xcb38d3ae14fc872dULL, 0xaa6bfa2a73433daaULL},
    {"eager/page4/w3", StorageMode::EagerCopy, 4, 3, 0xeb0caede4752db2aULL,
     0x2ef585724907a1ceULL, 0x02309b4a0a92592bULL, 0xe0889786589a5305ULL},
}};

std::string hex(std::uint64_t value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "0x%016llxULL",
                static_cast<unsigned long long>(value));
  return buffer;
}

}  // namespace

int main(int argc, char** argv) {
  const bool print = argc > 1 && std::string_view(argv[1]) == "--print";
  int failures = 0;
  for (const Expected& expected : kExpected) {
    try {
      const Digests actual = run_script(expected.mode, expected.page_tokens);
      const std::uint64_t views = actual.views.value();
      const std::uint64_t logits = actual.logits.value();
      const std::uint64_t stats = actual.stats.value();
      if (print) {
        std::cout << expected.name << ": " << hex(views) << ", "
                  << hex(logits) << ", " << hex(stats) << '\n';
        continue;
      }
      const auto check = [&](const char* what, std::uint64_t got,
                             std::uint64_t want) {
        if (got != want) {
          std::cerr << "FAIL " << expected.name << " " << what << ": got "
                    << hex(got) << ", expected " << hex(want) << '\n';
          ++failures;
        }
      };
      check("views", views, expected.views);
      check("logits", logits, expected.logits);
      check("stats", stats, expected.stats);
    } catch (const std::exception& exception) {
      std::cerr << "FAIL " << expected.name << ": " << exception.what()
                << '\n';
      ++failures;
    }
  }
  for (const WindowExpected& expected : kWindowExpected) {
    try {
      script_window_tokens = expected.window_tokens;
      const Digests actual = run_script(expected.mode, expected.page_tokens);
      script_window_tokens = 0;
      const std::uint64_t got[4] = {actual.views.value(), actual.logits.value(),
                                    actual.stats.value(),
                                    actual.window.value()};
      const std::uint64_t want[4] = {expected.views, expected.logits,
                                     expected.stats, expected.window};
      const char* what[4] = {"views", "logits", "stats", "window"};
      if (print) {
        std::cout << expected.name << ": " << hex(got[0]) << ", "
                  << hex(got[1]) << ", " << hex(got[2]) << ", "
                  << hex(got[3]) << '\n';
        continue;
      }
      for (int index = 0; index < 4; ++index) {
        if (got[index] != want[index]) {
          std::cerr << "FAIL " << expected.name << " " << what[index]
                    << ": got " << hex(got[index]) << ", expected "
                    << hex(want[index]) << '\n';
          ++failures;
        }
      }
    } catch (const std::exception& exception) {
      script_window_tokens = 0;
      std::cerr << "FAIL " << expected.name << ": " << exception.what()
                << '\n';
      ++failures;
    }
  }
  if (failures != 0) {
    return 1;
  }
  if (!print) {
    std::cout << "golden digests match\n";
  }
  return 0;
}
