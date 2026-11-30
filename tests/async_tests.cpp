// Tests of Runtime::advance_async and Operation on the reference model.
//
// Lifecycle points are reached with the TestHooks pause controls, so every
// check below is deterministic except the race and stress tests, whose
// assertions accept exactly the legal outcomes of every interleaving.
// Expected states come from straight synchronous runs on fresh runtimes: the
// reference model's state after a token history does not depend on how the
// history was split into advance calls.

#include "branchforge/branchforge.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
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
using branchforge::OperationStatus;
using branchforge::Result;
using branchforge::Runtime;
using branchforge::Snapshot;
using branchforge::StateView;
using branchforge::StorageMode;
using branchforge::TestHooks;
using branchforge::TokenId;

using Tokens = std::vector<TokenId>;

StorageMode g_mode = StorageMode::Shared;

Config make_config(std::shared_ptr<TestHooks> hooks = {},
                   std::size_t workers = 1) {
  Config config;
  config.storage_mode = g_mode;
  // Two-token pages make short histories cross page boundaries and share
  // partially filled tail pages.
  config.attention_page_tokens = 2;
  config.test_hooks = std::move(hooks);
  config.async_worker_threads = workers;
  return config;
}

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename T>
T take(Result<T>&& result, const std::string& context) {
  if (!result) {
    throw std::runtime_error(context + ": " +
                             branchforge::to_string(result.error().code) +
                             ": " + result.error().message);
  }
  return std::move(result).value();
}

template <typename T>
void require_error(const Result<T>& result,
                   ErrorCode expected,
                   const std::string& context) {
  require(!result, context + ": operation unexpectedly succeeded");
  require(result.error().code == expected,
          context + ": expected " + branchforge::to_string(expected) +
              ", got " + branchforge::to_string(result.error().code) + " (" +
              result.error().message + ")");
}

bool same_view(const StateView& left, const StateView& right) {
  return left.position == right.position &&
         left.attention_tokens == right.attention_tokens &&
         left.recurrent_state == right.recurrent_state &&
         left.rng_state == right.rng_state;
}

void require_view(const Runtime& runtime,
                  const Branch& branch,
                  const StateView& expected,
                  const std::string& context) {
  require(same_view(take(runtime.inspect(branch), context + ": inspect"),
                    expected),
          context + ": branch state differs from the expected state");
}

bool same_bits(const std::vector<float>& left, const std::vector<float>& right) {
  return left.size() == right.size() &&
         (left.empty() ||
          std::memcmp(left.data(), right.data(), left.size() * sizeof(float)) ==
              0);
}

void require_same_result(const AdvanceResult& actual,
                         const AdvanceResult& expected,
                         const std::string& context) {
  require(actual.position == expected.position, context + ": position differs");
  require(!actual.logits.empty(), context + ": no logits");
  require(same_bits(actual.logits, expected.logits),
          context + ": logits are not bit-identical");
}

// Live storage figures; cumulative counters are excluded.
struct Live {
  std::uint64_t pages = 0;
  std::uint64_t attention_bytes = 0;
  std::uint64_t buffers = 0;
  std::uint64_t recurrent_bytes = 0;
  std::uint64_t shared_bytes = 0;
  bool operator==(const Live&) const = default;
};

Live live(const Runtime& runtime) {
  const MemoryStats stats = runtime.memory_stats();
  return Live{stats.live_attention_pages, stats.live_attention_bytes,
              stats.live_recurrent_buffers, stats.live_recurrent_bytes,
              stats.shared_bytes};
}

void require_reclaimed(const Runtime& runtime, const std::string& context) {
  const MemoryStats stats = runtime.memory_stats();
  require(stats.live_attention_pages == 0 && stats.live_attention_bytes == 0 &&
              stats.live_recurrent_buffers == 0 &&
              stats.live_recurrent_bytes == 0 && stats.shared_bytes == 0,
          context + ": live storage remains");
  require(stats.allocations == stats.frees,
          context + ": allocations and frees differ");
}

Tokens sequence(std::size_t count, TokenId first) {
  Tokens tokens;
  for (std::size_t index = 0; index < count; ++index) {
    tokens.push_back(static_cast<TokenId>((first + index) % 32));
  }
  return tokens;
}

Tokens concat(const Tokens& left, const Tokens& right) {
  Tokens all = left;
  all.insert(all.end(), right.begin(), right.end());
  return all;
}

struct Expected {
  StateView view;
  AdvanceResult result;
};

// `history` advanced in one synchronous call on a fresh runtime.
Expected straight(const Tokens& history) {
  Runtime runtime(make_config());
  const Snapshot root = take(runtime.root_snapshot(), "reference root");
  Branch branch = take(runtime.fork(root), "reference fork");
  Expected expected;
  expected.result = take(runtime.advance(branch, history), "reference advance");
  expected.view = take(runtime.inspect(branch), "reference inspect");
  return expected;
}

Snapshot keep(const Runtime& runtime, Branch& branch) {
  auto kept = take(runtime.discard_or_keep(branch, BranchDecision::Keep), "keep");
  require(kept.has_value(), "KEEP returned no snapshot");
  return std::move(*kept);
}

Snapshot snapshot_of(const Runtime& runtime,
                     const Snapshot& root,
                     const Tokens& history) {
  Branch branch = take(runtime.fork(root), "prefix fork");
  take(runtime.advance(branch, history), "prefix advance");
  return keep(runtime, branch);
}

// Every call that uses or consumes the branch must be rejected with Busy
// while an operation is outstanding.
void require_busy(const Runtime& runtime,
                  Branch& branch,
                  const std::string& context) {
  const Tokens one{1};
  const Tokens none;
  require_error(runtime.advance(branch, one), ErrorCode::Busy,
                context + ": advance");
  require_error(runtime.advance(branch, none), ErrorCode::Busy,
                context + ": empty advance");
  require_error(runtime.advance_async(branch, one), ErrorCode::Busy,
                context + ": advance_async");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Keep),
                ErrorCode::Busy, context + ": KEEP");
  require_error(runtime.discard_or_keep(branch, BranchDecision::Discard),
                ErrorCode::Busy, context + ": DISCARD");
  require_error(runtime.inspect(branch), ErrorCode::Busy, context + ": inspect");
  require(branch.valid(), context + ": rejected calls must keep the handle");
}

// --- Equivalence with the synchronous advance. ----------------------------

void test_async_matches_sync() {
  Runtime sync_runtime(make_config());
  Runtime async_runtime(make_config({}, 2));
  const Snapshot sync_root = take(sync_runtime.root_snapshot(), "sync root");
  const Snapshot async_root = take(async_runtime.root_snapshot(), "async root");
  Branch sync_branch = take(sync_runtime.fork(sync_root), "sync fork");
  Branch async_branch = take(async_runtime.fork(async_root), "async fork");

  const std::vector<Tokens> schedule{
      {}, {1}, {2, 3}, {4, 5, 6, 7, 8}, {}, sequence(9, 3), {31}};
  const auto compare = [&](const std::string& context) {
    require(same_view(take(sync_runtime.inspect(sync_branch), context),
                      take(async_runtime.inspect(async_branch), context)),
            context + ": states differ");
    const MemoryStats a = sync_runtime.memory_stats();
    const MemoryStats b = async_runtime.memory_stats();
    require(a.live_attention_pages == b.live_attention_pages &&
                a.live_attention_bytes == b.live_attention_bytes &&
                a.live_recurrent_buffers == b.live_recurrent_buffers &&
                a.live_recurrent_bytes == b.live_recurrent_bytes &&
                a.shared_bytes == b.shared_bytes &&
                a.mutation_copied_bytes == b.mutation_copied_bytes &&
                a.allocations == b.allocations && a.frees == b.frees,
            context + ": storage accounting differs");
  };
  for (std::size_t call = 0; call < schedule.size(); ++call) {
    const std::string context = "call " + std::to_string(call);
    const AdvanceResult expected =
        take(sync_runtime.advance(sync_branch, schedule[call]), context);
    Operation operation =
        take(async_runtime.advance_async(async_branch, schedule[call]), context);
    require(operation.valid(), context + ": empty operation");
    const AdvanceResult actual = take(operation.wait(), context + ": wait");
    require(operation.status() == OperationStatus::Succeeded,
            context + ": status after success");
    require_same_result(actual, expected, context);
    compare(context);
  }

  // Forks of kept snapshots and a shared partially filled tail.
  Snapshot sync_kept = keep(sync_runtime, sync_branch);
  Snapshot async_kept = keep(async_runtime, async_branch);
  Branch sync_child = take(sync_runtime.fork(sync_kept), "sync child");
  Branch async_child = take(async_runtime.fork(async_kept), "async child");
  const Tokens more = sequence(5, 17);
  const AdvanceResult expected = take(sync_runtime.advance(sync_child, more), "child");
  const AdvanceResult actual =
      take(take(async_runtime.advance_async(async_child, more), "child").wait(),
           "child wait");
  require_same_result(actual, expected, "child of kept snapshot");
  require(same_view(take(sync_runtime.inspect(sync_child), "child"),
                    take(async_runtime.inspect(async_child), "child")),
          "child states differ");
}

void test_tokens_are_copied_at_submission() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  const Tokens original = sequence(7, 4);
  const Expected expected = straight(original);

  hooks->pause_next_async_before_start();
  Operation operation;
  {
    auto buffer = std::make_unique<Tokens>(original);
    operation = take(runtime.advance_async(branch, *buffer), "submit");
    hooks->wait_until_async_paused();
    std::fill(buffer->begin(), buffer->end(), TokenId{31});
  }  // The caller's buffer is gone before the operation reads its tokens.
  hooks->resume_async();
  require_same_result(take(operation.wait(), "wait"), expected.result,
                      "copied tokens");
  require_view(runtime, branch, expected.view, "copied tokens");
}

// --- Cancellation at every lifecycle point. -------------------------------

enum class Point { BeforeStart, AfterTokens, AfterCommit };

void arm(TestHooks& hooks, Point point, std::size_t tokens) {
  switch (point) {
    case Point::BeforeStart:
      hooks.pause_next_async_before_start();
      break;
    case Point::AfterTokens:
      hooks.pause_next_async_after_tokens(tokens);
      break;
    case Point::AfterCommit:
      hooks.pause_next_async_after_commit();
      break;
  }
}

void test_cancel_at_every_lifecycle_point() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  // Three tokens leave a partially filled tail page shared with forks.
  const Tokens prefix = sequence(3, 1);
  const Snapshot parent = snapshot_of(runtime, root, prefix);
  const Tokens next = sequence(5, 10);

  struct Case {
    Point point;
    std::size_t tokens;
  };
  std::vector<Case> cases{{Point::BeforeStart, 0}};
  for (std::size_t count = 1; count <= next.size(); ++count) {
    cases.push_back({Point::AfterTokens, count});
  }
  cases.push_back({Point::AfterCommit, 0});

  // Variant 0 advances a fresh fork, whose tail page and recurrent state are
  // shared with the parent snapshot (copy-on-write paths). Variant 1 first
  // advances the branch alone, so it owns them (in-place paths).
  for (int variant = 0; variant < 2; ++variant) {
    const Tokens history = variant == 0 ? prefix : concat(prefix, {7});
    const Expected before = straight(history);
    const Expected after = straight(concat(history, next));
    for (const Case& item : cases) {
      const std::string context =
          "variant " + std::to_string(variant) + ", point " +
          std::to_string(static_cast<int>(item.point)) + "/" +
          std::to_string(item.tokens);
      Branch branch = take(runtime.fork(parent), context + ": fork");
      if (variant == 1) {
        take(runtime.advance(branch, Tokens{7}), context + ": own state");
      }
      require_view(runtime, branch, before.view, context + ": before");
      const Live live_before = live(runtime);

      arm(*hooks, item.point, item.tokens);
      Operation operation =
          take(runtime.advance_async(branch, next), context + ": submit");
      hooks->wait_until_async_paused();
      require(operation.status() == OperationStatus::Running,
              context + ": paused operation should be Running");
      require_busy(runtime, branch, context);
      operation.cancel();
      operation.cancel();
      const auto result = operation.wait();
      operation.cancel();

      if (item.point == Point::AfterCommit) {
        // A cancel after the commit has no effect.
        require(result.has_value(), context + ": committed advance must succeed");
        require(operation.status() == OperationStatus::Succeeded,
                context + ": status after commit");
        require_same_result(result.value(), after.result, context);
        require_view(runtime, branch, after.view, context + ": after commit");
      } else {
        require_error(result, ErrorCode::Cancelled, context);
        require(operation.status() == OperationStatus::Cancelled,
                context + ": status after cancel");
        require_view(runtime, branch, before.view, context + ": rolled back");
        require(live(runtime) == live_before,
                context + ": live storage differs after rollback");
        // The retry starts from the unchanged boundary.
        Operation retry = take(runtime.advance_async(branch, next),
                               context + ": retry submit");
        require_same_result(take(retry.wait(), context + ": retry"),
                            after.result, context + ": retry");
        require_view(runtime, branch, after.view, context + ": retry");
      }
      take(runtime.discard_or_keep(branch, BranchDecision::Discard),
           context + ": discard");
    }
  }
}

void test_cancel_pending_operation() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks, 1));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch first = take(runtime.fork(root), "first fork");
  Branch second = take(runtime.fork(root), "second fork");
  const Tokens tokens = sequence(4, 5);
  const Expected expected = straight(tokens);
  const StateView empty = take(runtime.inspect(second), "inspect second");

  // The only worker is held by the first operation, so the second is queued.
  hooks->pause_next_async_before_start();
  Operation running = take(runtime.advance_async(first, tokens), "first submit");
  hooks->wait_until_async_paused();
  Operation queued = take(runtime.advance_async(second, tokens), "second submit");
  require(queued.status() == OperationStatus::Pending, "queued status");
  require_busy(runtime, second, "queued operation");

  // Cancelling a Pending operation finishes it at once and frees the branch,
  // even though the worker is still occupied.
  queued.cancel();
  require(queued.status() == OperationStatus::Cancelled,
          "pending cancel must finish at once");
  require_error(queued.wait(), ErrorCode::Cancelled, "pending cancel result");
  require_view(runtime, second, empty, "after pending cancel");
  require_same_result(take(runtime.advance(second, tokens), "sync retry"),
                      expected.result, "retry after pending cancel");

  hooks->resume_async();
  require_same_result(take(running.wait(), "first wait"), expected.result,
                      "first operation");
  require_view(runtime, first, expected.view, "first branch");
}

// --- Busy, siblings and retained snapshots. -------------------------------

void test_siblings_and_snapshots_unaffected() {
  auto hooks = std::make_shared<TestHooks>();
  // Two workers: the sibling's asynchronous advance runs while the paused
  // operation holds the other worker.
  Runtime runtime(make_config(hooks, 2));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const Tokens prefix = sequence(3, 2);
  const Snapshot parent = snapshot_of(runtime, root, prefix);
  const StateView parent_view = take(runtime.inspect(parent), "parent view");
  Branch sibling = take(runtime.fork(parent), "sibling fork");
  Branch branch = take(runtime.fork(parent), "branch fork");
  const Tokens next = sequence(4, 20);
  const Tokens sibling_tokens = sequence(3, 9);

  hooks->pause_next_async_after_tokens(2);
  Operation operation = take(runtime.advance_async(branch, next), "submit");
  hooks->wait_until_async_paused();
  require_busy(runtime, branch, "paused after two tokens");

  take(runtime.advance(sibling, sibling_tokens), "sibling sync advance");
  Operation sibling_operation =
      take(runtime.advance_async(sibling, sibling_tokens), "sibling async");
  take(sibling_operation.wait(), "sibling async wait");
  const Tokens sibling_history =
      concat(concat(prefix, sibling_tokens), sibling_tokens);
  require_view(runtime, sibling, straight(sibling_history).view, "sibling");
  require(same_view(take(runtime.inspect(parent), "parent"), parent_view),
          "retained snapshot changed");
  Branch other = take(runtime.fork(parent), "fork during operation");
  take(runtime.advance(other, Tokens{1}), "advance other");
  const Snapshot other_kept = keep(runtime, other);
  require_view(runtime, take(runtime.fork(other_kept), "refork"),
               straight(concat(prefix, {1})).view, "kept during operation");
  take(runtime.root_snapshot(), "root during operation");
  (void)runtime.memory_stats();

  hooks->resume_async();
  take(operation.wait(), "wait");
  require_view(runtime, branch, straight(concat(prefix, next)).view, "branch");
  require(same_view(take(runtime.inspect(parent), "parent"), parent_view),
          "retained snapshot changed after the operation");
}

// --- Failures inside an asynchronous advance. -----------------------------

void test_injected_failure_rolls_back() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const Tokens prefix = sequence(3, 6);
  const Snapshot parent = snapshot_of(runtime, root, prefix);
  const Tokens next = sequence(5, 12);
  const Expected after = straight(concat(prefix, next));

  for (std::size_t count = 1; count <= next.size(); ++count) {
    const std::string context = "failure after " + std::to_string(count);
    Branch branch = take(runtime.fork(parent), context);
    const StateView before = take(runtime.inspect(branch), context);
    const Live live_before = live(runtime);
    hooks->fail_next_advance_after_tokens(count);
    Operation operation = take(runtime.advance_async(branch, next), context);
    require_error(operation.wait(), ErrorCode::ResourceExhausted, context);
    require(operation.status() == OperationStatus::Failed, context + ": status");
    require_view(runtime, branch, before, context + ": rolled back");
    require(live(runtime) == live_before, context + ": live storage differs");
    require_same_result(
        take(take(runtime.advance_async(branch, next), context).wait(),
             context + ": retry"),
        after.result, context + ": retry");
    take(runtime.discard_or_keep(branch, BranchDecision::Discard), context);
  }
}

void test_budget_exhaustion_is_fail_fast() {
  // Root recurrent state is 32 bytes; a first advance needs a page (8 bytes)
  // plus, unless it owns its recurrent state, a 32-byte copy.
  Config config = make_config();
  config.max_live_state_bytes = 64;
  Runtime runtime(config);
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  const StateView before = take(runtime.inspect(branch), "before");
  const Live live_before = live(runtime);
  Operation operation = take(runtime.advance_async(branch, sequence(3, 1)), "submit");
  require_error(operation.wait(), ErrorCode::ResourceExhausted, "over budget");
  require(operation.status() == OperationStatus::Failed, "budget status");
  require_view(runtime, branch, before, "after budget failure");
  require(live(runtime) == live_before, "budget failure changed live storage");
  take(runtime.advance(branch, Tokens{}), "empty advance after failure");
}

// --- Handle lifetimes. ----------------------------------------------------

void test_dropped_operation_completes() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks, 1));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch kept_branch = take(runtime.fork(root), "fork");
  Branch flush = take(runtime.fork(root), "flush fork");
  const Tokens tokens = sequence(5, 3);
  const Expected expected = straight(tokens);

  hooks->pause_next_async_before_start();
  {
    Operation dropped = take(runtime.advance_async(kept_branch, tokens), "submit");
    hooks->wait_until_async_paused();
  }
  require_busy(runtime, kept_branch, "after dropping the operation");
  hooks->resume_async();
  // One worker runs operations in submission order, so once this one is
  // done the dropped one has finished too.
  take(take(runtime.advance_async(flush, Tokens{}), "flush").wait(), "flush wait");
  require_view(runtime, kept_branch, expected.view, "dropped operation");

  // Dropping both the operation and the branch: the advance completes and
  // the branch is then discarded and its storage freed.
  {
    Branch abandoned = take(runtime.fork(root), "abandoned fork");
    hooks->pause_next_async_after_tokens(2);
    Operation operation = take(runtime.advance_async(abandoned, tokens), "submit");
    hooks->wait_until_async_paused();
    abandoned = Branch{};
    hooks->resume_async();
    require_same_result(take(operation.wait(), "abandoned wait"), expected.result,
                        "abandoned branch operation");
  }
  take(runtime.discard_or_keep(kept_branch, BranchDecision::Discard), "discard");
  take(runtime.discard_or_keep(flush, BranchDecision::Discard), "discard flush");
}

void test_runtime_destroyed_with_operations() {
  for (const Point point : {Point::AfterTokens, Point::AfterCommit}) {
    auto hooks = std::make_shared<TestHooks>();
    auto runtime = std::make_unique<Runtime>(make_config(hooks, 1));
    const Snapshot root = take(runtime->root_snapshot(), "root");
    Branch done_branch = take(runtime->fork(root), "fork done");
    Branch running_branch = take(runtime->fork(root), "fork running");
    Branch queued_a = take(runtime->fork(root), "fork queued a");
    Branch queued_b = take(runtime->fork(root), "fork queued b");
    const Tokens tokens = sequence(4, 8);
    const Expected expected = straight(tokens);

    Operation done = take(runtime->advance_async(done_branch, tokens), "done");
    take(done.wait(), "done wait");
    arm(*hooks, point, 2);
    Operation running = take(runtime->advance_async(running_branch, tokens), "run");
    hooks->wait_until_async_paused();
    Operation first_queued = take(runtime->advance_async(queued_a, tokens), "q1");
    Operation second_queued = take(runtime->advance_async(queued_b, tokens), "q2");

    // Destruction cancels the queued operations and the running one (which
    // the cancel wakes from its pause) and joins the worker.
    runtime.reset();

    if (point == Point::AfterCommit) {
      require(running.status() == OperationStatus::Succeeded,
              "committed operation must survive runtime destruction");
      require_same_result(take(running.wait(), "running"), expected.result,
                          "committed operation");
    } else {
      require(running.status() == OperationStatus::Cancelled,
              "running operation must be cancelled by runtime destruction");
      require_error(running.wait(), ErrorCode::Cancelled, "running");
    }
    for (Operation* operation : {&first_queued, &second_queued}) {
      require(operation->status() == OperationStatus::Cancelled,
              "queued operation must be cancelled by runtime destruction");
      require_error(operation->wait(), ErrorCode::Cancelled, "queued");
      operation->cancel();
    }
    // A finished operation keeps its result after the runtime is gone.
    require_same_result(take(done.wait(), "done after destruction"),
                        expected.result, "done after destruction");
    done.cancel();
    require(done.status() == OperationStatus::Succeeded, "done status");
    // The handles below are released after their runtime.
  }
}

void test_runtime_move_with_operations() {
  auto hooks = std::make_shared<TestHooks>();
  Runtime source(make_config(hooks, 1));
  const Snapshot root = take(source.root_snapshot(), "root");
  Branch branch = take(source.fork(root), "fork");
  const Tokens tokens = sequence(6, 2);
  const Expected expected = straight(tokens);

  hooks->pause_next_async_after_tokens(3);
  Operation operation = take(source.advance_async(branch, tokens), "submit");
  hooks->wait_until_async_paused();
  Runtime moved(std::move(source));
  require_error(source.advance_async(branch, tokens), ErrorCode::InvalidHandle,
                "moved-from runtime");
  require_busy(moved, branch, "after runtime move");
  hooks->resume_async();
  require_same_result(take(operation.wait(), "wait"), expected.result,
                      "operation across runtime move");
  require_view(moved, branch, expected.view, "after runtime move");

  // Move-assigning over a runtime cancels that runtime's operations.
  Runtime target(make_config(hooks, 1));
  const Snapshot target_root = take(target.root_snapshot(), "target root");
  Branch target_branch = take(target.fork(target_root), "target fork");
  hooks->pause_next_async_before_start();
  Operation target_operation =
      take(target.advance_async(target_branch, tokens), "target submit");
  hooks->wait_until_async_paused();
  target = std::move(moved);
  require_error(target_operation.wait(), ErrorCode::Cancelled,
                "operation of overwritten runtime");
  require_view(target, branch, expected.view, "after move assignment");
  take(take(target.advance_async(branch, Tokens{1}), "after move").wait(),
       "after move wait");
}

void test_operation_handle_rules() {
  Operation empty;
  require(!empty.valid(), "default operation must be empty");
  require(empty.status() == OperationStatus::Failed, "empty status");
  require_error(empty.wait(), ErrorCode::InvalidHandle, "empty wait");
  empty.cancel();

  auto hooks = std::make_shared<TestHooks>();
  Runtime runtime(make_config(hooks, 1));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  Branch branch = take(runtime.fork(root), "fork");
  const Tokens tokens = sequence(3, 1);
  const Expected expected = straight(tokens);
  Operation first = take(runtime.advance_async(branch, tokens), "submit");
  Operation moved = std::move(first);
  require(!first.valid() && moved.valid(), "operation move");
  require_error(first.wait(), ErrorCode::InvalidHandle, "moved-from wait");

  // wait() is repeatable and may be called from several threads.
  std::optional<Result<AdvanceResult>> other;
  std::thread waiter([&] { other.emplace(moved.wait()); });
  const auto mine = moved.wait();
  waiter.join();
  require(other.has_value(), "concurrent wait did not return");
  require_same_result(take(Result<AdvanceResult>(mine), "wait"), expected.result,
                      "first wait");
  require_same_result(take(std::move(*other), "other wait"), expected.result,
                      "concurrent wait");
  require_same_result(take(moved.wait(), "third wait"), expected.result,
                      "repeated wait");

  // Every pre-execution check is reported by advance_async itself.
  Branch empty_branch;
  require_error(runtime.advance_async(empty_branch, tokens),
                ErrorCode::InvalidHandle, "empty branch");
  Runtime other_runtime(make_config());
  require_error(other_runtime.advance_async(branch, tokens),
                ErrorCode::WrongRuntime, "other runtime");
  require_error(runtime.advance_async(branch, Tokens{32}), ErrorCode::InvalidToken,
                "invalid token");
  Config limited = make_config();
  limited.max_position = 2;
  Runtime limited_runtime(limited);
  Branch limited_branch =
      take(limited_runtime.fork(take(limited_runtime.root_snapshot(), "root")),
           "limited fork");
  require_error(limited_runtime.advance_async(limited_branch, tokens),
                ErrorCode::PositionLimit, "position limit");
  take(runtime.discard_or_keep(branch, BranchDecision::Discard), "discard");
  require_error(runtime.advance_async(branch, tokens), ErrorCode::StaleHandle,
                "stale branch");

  Config invalid = make_config();
  invalid.async_worker_threads = 0;
  require_error(Runtime::create(invalid), ErrorCode::InvalidArgument,
                "zero worker threads");
  bool threw = false;
  try {
    Runtime rejected(invalid);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, "Runtime(Config) must reject zero worker threads");
}

// --- Races and stress. ----------------------------------------------------

// KEEP or DISCARD on one thread races advance_async (sometimes cancelled) on
// another. The only legal outcomes: the finalization wins and the advance is
// rejected (Busy or StaleHandle), or the advance (or its cancellation)
// completes first and the finalization sees its final state. A kept snapshot
// must hold either the full prior boundary or the full new one.
void test_keep_discard_race() {
  Runtime runtime(make_config({}, 2));
  const Snapshot root = take(runtime.root_snapshot(), "root");
  const Tokens prefix = sequence(3, 4);
  const Tokens next = sequence(3, 25);
  const Snapshot parent = snapshot_of(runtime, root, prefix);
  const StateView before = straight(prefix).view;
  const StateView after = straight(concat(prefix, next)).view;
  std::size_t advanced_first = 0;
  std::size_t cancelled = 0;
  std::size_t finalized_first = 0;
  std::size_t finalizer_saw_busy = 0;

  for (int iteration = 0; iteration < 300; ++iteration) {
    const std::string context = "race " + std::to_string(iteration);
    const bool keep_branch = iteration % 2 == 0;
    const bool cancel = iteration % 3 == 0;
    // Whichever side releases the other gets a head start; alternating it
    // makes both orders occur.
    const bool finalizer_leads = iteration % 4 < 2;
    Branch branch = take(runtime.fork(parent), context);
    std::atomic<bool> start{false};
    std::optional<Result<std::optional<Snapshot>>> finalized;
    bool saw_busy = false;
    std::thread finalizer([&] {
      if (finalizer_leads) {
        start.store(true);
      } else {
        while (!start.load()) {
          std::this_thread::yield();
        }
      }
      for (;;) {
        auto result = runtime.discard_or_keep(
            branch, keep_branch ? BranchDecision::Keep : BranchDecision::Discard);
        if (result || result.error().code != ErrorCode::Busy) {
          finalized.emplace(std::move(result));
          return;
        }
        saw_busy = true;
        std::this_thread::yield();
      }
    });
    if (finalizer_leads) {
      while (!start.load()) {
        std::this_thread::yield();
      }
    } else {
      start.store(true);
    }
    auto submitted = runtime.advance_async(branch, next);
    std::optional<Result<AdvanceResult>> outcome;
    if (submitted) {
      if (cancel) {
        submitted.value().cancel();
      }
      outcome.emplace(submitted.value().wait());
    }
    finalizer.join();
    finalizer_saw_busy += saw_busy ? 1U : 0U;

    require(finalized.has_value() && finalized->has_value(),
            context + ": finalization must eventually succeed");
    bool advanced = false;
    if (!submitted) {
      const ErrorCode code = submitted.error().code;
      require(code == ErrorCode::Busy || code == ErrorCode::StaleHandle,
              context + ": unexpected advance_async error " +
                  branchforge::to_string(code));
      ++finalized_first;
    } else if (*outcome) {
      advanced = true;
      ++advanced_first;
    } else {
      require(outcome->error().code == ErrorCode::Cancelled,
              context + ": unexpected operation error");
      ++cancelled;
    }
    if (keep_branch) {
      const auto& kept = finalized->value();
      require(kept.has_value(), context + ": KEEP returned no snapshot");
      require(same_view(take(runtime.inspect(*kept), context),
                        advanced ? after : before),
              context + ": kept snapshot holds a mixed state");
    } else {
      require(!finalized->value().has_value(), context + ": DISCARD snapshot");
    }
    require(!branch.valid(), context + ": branch must be finalized");
  }
  std::cout << "  keep/discard race (" << (g_mode == StorageMode::Shared ? "shared" : "eager")
            << "): advance committed first " << advanced_first
            << ", cancelled first " << cancelled << ", finalization first "
            << finalized_first << "; finalization saw Busy in "
            << finalizer_saw_busy << " of 300\n";
}

// Several threads drive their own branches with synchronous and asynchronous
// advances, cancellations, KEEP and DISCARD, forking from a shared pool of
// retained snapshots. Every final state must equal a straight run of its
// token history, and everything must be reclaimed at the end.
void test_multithread_stress() {
  constexpr std::size_t kThreads = 4;
  constexpr std::size_t kBranchesPerThread = 3;
  constexpr int kSteps = 200;
  auto runtime = std::make_unique<Runtime>(make_config({}, 3));
  struct Retained {
    Snapshot snapshot;
    Tokens history;
  };
  std::mutex pool_mutex;
  std::vector<Retained> pool;
  {
    const Snapshot root = take(runtime->root_snapshot(), "root");
    pool.push_back({root, {}});
    pool.push_back({snapshot_of(*runtime, root, sequence(3, 1)), sequence(3, 1)});
    pool.push_back({snapshot_of(*runtime, root, sequence(6, 9)), sequence(6, 9)});
  }

  struct Lane {
    Branch branch;
    Tokens history;
  };
  std::vector<std::vector<Lane>> lanes(kThreads);
  std::vector<std::string> failures(kThreads);
  std::vector<std::thread> threads;
  for (std::size_t thread_index = 0; thread_index < kThreads; ++thread_index) {
    threads.emplace_back([&, thread_index] {
      try {
        std::mt19937_64 random(1000 + thread_index);
        const auto pick = [&] {
          std::lock_guard lock(pool_mutex);
          return pool[random() % pool.size()];
        };
        auto& mine = lanes[thread_index];
        for (std::size_t index = 0; index < kBranchesPerThread; ++index) {
          Retained start = pick();
          mine.push_back({take(runtime->fork(start.snapshot), "fork"), start.history});
        }
        for (int step = 0; step < kSteps; ++step) {
          Lane& lane = mine[random() % mine.size()];
          Tokens tokens(random() % 5);
          for (auto& token : tokens) {
            token = static_cast<TokenId>(random() % 32);
          }
          const auto choice = random() % 10;
          if (choice < 3) {
            take(take(runtime->advance_async(lane.branch, tokens), "async").wait(),
                 "async wait");
            lane.history.insert(lane.history.end(), tokens.begin(), tokens.end());
          } else if (choice < 5) {
            Operation operation =
                take(runtime->advance_async(lane.branch, tokens), "cancel submit");
            operation.cancel();
            const auto result = operation.wait();
            if (result) {
              lane.history.insert(lane.history.end(), tokens.begin(), tokens.end());
            } else if (result.error().code != ErrorCode::Cancelled) {
              throw std::runtime_error(std::string("cancelled advance failed: ") +
                                       result.error().message);
            }
          } else if (choice < 6) {
            take(runtime->advance(lane.branch, tokens), "sync");
            lane.history.insert(lane.history.end(), tokens.begin(), tokens.end());
          } else if (choice < 7) {
            // One operation on every branch of this thread at once.
            std::vector<Operation> operations;
            for (Lane& each : mine) {
              operations.push_back(
                  take(runtime->advance_async(each.branch, tokens), "batch"));
            }
            for (std::size_t index = 0; index < mine.size(); ++index) {
              take(operations[index].wait(), "batch wait");
              mine[index].history.insert(mine[index].history.end(),
                                         tokens.begin(), tokens.end());
            }
          } else if (choice < 8) {
            Snapshot kept = keep(*runtime, lane.branch);
            {
              std::lock_guard lock(pool_mutex);
              pool.push_back({kept, lane.history});
            }
            Retained start = pick();
            lane = {take(runtime->fork(start.snapshot), "refork"), start.history};
          } else if (choice < 9) {
            take(runtime->discard_or_keep(lane.branch, BranchDecision::Discard),
                 "discard");
            Retained start = pick();
            lane = {take(runtime->fork(start.snapshot), "refork"), start.history};
          } else {
            // Drop the branch handle while its operation is outstanding.
            Operation operation =
                take(runtime->advance_async(lane.branch, tokens), "abandon");
            Retained start = pick();
            lane = {take(runtime->fork(start.snapshot), "refork"), start.history};
            take(operation.wait(), "abandoned wait");
          }
        }
      } catch (const std::exception& exception) {
        failures[thread_index] = exception.what();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (const auto& failure : failures) {
    require(failure.empty(), "stress thread failed: " + failure);
  }
  for (auto& thread_lanes : lanes) {
    for (Lane& lane : thread_lanes) {
      require_view(*runtime, lane.branch, straight(lane.history).view,
                   "stress branch");
    }
  }
  for (const Retained& retained : pool) {
    require(same_view(take(runtime->inspect(retained.snapshot), "pool"),
                      straight(retained.history).view),
            "stress snapshot differs from its history");
  }
  lanes.clear();
  pool.clear();
  require_reclaimed(*runtime, "after stress");
}

}  // namespace

int main() {
  for (const auto mode : {StorageMode::EagerCopy, StorageMode::Shared}) {
    g_mode = mode;
    const char* mode_name = mode == StorageMode::Shared ? "shared" : "eager";
    try {
      test_async_matches_sync();
      test_tokens_are_copied_at_submission();
      test_cancel_at_every_lifecycle_point();
      test_cancel_pending_operation();
      test_siblings_and_snapshots_unaffected();
      test_injected_failure_rolls_back();
      test_budget_exhaustion_is_fail_fast();
      test_dropped_operation_completes();
      test_runtime_destroyed_with_operations();
      test_runtime_move_with_operations();
      test_operation_handle_rules();
      test_keep_discard_race();
      test_multithread_stress();
    } catch (const std::exception& exception) {
      std::cerr << "branchforge_async_tests (" << mode_name
                << " storage): " << exception.what() << '\n';
      return 1;
    }
  }
  std::cout << "branchforge_async_tests: all checks passed\n";
  return 0;
}
