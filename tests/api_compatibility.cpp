// Source compatibility of the asynchronous handles. Code written against
// 0.4.0 must still compile: a forward declaration of Operation, pointers to
// it before the header is included, Result<Operation>, containers of
// Operation, overloads keyed on the handle type, member-function pointers to
// the existing entry points, generic code calling wait(), and braced
// arguments. SampleOperation is a distinct type that converts to nothing.
// Compiled into branchforge_async_sampling_tests, which also runs it.

namespace branchforge {
class Operation;
class SampleOperation;
class Runtime;
class Branch;
}  // namespace branchforge

namespace {

// A pointer to the incomplete type, as in a user header.
struct Job {
  branchforge::Operation* operation = nullptr;
};

}  // namespace

#include "branchforge/branchforge.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace branchforge_test {

namespace {

using namespace branchforge;

// A user overload set keyed on the handle type.
int kind(const Operation&) { return 1; }
int kind(const SampleOperation&) { return 3; }

template <typename Handle>
auto finish(Handle& handle) {
  return handle.wait();
}

static_assert(std::is_nothrow_move_constructible_v<Operation>);
static_assert(std::is_nothrow_move_assignable_v<Operation>);
static_assert(!std::is_copy_constructible_v<Operation>);
static_assert(std::is_nothrow_move_constructible_v<SampleOperation>);
static_assert(std::is_nothrow_move_assignable_v<SampleOperation>);
static_assert(!std::is_copy_constructible_v<SampleOperation>);
static_assert(!std::is_copy_assignable_v<SampleOperation>);
static_assert(!std::is_convertible_v<SampleOperation, Operation>);
static_assert(!std::is_convertible_v<Operation, SampleOperation>);
static_assert(!std::is_constructible_v<Operation, SampleOperation&&>);
static_assert(std::is_same_v<decltype(std::declval<const Operation&>().wait()),
                             Result<AdvanceResult>>);
static_assert(
    std::is_same_v<decltype(std::declval<const SampleOperation&>().wait()),
                   Result<SampleResult>>);

}  // namespace

// Returns the number of patterns that behaved as expected on `branch`, which
// must be a Ready branch of `runtime` with logits to sample from.
int run_api_compatibility_patterns(const Runtime& runtime, Branch& branch) {
  int passed = 0;

  // 0.4.0 patterns.
  const std::vector<TokenId> tokens{1, 2};
  Result<Operation> submitted = runtime.advance_async(branch, tokens);
  std::vector<Operation> operations;
  std::optional<Operation> maybe;
  if (submitted) {
    operations.push_back(std::move(submitted).value());
    maybe.emplace(std::move(operations.back()));
  }
  const Job job{maybe ? &*maybe : nullptr};
  if (job.operation != nullptr && kind(*job.operation) == 1) {
    const Result<AdvanceResult> advanced = finish(*job.operation);
    passed += advanced ? 1 : 0;
  }
  // The braced empty token list still selects advance_async.
  Result<Operation> empty_advance = runtime.advance_async(branch, {});
  if (empty_advance) {
    passed += finish(empty_advance.value()) ? 1 : 0;
  }
  Result<Operation> (Runtime::*submit)(Branch&, std::span<const TokenId>)
      const = &Runtime::advance_async;
  Result<SampleResult> (Runtime::*sample)(Branch&, const SamplingConfig&)
      const = &Runtime::sample_and_advance;
  SamplingConfig greedy;
  greedy.temperature = 0.0;
  greedy.max_tokens = 1;
  passed += (runtime.*sample)(branch, greedy) ? 1 : 0;
  Result<Operation> through_pointer = (runtime.*submit)(branch, tokens);
  if (through_pointer) {
    passed += through_pointer.value().wait() ? 1 : 0;
  }

  // The new call, with the same argument spellings as sample_and_advance.
  Result<SampleOperation> (Runtime::*generate)(Branch&, const SamplingConfig&)
      const = &Runtime::sample_and_advance_async;
  std::vector<SampleOperation> generations;
  // A braced designated-initializer argument, which 0.4.x code may pass to
  // sample_and_advance, also selects the new call. Every member is named:
  // GCC and Clang warn (-Wmissing-field-initializers) about members left out
  // of a designated initializer, so a member added to SamplingConfig must be
  // added here too.
  Result<SampleOperation> designated = runtime.sample_and_advance_async(
      branch, {.temperature = 0.0,
               .top_k = 0,
               .top_p = 1.0,
               .max_tokens = 2,
               .stop_tokens = {},
               .min_p = 0.0,
               .repeat_penalty = 1.0,
               .frequency_penalty = 0.0,
               .presence_penalty = 0.0,
               .penalty_last_n = 64});
  if (designated) {
    generations.push_back(std::move(designated).value());
  }
  for (SampleOperation& generation : generations) {
    if (kind(generation) == 3) {
      const Result<SampleResult> generated = finish(generation);
      passed += generated && generated.value().tokens.size() <= 2 ? 1 : 0;
    }
  }
  SamplingConfig lvalue;
  lvalue.max_tokens = 1;
  Result<SampleOperation> from_lvalue = (runtime.*generate)(branch, lvalue);
  if (from_lvalue) {
    passed += from_lvalue.value().wait() ? 1 : 0;
  }
  Result<SampleOperation> from_temporary =
      runtime.sample_and_advance_async(branch, SamplingConfig{});
  if (from_temporary) {
    passed += from_temporary.value().wait() ? 1 : 0;
  }
  return passed;
}

// The number of patterns run_api_compatibility_patterns checks.
int api_compatibility_pattern_count() { return 7; }

}  // namespace branchforge_test
