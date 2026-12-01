#pragma once

// Test-only entry point of the llama.cpp backend. Not installed.

#include "branchforge/llama_cpp.hpp"

#include <atomic>
#include <cstddef>
#include <memory>

namespace branchforge::detail {

// Adapter-level failure injection for the tests.
struct LlamaCppTestHooks {
  // When nonzero, the next generation that reaches its n-th chooser call
  // (counting from 1) ends there with TokenChoice::Fail instead of calling
  // the runtime's chooser, as if the chooser had rejected the logits. The
  // value is reset to zero when it fires.
  std::atomic<std::size_t> fail_generation_at_choice{0};
  // When nonzero, the checkpoint of the next generation that has fed this
  // many tokens reports Cancelled (the synchronous runtime never cancels a
  // generation itself). Reset to zero when it fires.
  std::atomic<std::size_t> cancel_generation_after_tokens{0};
};

// create_llama_cpp_runtime with Config::test_hooks attached, so tests can
// block an advance or inject a failure after a given token count, and with
// optional adapter-level hooks.
Result<Runtime> create_llama_cpp_runtime_with_hooks(
    LlamaCppConfig config,
    std::shared_ptr<TestHooks> hooks,
    std::shared_ptr<LlamaCppTestHooks> adapter_hooks = nullptr);

}  // namespace branchforge::detail
