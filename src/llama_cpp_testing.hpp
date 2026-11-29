#pragma once

// Test-only entry point of the llama.cpp backend. Not installed.

#include "branchforge/llama_cpp.hpp"

#include <memory>

namespace branchforge::detail {

// create_llama_cpp_runtime with Config::test_hooks attached, so tests can
// block an advance or inject a failure after a given token count.
Result<Runtime> create_llama_cpp_runtime_with_hooks(
    LlamaCppConfig config,
    std::shared_ptr<TestHooks> hooks);

}  // namespace branchforge::detail
