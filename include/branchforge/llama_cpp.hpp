#pragma once

// Optional llama.cpp model backend. Available only when Branchforge is built
// with -DBRANCHFORGE_BACKEND_LLAMA_CPP=ON and the program links the
// branchforge::llama_cpp target. See docs/LLAMA_CPP.md.

#include "branchforge/branchforge.hpp"

#include <cstdint>
#include <string>

namespace branchforge {

struct LlamaCppConfig {
  // Path of a GGUF model file. The model runs on the CPU.
  std::string model_path;
  // Token positions available to each snapshot and branch. advance fails with
  // PositionLimit beyond it.
  std::uint32_t context_tokens = 4096;
  // Maximum number of live snapshot states plus live branches. Copies of one
  // Snapshot handle count once. fork and root_snapshot fail with
  // ResourceExhausted when the limit is reached.
  std::uint32_t max_states = 64;
  // Threads used by the engine for every call.
  int threads = 1;
  // llama.cpp's kv_unified setting: true keeps one attention cache of
  // context_tokens cells shared by all states, false gives every engine
  // sequence its own cache of context_tokens cells.
  bool unified_cache = true;
};

// Loads the model and creates a runtime whose snapshots and branches hold
// llama.cpp sequence state. Returns InvalidArgument for an invalid
// configuration or a model that cannot be loaded, and ResourceExhausted when
// the engine context cannot be created.
Result<Runtime> create_llama_cpp_runtime(LlamaCppConfig config);

}  // namespace branchforge
