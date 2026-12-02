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
  // Maximum number of live snapshot states plus live branches, 1 to 255 and
  // less than context_tokens. Copies of one Snapshot handle count once. fork
  // and root_snapshot fail with ResourceExhausted when the limit is reached.
  std::uint32_t max_states = 8;
  // Threads used by the engine for every call, 1 to 512.
  int threads = 1;
  // llama.cpp's kv_unified setting. false (the default) gives every engine
  // sequence its own attention cache of context_tokens cells, so the context
  // reserves context_tokens x (max_states + 1) cells. true keeps one cache of
  // context_tokens cells shared by all states: far less memory, but it has
  // returned different logits on a real model after states were forked and
  // released repeatedly. Read docs/LLAMA_CPP.md before enabling it.
  bool unified_cache = false;
};

// Loads the model and creates a runtime whose snapshots and branches hold
// llama.cpp sequence state. Returns InvalidArgument for an invalid
// configuration or a model that cannot be loaded, and ResourceExhausted when
// the engine context cannot be created.
Result<Runtime> create_llama_cpp_runtime(LlamaCppConfig config);

}  // namespace branchforge
