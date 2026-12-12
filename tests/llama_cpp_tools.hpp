// Helpers shared by the llama.cpp validation program and the llama.cpp
// benchmark: the model's tokenizer, GGUF metadata, peak resident memory, a
// median, and plain llama.cpp calls without Branchforge. Header-only.
#pragma once

#include "branchforge/branchforge.hpp"
#include "test_support.hpp"

#include <llama.h>

#include <sys/resource.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace branchforge_llama_tools {

using Tokens = std::vector<branchforge::TokenId>;
using Logits = std::vector<float>;

// Tokenizes `text` with the model's own tokenizer; `add_special` adds the
// model's BOS token where the model asks for one.
inline Tokens tokenize(const llama_model* model, const std::string& text,
                       bool add_special) {
  const llama_vocab* vocab = llama_model_get_vocab(model);
  std::vector<llama_token> tokens(text.size() + 16);
  int count = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                             tokens.data(), static_cast<int>(tokens.size()),
                             add_special, false);
  if (count < 0) {
    tokens.resize(static_cast<std::size_t>(-count));
    count = llama_tokenize(vocab, text.c_str(), static_cast<int>(text.size()),
                           tokens.data(), static_cast<int>(tokens.size()),
                           add_special, false);
  }
  branchforge_test::require(count > 0, "the model's tokenizer returned no tokens");
  return Tokens(tokens.begin(), tokens.begin() + count);
}

// A GGUF metadata string, or "(not set)".
inline std::string meta(const llama_model* model, const char* key) {
  char buffer[256] = {};
  if (llama_model_meta_val_str(model, key, buffer, sizeof(buffer)) < 0) {
    return "(not set)";
  }
  return buffer;
}

// Peak resident size of this process so far, in MiB. getrusage reports
// ru_maxrss in bytes on macOS and in KiB on Linux.
inline double peak_resident_mib() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);  // bytes
#else
  return static_cast<double>(usage.ru_maxrss) / 1024.0;  // KiB
#endif
}

inline double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const std::size_t middle = samples.size() / 2;
  return samples.size() % 2 == 1
             ? samples[middle]
             : (samples[middle - 1] + samples[middle]) / 2.0;
}

// Raw llama.cpp on a loaded model: one context with `sequences` per-sequence
// caches of `context_tokens` cells each, batches of min(context_tokens, 512)
// tokens, and the context settings the Branchforge adapter uses.
class RawEngine {
 public:
  RawEngine(llama_model* model, std::uint32_t context_tokens,
            std::uint32_t sequences, int threads)
      : vocabulary_(static_cast<std::size_t>(
            llama_vocab_n_tokens(llama_model_get_vocab(model)))) {
    llama_context_params params = llama_context_default_params();
    batch_tokens_ = std::min<std::uint32_t>(context_tokens, 512);
    params.n_ctx = context_tokens * sequences;
    params.n_batch = batch_tokens_;
    params.n_ubatch = batch_tokens_;
    params.n_seq_max = sequences;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.kv_unified = false;
    params.offload_kqv = false;
    params.op_offload = false;
    params.no_perf = true;
    context_ = llama_init_from_model(model, params);
    branchforge_test::require(context_ != nullptr, "raw llama.cpp context");
    memory_ = llama_get_memory(context_);
    batch_ = llama_batch_ext_init(context_);
    if (batch_ == nullptr) {
      llama_free(context_);
      branchforge_test::require(false, "raw llama.cpp batch");
    }
  }
  RawEngine(const RawEngine&) = delete;
  RawEngine& operator=(const RawEngine&) = delete;
  ~RawEngine() {
    llama_batch_ext_free(batch_);
    llama_free(context_);
  }

  // Decodes `tokens` on `seq` from `position`, in chunks, logits for the
  // last token only; returns them.
  Logits decode(llama_seq_id seq, std::span<const branchforge::TokenId> tokens,
                std::size_t position) {
    std::int32_t last = -1;
    for (std::size_t start = 0; start < tokens.size(); start += batch_tokens_) {
      const std::size_t end = std::min(tokens.size(), start + batch_tokens_);
      llama_batch_ext_clear(batch_);
      for (std::size_t k = start; k < end; ++k) {
        const std::int32_t index = llama_batch_ext_add_token(batch_, seq, tokens[k]);
        const auto pos = static_cast<llama_pos>(position + k);
        const bool output = k + 1 == tokens.size();
        branchforge_test::require(
            index >= 0 && llama_batch_ext_set_pos(batch_, index, &pos) &&
                llama_batch_ext_set_output_logits(batch_, index, output),
            "raw batch");
        if (output) {
          last = index;
        }
      }
      branchforge_test::require(
          llama_process(context_, LLAMA_PROCESS_TYPE_DECODE, batch_) == 0,
          "raw llama_process");
    }
    const float* logits = llama_get_logits_ith(context_, last);
    branchforge_test::require(logits != nullptr, "raw logits");
    return Logits(logits, logits + vocabulary_);
  }

  void copy(llama_seq_id from, llama_seq_id to) {
    llama_memory_seq_cp(memory_, from, to, -1, -1);
  }
  void remove(llama_seq_id seq) { llama_memory_seq_rm(memory_, seq, -1, -1); }

 private:
  std::size_t vocabulary_ = 0;
  llama_context* context_ = nullptr;
  llama_memory_t memory_ = nullptr;
  llama_batch_ext* batch_ = nullptr;
  std::uint32_t batch_tokens_ = 0;
};

}  // namespace branchforge_llama_tools
