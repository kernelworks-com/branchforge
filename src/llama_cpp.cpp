#include "branchforge/llama_cpp.hpp"

#include "backend.hpp"
#include "llama_cpp_testing.hpp"

#include <llama.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace branchforge {

namespace {

// Tokens per llama_process call. Longer advances are fed in chunks of this
// size; the chunking is part of the numerical contract in docs/LLAMA_CPP.md.
constexpr std::uint32_t kMaxBatchTokens = 512;

Error make_error(ErrorCode code, std::string message) {
  return Error{code, std::move(message)};
}

// Owns the model, the context and the reusable batch. One llama context is
// not thread-safe, so every engine call and every change to the bookkeeping
// below happens under `mutex`.
class Engine {
 public:
  Engine() = default;
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;
  ~Engine() {
    if (batch != nullptr) {
      llama_batch_ext_free(batch);
    }
    if (context != nullptr) {
      llama_free(context);
    }
    if (model != nullptr) {
      llama_model_free(model);
    }
  }

  std::mutex mutex;
  llama_model* model = nullptr;
  llama_context* context = nullptr;
  llama_memory_t memory = nullptr;
  llama_batch_ext* batch = nullptr;
  std::uint32_t vocabulary_size = 0;
  std::uint32_t batch_tokens = 0;
  std::uint32_t max_states = 0;
  // Live snapshot states plus live branches.
  std::uint32_t live_states = 0;
  // Engine sequence ids not used by any state. There are max_states + 1 ids:
  // live states never hold more than max_states distinct sequences, so one id
  // is always free for the scratch sequence of an advance.
  std::vector<llama_seq_id> free_sequences;
  // Number of states holding each published sequence. A published sequence
  // holds a completed boundary and is never modified; states at the same
  // boundary (a snapshot and the branches forked from it that have not
  // advanced) share it. Counts change only under `mutex`, together with
  // live_states, so the free-id guarantee above holds at every lock release.
  std::vector<std::uint32_t> sequence_refs;

  // Removes every cell of `id` and returns the id. Caller holds `mutex`.
  void release_sequence_locked(llama_seq_id id) noexcept {
    llama_memory_seq_rm(memory, id, -1, -1);
    sequence_refs[static_cast<std::size_t>(id)] = 0;
    free_sequences.push_back(id);  // capacity reserved at creation
  }

  void ref_sequence_locked(llama_seq_id id) noexcept {
    ++sequence_refs[static_cast<std::size_t>(id)];
  }

  void unref_sequence_locked(llama_seq_id id) noexcept {
    if (--sequence_refs[static_cast<std::size_t>(id)] == 0) {
      release_sequence_locked(id);
    }
  }
};

class LlamaState final : public detail::BackendState {
 public:
  explicit LlamaState(std::shared_ptr<Engine> engine)
      : engine_(std::move(engine)) {}
  ~LlamaState() override {
    std::lock_guard lock(engine_->mutex);
    if (counted_) {
      --engine_->live_states;
    }
    if (sequence >= 0) {
      engine_->unref_sequence_locked(sequence);
    }
  }

  // Claims one of the max_states state slots. Caller holds the engine mutex.
  [[nodiscard]] bool claim_slot_locked() noexcept {
    if (engine_->live_states >= engine_->max_states) {
      return false;
    }
    ++engine_->live_states;
    counted_ = true;
    return true;
  }

  // Published engine sequence of this state's boundary; -1 at position zero,
  // where the engine holds nothing for the state. Changed only under the
  // engine mutex.
  llama_seq_id sequence = -1;
  // Token history and the logits after its last token. Both are immutable
  // once published and shared with forks; null at position zero.
  std::shared_ptr<const std::vector<TokenId>> tokens;
  std::shared_ptr<const std::vector<float>> logits;

  [[nodiscard]] std::uint64_t position() const noexcept {
    return tokens ? tokens->size() : 0;
  }

 private:
  std::shared_ptr<Engine> engine_;
  bool counted_ = false;
};

class LlamaBackend final : public detail::Backend {
 public:
  explicit LlamaBackend(std::shared_ptr<Engine> engine)
      : engine_(std::move(engine)) {}

  Result<std::shared_ptr<detail::BackendState>> make_root() override {
    auto state = std::make_shared<LlamaState>(engine_);
    std::lock_guard lock(engine_->mutex);
    if (!state->claim_slot_locked()) {
      return slots_exhausted();
    }
    return std::shared_ptr<detail::BackendState>(std::move(state));
  }

  Result<std::shared_ptr<detail::BackendState>> fork(
      const detail::BackendState& source_state) override {
    const auto& source = static_cast<const LlamaState&>(source_state);
    auto state = std::make_shared<LlamaState>(engine_);
    state->tokens = source.tokens;
    state->logits = source.logits;
    std::lock_guard lock(engine_->mutex);
    if (!state->claim_slot_locked()) {
      return slots_exhausted();
    }
    // The branch shares the snapshot's sequence until its first advance.
    state->sequence = source.sequence;
    if (state->sequence >= 0) {
      engine_->ref_sequence_locked(state->sequence);
    }
    return std::shared_ptr<detail::BackendState>(std::move(state));
  }

  Result<AdvanceResult> advance(detail::BackendState& state_ref,
                                std::span<const TokenId> tokens,
                                const detail::AdvanceCheckpoint& checkpoint) override;

  StateView view(const detail::BackendState& state_ref) const override {
    const auto& state = static_cast<const LlamaState&>(state_ref);
    StateView view;
    view.position = state.position();
    if (state.tokens) {
      view.attention_tokens = *state.tokens;
    }
    return view;
  }

  std::uint64_t engine_state_bytes() const override {
    std::lock_guard lock(engine_->mutex);
    std::uint64_t total = 0;
    for (std::size_t id = 0; id < engine_->sequence_refs.size(); ++id) {
      if (engine_->sequence_refs[id] > 0) {
        total += llama_state_seq_get_size(engine_->context,
                                          static_cast<llama_seq_id>(id));
      }
    }
    return total;
  }

 private:
  static Error slots_exhausted() {
    return make_error(ErrorCode::ResourceExhausted,
                      "all llama.cpp state slots (max_states) are in use");
  }

  std::shared_ptr<Engine> engine_;
};

// The new boundary is computed in a scratch sequence: a copy of the branch's
// sequence that receives the tokens. Only when every llama_process call has
// succeeded does the scratch sequence replace the branch's sequence; on any
// failure the scratch sequence is removed whole and the branch is unchanged.
// llama.cpp cannot remove a partial range from recurrent state, so this never
// relies on trimming a sequence back. Cancellation is checked through the
// checkpoint after each llama_process call, so a cancelled advance stops at
// a chunk boundary and is rolled back like a failed one.
Result<AdvanceResult> LlamaBackend::advance(
    detail::BackendState& state_ref,
    std::span<const TokenId> tokens,
    const detail::AdvanceCheckpoint& checkpoint) {
  auto& state = static_cast<LlamaState&>(state_ref);
  const std::uint64_t start = state.position();
  if (tokens.empty()) {
    return AdvanceResult{
        start, state.logits ? *state.logits : std::vector<float>{}};
  }

  // Allocate everything publication needs before touching the engine.
  auto new_tokens = std::make_shared<std::vector<TokenId>>();
  new_tokens->reserve(start + tokens.size());
  if (state.tokens) {
    new_tokens->insert(new_tokens->end(), state.tokens->begin(),
                       state.tokens->end());
  }
  new_tokens->insert(new_tokens->end(), tokens.begin(), tokens.end());
  auto new_logits =
      std::make_shared<std::vector<float>>(engine_->vocabulary_size);
  AdvanceResult result{start + tokens.size(), {}};
  result.logits.resize(engine_->vocabulary_size);

  std::lock_guard lock(engine_->mutex);
  if (engine_->free_sequences.empty()) {
    return make_error(ErrorCode::InternalFailure,
                      "no free llama.cpp sequence for the advance");
  }
  const llama_seq_id id = engine_->free_sequences.back();
  engine_->free_sequences.pop_back();
  const auto reject = [&](ErrorCode code, std::string message) {
    engine_->release_sequence_locked(id);
    return make_error(code, std::move(message));
  };

  try {
    if (state.sequence >= 0) {
      llama_memory_seq_cp(engine_->memory, state.sequence, id, -1, -1);
    }
    std::size_t applied = 0;
    std::int32_t last_index = -1;
    while (applied < tokens.size()) {
      const std::size_t chunk = std::min<std::size_t>(
          engine_->batch_tokens, tokens.size() - applied);
      const bool final_chunk = applied + chunk == tokens.size();
      llama_batch_ext_clear(engine_->batch);
      for (std::size_t k = 0; k < chunk; ++k) {
        const std::size_t offset = applied + k;
        const std::int32_t index = llama_batch_ext_add_token(
            engine_->batch, id, static_cast<llama_token>(tokens[offset]));
        if (index < 0) {
          return reject(ErrorCode::InternalFailure,
                       "llama_batch_ext_add_token failed");
        }
        const auto position = static_cast<llama_pos>(start + offset);
        const bool output = final_chunk && k + 1 == chunk;
        if (!llama_batch_ext_set_pos(engine_->batch, index, &position) ||
            !llama_batch_ext_set_output_logits(engine_->batch, index, output)) {
          return reject(ErrorCode::InternalFailure,
                       "unable to set llama.cpp batch entry");
        }
        if (output) {
          last_index = index;
        }
      }
      const std::int32_t status =
          llama_process(engine_->context, LLAMA_PROCESS_TYPE_DECODE,
                        engine_->batch);
      if (status == 1) {
        return reject(ErrorCode::ResourceExhausted,
                     "llama.cpp found no free cache cells for the advance");
      }
      if (status != 0) {
        return reject(ErrorCode::InternalFailure,
                     "llama_process failed with status " +
                         std::to_string(status));
      }
      applied += chunk;
      const detail::AdvanceCheck check =
          checkpoint ? checkpoint(applied) : detail::AdvanceCheck::Continue;
      if (check == detail::AdvanceCheck::InjectedFailure) {
        return reject(ErrorCode::ResourceExhausted,
                     "injected failure after " + std::to_string(applied) +
                         " tokens");
      }
      if (check == detail::AdvanceCheck::Cancelled) {
        return reject(ErrorCode::Cancelled,
                     "advance cancelled after " + std::to_string(applied) +
                         " tokens");
      }
    }
    const float* logits = llama_get_logits_ith(engine_->context, last_index);
    if (logits == nullptr) {
      return reject(ErrorCode::InternalFailure, "llama.cpp returned no logits");
    }
    std::copy_n(logits, engine_->vocabulary_size, new_logits->begin());
    std::copy_n(logits, engine_->vocabulary_size, result.logits.begin());
  } catch (const std::bad_alloc&) {
    return reject(ErrorCode::ResourceExhausted,
                 "unable to allocate during llama.cpp advance");
  } catch (...) {
    return reject(ErrorCode::InternalFailure, "llama.cpp advance failed");
  }

  // Publication cannot fail. The replaced sequence is released here, under
  // the same lock, unless another state still shares it.
  engine_->sequence_refs[static_cast<std::size_t>(id)] = 1;
  const llama_seq_id replaced = state.sequence;
  state.sequence = id;
  if (replaced >= 0) {
    engine_->unref_sequence_locked(replaced);
  }
  state.tokens = std::move(new_tokens);
  state.logits = std::move(new_logits);
  return result;
}

Result<Runtime> create_runtime(LlamaCppConfig config,
                               std::shared_ptr<TestHooks> hooks) {
  if (config.model_path.empty()) {
    return make_error(ErrorCode::InvalidArgument, "model_path must not be empty");
  }
  if (config.context_tokens == 0) {
    return make_error(ErrorCode::InvalidArgument,
                      "context_tokens must be greater than zero");
  }
  const std::size_t sequence_limit = llama_max_parallel_sequences();
  if (config.max_states == 0 || config.max_states >= sequence_limit) {
    return make_error(ErrorCode::InvalidArgument,
                      "max_states must be between 1 and " +
                          std::to_string(sequence_limit - 1));
  }
  if (config.threads < 1) {
    return make_error(ErrorCode::InvalidArgument, "threads must be at least 1");
  }
  const std::uint32_t sequences = config.max_states + 1;
  // Without a unified cache llama.cpp gives each sequence n_ctx / n_seq_max
  // cells, so the context is sized for context_tokens per sequence.
  const std::uint64_t context_cells =
      config.unified_cache
          ? config.context_tokens
          : static_cast<std::uint64_t>(config.context_tokens) * sequences;
  if (context_cells > std::numeric_limits<std::uint32_t>::max() / 2) {
    return make_error(ErrorCode::InvalidArgument,
                      "context_tokens is too large for this configuration");
  }

  static std::once_flag backend_initialized;
  std::call_once(backend_initialized, [] { llama_backend_init(); });

  try {
    auto engine = std::make_shared<Engine>();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    engine->model =
        llama_model_load_from_file(config.model_path.c_str(), model_params);
    if (engine->model == nullptr) {
      return make_error(ErrorCode::InvalidArgument,
                        "unable to load a llama.cpp model from " +
                            config.model_path);
    }
    const std::int32_t vocabulary =
        llama_vocab_n_tokens(llama_model_get_vocab(engine->model));
    if (vocabulary <= 0) {
      return make_error(ErrorCode::InvalidArgument, "model has no vocabulary");
    }
    engine->vocabulary_size = static_cast<std::uint32_t>(vocabulary);
    engine->batch_tokens = std::min(config.context_tokens, kMaxBatchTokens);
    engine->max_states = config.max_states;

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<std::uint32_t>(context_cells);
    context_params.n_batch = engine->batch_tokens;
    context_params.n_ubatch = engine->batch_tokens;
    context_params.n_seq_max = sequences;
    context_params.n_threads = config.threads;
    context_params.n_threads_batch = config.threads;
    context_params.kv_unified = config.unified_cache;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.no_perf = true;
    engine->context = llama_init_from_model(engine->model, context_params);
    if (engine->context == nullptr) {
      return make_error(ErrorCode::ResourceExhausted,
                        "unable to create the llama.cpp context");
    }
    if (llama_n_ctx_seq(engine->context) < config.context_tokens ||
        llama_n_seq_max(engine->context) < sequences) {
      return make_error(ErrorCode::InternalFailure,
                        "llama.cpp context is smaller than requested");
    }
    engine->memory = llama_get_memory(engine->context);
    engine->batch = llama_batch_ext_init(engine->context);
    if (engine->memory == nullptr || engine->batch == nullptr) {
      return make_error(ErrorCode::ResourceExhausted,
                        "unable to create the llama.cpp batch");
    }
    engine->free_sequences.reserve(sequences);
    engine->sequence_refs.assign(sequences, 0);
    for (std::uint32_t id = sequences; id > 0; --id) {
      engine->free_sequences.push_back(static_cast<llama_seq_id>(id - 1));
    }

    Config runtime_config;
    runtime_config.vocabulary_size = engine->vocabulary_size;
    runtime_config.max_position = config.context_tokens;
    runtime_config.adapter_id = "llama.cpp";
    runtime_config.test_hooks = std::move(hooks);
    return detail::RuntimeFactory::create(
        std::move(runtime_config),
        std::make_shared<LlamaBackend>(std::move(engine)));
  } catch (const std::bad_alloc&) {
    return make_error(ErrorCode::ResourceExhausted,
                      "unable to allocate the llama.cpp runtime");
  }
}

}  // namespace

Result<Runtime> create_llama_cpp_runtime(LlamaCppConfig config) {
  return create_runtime(std::move(config), nullptr);
}

Result<Runtime> detail::create_llama_cpp_runtime_with_hooks(
    LlamaCppConfig config,
    std::shared_ptr<TestHooks> hooks) {
  return create_runtime(std::move(config), std::move(hooks));
}

}  // namespace branchforge
