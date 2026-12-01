#pragma once

// Internal interface between the runtime core and a model backend. Not
// installed and not part of the public API; it may change at any time.

#include "branchforge/branchforge.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace branchforge::detail {

// The backend's part of one snapshot or branch state. Every live snapshot
// state and every live branch owns exactly one BackendState; Snapshot copies
// share theirs. Destroying it returns whatever the backend reserved for it.
class BackendState {
 public:
  BackendState() = default;
  BackendState(const BackendState&) = delete;
  BackendState& operator=(const BackendState&) = delete;
  virtual ~BackendState() = default;
};

// What a backend does after a checkpoint of an advance.
enum class AdvanceCheck {
  Continue,
  // Fail with ResourceExhausted (failure-injection tests only).
  InjectedFailure,
  // Stop and fail with ErrorCode::Cancelled.
  Cancelled,
};

// Called by a backend after it has applied `token_count` tokens of the
// current advance to its staged state, and before it publishes anything.
// A backend that applies tokens in chunks calls it after each chunk. Every
// result other than Continue makes the advance fail with the branch
// unchanged. May block (test pause points).
using AdvanceCheckpoint = std::function<AdvanceCheck(std::size_t token_count)>;

// Decision of a TokenChooser for the logits at the staged boundary.
//   Feed  apply `token` and continue;
//   Stop  end the generation here and commit what was fed (the chosen token
//         is not applied);
//   Fail  abort: nothing is committed and the state is unchanged.
struct TokenChoice {
  enum class Kind { Feed, Stop, Fail };
  Kind kind = Kind::Fail;
  TokenId token = 0;
};

// Chooses the next token from the logits at the staged boundary of a
// generation. Supplied by the runtime; it records the choices itself and
// must not throw. A Feed token is always inside the vocabulary.
using TokenChooser =
    std::function<TokenChoice(std::span<const float> logits)>;

class Backend {
 public:
  Backend() = default;
  Backend(const Backend&) = delete;
  Backend& operator=(const Backend&) = delete;
  virtual ~Backend() = default;

  // State of a new root snapshot at position zero.
  virtual Result<std::shared_ptr<BackendState>> make_root() = 0;

  // State of a new branch at `source`'s boundary.
  virtual Result<std::shared_ptr<BackendState>> fork(
      const BackendState& source) = 0;

  // Applies `tokens` (already validated against vocabulary and position
  // limits) to `state`. On success `state` is at the new boundary; on any
  // failure, including a checkpoint that stops the advance, it is unchanged.
  // `tokens` may be empty. `checkpoint` may be empty. The runtime calls this
  // for one state from one thread at a time, but may call it for different
  // states from several threads at once.
  virtual Result<AdvanceResult> advance(BackendState& state,
                                        std::span<const TokenId> tokens,
                                        const AdvanceCheckpoint& checkpoint) = 0;

  // Whether `state` has logits a generation can sample from. A backend whose
  // root state has no logits returns false for it. The default returns false
  // for every state, so sample_and_advance rejects max_tokens >= 1.
  [[nodiscard]] virtual bool has_logits(const BackendState& state) const {
    (void)state;
    return false;
  }

  // One staged generation of at most `max_tokens` tokens (already checked
  // against the position limit): repeat { call `chooser` with the logits at
  // the staged boundary; on Feed apply the token and call `checkpoint` (if
  // not empty) with the number of tokens applied so far; on Stop end }, and
  // stop after `max_tokens` fed tokens without calling the chooser again.
  // `max_tokens` 0 calls nothing and returns the current logits. On success
  // `state` is at the new boundary and the result holds the new position and
  // its logits. On Fail, on a checkpoint result other than Continue, or on
  // any other failure, `state` is unchanged and an error is returned; the
  // runtime discards the chooser's records then. Same threading rules as
  // advance. The default reports that sampling is not implemented.
  virtual Result<AdvanceResult> sample_and_advance(
      BackendState& state,
      std::size_t max_tokens,
      const TokenChooser& chooser,
      const AdvanceCheckpoint& checkpoint) {
    (void)state;
    (void)max_tokens;
    (void)chooser;
    (void)checkpoint;
    return Error{ErrorCode::InternalFailure,
                 "sampling is not implemented for this backend"};
  }

  [[nodiscard]] virtual StateView view(const BackendState& state) const = 0;

  // Engine-reported bytes of all live states.
  [[nodiscard]] virtual std::uint64_t engine_state_bytes() const = 0;
};

// Lets an adapter library build a Runtime around its backend. `config`
// describes the backend's token domain (vocabulary_size, max_position);
// its storage fields are ignored.
struct RuntimeFactory {
  static Result<Runtime> create(Config config, std::shared_ptr<Backend> backend);
};

}  // namespace branchforge::detail
