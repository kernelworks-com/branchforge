#pragma once

// Internal interface between the runtime core and a model backend. Not
// installed and not part of the public API; it may change at any time.

#include "branchforge/branchforge.hpp"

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

// Called by a backend after it has applied `token_count` tokens of the
// current advance; returning true makes the advance fail with
// ResourceExhausted. Used only for failure-injection tests.
using AdvanceFailurePoint = std::function<bool(std::size_t token_count)>;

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
  // failure it is unchanged. `tokens` may be empty.
  virtual Result<AdvanceResult> advance(BackendState& state,
                                        std::span<const TokenId> tokens,
                                        const AdvanceFailurePoint& fail) = 0;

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
