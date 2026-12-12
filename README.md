# Branchforge

**Fork model state. Explore independent continuations. Keep the result you need.**

Branchforge is a C++ library for experimenting with inference branches: start two
continuations from the same snapshot, feed them different tokens, and retain or
discard each branch without changing the original state.

It is for inference engineers exploring search, branching, and state ownership.
**The default build is an experimental CPU toy backend.** You can test branch
behavior today. An optional llama.cpp backend can load a GGUF model; it is
tested in CI with a small random-weight model and has been checked locally on
two small real models.

## Try it

You need a C++20 compiler and CMake 3.20+. No GPU or model download is needed.
See [build help](docs/BUILDING.md) if `cmake` is missing or compilation fails.

```sh
git clone https://github.com/kernelworks-com/branchforge.git
cd branchforge
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
./build/branchforge_demo
```

Already in the repository? Start at the `cmake` command. The demo prints:

```text
left position=3 tokens=[4,8,15] recurrent[0]=745016773
right position=2 tokens=[16,23] recurrent[0]=362206358
root position=0 tokens=[] recurrent[0]=0
kept position=3 tokens=[4,8,15] recurrent[0]=745016773
continuation position=4 tokens=[4,8,15,24] recurrent[0]=440169141
```

The two branches have different histories while the root stays unchanged. Keeping
`left` creates a reusable snapshot; advancing a new branch from it leaves that
snapshot unchanged too. The recurrent values are deterministic toy-model state.

## Work with branches

| Operation | What you get |
|---|---|
| `fork(snapshot)` | An independent mutable branch starting at a snapshot. |
| `advance(branch, token_ids)` | Updated state and toy logits after consuming those exact token IDs. |
| `sample_and_advance(branch, config)` | Tokens sampled from the branch's logits and fed to it, up to `max_tokens` or a stop token. |
| `discard_or_keep(branch, Keep)` | An immutable snapshot you can fork again. |
| `discard_or_keep(branch, Discard)` | A retired branch with no retained snapshot. |

`advance` takes token IDs, not a number of tokens to generate; to let the runtime
choose tokens, use `sample_and_advance`. Check each returned
`Result` before using its value. The [complete C++ example](examples/branch_explorer.cpp)
shows error handling, branching, inspection, and cleanup. See the
[API reference](docs/REFERENCE.md) for ownership and failure behavior, and the
[semantics tables](docs/SEMANTICS.md) for legal transitions and rejected operations.

## What works today

- Independent branches over token history, recurrent state, position, and RNG state.
- A synchronous sampler (greedy, temperature, top-k, top-p, min-p, penalties, stop tokens) with a
  sampling stream per branch, chosen at fork. Its token choice is integer-based;
  the same toy-model samples are checked on Linux x86-64 and arm64 and on macOS
  arm64 ([details](docs/REFERENCE.md#sampling)).
- An optional sliding-window component in the toy model
  ([details](docs/REFERENCE.md#sliding-window)).
- Shared history pages with copy-on-write, an eager-copy mode for comparison, and
  memory accounting through `memory_stats()`.
- Immutable snapshots, checked branch handles, and stale-handle rejection.
- Atomic advance and KEEP failures: rejected work preserves the prior branch state.
- A `Busy` result when another mutation holds the branch, plus automatic cleanup.
- `advance_async` with a waitable, cancellable `Operation`; a cancelled advance rolls
  the branch back ([details](docs/REFERENCE.md#asynchronous-advance)).
- An optional, experimental CPU-only [llama.cpp backend](docs/LLAMA_CPP.md), built from source, tested with a small random-weight model and checked locally on two small real models.

GPU backends are future work, and real-model validation so far is two local
runs on one machine; the sliding window is not available on the llama.cpp
backend. Branches do not merge, and application side effects are outside the
snapshot. The [CPU benchmark](docs/BENCHMARKS.md) measures only the toy runtime's
storage and lifecycle cost. On two small real models on one laptop CPU,
forking a kept prompt was 1.2 to 4.8 times faster than evaluating the prompt
again for each continuation, with identical results, and within 13 % of plain
llama.cpp doing the same work with its own sequence copy; Branchforge is not
faster than llama.cpp ([measurements](docs/LLAMA_CPP.md#fork-versus-replay-results)).

## Tests and feedback

```sh
ctest --test-dir build --output-on-failure --no-tests=error
```

Tests cover branch independence, state/logit equivalence, stale handles, ownership
transfer, allocation failures, and concurrent mutation. Build automation is
described in [CI details](.github/CI.md).

[Open an issue](https://github.com/kernelworks-com/branchforge/issues) with a small
example and the expected versus actual branch behavior. Include tool versions for
build problems. Synthetic examples are preferred over customer data.

Branchforge is an independent [Kernelworks](https://github.com/kernelworks-com)
project; no sibling project is required. Licensed under [Apache-2.0](LICENSE).
Changes are listed in the [changelog](CHANGELOG.md).
