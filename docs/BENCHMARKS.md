# CPU benchmark

`branchforge_benchmark` measures what the two storage modes of the synchronous
CPU runtime cost in time and bytes on one branching workload. It runs on the
deterministic toy backend, so it measures the runtime's storage and lifecycle
bookkeeping only. It says nothing about inference speed or memory with a real
model, and no such benefit is claimed. A second, smaller grid runs the same
workload with the toy model's [sliding window](REFERENCE.md#sliding-window)
on; see [sliding-window cases](#sliding-window-cases).

## What is measured

The same workload runs in `StorageMode::EagerCopy` (the correctness baseline)
and `StorageMode::Shared` (the default):

1. Build a prefix snapshot: fork the root, advance by P tokens in one call, KEEP.
2. Fork N siblings from the prefix.
3. Advance every sibling by T tokens, one token per `advance` call: first one
   token for each sibling, then the remaining T-1 tokens round-robin.
4. KEEP the first N/2 siblings, DISCARD the rest.
5. Release the kept snapshots, the prefix and the branch handles.

Reported for each mode:

| Column | Meaning |
|---|---|
| fork | Time of step 2 divided by N. |
| first advance | Time of the first one-token `advance` of every sibling, divided by N. In Shared mode this is where the recurrent state (and, in the window cases, the window ring) is copied. |
| steady advance | Time of the remaining one-token advances divided by N×(T-1); `n/a` when T=1. |
| KEEP | Time of the KEEP calls divided by N/2. |
| DISCARD | Time of the DISCARD calls divided by the number of discards. The synchronous runtime frees a discarded branch's storage inside the DISCARD call, so logical discard and physical reclaim happen together; there is no separate reclaim latency to report. |
| release | Time of step 5 (dropping every remaining handle), not per operation. |
| prefix build | Time of step 1. |
| total | Sum of all phase times above, steps 1 to 5. |
| total S/E | Median Shared total divided by median EagerCopy total. |
| peak live bytes | Largest `live_attention_bytes + live_recurrent_bytes` from `Runtime::memory_stats()`, sampled after steps 1, 2, the first advances and step 3. Pages count at full capacity. The main grid runs with the sliding window off (`window_tokens` 0). `live_window_bytes` is never part of this column; the window cases report it in columns of their own. |
| fork / KEEP / mutation copied | Change in `fork_copied_bytes`, `keep_copied_bytes` and `mutation_copied_bytes` from the end of step 1 to the end of step 5. |

Method:

- Timer: `std::chrono::steady_clock`, one thread, no pinning (macOS has no
  public way to pin a thread to a core).
- Every case runs one unmeasured warmup run per mode, then R measured
  repetitions per mode (default R = 15). The two modes alternate, and the
  order swaps every repetition so slow drift does not favor one mode.
- Each run uses a fresh `Runtime`. Each latency cell is the median over the R
  repetitions with the 10th and 90th percentiles in brackets (linear
  interpolation between sorted samples). `--csv` also writes min and max.
- `memory_stats()` and `inspect()` calls between phases are not timed.
- Cross-mode check: after every run, the final `StateView` (position, attention
  tokens, recurrent state, RNG state) and the last logits of sibling 0 (kept)
  and sibling N-1 (discarded) must equal those of the EagerCopy warmup run
  exactly. The kept snapshot must also match its branch, live storage must be
  zero after step 5, and byte counts must not change between repetitions.
  Any mismatch aborts with exit status 1.

Grid: P ∈ {256, 4096, 65536}, N ∈ {4, 64}, T ∈ {1, 64},
`attention_page_tokens` ∈ {16 (default), 256}, `recurrent_width` ∈ {4 (default),
4096}; vocabulary 32. The width changes the ratio of recurrent to attention
state: one sibling's recurrent state is 32 bytes at width 4 and 32 KiB at
width 4096, while P tokens of attention history are 4×P bytes.

Every P in the grid fills whole pages, so a sibling's first advance allocates a
new page instead of copying a shared partially filled tail page. Tail
copy-on-write is exercised by the `--quick` grid (P = 70) but not timed here.

### Sliding-window cases

A second grid runs the same workload, in both modes and with the same method
and checks, with `Config::window_tokens` (W) set. Each window size has a
window-off row with every other parameter equal, measured in the same run:

Grid: P = 4096, N ∈ {4, 64}, T = 64, `attention_page_tokens` 16,
`recurrent_width` 4, W ∈ {0 (off), 256, 4096, 65536}; 8 cases.

With the window on, every state holds a ring of W × 8 bytes. In Shared mode
`fork` shares the ring and a sibling's first advance copies all of it; in
EagerCopy mode `fork` and KEEP copy it, and an advance on a ring the branch
holds alone stages its new entries without copying the ring. Every token and
every logits computation also runs a convolution over the newest
`min(p + 1, W)` entries ([details](REFERENCE.md#sliding-window)), so steady
advance and prefix build cost depend on how full the ring is, not only on W.

P is fixed at 4096 because the prefix build runs that convolution for each
of its P tokens, visiting about P × min(P, W) / 2 entries in all; P = W =
65536 would visit 256 times as many as P = W = 4096, which took about 28.5 ms
per run here. At W = 65536 the ring is therefore partly filled: at most
4096 + 64 of its 65536 entries are written, while all 512 KiB of it is
allocated, copied and counted.

The window tables have the columns above plus:

| Column | Meaning |
|---|---|
| W | `window_tokens`; 0 is the window-off row. |
| steady W/off | Median steady advance divided by the median steady advance of the window-off row with the same N and mode. |
| window bytes after fork | `live_window_bytes` after step 2, before any sibling has advanced. |
| window bytes after first advance | `live_window_bytes` after every sibling's first one-token advance. |

The fork, KEEP and mutation copied columns include ring copies. In addition
to the checks above, every window run must report exactly one ring per
distinct state: W × 8 bytes after the forks in Shared mode, (N + 1) × W × 8
bytes in EagerCopy mode, (N + 1) × W × 8 bytes after the first advances in
both modes, and no window buffer after step 5. The `--quick` grid includes
three small window cases (W = 16 with P = 70, so the ring wraps, its
window-off twin, and W = 64 with P = 32).

## What is not measured

- Any real model, GPU, device memory, or serving engine. The toy model's
  per-token work is small and its recurrent update is a simple loop over
  `recurrent_width` integers.
- Comparison with another engine's prefix or state sharing. The comparison
  with an existing backend's sharing that a full study would need was not done.
- Concurrency, cancellation, asynchronous reclaim, replay, or branch depth
  beyond one level.
- The sliding window beyond the small window grid: no full ring at
  W = 65536, no other P, T, page size or recurrent width with the window on,
  and no `sample_and_advance` with the window on. The staging overlay an
  advance uses on an unshared ring is transient and not counted in any byte
  column. The window exists only in the toy model; the llama.cpp backend has
  no window and none of these rows apply to it.
- `sample_and_advance` end to end. Only the sampling kernel on its own was
  timed (see [sampling kernel timing](#sampling-kernel-timing)); the
  llama.cpp generation timing is on [the llama.cpp page](LLAMA_CPP.md#generation-timing).
- Allocator-reserved or resident memory. Byte figures are the runtime's own
  accounting; handle and page-table metadata is not counted.
- The transient extra copy inside an EagerCopy KEEP (the snapshot copy exists
  briefly next to the branch's storage before the branch is cleared). Peak
  live bytes are sampled only between phases.

## Environment of the recorded run

| Item | Value |
|---|---|
| Machine | Apple M2 Pro (6 performance + 4 efficiency cores), 16 GB memory |
| OS | macOS 26.3.1 (build 25D2128) |
| Power | Running on battery (98 %, discharging); load average about 1.1 to 1.4 |
| Compiler | Apple clang version 17.0.0 (clang-1700.0.13.3), arm64-apple-darwin25.3.0 |
| CMake | 4.4.5 |
| Build | `-DCMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG`) with `-isystem <SDK>/usr/include/c++/v1 -Wall -Wextra -Wpedantic -Werror` |
| Source | commit `1afd8af` (the benchmark commit; later commits change documentation only) |
| Repetitions | 1 warmup + 15 measured runs per mode per case, 48 cases |
| Run time | 69.7 s wall time for the full grid |

## Reproduce

From the repository root (on macOS the `-isystem` flag works around the SDK
header issue described in [build help](BUILDING.md); omit it elsewhere):

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DCMAKE_CXX_FLAGS="-isystem$(xcrun --show-sdk-path)/usr/include/c++/v1 -Wall -Wextra -Wpedantic -Werror"
cmake --build build --parallel 4
mkdir -p benchmarks/results
./build/branchforge_benchmark --csv benchmarks/results/run.csv | tee benchmarks/results/run.txt
```

This runs the main grid and then the window grid. Options: `--quick` (three
tiny cases and three tiny window cases, 3 repetitions), `--window-only` (only
the window grid), `--reps N`, `--csv FILE`, and `--markdown FILE` (the run's
header and the window tables in the Markdown form used below; see
[regenerating the window results](#regenerating-the-window-results)). The
CSV has one row per case and mode for both grids; its last three columns
(`window_tokens`, `window_bytes_after_fork`,
`window_bytes_after_first_advance`) were added with the window grid.
The program prints the compiler and build type and warns when the build is not
optimized, has assertions enabled, or uses sanitizers. `benchmarks/results/` is
ignored by Git; raw result files are not committed.

`BRANCHFORGE_BUILD_BENCHMARKS` (default `ON`) controls whether the executable
is built. It is never installed. With `BUILD_TESTING` on, CTest runs
`branchforge_benchmark --quick` as `branchforge_benchmark_smoke` and
`branchforge_benchmark --quick --window-only --reps 1` with `--csv` and
`--markdown` as `branchforge_benchmark_window_smoke`; these tests check only
that the run completes and that every check passes, never timing.

## Results

Header printed by the recorded run:

```text
branchforge_benchmark 0.1.0
compiler: clang 17.0.0 (clang-1700.0.13.3)
build type: Release (optimized=yes, NDEBUG=yes, sanitizers=no)
mode: full, 48 cases, 1 warmup run per mode per case, 15 measured repetitions per mode, modes interleaved
model: deterministic toy backend, vocabulary 32; single thread; std::chrono::steady_clock
workload: prefix of P tokens -> fork N siblings -> advance each by T tokens, one token per call -> KEEP first N/2, DISCARD the rest -> release all
cells: median [p10-p90] over repetitions; per-op values are phase time / operations in the phase
discard: logical discard and physical free happen in the same synchronous call, so one number covers both
bytes: live = attention pages + recurrent buffers at phase boundaries; copied = memory_stats() deltas after the prefix is built
...
cross-mode check: final StateView and logits of one kept and one discarded sibling were identical in both modes for all 48 cases
```

All latency cells are median [p10-p90] over 15 repetitions, copied from the
program's output. Byte counts were identical in every repetition and in both
full runs.

#### recurrent_width 4, attention_page_tokens 16

| P | N | T | mode | fork µs/op | first advance µs/op | steady advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | prefix build ms | total ms | total S/E |
|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|
| 256 | 4 | 1 | eager | 1.79 [1.72-2.02] | 0.417 [0.406-0.467] | n/a | 3.50 [3.31-4.03] | 1.40 [1.38-1.48] | 4.62 [4.50-4.84] | 0.00892 [0.00854-0.01009] | 0.0330 [0.0312-0.0343] |  |
| 256 | 4 | 1 | shared | 0.146 [0.135-0.387] | 0.552 [0.521-1.054] | n/a | 0.104 [0.104-0.146] | 0.291 [0.271-0.312] | 2.08 [2.00-2.27] | 0.00554 [0.00537-0.00649] | 0.0114 [0.0109-0.0154] | 0.34 |
| 256 | 4 | 64 | eager | 1.74 [1.70-1.81] | 0.406 [0.385-0.417] | 0.206 [0.205-0.207] | 3.62 [3.54-3.73] | 1.67 [1.63-1.69] | 5.12 [4.96-5.25] | 0.00858 [0.00835-0.00873] | 0.0849 [0.0843-0.0855] |  |
| 256 | 4 | 64 | shared | 0.125 [0.125-0.158] | 0.510 [0.490-0.538] | 0.203 [0.203-0.204] | 0.104 [0.092-0.125] | 0.521 [0.500-0.521] | 2.54 [2.47-2.67] | 0.00542 [0.00529-0.00565] | 0.0631 [0.0627-0.0635] | 0.74 |
| 256 | 64 | 1 | eager | 1.82 [1.80-1.91] | 0.389 [0.383-0.392] | n/a | 3.37 [3.34-3.39] | 1.52 [1.50-1.53] | 53.4 [52.9-53.7] | 0.00908 [0.00901-0.00940] | 0.360 [0.357-0.368] |  |
| 256 | 64 | 1 | shared | 0.0983 [0.0970-0.1128] | 0.457 [0.453-0.461] | n/a | 0.0807 [0.0794-0.0823] | 0.240 [0.237-0.243] | 9.71 [9.58-9.86] | 0.00575 [0.00558-0.00579] | 0.0613 [0.0608-0.0636] | 0.17 |
| 256 | 64 | 64 | eager | 1.80 [1.78-1.82] | 0.391 [0.385-0.398] | 0.204 [0.203-0.206] | 4.04 [4.02-4.11] | 1.80 [1.80-1.82] | 61.3 [60.9-62.1] | 0.00937 [0.00912-0.00959] | 1.22 [1.22-1.23] |  |
| 256 | 64 | 64 | shared | 0.100 [0.100-0.102] | 0.454 [0.453-0.457] | 0.203 [0.203-0.204] | 0.0833 [0.0807-0.0847] | 0.500 [0.493-0.505] | 17.3 [17.2-17.4] | 0.00613 [0.00571-0.00625] | 0.897 [0.896-0.900] | 0.73 |
| 4096 | 4 | 1 | eager | 25.1 [24.9-25.4] | 0.584 [0.577-0.621] | n/a | 48.8 [48.3-49.3] | 21.7 [21.4-22.0] | 62.2 [61.8-66.8] | 0.116 [0.116-0.117] | 0.422 [0.421-0.428] |  |
| 4096 | 4 | 1 | shared | 0.708 [0.698-0.719] | 0.604 [0.571-0.635] | n/a | 0.125 [0.125-0.145] | 0.604 [0.562-0.625] | 21.2 [20.9-21.4] | 0.0694 [0.0684-0.0699] | 0.0972 [0.0959-0.0980] | 0.23 |
| 4096 | 4 | 64 | eager | 25.3 [25.1-25.4] | 0.604 [0.594-0.621] | 0.211 [0.209-0.213] | 49.4 [49.2-49.9] | 22.0 [21.7-22.1] | 62.6 [62.0-63.3] | 0.116 [0.116-0.120] | 0.479 [0.477-0.482] |  |
| 4096 | 4 | 64 | shared | 0.719 [0.708-0.740] | 0.615 [0.594-0.642] | 0.211 [0.209-0.213] | 0.125 [0.125-0.125] | 0.875 [0.833-0.942] | 21.5 [21.2-21.7] | 0.0690 [0.0686-0.0697] | 0.151 [0.150-0.152] | 0.32 |
| 4096 | 64 | 1 | eager | 30.0 [29.9-30.0] | 0.552 [0.548-0.560] | n/a | 49.8 [49.6-50.1] | 22.2 [22.1-22.5] | 737 [732-739] | 0.117 [0.116-0.119] | 5.11 [5.10-5.13] |  |
| 4096 | 64 | 1 | shared | 0.727 [0.723-0.736] | 0.590 [0.580-0.597] | n/a | 0.0833 [0.0833-0.0854] | 0.574 [0.566-0.579] | 39.1 [38.9-39.3] | 0.0710 [0.0681-0.0719] | 0.216 [0.211-0.217] | 0.04 |
| 4096 | 64 | 64 | eager | 29.9 [29.8-30.1] | 0.543 [0.537-0.550] | 0.211 [0.211-0.212] | 50.4 [50.1-50.7] | 22.5 [22.4-22.7] | 745 [743-748] | 0.117 [0.115-0.121] | 6.00 [5.99-6.01] |  |
| 4096 | 64 | 64 | shared | 0.729 [0.723-0.733] | 0.587 [0.577-0.600] | 0.212 [0.211-0.213] | 0.0820 [0.0807-0.0833] | 0.844 [0.832-0.852] | 45.4 [45.3-45.7] | 0.0723 [0.0689-0.0733] | 1.09 [1.08-1.09] | 0.18 |
| 65536 | 4 | 1 | eager | 444 [443-446] | 3.41 [3.35-5.18] | n/a | 851 [849-853] | 370 [368-371] | 1028 [1024-1033] | 1.94 [1.93-1.95] | 7.21 [7.20-7.22] |  |
| 65536 | 4 | 1 | shared | 14.2 [14.1-14.2] | 3.53 [3.27-7.74] | n/a | 0.145 [0.125-0.146] | 7.25 [7.17-7.36] | 328 [327-329] | 1.11 [1.11-1.12] | 1.53 [1.52-1.54] | 0.21 |
| 65536 | 4 | 64 | eager | 444 [443-447] | 3.43 [2.78-7.19] | 0.687 [0.637-0.720] | 853 [851-856] | 370 [368-373] | 1025 [1021-1035] | 1.94 [1.93-1.95] | 7.38 [7.36-7.40] |  |
| 65536 | 4 | 64 | shared | 14.2 [14.2-14.2] | 3.27 [3.00-5.91] | 0.645 [0.610-0.712] | 0.125 [0.125-0.146] | 7.65 [7.46-7.78] | 329 [328-334] | 1.12 [1.11-1.13] | 1.70 [1.68-1.73] | 0.23 |
| 65536 | 64 | 1 | eager | 550 [545-557] | 25.2 [20.3-27.9] | n/a | 1162 [1154-1180] | 417 [413-421] | 12209 [12097-12253] | 2.02 [1.96-2.06] | 102 [101-102] |  |
| 65536 | 64 | 1 | shared | 14.9 [14.4-15.2] | 30.0 [26.0-30.7] | n/a | 0.0833 [0.0820-0.0875] | 7.70 [7.37-8.01] | 565 [557-573] | 1.18 [1.11-1.20] | 4.80 [4.58-4.96] | 0.05 |
| 65536 | 64 | 64 | eager | 549 [545-553] | 27.1 [25.2-29.3] | 2.21 [2.16-2.28] | 1200 [1185-1211] | 419 [417-421] | 12196 [12114-12260] | 1.99 [1.95-2.07] | 112 [111-112] |  |
| 65536 | 64 | 64 | shared | 14.8 [14.3-15.2] | 29.4 [25.7-31.1] | 2.23 [1.80-2.38] | 0.0846 [0.0825-0.0984] | 7.91 [7.75-8.15] | 574 [569-584] | 1.18 [1.11-1.20] | 14.0 [11.8-14.5] | 0.12 |

| P | N | T | mode | peak live bytes | fork copied | KEEP copied | mutation copied |
|---:|---:|---:|---|---:|---:|---:|---:|
| 256 | 4 | 1 | eager | 5536 | 4224 | 2120 | 0 |
| 256 | 4 | 1 | shared | 1440 | 0 | 0 | 128 |
| 256 | 4 | 64 | eager | 6304 | 4224 | 2624 | 0 |
| 256 | 4 | 64 | shared | 2208 | 0 | 0 | 128 |
| 256 | 64 | 1 | eager | 72736 | 67584 | 33920 | 0 |
| 256 | 64 | 1 | shared | 7200 | 0 | 0 | 2048 |
| 256 | 64 | 64 | eager | 85024 | 67584 | 41984 | 0 |
| 256 | 64 | 64 | shared | 19488 | 0 | 0 | 2048 |
| 4096 | 4 | 1 | eager | 82336 | 65664 | 32840 | 0 |
| 4096 | 4 | 1 | shared | 16800 | 0 | 0 | 128 |
| 4096 | 4 | 64 | eager | 83104 | 65664 | 33344 | 0 |
| 4096 | 4 | 64 | shared | 17568 | 0 | 0 | 128 |
| 4096 | 64 | 1 | eager | 1071136 | 1050624 | 525440 | 0 |
| 4096 | 64 | 1 | shared | 22560 | 0 | 0 | 2048 |
| 4096 | 64 | 64 | eager | 1083424 | 1050624 | 533504 | 0 |
| 4096 | 64 | 64 | shared | 34848 | 0 | 0 | 2048 |
| 65536 | 4 | 1 | eager | 1311136 | 1048704 | 524360 | 0 |
| 65536 | 4 | 1 | shared | 262560 | 0 | 0 | 128 |
| 65536 | 4 | 64 | eager | 1311904 | 1048704 | 524864 | 0 |
| 65536 | 4 | 64 | shared | 263328 | 0 | 0 | 128 |
| 65536 | 64 | 1 | eager | 17045536 | 16779264 | 8389760 | 0 |
| 65536 | 64 | 1 | shared | 268320 | 0 | 0 | 2048 |
| 65536 | 64 | 64 | eager | 17057824 | 16779264 | 8397824 | 0 |
| 65536 | 64 | 64 | shared | 280608 | 0 | 0 | 2048 |

#### recurrent_width 4, attention_page_tokens 256

| P | N | T | mode | fork µs/op | first advance µs/op | steady advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | prefix build ms | total ms | total S/E |
|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|
| 256 | 4 | 1 | eager | 0.375 [0.354-0.402] | 0.458 [0.438-0.504] | n/a | 0.812 [0.791-0.888] | 0.354 [0.321-0.367] | 1.00 [0.93-1.07] | 0.00400 [0.00392-0.00411] | 0.0106 [0.0105-0.0111] |  |
| 256 | 4 | 1 | shared | 0.125 [0.115-0.142] | 0.510 [0.490-0.548] | n/a | 0.104 [0.104-0.125] | 0.271 [0.250-0.292] | 0.834 [0.791-0.900] | 0.00342 [0.00337-0.00353] | 0.00758 [0.00746-0.00779] | 0.71 |
| 256 | 4 | 64 | eager | 0.375 [0.354-0.386] | 0.458 [0.438-0.475] | 0.195 [0.195-0.197] | 0.834 [0.779-0.855] | 0.354 [0.333-0.375] | 1.04 [1.00-1.07] | 0.00400 [0.00385-0.00404] | 0.0600 [0.0596-0.0604] |  |
| 256 | 4 | 64 | shared | 0.136 [0.125-0.146] | 0.531 [0.510-0.548] | 0.196 [0.196-0.197] | 0.104 [0.104-0.117] | 0.271 [0.250-0.271] | 0.833 [0.792-0.875] | 0.00342 [0.00337-0.00348] | 0.0571 [0.0569-0.0593] | 0.95 |
| 256 | 64 | 1 | eager | 0.337 [0.332-0.343] | 0.401 [0.398-0.406] | n/a | 0.802 [0.792-0.807] | 0.352 [0.349-0.356] | 12.2 [12.1-12.5] | 0.00417 [0.00403-0.00421] | 0.101 [0.100-0.101] |  |
| 256 | 64 | 1 | shared | 0.0794 [0.0781-0.0807] | 0.473 [0.468-0.476] | n/a | 0.0807 [0.0794-0.0820] | 0.237 [0.234-0.240] | 8.21 [8.14-8.28] | 0.00354 [0.00346-0.00363] | 0.0572 [0.0568-0.0576] | 0.57 |
| 256 | 64 | 64 | eager | 0.339 [0.335-0.344] | 0.402 [0.398-0.407] | 0.195 [0.194-0.195] | 0.818 [0.809-0.822] | 0.350 [0.346-0.356] | 12.3 [12.1-12.5] | 0.00417 [0.00413-0.00425] | 0.887 [0.886-0.889] |  |
| 256 | 64 | 64 | shared | 0.0801 [0.0790-0.0807] | 0.471 [0.467-0.478] | 0.195 [0.195-0.197] | 0.0807 [0.0794-0.0836] | 0.237 [0.233-0.240] | 8.29 [8.08-8.40] | 0.00354 [0.00350-0.00358] | 0.845 [0.842-0.851] | 0.95 |
| 4096 | 4 | 1 | eager | 2.46 [2.42-2.52] | 0.448 [0.427-0.469] | n/a | 4.56 [4.48-4.67] | 1.69 [1.62-1.71] | 5.17 [5.10-5.38] | 0.0447 [0.0445-0.0449] | 0.0741 [0.0737-0.0744] |  |
| 4096 | 4 | 1 | shared | 0.125 [0.125-0.146] | 0.562 [0.531-0.573] | n/a | 0.104 [0.092-0.125] | 0.312 [0.291-0.312] | 2.25 [2.08-2.36] | 0.0405 [0.0405-0.0407] | 0.0463 [0.0462-0.0466] | 0.63 |
| 4096 | 4 | 64 | eager | 2.44 [2.41-2.49] | 0.458 [0.431-0.475] | 0.195 [0.195-0.198] | 4.52 [4.46-4.62] | 1.65 [1.59-1.71] | 5.21 [5.10-5.34] | 0.0447 [0.0445-0.0448] | 0.123 [0.123-0.124] |  |
| 4096 | 4 | 64 | shared | 0.125 [0.125-0.142] | 0.562 [0.535-0.594] | 0.196 [0.195-0.197] | 0.104 [0.104-0.125] | 0.292 [0.291-0.312] | 2.29 [2.18-2.40] | 0.0405 [0.0405-0.0407] | 0.0957 [0.0955-0.0961] | 0.78 |
| 4096 | 64 | 1 | eager | 2.88 [2.85-2.89] | 0.438 [0.429-0.446] | n/a | 4.72 [4.68-4.84] | 1.89 [1.88-1.93] | 65.5 [64.9-66.2] | 0.0456 [0.0450-0.0465] | 0.536 [0.532-0.541] |  |
| 4096 | 64 | 1 | shared | 0.0977 [0.0970-0.1000] | 0.511 [0.488-0.516] | n/a | 0.0820 [0.0794-0.0833] | 0.260 [0.253-0.263] | 10.2 [10.2-10.4] | 0.0416 [0.0406-0.0419] | 0.102 [0.099-0.102] | 0.19 |
| 4096 | 64 | 64 | eager | 2.81 [2.79-2.86] | 0.434 [0.428-0.443] | 0.195 [0.194-0.196] | 4.69 [4.67-4.76] | 1.87 [1.86-1.89] | 65.1 [64.6-65.4] | 0.0458 [0.0451-0.0466] | 1.32 [1.31-1.33] |  |
| 4096 | 64 | 64 | shared | 0.101 [0.099-0.102] | 0.506 [0.484-0.513] | 0.195 [0.194-0.196] | 0.0833 [0.0820-0.0847] | 0.258 [0.253-0.262] | 10.2 [10.2-10.3] | 0.0419 [0.0410-0.0421] | 0.886 [0.882-0.891] | 0.67 |
| 65536 | 4 | 1 | eager | 42.4 [41.9-43.0] | 0.760 [0.729-0.865] | n/a | 71.9 [70.9-73.1] | 26.9 [26.6-27.4] | 80.9 [79.9-82.5] | 0.710 [0.707-0.719] | 1.16 [1.15-1.18] |  |
| 65536 | 4 | 1 | shared | 0.771 [0.731-0.806] | 0.771 [0.733-0.867] | n/a | 0.125 [0.104-0.138] | 0.708 [0.675-0.750] | 25.7 [25.2-26.5] | 0.641 [0.637-0.642] | 0.675 [0.670-0.677] | 0.58 |
| 65536 | 4 | 64 | eager | 42.1 [41.7-42.5] | 0.740 [0.708-0.779] | 0.198 [0.197-0.199] | 70.9 [70.4-71.6] | 26.7 [26.5-27.2] | 79.8 [78.6-80.7] | 0.709 [0.707-0.714] | 1.21 [1.20-1.21] |  |
| 65536 | 4 | 64 | shared | 0.719 [0.696-0.760] | 0.729 [0.692-0.802] | 0.198 [0.197-0.199] | 0.125 [0.113-0.146] | 0.708 [0.688-0.730] | 25.5 [25.2-26.1] | 0.639 [0.637-0.645] | 0.722 [0.719-0.730] | 0.60 |
| 65536 | 64 | 1 | eager | 46.4 [46.0-48.2] | 0.659 [0.634-0.732] | n/a | 86.0 [80.8-94.6] | 28.9 [28.2-31.1] | 957 [946-995] | 0.726 [0.710-0.733] | 8.33 [8.16-8.79] |  |
| 65536 | 64 | 1 | shared | 0.745 [0.724-0.795] | 0.674 [0.640-0.712] | n/a | 0.0833 [0.0820-0.0846] | 0.603 [0.593-0.627] | 43.8 [43.2-45.1] | 0.656 [0.635-0.661] | 0.814 [0.788-0.825] | 0.10 |
| 65536 | 64 | 64 | eager | 46.4 [46.0-47.0] | 0.645 [0.630-0.677] | 0.195 [0.194-0.196] | 86.3 [80.8-88.1] | 28.5 [27.8-29.3] | 955 [941-970] | 0.713 [0.706-0.735] | 9.13 [8.94-9.27] |  |
| 65536 | 64 | 64 | shared | 0.738 [0.726-0.758] | 0.658 [0.632-0.672] | 0.195 [0.194-0.196] | 0.0808 [0.0807-0.0833] | 0.598 [0.586-0.615] | 43.5 [42.9-44.5] | 0.655 [0.636-0.659] | 1.60 [1.57-1.60] | 0.17 |

| P | N | T | mode | peak live bytes | fork copied | KEEP copied | mutation copied |
|---:|---:|---:|---|---:|---:|---:|---:|
| 256 | 4 | 1 | eager | 9376 | 4224 | 2120 | 0 |
| 256 | 4 | 1 | shared | 5280 | 0 | 0 | 128 |
| 256 | 4 | 64 | eager | 9376 | 4224 | 2624 | 0 |
| 256 | 4 | 64 | shared | 5280 | 0 | 0 | 128 |
| 256 | 64 | 1 | eager | 134176 | 67584 | 33920 | 0 |
| 256 | 64 | 1 | shared | 68640 | 0 | 0 | 2048 |
| 256 | 64 | 64 | eager | 134176 | 67584 | 41984 | 0 |
| 256 | 64 | 64 | shared | 68640 | 0 | 0 | 2048 |
| 4096 | 4 | 1 | eager | 86176 | 65664 | 32840 | 0 |
| 4096 | 4 | 1 | shared | 20640 | 0 | 0 | 128 |
| 4096 | 4 | 64 | eager | 86176 | 65664 | 33344 | 0 |
| 4096 | 4 | 64 | shared | 20640 | 0 | 0 | 128 |
| 4096 | 64 | 1 | eager | 1132576 | 1050624 | 525440 | 0 |
| 4096 | 64 | 1 | shared | 84000 | 0 | 0 | 2048 |
| 4096 | 64 | 64 | eager | 1132576 | 1050624 | 533504 | 0 |
| 4096 | 64 | 64 | shared | 84000 | 0 | 0 | 2048 |
| 65536 | 4 | 1 | eager | 1314976 | 1048704 | 524360 | 0 |
| 65536 | 4 | 1 | shared | 266400 | 0 | 0 | 128 |
| 65536 | 4 | 64 | eager | 1314976 | 1048704 | 524864 | 0 |
| 65536 | 4 | 64 | shared | 266400 | 0 | 0 | 128 |
| 65536 | 64 | 1 | eager | 17106976 | 16779264 | 8389760 | 0 |
| 65536 | 64 | 1 | shared | 329760 | 0 | 0 | 2048 |
| 65536 | 64 | 64 | eager | 17106976 | 16779264 | 8397824 | 0 |
| 65536 | 64 | 64 | shared | 329760 | 0 | 0 | 2048 |

#### recurrent_width 4096, attention_page_tokens 16

| P | N | T | mode | fork µs/op | first advance µs/op | steady advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | prefix build ms | total ms | total S/E |
|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|
| 256 | 4 | 1 | eager | 3.40 [2.63-3.46] | 9.03 [8.95-9.48] | n/a | 5.38 [4.97-5.60] | 1.54 [1.49-1.60] | 4.75 [4.60-4.90] | 0.744 [0.741-0.752] | 0.813 [0.808-0.820] |  |
| 256 | 4 | 1 | shared | 0.136 [0.135-0.183] | 5.24 [5.18-5.30] | n/a | 0.125 [0.104-0.125] | 0.334 [0.300-0.354] | 2.12 [2.12-2.25] | 0.733 [0.728-0.743] | 0.758 [0.752-0.767] | 0.93 |
| 256 | 4 | 64 | eager | 2.65 [2.55-3.37] | 9.00 [8.94-9.25] | 8.32 [8.25-8.50] | 4.90 [4.84-5.12] | 1.77 [1.75-1.83] | 5.42 [5.31-5.53] | 0.746 [0.741-0.752] | 2.91 [2.89-2.96] |  |
| 256 | 4 | 64 | shared | 0.156 [0.156-0.173] | 5.21 [5.15-5.25] | 7.98 [7.95-8.10] | 0.104 [0.104-0.125] | 0.645 [0.613-0.646] | 2.50 [2.46-2.59] | 0.735 [0.730-0.746] | 2.78 [2.76-2.80] | 0.96 |
| 256 | 64 | 1 | eager | 2.40 [2.33-2.45] | 10.0 [9.9-10.7] | n/a | 6.78 [6.48-7.09] | 1.54 [1.53-1.57] | 53.9 [53.7-54.1] | 0.748 [0.743-0.753] | 1.86 [1.85-1.93] |  |
| 256 | 64 | 1 | shared | 0.0983 [0.0970-0.0994] | 4.03 [4.01-4.10] | n/a | 0.0807 [0.0799-0.0820] | 0.264 [0.262-0.269] | 10.3 [10.2-10.6] | 0.734 [0.730-0.739] | 1.02 [1.02-1.03] | 0.55 |
| 256 | 64 | 64 | eager | 2.45 [2.38-2.48] | 10.3 [10.0-11.8] | 9.76 [9.68-9.82] | 7.53 [7.42-7.92] | 1.85 [1.83-1.87] | 62.8 [62.1-68.3] | 0.748 [0.742-0.760] | 41.4 [41.0-41.8] |  |
| 256 | 64 | 64 | shared | 0.101 [0.098-0.108] | 4.04 [4.00-4.10] | 9.74 [9.68-9.82] | 0.0846 [0.0807-0.0888] | 0.542 [0.531-0.572] | 19.5 [18.2-22.6] | 0.735 [0.731-0.746] | 40.3 [40.1-40.7] | 0.97 |
| 4096 | 4 | 1 | eager | 26.0 [25.8-26.2] | 10.5 [10.3-11.8] | n/a | 49.2 [48.9-52.0] | 21.6 [21.4-22.1] | 62.1 [61.3-62.7] | 11.7 [11.7-11.8] | 12.1 [12.1-12.1] |  |
| 4096 | 4 | 1 | shared | 0.740 [0.712-0.788] | 4.42 [4.31-4.50] | n/a | 0.125 [0.113-0.125] | 0.708 [0.666-0.721] | 21.4 [21.1-21.7] | 11.7 [11.7-11.7] | 11.7 [11.7-11.7] | 0.97 |
| 4096 | 4 | 64 | eager | 25.8 [25.6-26.0] | 10.3 [10.2-12.0] | 8.52 [8.43-8.64] | 49.8 [49.5-50.1] | 22.0 [21.7-22.3] | 62.4 [61.9-63.1] | 11.7 [11.7-11.8] | 14.3 [14.2-14.3] |  |
| 4096 | 4 | 64 | shared | 0.750 [0.706-0.781] | 4.49 [4.37-4.60] | 8.57 [8.40-8.69] | 0.125 [0.113-0.125] | 0.980 [0.958-1.062] | 21.8 [21.6-22.1] | 11.7 [11.7-11.7] | 13.9 [13.8-13.9] | 0.98 |
| 4096 | 64 | 1 | eager | 30.8 [30.5-31.1] | 12.1 [11.0-13.4] | n/a | 51.0 [50.6-51.4] | 22.3 [22.2-22.6] | 734 [731-741] | 11.8 [11.7-11.8] | 17.6 [17.5-17.7] |  |
| 4096 | 64 | 1 | shared | 0.728 [0.719-0.783] | 4.17 [4.12-4.21] | n/a | 0.0820 [0.0807-0.0841] | 0.599 [0.589-0.607] | 40.4 [39.9-40.8] | 11.7 [11.7-11.7] | 12.1 [12.1-12.1] | 0.69 |
| 4096 | 64 | 64 | eager | 30.7 [30.5-31.1] | 11.6 [10.6-16.3] | 9.71 [9.68-9.73] | 51.7 [51.4-52.0] | 22.6 [22.5-22.7] | 743 [740-747] | 11.7 [11.7-11.8] | 56.7 [56.6-57.1] |  |
| 4096 | 64 | 64 | shared | 0.733 [0.726-0.770] | 4.19 [4.13-4.34] | 9.69 [9.68-9.71] | 0.0820 [0.0807-0.0854] | 0.863 [0.853-0.882] | 47.2 [46.5-50.2] | 11.7 [11.7-11.7] | 51.2 [51.1-51.3] | 0.90 |
| 65536 | 4 | 1 | eager | 452 [445-461] | 26.4 [24.1-32.4] | n/a | 861 [854-870] | 371 [369-377] | 1028 [1024-1036] | 188 [187-188] | 193 [193-193] |  |
| 65536 | 4 | 1 | shared | 14.3 [14.2-14.8] | 7.89 [6.94-9.18] | n/a | 0.145 [0.113-0.200] | 7.65 [7.55-8.38] | 333 [329-345] | 187 [187-188] | 187 [187-189] | 0.97 |
| 65536 | 4 | 64 | eager | 447 [444-457] | 26.2 [20.3-30.3] | 9.56 [9.43-9.75] | 855 [851-863] | 371 [369-373] | 1029 [1027-1035] | 188 [188-188] | 195 [195-196] |  |
| 65536 | 4 | 64 | shared | 14.2 [14.2-14.3] | 7.34 [6.96-7.63] | 9.51 [9.43-9.60] | 0.146 [0.125-0.179] | 8.00 [7.82-8.27] | 331 [329-333] | 187 [187-187] | 190 [189-190] | 0.97 |
| 65536 | 64 | 1 | eager | 543 [532-554] | 27.8 [24.7-34.3] | n/a | 1029 [981-1101] | 398 [394-424] | 12126 [11964-12239] | 188 [188-188] | 282 [280-288] |  |
| 65536 | 64 | 1 | shared | 14.8 [14.6-15.0] | 9.53 [9.30-11.07] | n/a | 0.0833 [0.0820-0.0888] | 7.71 [7.53-7.84] | 567 [563-572] | 187 [187-187] | 189 [189-189] | 0.67 |
| 65536 | 64 | 64 | eager | 541 [536-553] | 27.9 [24.8-34.2] | 12.0 [11.6-13.1] | 1139 [1079-1154] | 409 [404-412] | 12120 [12049-12191] | 188 [187-188] | 333 [331-340] |  |
| 65536 | 64 | 64 | shared | 14.8 [14.5-15.1] | 9.41 [9.29-10.73] | 11.6 [10.7-11.9] | 0.0912 [0.0826-0.1000] | 8.03 [7.90-8.22] | 578 [572-585] | 187 [187-187] | 236 [232-237] | 0.71 |

| P | N | T | mode | peak live bytes | fork copied | KEEP copied | mutation copied |
|---:|---:|---:|---|---:|---:|---:|---:|
| 256 | 4 | 1 | eager | 169216 | 135168 | 67592 | 0 |
| 256 | 4 | 1 | shared | 165120 | 0 | 0 | 131072 |
| 256 | 4 | 64 | eager | 169984 | 135168 | 68096 | 0 |
| 256 | 4 | 64 | shared | 165888 | 0 | 0 | 131072 |
| 256 | 64 | 1 | eager | 2200576 | 2162688 | 1081472 | 0 |
| 256 | 64 | 1 | shared | 2135040 | 0 | 0 | 2097152 |
| 256 | 64 | 64 | eager | 2212864 | 2162688 | 1089536 | 0 |
| 256 | 64 | 64 | shared | 2147328 | 0 | 0 | 2097152 |
| 4096 | 4 | 1 | eager | 246016 | 196608 | 98312 | 0 |
| 4096 | 4 | 1 | shared | 180480 | 0 | 0 | 131072 |
| 4096 | 4 | 64 | eager | 246784 | 196608 | 98816 | 0 |
| 4096 | 4 | 64 | shared | 181248 | 0 | 0 | 131072 |
| 4096 | 64 | 1 | eager | 3198976 | 3145728 | 1572992 | 0 |
| 4096 | 64 | 1 | shared | 2150400 | 0 | 0 | 2097152 |
| 4096 | 64 | 64 | eager | 3211264 | 3145728 | 1581056 | 0 |
| 4096 | 64 | 64 | shared | 2162688 | 0 | 0 | 2097152 |
| 65536 | 4 | 1 | eager | 1474816 | 1179648 | 589832 | 0 |
| 65536 | 4 | 1 | shared | 426240 | 0 | 0 | 131072 |
| 65536 | 4 | 64 | eager | 1475584 | 1179648 | 590336 | 0 |
| 65536 | 4 | 64 | shared | 427008 | 0 | 0 | 131072 |
| 65536 | 64 | 1 | eager | 19173376 | 18874368 | 9437312 | 0 |
| 65536 | 64 | 1 | shared | 2396160 | 0 | 0 | 2097152 |
| 65536 | 64 | 64 | eager | 19185664 | 18874368 | 9445376 | 0 |
| 65536 | 64 | 64 | shared | 2408448 | 0 | 0 | 2097152 |

#### recurrent_width 4096, attention_page_tokens 256

| P | N | T | mode | fork µs/op | first advance µs/op | steady advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | prefix build ms | total ms | total S/E |
|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|
| 256 | 4 | 1 | eager | 2.00 [1.18-2.08] | 8.57 [8.50-8.61] | n/a | 1.96 [1.88-2.01] | 0.354 [0.333-0.388] | 1.08 [1.00-1.12] | 0.739 [0.732-0.743] | 0.785 [0.776-0.790] |  |
| 256 | 4 | 1 | shared | 0.125 [0.125-0.136] | 5.20 [5.16-5.33] | n/a | 0.125 [0.104-0.125] | 0.334 [0.312-0.354] | 0.875 [0.808-0.959] | 0.731 [0.727-0.735] | 0.754 [0.750-0.757] | 0.96 |
| 256 | 4 | 64 | eager | 2.01 [1.20-2.11] | 8.58 [8.53-8.66] | 7.98 [7.91-8.07] | 2.42 [2.02-2.50] | 0.375 [0.354-0.396] | 1.04 [0.98-1.08] | 0.740 [0.735-0.749] | 2.80 [2.78-2.82] |  |
| 256 | 4 | 64 | shared | 0.136 [0.125-0.152] | 5.24 [5.19-5.33] | 7.91 [7.83-8.07] | 0.125 [0.104-0.146] | 0.354 [0.312-0.354] | 0.875 [0.792-0.917] | 0.729 [0.726-0.738] | 2.75 [2.72-2.79] | 0.98 |
| 256 | 64 | 1 | eager | 0.898 [0.891-0.959] | 9.96 [9.89-10.35] | n/a | 4.22 [3.61-4.47] | 0.359 [0.357-0.365] | 13.2 [13.1-13.7] | 0.739 [0.734-0.748] | 1.59 [1.58-1.63] |  |
| 256 | 64 | 1 | shared | 0.0833 [0.0820-0.0857] | 4.05 [4.04-4.16] | n/a | 0.0808 [0.0794-0.0820] | 0.255 [0.251-0.261] | 9.25 [9.21-9.55] | 0.733 [0.729-0.738] | 1.02 [1.01-1.02] | 0.64 |
| 256 | 64 | 64 | eager | 0.926 [0.896-0.970] | 10.4 [10.1-10.8] | 9.68 [9.67-9.88] | 3.80 [3.01-4.38] | 0.379 [0.367-0.389] | 13.5 [13.2-17.0] | 0.744 [0.739-0.748] | 40.6 [40.6-41.7] |  |
| 256 | 64 | 64 | shared | 0.0820 [0.0810-0.0846] | 4.10 [4.07-4.15] | 9.68 [9.66-9.73] | 0.0820 [0.0807-0.0828] | 0.264 [0.260-0.276] | 9.83 [9.46-13.58] | 0.732 [0.727-0.736] | 40.0 [40.0-40.3] | 0.99 |
| 4096 | 4 | 1 | eager | 3.93 [3.80-4.06] | 10.0 [9.9-10.2] | n/a | 5.73 [5.68-5.88] | 1.75 [1.73-1.83] | 5.17 [5.10-5.30] | 11.7 [11.6-11.7] | 11.7 [11.7-11.8] |  |
| 4096 | 4 | 1 | shared | 0.177 [0.156-0.204] | 5.06 [4.91-5.19] | n/a | 0.104 [0.104-0.125] | 0.354 [0.342-0.375] | 2.33 [2.29-2.40] | 11.6 [11.6-11.7] | 11.6 [11.6-11.7] | 0.99 |
| 4096 | 4 | 64 | eager | 3.93 [3.84-4.10] | 10.0 [10.0-10.2] | 8.14 [8.02-8.23] | 5.77 [5.64-5.99] | 1.75 [1.73-1.81] | 5.17 [5.10-5.23] | 11.7 [11.6-11.7] | 13.8 [13.7-13.8] |  |
| 4096 | 4 | 64 | shared | 0.167 [0.156-0.190] | 5.07 [5.02-5.12] | 7.95 [7.87-8.04] | 0.125 [0.112-0.146] | 0.354 [0.342-0.375] | 2.38 [2.35-2.44] | 11.6 [11.6-11.7] | 13.7 [13.6-13.7] | 0.99 |
| 4096 | 64 | 1 | eager | 3.50 [3.45-3.67] | 10.3 [10.0-11.3] | n/a | 7.67 [7.56-8.30] | 1.93 [1.91-1.99] | 66.7 [66.2-68.2] | 11.7 [11.6-11.7] | 12.9 [12.9-13.0] |  |
| 4096 | 64 | 1 | shared | 0.0990 [0.0973-0.1013] | 4.08 [4.02-4.14] | n/a | 0.0807 [0.0799-0.0815] | 0.271 [0.268-0.274] | 11.4 [11.2-11.5] | 11.7 [11.6-11.7] | 11.9 [11.9-12.0] | 0.92 |
| 4096 | 64 | 64 | eager | 3.55 [3.47-3.62] | 10.2 [10.1-12.1] | 9.68 [9.66-9.70] | 8.10 [7.88-8.58] | 2.00 [1.96-2.11] | 67.3 [66.4-67.9] | 11.7 [11.7-11.7] | 52.0 [51.9-52.2] |  |
| 4096 | 64 | 64 | shared | 0.102 [0.098-0.119] | 4.12 [4.02-4.28] | 9.67 [9.66-9.95] | 0.0833 [0.0820-0.0846] | 0.277 [0.273-0.285] | 12.2 [11.6-15.9] | 11.7 [11.6-11.7] | 50.9 [50.9-52.1] | 0.98 |
| 65536 | 4 | 1 | eager | 45.7 [44.2-48.3] | 19.9 [15.9-27.5] | n/a | 76.1 [73.9-80.5] | 28.2 [27.8-29.2] | 84.1 [82.9-85.8] | 186 [186-187] | 187 [187-187] |  |
| 65536 | 4 | 1 | shared | 0.771 [0.754-0.994] | 4.81 [4.48-5.09] | n/a | 0.125 [0.104-0.125] | 0.750 [0.688-0.938] | 28.2 [26.9-30.1] | 186 [186-187] | 187 [186-187] | 1.00 |
| 65536 | 4 | 64 | eager | 44.8 [44.1-48.7] | 20.7 [17.4-23.5] | 9.10 [8.93-9.31] | 76.7 [74.8-82.1] | 28.5 [28.4-30.2] | 84.7 [83.6-86.5] | 186 [186-187] | 189 [189-189] |  |
| 65536 | 4 | 64 | shared | 0.854 [0.731-0.969] | 4.95 [4.67-5.24] | 8.67 [8.52-8.76] | 0.125 [0.125-0.146] | 0.791 [0.717-1.033] | 30.5 [28.7-33.8] | 186 [186-187] | 189 [188-189] | 1.00 |
| 65536 | 64 | 1 | eager | 50.5 [49.1-55.7] | 26.9 [22.5-32.2] | n/a | 85.1 [81.2-98.9] | 29.6 [28.6-32.4] | 965 [955-1008] | 186 [186-187] | 196 [196-197] |  |
| 65536 | 64 | 1 | shared | 0.795 [0.742-0.872] | 4.69 [4.42-4.81] | n/a | 0.0820 [0.0807-0.0867] | 0.639 [0.614-0.669] | 47.2 [46.5-52.2] | 186 [186-188] | 187 [187-188] | 0.95 |
| 65536 | 64 | 64 | eager | 50.2 [49.0-53.0] | 26.6 [22.3-29.0] | 9.86 [9.72-9.89] | 89.5 [83.8-99.9] | 30.6 [28.8-31.6] | 987 [963-1011] | 186 [186-187] | 236 [235-237] |  |
| 65536 | 64 | 64 | shared | 0.795 [0.746-0.902] | 4.59 [4.34-4.79] | 9.83 [9.71-9.90] | 0.0833 [0.0825-0.1065] | 0.660 [0.623-0.782] | 49.5 [46.7-53.0] | 186 [186-186] | 226 [226-227] | 0.96 |

| P | N | T | mode | peak live bytes | fork copied | KEEP copied | mutation copied |
|---:|---:|---:|---|---:|---:|---:|---:|
| 256 | 4 | 1 | eager | 173056 | 135168 | 67592 | 0 |
| 256 | 4 | 1 | shared | 168960 | 0 | 0 | 131072 |
| 256 | 4 | 64 | eager | 173056 | 135168 | 68096 | 0 |
| 256 | 4 | 64 | shared | 168960 | 0 | 0 | 131072 |
| 256 | 64 | 1 | eager | 2262016 | 2162688 | 1081472 | 0 |
| 256 | 64 | 1 | shared | 2196480 | 0 | 0 | 2097152 |
| 256 | 64 | 64 | eager | 2262016 | 2162688 | 1089536 | 0 |
| 256 | 64 | 64 | shared | 2196480 | 0 | 0 | 2097152 |
| 4096 | 4 | 1 | eager | 249856 | 196608 | 98312 | 0 |
| 4096 | 4 | 1 | shared | 184320 | 0 | 0 | 131072 |
| 4096 | 4 | 64 | eager | 249856 | 196608 | 98816 | 0 |
| 4096 | 4 | 64 | shared | 184320 | 0 | 0 | 131072 |
| 4096 | 64 | 1 | eager | 3260416 | 3145728 | 1572992 | 0 |
| 4096 | 64 | 1 | shared | 2211840 | 0 | 0 | 2097152 |
| 4096 | 64 | 64 | eager | 3260416 | 3145728 | 1581056 | 0 |
| 4096 | 64 | 64 | shared | 2211840 | 0 | 0 | 2097152 |
| 65536 | 4 | 1 | eager | 1478656 | 1179648 | 589832 | 0 |
| 65536 | 4 | 1 | shared | 430080 | 0 | 0 | 131072 |
| 65536 | 4 | 64 | eager | 1478656 | 1179648 | 590336 | 0 |
| 65536 | 4 | 64 | shared | 430080 | 0 | 0 | 131072 |
| 65536 | 64 | 1 | eager | 19234816 | 18874368 | 9437312 | 0 |
| 65536 | 64 | 1 | shared | 2457600 | 0 | 0 | 2097152 |
| 65536 | 64 | 64 | eager | 19234816 | 18874368 | 9445376 | 0 |
| 65536 | 64 | 64 | shared | 2457600 | 0 | 0 | 2097152 |


## Run-to-run variation

The full grid was run twice back to back with the same binary; the tables are
from the first run. Comparing the 720 median cells of the two runs: the median
change was 1.1 %, 90 % of cells changed by at most 6.5 %, and the totals
changed by a median of 0.6 % (90 % within 2.4 %). The largest changes were in
sub-10 µs EagerCopy cells: one EagerCopy KEEP median doubled (1.96 to 3.92 µs
at P=256, N=4, T=1, page 256, width 4096), and one EagerCopy total rose 21.6 %
(1.86 to 2.27 ms at P=256, N=64, T=1, page 16, width 4096), which moved that
row's total S/E from 0.55 to 0.45. Every other total S/E ratio stayed within
5 % except P=65536, N=64, T=1, page 256, width 4 (0.10 to 0.09). Each statement
in the reading below holds for both runs.

An earlier exploratory run of the same code with 3 repetitions, about ten
minutes before, showed medians up to about twice as large for the smallest
operations (for example EagerCopy fork at P=256, N=4, T=1, page 16: 3.98 µs
against 1.79 µs here). Variation between runs at different times on this machine, which was on
battery and does not pin threads to performance cores, is therefore larger than
the variation between the two recorded runs. Treat differences of less than
about 2× in sub-microsecond cells as unresolved.

## Reading the numbers

Where Shared is cheaper:

- **fork** is cheaper in every case, but it is not constant-time. Shared fork
  copies the snapshot's page table and increments a reference count per page,
  so it grows with the number of pages: about 0.1 to 0.16 µs at P=256 and about
  14 to 15 µs at P=65536 with 16-token pages (about 0.7 to 0.85 µs with
  256-token pages). EagerCopy fork copies every token and the recurrent state: 444 to
  550 µs at P=65536 with 16-token pages.
- **KEEP** in Shared mode moves the branch's storage into the snapshot and
  measured about 0.08 to 0.15 µs in every case; EagerCopy KEEP copies the branch
  (up to 1200 µs at P=65536, N=64).
- **DISCARD** and **release** are cheaper in every case, because there is less
  private storage to free. The DISCARD gap is small where little is shared
  (P=256 with 256-token pages and width 4096: 0.334 against 0.354 µs).
- **Peak live bytes** are 1.6 % to 56 % of EagerCopy's at width 4, and
  **copied bytes** fall from N×(4P + 8×width) at fork plus a full copy per KEEP
  to N×8×width at the first advance.

Where Shared is slower or no better:

- **First advance** at width 4 is slower in Shared mode in 22 of 24 cases
  (1.01× to 1.32× the EagerCopy median in the recorded run; 20 of 24 in the
  second run). That advance allocates a new recurrent buffer and copies the
  shared state; the remaining cases are within noise. The copy that fork skips
  is paid here, so fork latency alone overstates the saving.
- At width 4096 the Shared first advance is faster (about 4 to 10 µs against
  8.6 to 28 µs). This is a property of this runtime, not of sharing: for failure
  atomicity, every non-empty advance on unshared recurrent state computes in a
  temporary copy of the whole recurrent state and copies it back on success
  (see `advance` in `src/branchforge.cpp`), so an EagerCopy advance also copies
  the recurrent state every time. The Shared first advance replaces that copy
  instead of adding one. These temporary copies are not counted in
  `memory_stats()`.
- **Steady-state advance** is the same in both modes within noise (Shared /
  EagerCopy from 0.93 to 1.02 in both runs). Once a branch owns its tail page
  and recurrent buffer the two modes run the same code.
- **Total workload time** is never higher for Shared in either run, but in 21 of
  48 cases total S/E is 0.90 or more: 19 of the 24 width-4096 cases (the five
  exceptions all have N=64) and the two width-4 cases with P=256, T=64 and
  256-token pages. Where per-token recurrent work dominates (width 4096, T=64),
  or the prefix build dominates (P=65536 at width 4096, about 186 to 188 ms of
  a 187 to 195 ms total for N=4), the storage mode hardly matters. At P=65536,
  N=4, page 256, width 4096 the ratio is 1.00.
- **Peak live bytes at width 4096** are 97 % to 98 % of EagerCopy's at P=256
  (2135040 against 2200576 bytes for N=64, 16-token pages): each sibling's
  private 32 KiB recurrent copy dominates and sharing the attention prefix saves
  little. Even at P=65536, N=64 Shared holds 12.5 % to 12.8 % of EagerCopy's
  peak, almost all of it the 64 recurrent copies.
- Larger pages reduce Shared fork and release cost but raise peak live bytes,
  because pages are counted at full capacity: at P=256, N=4, width 4 Shared
  holds 5280 bytes with 256-token pages against 1440 with 16-token pages.

Observed in both modes: with 16-token pages, steady-state advance per token
grows with P (about 0.2 µs at P=256 to about 2.2 µs at P=65536, N=64), but not
with 256-token pages (about 0.2 µs at every P). This is consistent with
`advance` reserving the page table to the exact size it needs, which
reallocates the whole table each time a branch starts a new page. That
explanation comes from reading the code and was not measured separately.
Since the recorded run, an advance grows the page table geometrically
instead; the benchmark has not been rerun on that code, so the figures above
describe the recorded commit only.

## Sliding-window results

**Provisional.** This run was made while other builds were running on the
same machine (load average about 4 to 5 on 10 cores), on battery. The figures
are expected to be replaced by a run on an otherwise idle machine; see
[regenerating the window results](#regenerating-the-window-results). It is a
separate run from the main grid above, on a later commit, and does not
replace any of the main grid's figures.

| Item | Value |
|---|---|
| Date | 2026-12-03 |
| Machine | Apple M2 Pro (6 performance + 4 efficiency cores), 16 GB memory |
| OS | macOS 26.3.1 (build 25D2128) |
| Power | Running on battery (100 %, discharging); load average about 4.1 to 5.1 from other builds running at the same time |
| Compiler | Apple clang version 17.0.0 (clang-1700.0.13.3), arm64-apple-darwin25.3.0 |
| CMake | 4.5.1 |
| Build | `-DCMAKE_BUILD_TYPE=Release` (`-O3 -DNDEBUG`) with `-isystem <SDK>/usr/include/c++/v1 -Wall -Wextra -Wpedantic -Werror -Wmissing-field-initializers -Wmissing-designated-field-initializers` |
| Source | commit `fa57e48` (the commit that adds the window cases; later commits change documentation only) |
| Command | `./build/branchforge_benchmark --window-only --csv benchmarks/results/window.csv --markdown benchmarks/results/window.md` |
| Repetitions | 1 warmup + 15 measured runs per mode per case, 8 cases |
| Run time | 12.6 s wall time for the window grid alone; 89 to 93 s for a default run of both grids on the same loaded machine |

Everything between the markers below was written by `--markdown` and pasted
unchanged by `scripts/update_window_results.py`.

<!-- window-results:begin -->
Header printed by the run:

```text
branchforge_benchmark 0.5.0
compiler: clang 17.0.0 (clang-1700.0.13.3)
build type: Release (optimized=yes, NDEBUG=yes, sanitizers=no)
mode: full, window cases only
window cases: 8, same workload with window_tokens W set, 1 warmup run per mode per case, 15 measured repetitions per mode, modes interleaved
model: deterministic toy backend, vocabulary 32; single thread; std::chrono::steady_clock
workload: prefix of P tokens -> fork N siblings -> advance each by T tokens, one token per call -> KEEP first N/2, DISCARD the rest -> release all
cells: median [p10-p90] over repetitions; per-op values are phase time / operations in the phase
discard: logical discard and physical free happen in the same synchronous call, so one number covers both
bytes: live = attention pages + recurrent buffers at phase boundaries; copied = memory_stats() deltas after the prefix is built
window bytes: live_window_bytes after all N forks and after all N first advances; copied counters include window rings
...
window check: the same cross-mode check, plus live window bytes of one ring per distinct state, held for all 8 window cases
```

All latency cells are median [p10-p90] over 15 repetitions.

#### Window rows: recurrent_width 4, attention_page_tokens 16

| P | N | T | W | mode | fork µs/op | first advance µs/op | steady advance µs/token | KEEP µs/op | DISCARD µs/op | release µs | prefix build ms | total ms | total S/E | steady W/off |
|---:|---:|---:|---:|---|---|---|---|---|---|---|---|---|---:|---:|
| 4096 | 4 | 64 | 0 | eager | 25.4 [25.1-26.0] | 0.635 [0.619-0.698] | 0.221 [0.220-0.223] | 49.9 [49.5-50.4] | 22.3 [22.2-22.5] | 63.7 [63.3-64.9] | 0.137 [0.135-0.140] | 0.505 [0.502-0.508] |  |  |
| 4096 | 4 | 64 | 0 | shared | 0.729 [0.681-0.750] | 0.625 [0.608-0.710] | 0.222 [0.220-0.227] | 0.146 [0.146-0.179] | 0.875 [0.834-0.908] | 22.1 [21.9-22.3] | 0.0883 [0.0864-0.0956] | 0.174 [0.172-0.182] | 0.34 |  |
| 4096 | 4 | 64 | 256 | eager | 25.8 [25.5-27.1] | 2.54 [2.46-3.04] | 1.99 [1.98-2.14] | 51.5 [51.1-60.0] | 22.8 [22.5-23.2] | 65.0 [63.8-66.3] | 3.57 [3.56-3.69] | 4.41 [4.38-4.56] |  | 8.99 |
| 4096 | 4 | 64 | 256 | shared | 0.844 [0.769-1.339] | 2.78 [2.61-4.13] | 1.99 [1.98-2.33] | 0.208 [0.154-0.454] | 1.17 [1.05-1.58] | 23.5 [22.5-25.6] | 3.53 [3.51-3.69] | 4.12 [4.05-4.34] | 0.93 | 8.98 |
| 4096 | 4 | 64 | 4096 | eager | 28.2 [27.1-30.7] | 28.8 [28.6-29.8] | 28.1 [27.8-28.9] | 55.5 [53.5-59.0] | 23.1 [22.7-24.5] | 66.0 [64.0-69.0] | 28.7 [28.3-29.8] | 36.2 [35.9-37.4] |  | 127.12 |
| 4096 | 4 | 64 | 4096 | shared | 1.02 [0.91-1.13] | 30.2 [29.4-31.2] | 27.9 [27.7-28.3] | 0.292 [0.217-0.542] | 1.40 [1.32-1.80] | 24.3 [23.7-25.9] | 28.5 [28.3-29.4] | 35.7 [35.4-36.7] | 0.99 | 125.65 |
| 4096 | 4 | 64 | 65536 | eager | 39.1 [38.3-44.6] | 28.8 [28.6-30.0] | 28.1 [28.0-28.6] | 69.3 [66.6-75.8] | 23.6 [23.2-24.6] | 67.1 [66.6-69.2] | 28.7 [28.5-28.9] | 36.3 [36.1-36.6] |  | 126.80 |
| 4096 | 4 | 64 | 65536 | shared | 1.00 [0.90-1.23] | 41.9 [40.8-45.1] | 28.1 [28.0-28.7] | 0.333 [0.225-0.604] | 1.98 [1.79-2.71] | 26.0 [24.9-28.5] | 28.4 [28.3-28.7] | 35.7 [35.6-36.2] | 0.99 | 126.61 |
| 4096 | 64 | 64 | 0 | eager | 30.7 [30.2-31.7] | 0.608 [0.591-0.988] | 0.221 [0.219-0.226] | 52.4 [51.4-56.3] | 23.1 [22.9-24.1] | 767 [756-835] | 0.137 [0.134-0.144] | 6.26 [6.15-6.42] |  |  |
| 4096 | 64 | 64 | 0 | shared | 0.792 [0.777-0.837] | 0.639 [0.614-0.712] | 0.220 [0.218-0.223] | 0.121 [0.120-0.127] | 0.876 [0.860-0.908] | 47.2 [46.7-49.5] | 0.0915 [0.0886-0.0974] | 1.15 [1.14-1.17] | 0.18 |  |
| 4096 | 64 | 64 | 256 | eager | 31.2 [30.7-33.3] | 2.44 [2.36-2.58] | 1.99 [1.97-2.01] | 53.6 [52.6-62.6] | 23.7 [23.1-28.5] | 770 [760-800] | 3.62 [3.58-3.69] | 17.2 [16.9-17.6] |  | 9.02 |
| 4096 | 64 | 64 | 256 | shared | 0.811 [0.785-0.884] | 2.62 [2.54-3.03] | 2.00 [1.98-2.04] | 0.143 [0.123-0.164] | 1.18 [1.01-1.34] | 55.1 [51.8-63.3] | 3.54 [3.52-3.59] | 12.0 [11.8-12.1] | 0.70 | 9.09 |
| 4096 | 64 | 64 | 4096 | eager | 32.9 [32.2-33.9] | 28.6 [28.4-29.1] | 28.1 [28.0-28.2] | 57.4 [56.1-60.9] | 23.7 [23.4-26.5] | 770 [759-789] | 28.5 [28.3-28.8] | 149 [148-149] |  | 127.31 |
| 4096 | 64 | 64 | 4096 | shared | 0.905 [0.866-1.022] | 29.6 [29.3-31.3] | 28.1 [27.9-28.3] | 0.163 [0.155-0.172] | 1.32 [1.29-1.41] | 60.7 [59.2-64.8] | 28.4 [28.3-28.6] | 144 [143-144] | 0.97 | 127.88 |
| 4096 | 64 | 64 | 65536 | eager | 44.5 [42.2-52.0] | 29.0 [28.6-30.1] | 28.4 [28.3-28.7] | 72.2 [69.7-83.6] | 24.3 [23.9-25.7] | 788 [780-819] | 28.7 [28.5-28.8] | 152 [151-153] |  | 128.75 |
| 4096 | 64 | 64 | 65536 | shared | 0.865 [0.827-0.944] | 40.8 [39.9-53.7] | 28.3 [28.2-28.7] | 0.167 [0.161-0.173] | 1.91 [1.83-2.09] | 78.2 [76.3-82.6] | 28.4 [28.3-28.5] | 145 [145-148] | 0.96 | 128.78 |

| P | N | T | W | mode | peak live bytes | window bytes after fork | window bytes after first advance | fork copied | KEEP copied | mutation copied |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | 4 | 64 | 0 | eager | 83104 | 0 | 0 | 65664 | 33344 | 0 |
| 4096 | 4 | 64 | 0 | shared | 17568 | 0 | 0 | 0 | 0 | 128 |
| 4096 | 4 | 64 | 256 | eager | 83104 | 10240 | 10240 | 73856 | 37440 | 0 |
| 4096 | 4 | 64 | 256 | shared | 17568 | 2048 | 10240 | 0 | 0 | 8320 |
| 4096 | 4 | 64 | 4096 | eager | 83104 | 163840 | 163840 | 196736 | 98880 | 0 |
| 4096 | 4 | 64 | 4096 | shared | 17568 | 32768 | 163840 | 0 | 0 | 131200 |
| 4096 | 4 | 64 | 65536 | eager | 83104 | 2621440 | 2621440 | 2162816 | 1081920 | 0 |
| 4096 | 4 | 64 | 65536 | shared | 17568 | 524288 | 2621440 | 0 | 0 | 2097280 |
| 4096 | 64 | 64 | 0 | eager | 1083424 | 0 | 0 | 1050624 | 533504 | 0 |
| 4096 | 64 | 64 | 0 | shared | 34848 | 0 | 0 | 0 | 0 | 2048 |
| 4096 | 64 | 64 | 256 | eager | 1083424 | 133120 | 133120 | 1181696 | 599040 | 0 |
| 4096 | 64 | 64 | 256 | shared | 34848 | 2048 | 133120 | 0 | 0 | 133120 |
| 4096 | 64 | 64 | 4096 | eager | 1083424 | 2129920 | 2129920 | 3147776 | 1582080 | 0 |
| 4096 | 64 | 64 | 4096 | shared | 34848 | 32768 | 2129920 | 0 | 0 | 2099200 |
| 4096 | 64 | 64 | 65536 | eager | 1083424 | 34078720 | 34078720 | 34605056 | 17310720 | 0 |
| 4096 | 64 | 64 | 65536 | shared | 34848 | 524288 | 34078720 | 0 | 0 | 33556480 |
<!-- window-results:end -->

### Regenerating the window results

From the repository root, after building as in [reproduce](#reproduce):

```sh
mkdir -p benchmarks/results
./build/branchforge_benchmark --window-only \
  --csv benchmarks/results/window.csv \
  --markdown benchmarks/results/window.md | tee benchmarks/results/window.txt
python3 scripts/update_window_results.py benchmarks/results/window.md
```

The script replaces only the text between the two markers. The environment
table above, the run-to-run paragraph and the figures quoted in the reading
below are edited by hand.

### Window run-to-run variation

The window grid was run twice back to back with the same binary; the tables
are from the first run. Comparing the 128 median latency cells of the two
runs: the median change was 1.0 %, 90 % of cells changed by at most 6.2 %,
and the totals changed by a median of 0.7 % (at most 7.0 %). The largest
change was a Shared KEEP median (0.146 to 0.188 µs at N=4, W=0). Byte counts
were identical in both runs. Each statement in the reading below holds for
both runs.

### Reading the window numbers

These describe this run on this machine only, on the toy backend.

- **Shared fork** measured 0.7 to 1.1 µs per fork at every W, W = 0
  included: the ring is shared, not copied. **EagerCopy fork** copies the
  ring for every sibling and rose from 25.4 µs at W = 0 to 39.1 µs at
  W = 65536 for N=4 (30.7 to 44.5 µs for N=64).
- **First advance**: in Shared mode this is where each sibling copies the
  ring (mutation copied grows by N × W × 8 bytes). At W = 65536 it measured
  41.9 µs (N=4) and 40.8 µs (N=64) against 28.8 and 29.0 µs in EagerCopy
  mode, where an advance on a ring the branch holds alone does not copy it
  (mutation copied 0). At W = 256 and 4096 the Shared first advance was
  within 10 % of EagerCopy's.
- **Steady advance** with the window on was about 9× the window-off figure
  at W = 256 (steady W/off 8.75 to 9.09 over both runs) and 124× to 138× at
  W = 4096 and W = 65536 (125.65 to 128.78 in the recorded run). W = 65536
  is no higher than W = 4096 here because at P=4096, T=64 the convolution
  covers at most 4160 entries either way; this grid does not measure a full
  65536-entry ring. Shared and EagerCopy steady advance
  agree within 1 % in the recorded run and within 6 % in the second.
- **Prefix build** rose from about 0.1 ms with the window off to about 3.6 ms
  at W = 256 and 28.4 to 29.8 ms at W = 4096 and 65536.
- **Total S/E** was 0.34 (N=4) and 0.18 (N=64) with the window off, 0.93 and
  0.70 at W = 256, and 0.96 to 0.99 at W = 4096 and 65536 (second run: 0.35,
  0.18, 0.92, 0.69 and 0.96 to 1.00).
- **Window bytes**: after the forks, Shared mode holds one ring (W × 8 bytes)
  and EagerCopy mode N + 1 rings; after every sibling's first advance both
  modes hold N + 1 rings. At N=64, W = 65536 that is 524288 bytes against
  34078720 bytes (65 rings of 512 KiB) after the forks, and 34078720 bytes in
  both modes after the first advances.
- **EagerCopy KEEP** copies the ring too: 49.9 to 69.3 µs per KEEP from W = 0
  to W = 65536 at N=4. Shared KEEP stayed between 0.11 and 0.36 µs; the
  differences between those sub-microsecond medians are treated as
  unresolved.
- **Peak live bytes** do not change with W because the column excludes
  window bytes by definition.

## Sampling kernel timing

This is a separate measurement, not part of `branchforge_benchmark` and not
of the recorded run above. One run on an Apple M2 Pro (on battery), Apple
Clang 17, `-O3`: the time the internal sampling kernel takes to choose one
token from a logit vector, per sampled token, with temperature 0.8 in every
column except greedy. Logits are bell-shaped (standard deviation about 3.5);
each figure is the median of seven batches after a warm-up batch. The 0.4.0
routine and the current kernel ran in the same process on the same inputs,
the current kernel reusing its working memory between tokens as
`sample_and_advance` does:

| Vocabulary | Kernel | Greedy | T > 0 | top-k 40 | top-p 0.9 |
|---|---|---|---|---|---|
| 128 | 0.4.0 | 0.21 µs | 1.8 µs | 1.4 µs | 3.5 µs |
| 128 | current | 0.17 µs | 1.4 µs | 1.3 µs | 2.8 µs |
| 32k | 0.4.0 | 39 µs | 397 µs | 330 µs | 2.71 ms |
| 32k | current | 39 µs | 350 µs | 90 µs | 422 µs |
| 131k | 0.4.0 | 154 µs | 1.58 ms | 1.16 ms | 12.2 ms |
| 131k | current | 153 µs | 1.40 ms | 0.33 ms | 1.68 ms |

The two kernels choose the same token for every input. The current one finds
the top-p cut with a histogram instead of sorting all candidates and keeps
top-k up to 4096 in a bounded heap; T > 0 without filters still computes every
weight and is only slightly faster. Its working memory is at most 12 bytes
per vocabulary entry plus 96 KiB (about 1.6 MiB at 131k). With fresh working
memory for every token the figures were within 4% of the current row. An
earlier run of the 0.4.0 kernel, with logits of unrecorded shape, measured
0.91 ms rather than 1.16 ms for top-k 40 at 131k; the other 0.4.0 figures
agreed within about 20%. The figures cover only the choice of a token, not
the model computation or the rest of `sample_and_advance`.

## Limits

- Toy model only: the per-token work is far smaller than a real model's, so
  storage costs weigh much more here than they would in real inference.
- One machine (Apple M2 Pro on battery), one compiler, one single-threaded
  process, no GPU, no real model, no comparison with other engines.
- Numbers will differ on other hardware, compilers, allocators and operating
  systems, and between runs at different times on this one (see run-to-run
  variation).
- No zero-copy or constant-time claim is made for any operation, and no
  performance benefit is claimed for real inference.
- The sliding-window figures are provisional: two back-to-back runs, made
  while other builds loaded the machine, of which the tables show the first. They cover one prefix length (P = 4096), one
  page size, one recurrent width and T = 64, and no full ring at W = 65536.
  The window and its convolution are part of the toy model only; they say
  nothing about the attention window of any real model, and the llama.cpp
  backend has no window.
