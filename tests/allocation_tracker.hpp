// Records the largest single allocation made through operator new while
// tracking is on, and injects allocation failures. The replacement allocation
// functions live in allocation_tracker.cpp, which only the executables that
// need them link; they are inert until start_allocation_tracking() or one of
// the failure functions is called.
#pragma once

#include <cstddef>

namespace branchforge_test {

// Resets the record and starts tracking, for every thread.
void start_allocation_tracking() noexcept;

// Stops tracking and returns the largest allocation size, in bytes, requested
// through any form of operator new since the last start.
std::size_t stop_allocation_tracking() noexcept;

// Arms an injected failure, for every thread: the first `skip` allocations
// through operator new succeed, and the next one fails (the throwing forms
// throw std::bad_alloc, the nothrow forms return null). With `persistent`,
// every later allocation fails too, until disarm_allocation_failure().
void fail_allocations_after(std::size_t skip, bool persistent = false) noexcept;

// Disarms the injected failure and returns whether it happened, that is
// whether at least one allocation failed since it was armed.
bool disarm_allocation_failure() noexcept;

// Makes every request for more than `bytes` bytes fail as above, without
// asking the C library (or a sanitizer's allocator) for it. Pass SIZE_MAX to
// turn it off, which is the initial state.
void fail_allocations_larger_than(std::size_t bytes) noexcept;

}  // namespace branchforge_test
