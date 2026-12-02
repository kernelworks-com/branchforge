// Records the largest single allocation made through operator new while
// tracking is on, and injects allocation failures. The replacement allocation
// functions live in allocation_tracker.cpp, which only the executables that
// need them link; they are inert until start_allocation_tracking() or one of
// the failure functions is called.
//
// In a ThreadSanitizer build the replacement functions are not defined: the
// ThreadSanitizer C++ runtime defines the global allocation functions itself
// (on Linux some of them as strong symbols, so a replacement does not link).
// There the tracker can neither observe nor fail allocations, every function
// below is a no-op, and allocation_tracking_available() returns false. Tests
// must check it and report what they skip.
#pragma once

#include <cstddef>

// The one place that decides whether this is a ThreadSanitizer build: GCC
// defines __SANITIZE_THREAD__, Clang answers __has_feature(thread_sanitizer).
#if defined(__SANITIZE_THREAD__)
#define BRANCHFORGE_TEST_THREAD_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define BRANCHFORGE_TEST_THREAD_SANITIZER 1
#endif
#endif
#ifndef BRANCHFORGE_TEST_THREAD_SANITIZER
#define BRANCHFORGE_TEST_THREAD_SANITIZER 0
#endif

namespace branchforge_test {

inline constexpr bool kThreadSanitizerBuild =
    BRANCHFORGE_TEST_THREAD_SANITIZER != 0;

// Whether the replacement allocation functions are in use: checks that a
// probe allocation is recorded and that an armed failure makes one fail.
// Call it while no other thread allocates and no tracking is in progress.
// False in a ThreadSanitizer build; in any other build false means the
// replacement is not working, and a test must fail.
bool allocation_tracking_available() noexcept;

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
