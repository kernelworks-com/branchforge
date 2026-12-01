// Records the largest single allocation made through operator new while
// tracking is on. The replacement allocation functions live in
// allocation_tracker.cpp, which only the executables that need them link;
// they are inert until start_allocation_tracking() is called.
#pragma once

#include <cstddef>

namespace branchforge_test {

// Resets the record and starts tracking, for every thread.
void start_allocation_tracking() noexcept;

// Stops tracking and returns the largest allocation size, in bytes, requested
// through any form of operator new since the last start.
std::size_t stop_allocation_tracking() noexcept;

}  // namespace branchforge_test
