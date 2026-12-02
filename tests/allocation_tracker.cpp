// Replacement global allocation functions that record the largest request
// while tracking is on and inject allocation failures on request (see
// allocation_tracker.hpp).
//
// They are defined in this translation unit only, never inline or in a
// header, so callers cannot see their bodies: a compiler that inlined them
// would see free() applied to memory it attributes to operator new. Every
// form allocates with malloc (or posix_memalign for over-aligned requests)
// and every matching delete releases with free, so the pairs agree on every
// C library. AddressSanitizer intercepts malloc, posix_memalign and free, so
// this works under it as well.
//
// In a ThreadSanitizer build nothing is replaced and the functions of
// allocation_tracker.hpp do nothing (see there); that part is at the end.

#include "allocation_tracker.hpp"

#if !BRANCHFORGE_TEST_THREAD_SANITIZER

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#include <stdlib.h>  // posix_memalign

namespace {

std::atomic<bool> g_tracking{false};
std::atomic<std::size_t> g_largest{0};

void record(std::size_t size) noexcept {
  if (!g_tracking.load(std::memory_order_relaxed)) {
    return;
  }
  std::size_t largest = g_largest.load(std::memory_order_relaxed);
  while (size > largest &&
         !g_largest.compare_exchange_weak(largest, size,
                                          std::memory_order_relaxed)) {
  }
}

// Allocations still allowed to succeed before the injected failure, or -1
// when no failure is armed.
std::atomic<std::int64_t> g_remaining{-1};
std::atomic<bool> g_persistent{false};
std::atomic<bool> g_failed{false};
std::atomic<std::size_t> g_size_limit{std::numeric_limits<std::size_t>::max()};

// Whether this request must fail.
bool inject_failure(std::size_t size) noexcept {
  if (size > g_size_limit.load(std::memory_order_relaxed)) {
    return true;
  }
  std::int64_t remaining = g_remaining.load(std::memory_order_relaxed);
  while (remaining >= 0) {
    if (remaining == 0) {
      if (!g_persistent.load(std::memory_order_relaxed) &&
          !g_remaining.compare_exchange_weak(remaining, -1,
                                             std::memory_order_relaxed)) {
        continue;
      }
      g_failed.store(true, std::memory_order_relaxed);
      return true;
    }
    if (g_remaining.compare_exchange_weak(remaining, remaining - 1,
                                          std::memory_order_relaxed)) {
      return false;
    }
  }
  return false;
}

void* allocate(std::size_t size) noexcept {
  record(size);
  if (inject_failure(size)) {
    return nullptr;
  }
  return std::malloc(size == 0 ? 1 : size);
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) noexcept {
  record(size);
  if (inject_failure(size)) {
    return nullptr;
  }
  std::size_t align = static_cast<std::size_t>(alignment);
  if (align < sizeof(void*)) {
    align = sizeof(void*);
  }
  void* pointer = nullptr;
  if (posix_memalign(&pointer, align, size == 0 ? 1 : size) != 0) {
    return nullptr;
  }
  return pointer;
}

void* allocate_or_throw(std::size_t size) {
  if (void* pointer = allocate(size)) {
    return pointer;
  }
  throw std::bad_alloc();
}

void* allocate_aligned_or_throw(std::size_t size, std::align_val_t alignment) {
  if (void* pointer = allocate_aligned(size, alignment)) {
    return pointer;
  }
  throw std::bad_alloc();
}

}  // namespace

namespace branchforge_test {

bool allocation_tracking_available() noexcept {
  // The size is volatile so that the probe cannot be folded away.
  volatile std::size_t probe_size = 4099;
  start_allocation_tracking();
  void* probe = ::operator new(probe_size, std::nothrow);
  ::operator delete(probe);
  const bool recorded = stop_allocation_tracking() == probe_size;
  fail_allocations_after(0);
  void* refused = ::operator new(probe_size, std::nothrow);
  const bool failed = disarm_allocation_failure();
  ::operator delete(refused);
  return recorded && failed && refused == nullptr;
}

void start_allocation_tracking() noexcept {
  g_largest.store(0, std::memory_order_relaxed);
  g_tracking.store(true, std::memory_order_seq_cst);
}

std::size_t stop_allocation_tracking() noexcept {
  g_tracking.store(false, std::memory_order_seq_cst);
  return g_largest.load(std::memory_order_relaxed);
}

void fail_allocations_after(std::size_t skip, bool persistent) noexcept {
  g_failed.store(false, std::memory_order_seq_cst);
  g_persistent.store(persistent, std::memory_order_seq_cst);
  g_remaining.store(static_cast<std::int64_t>(skip), std::memory_order_seq_cst);
}

bool disarm_allocation_failure() noexcept {
  g_remaining.store(-1, std::memory_order_seq_cst);
  g_persistent.store(false, std::memory_order_seq_cst);
  return g_failed.exchange(false, std::memory_order_seq_cst);
}

void fail_allocations_larger_than(std::size_t bytes) noexcept {
  g_size_limit.store(bytes, std::memory_order_seq_cst);
}

}  // namespace branchforge_test

void* operator new(std::size_t size) { return allocate_or_throw(size); }
void* operator new[](std::size_t size) { return allocate_or_throw(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  return allocate(size);
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
  return allocate(size);
}
void* operator new(std::size_t size, std::align_val_t alignment) {
  return allocate_aligned_or_throw(size, alignment);
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return allocate_aligned_or_throw(size, alignment);
}
void* operator new(std::size_t size,
                   std::align_val_t alignment,
                   const std::nothrow_t&) noexcept {
  return allocate_aligned(size, alignment);
}
void* operator new[](std::size_t size,
                     std::align_val_t alignment,
                     const std::nothrow_t&) noexcept {
  return allocate_aligned(size, alignment);
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer,
                     std::align_val_t,
                     const std::nothrow_t&) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer,
                       std::align_val_t,
                       const std::nothrow_t&) noexcept {
  std::free(pointer);
}

#else  // BRANCHFORGE_TEST_THREAD_SANITIZER

namespace branchforge_test {

bool allocation_tracking_available() noexcept { return false; }
void start_allocation_tracking() noexcept {}
std::size_t stop_allocation_tracking() noexcept { return 0; }
void fail_allocations_after(std::size_t, bool) noexcept {}
bool disarm_allocation_failure() noexcept { return false; }
void fail_allocations_larger_than(std::size_t) noexcept {}

}  // namespace branchforge_test

#endif  // BRANCHFORGE_TEST_THREAD_SANITIZER
