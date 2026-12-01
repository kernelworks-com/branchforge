// Replacement global allocation functions that record the largest request
// while tracking is on (see allocation_tracker.hpp).
//
// They are defined in this translation unit only, never inline or in a
// header, so callers cannot see their bodies: a compiler that inlined them
// would see free() applied to memory it attributes to operator new. Every
// form allocates with malloc (or posix_memalign for over-aligned requests)
// and every matching delete releases with free, so the pairs agree on every
// C library. Sanitizers intercept malloc, posix_memalign and free, so this
// works under AddressSanitizer and ThreadSanitizer as well.

#include "allocation_tracker.hpp"

#include <atomic>
#include <cstddef>
#include <cstdlib>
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

void* allocate(std::size_t size) noexcept {
  record(size);
  return std::malloc(size == 0 ? 1 : size);
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) noexcept {
  record(size);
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

void start_allocation_tracking() noexcept {
  g_largest.store(0, std::memory_order_relaxed);
  g_tracking.store(true, std::memory_order_seq_cst);
}

std::size_t stop_allocation_tracking() noexcept {
  g_tracking.store(false, std::memory_order_seq_cst);
  return g_largest.load(std::memory_order_relaxed);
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
