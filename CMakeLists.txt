cmake_minimum_required(VERSION 3.20)

project(branchforge VERSION 0.6.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CTest)
find_package(Threads REQUIRED)

add_library(branchforge STATIC
  src/branchforge.cpp
  src/sampler.cpp
)

target_compile_features(branchforge PUBLIC cxx_std_20)
# Runtime::advance_async runs on worker threads owned by the runtime.
target_link_libraries(branchforge PUBLIC Threads::Threads)
target_include_directories(branchforge
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(branchforge PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
  target_compile_options(branchforge PRIVATE /W4)
endif()

add_executable(branchforge_demo examples/branch_explorer.cpp)
target_link_libraries(branchforge_demo PRIVATE branchforge)

if(BUILD_TESTING)
  add_executable(branchforge_tests tests/runtime_tests.cpp)
  target_link_libraries(branchforge_tests PRIVATE branchforge Threads::Threads)
  add_test(NAME branchforge_tests COMMAND branchforge_tests)

  add_executable(branchforge_storage_tests tests/storage_tests.cpp)
  target_link_libraries(branchforge_storage_tests PRIVATE branchforge Threads::Threads)
  add_test(NAME branchforge_storage_tests COMMAND branchforge_storage_tests)

  add_executable(branchforge_async_tests tests/async_tests.cpp)
  target_link_libraries(branchforge_async_tests PRIVATE branchforge Threads::Threads)
  add_test(NAME branchforge_async_tests COMMAND branchforge_async_tests)

  add_executable(branchforge_golden_tests tests/golden_tests.cpp)
  target_link_libraries(branchforge_golden_tests PRIVATE branchforge Threads::Threads)
  add_test(NAME branchforge_golden_tests COMMAND branchforge_golden_tests)

  # tests/sampler_reference_0_4.cpp is the 0.4.0 kernel, frozen as an oracle.
  add_executable(branchforge_sampler_kernel_tests tests/sampler_kernel_tests.cpp
    tests/sampler_reference_0_4.cpp)
  target_link_libraries(branchforge_sampler_kernel_tests PRIVATE branchforge)
  target_include_directories(branchforge_sampler_kernel_tests PRIVATE src)
  add_test(NAME branchforge_sampler_kernel_tests COMMAND branchforge_sampler_kernel_tests)

  add_executable(branchforge_sampler_differential_tests
    tests/sampler_differential_tests.cpp tests/sampler_reference_0_4.cpp)
  target_link_libraries(branchforge_sampler_differential_tests PRIVATE branchforge)
  target_include_directories(branchforge_sampler_differential_tests PRIVATE src)
  add_test(NAME branchforge_sampler_differential_tests
    COMMAND branchforge_sampler_differential_tests)

  # allocation_tracker.cpp replaces the global allocation functions for this
  # executable only, except in a ThreadSanitizer build, where it replaces
  # nothing and the tracking checks are skipped.
  add_executable(branchforge_sampler_tests tests/sampler_tests.cpp
    tests/allocation_tracker.cpp)
  target_link_libraries(branchforge_sampler_tests PRIVATE branchforge Threads::Threads)
  # The tests use the internal kernel as an oracle and a test backend.
  target_include_directories(branchforge_sampler_tests PRIVATE src)
  add_test(NAME branchforge_sampler_tests COMMAND branchforge_sampler_tests)

  # Repetition penalties against an independent oracle that samples with the
  # frozen 0.4.0 routine; also uses the allocation tracker and pause points.
  add_executable(branchforge_sampler_penalty_tests
    tests/sampler_penalty_tests.cpp tests/sampler_reference_0_4.cpp
    tests/allocation_tracker.cpp)
  target_link_libraries(branchforge_sampler_penalty_tests PRIVATE branchforge Threads::Threads)
  target_include_directories(branchforge_sampler_penalty_tests PRIVATE src)
  add_test(NAME branchforge_sampler_penalty_tests COMMAND branchforge_sampler_penalty_tests)
  set_tests_properties(branchforge_sampler_penalty_tests PROPERTIES TIMEOUT 300)

  # Injects allocation failures through the same replacement allocation
  # functions.
  add_executable(branchforge_allocation_failure_tests
    tests/allocation_failure_tests.cpp tests/allocation_tracker.cpp)
  target_link_libraries(branchforge_allocation_failure_tests PRIVATE branchforge Threads::Threads)
  add_test(NAME branchforge_allocation_failure_tests COMMAND branchforge_allocation_failure_tests)

  # Asynchronous sampling, on the reference model and on a test backend
  # behind the internal backend interface; also compiles the source
  # compatibility checks of the handle types.
  add_executable(branchforge_async_sampling_tests tests/async_sampling_tests.cpp
    tests/api_compatibility.cpp tests/allocation_tracker.cpp)
  target_link_libraries(branchforge_async_sampling_tests PRIVATE branchforge Threads::Threads)
  target_include_directories(branchforge_async_sampling_tests PRIVATE src)
  add_test(NAME branchforge_async_sampling_tests COMMAND branchforge_async_sampling_tests)

  # A missing pause point or cancellation check makes these tests wait
  # forever rather than fail; the timeout turns that into a failure. The
  # property replaces ctest --timeout, so it matches the 300 s of the CI jobs.
  set_tests_properties(branchforge_async_sampling_tests branchforge_async_tests
    branchforge_allocation_failure_tests PROPERTIES TIMEOUT 300)
endif()

install(TARGETS branchforge
  EXPORT branchforgeTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
# The llama.cpp backend header is installed with the backend's package
# component, only when BRANCHFORGE_BACKEND_LLAMA_CPP is ON; see
# cmake/BranchforgeLlamaCpp.cmake.
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  PATTERN llama_cpp.hpp EXCLUDE)
install(EXPORT branchforgeTargets
  FILE branchforgeTargets.cmake
  NAMESPACE branchforge::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/branchforge
)

# Version header, CMake package configuration, demo, and documentation.
configure_file(cmake/version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/branchforge/version.hpp
  @ONLY
)
target_include_directories(branchforge
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/branchforge/version.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/branchforge
)

include(CMakePackageConfigHelpers)
set(BRANCHFORGE_CMAKE_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/branchforge)
configure_package_config_file(cmake/branchforgeConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/branchforgeConfig.cmake
  INSTALL_DESTINATION ${BRANCHFORGE_CMAKE_INSTALL_DIR}
)
# 0.x releases make no compatibility promise across minor versions.
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/branchforgeConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMinorVersion
)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/branchforgeConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/branchforgeConfigVersion.cmake
  DESTINATION ${BRANCHFORGE_CMAKE_INSTALL_DIR}
)

install(TARGETS branchforge_demo RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES LICENSE README.md CHANGELOG.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(DIRECTORY docs/ DESTINATION ${CMAKE_INSTALL_DOCDIR}/docs)

# CPU benchmark of storage and lifecycle cost; built but not installed.
option(BRANCHFORGE_BUILD_BENCHMARKS "Build the branchforge_benchmark executable" ON)
if(BRANCHFORGE_BUILD_BENCHMARKS)
  add_executable(branchforge_benchmark benchmarks/branch_benchmark.cpp)
  target_link_libraries(branchforge_benchmark PRIVATE branchforge)
  # Shares the state comparison helper with the tests.
  target_include_directories(branchforge_benchmark PRIVATE tests)
  target_compile_definitions(branchforge_benchmark PRIVATE
    BRANCHFORGE_BENCHMARK_BUILD_TYPE="$<IF:$<CONFIG:>,none,$<CONFIG>>"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(branchforge_benchmark PRIVATE -Wall -Wextra -Wpedantic)
  elseif(MSVC)
    target_compile_options(branchforge_benchmark PRIVATE /W4)
  endif()
  if(BUILD_TESTING)
    # Smoke test only: checks that the run completes, with and without the
    # sliding window, and that both storage modes give identical results. No
    # timing is checked.
    add_test(NAME branchforge_benchmark_smoke COMMAND branchforge_benchmark --quick)
    # Also runs the --window-only, --csv and --markdown paths.
    add_test(NAME branchforge_benchmark_window_smoke
      COMMAND branchforge_benchmark --quick --window-only --reps 1
        --csv ${CMAKE_CURRENT_BINARY_DIR}/benchmark_window_smoke.csv
        --markdown ${CMAKE_CURRENT_BINARY_DIR}/benchmark_window_smoke.md)
  endif()
endif()

# Optional llama.cpp model backend (CPU only, fetches llama.cpp). When ON, it is
# also installed as the llama_cpp component of the CMake package; see
# docs/LLAMA_CPP.md.
option(BRANCHFORGE_BACKEND_LLAMA_CPP "Build the llama.cpp backend and its tests" OFF)
if(BRANCHFORGE_BACKEND_LLAMA_CPP)
  include(cmake/BranchforgeLlamaCpp.cmake)
  if(TEST branchforge_llama_cpp_tests)
    # The asynchronous tests use pause points; see the other TIMEOUT above.
    set_tests_properties(branchforge_llama_cpp_tests PROPERTIES TIMEOUT 600)
  endif()
endif()
