# Optional llama.cpp backend (BRANCHFORGE_BACKEND_LLAMA_CPP). Included from the
# top-level CMakeLists.txt only when the option is ON. The adapter target is
# build-tree only: neither it nor llama.cpp is installed or exported.

if(CMAKE_VERSION VERSION_LESS 3.28)
  message(FATAL_ERROR
    "BRANCHFORGE_BACKEND_LLAMA_CPP requires CMake 3.28 or newer "
    "(found ${CMAKE_VERSION})")
endif()

include(FetchContent)

# Pinned to the llama.cpp commit of tag b12844. To build from an existing
# checkout of that commit, pass -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=<path>.
# EXCLUDE_FROM_ALL keeps llama.cpp's own targets and install rules out of the
# default build and `cmake --install`; SYSTEM keeps its headers from tripping
# Branchforge's warning flags.
FetchContent_Declare(llama_cpp
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG db1165480c214ae0634bb6ad8a6ddc3783f6022b
  EXCLUDE_FROM_ALL
  SYSTEM
)

# Adds llama.cpp in a function scope so the settings below apply only to its
# directories. Branchforge's CI passes warning flags (including -Werror)
# through CMAKE_CXX_FLAGS; they are removed here so third-party sources are
# built with their own warning settings, while other flags (sanitizers,
# include paths) are kept.
function(branchforge_add_llama_cpp)
  foreach(lang C CXX)
    separate_arguments(flags UNIX_COMMAND "${CMAKE_${lang}_FLAGS}")
    set(kept "")
    foreach(flag IN LISTS flags)
      if((flag MATCHES "^-W" AND NOT flag MATCHES "^-W[alp],") OR
         flag MATCHES "^-pedantic")
        continue()
      endif()
      list(APPEND kept "${flag}")
    endforeach()
    list(JOIN kept " " joined)
    set(CMAKE_${lang}_FLAGS "${joined}")
  endforeach()

  # Static, CPU-only build without network, GPU or host-specific code.
  set(BUILD_SHARED_LIBS OFF)
  set(GGML_METAL OFF)
  set(GGML_BLAS OFF)
  set(GGML_ACCELERATE OFF)
  set(GGML_NATIVE OFF)
  set(GGML_OPENMP OFF)
  set(LLAMA_CURL OFF)
  set(LLAMA_OPENSSL OFF)
  set(LLAMA_BUILD_TESTS OFF)
  set(LLAMA_BUILD_TOOLS OFF)
  set(LLAMA_BUILD_EXAMPLES OFF)
  set(LLAMA_BUILD_SERVER OFF)
  set(LLAMA_BUILD_APP OFF)
  set(LLAMA_TESTS_INSTALL OFF)
  set(LLAMA_TOOLS_INSTALL OFF)
  # The common library is needed only by the test-model generator.
  set(LLAMA_BUILD_COMMON ${BUILD_TESTING})

  FetchContent_MakeAvailable(llama_cpp)

  if(BUILD_TESTING)
    set(BRANCHFORGE_LLAMA_CPP_SOURCE_DIR "${llama_cpp_SOURCE_DIR}")
    add_subdirectory(tests/llama_cpp_model)
  endif()
endfunction()

branchforge_add_llama_cpp()

add_library(branchforge_llama_cpp STATIC src/llama_cpp.cpp)
add_library(branchforge::llama_cpp ALIAS branchforge_llama_cpp)
target_link_libraries(branchforge_llama_cpp PUBLIC branchforge PRIVATE llama)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(branchforge_llama_cpp PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
  target_compile_options(branchforge_llama_cpp PRIVATE /W4)
endif()

if(BUILD_TESTING)
  # The test model is generated at build time with random weights (fixed
  # seed); nothing is downloaded.
  set(BRANCHFORGE_LLAMA_CPP_TEST_MODEL
    "${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_model/lfm2-dense.gguf")
  add_custom_command(
    OUTPUT "${BRANCHFORGE_LLAMA_CPP_TEST_MODEL}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
      "${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_model"
    COMMAND branchforge_llama_model_generator -a lfm2 -s 7
      -o "${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_model"
    DEPENDS branchforge_llama_model_generator
    COMMENT "Generating the random-weight LFM2 test model"
    VERBATIM
  )
  add_custom_target(branchforge_llama_cpp_test_model ALL
    DEPENDS "${BRANCHFORGE_LLAMA_CPP_TEST_MODEL}")

  add_executable(branchforge_llama_cpp_tests tests/llama_cpp_tests.cpp)
  target_include_directories(branchforge_llama_cpp_tests PRIVATE src)
  target_link_libraries(branchforge_llama_cpp_tests
    PRIVATE branchforge_llama_cpp llama Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(branchforge_llama_cpp_tests
      PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_dependencies(branchforge_llama_cpp_tests branchforge_llama_cpp_test_model)
  add_test(NAME branchforge_llama_cpp_tests
    COMMAND branchforge_llama_cpp_tests "${BRANCHFORGE_LLAMA_CPP_TEST_MODEL}")

  # Validation program for real model files; see docs/LLAMA_CPP.md. It links
  # llama.cpp's build-info library (built with the common library, which
  # BUILD_TESTING enables) to print the llama.cpp commit.
  add_executable(branchforge_llama_cpp_validate tests/llama_cpp_validate.cpp)
  target_include_directories(branchforge_llama_cpp_validate PRIVATE src)
  target_link_libraries(branchforge_llama_cpp_validate
    PRIVATE branchforge_llama_cpp llama llama-common-base Threads::Threads)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(branchforge_llama_cpp_validate
      PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_dependencies(branchforge_llama_cpp_validate branchforge_llama_cpp_test_model)
  # Smoke run on the generated model (random weights, a test tokenizer that
  # splits text into 5-byte pieces): exercises every check with small sizes.
  # Its results say nothing about a real model.
  add_test(NAME branchforge_llama_cpp_validate_smoke
    COMMAND branchforge_llama_cpp_validate "${BRANCHFORGE_LLAMA_CPP_TEST_MODEL}"
      --context 512 --tokens 6 --siblings 3 --reps 1 --threads 2)

  # A real model is never downloaded. Point this at a GGUF file that already
  # exists to add a CTest entry that validates it with the default sizes.
  set(BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL "" CACHE FILEPATH
    "Existing GGUF model file to validate with branchforge_llama_cpp_validate (optional)")
  if(BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL)
    if(EXISTS "${BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL}" AND
       NOT IS_DIRECTORY "${BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL}")
      add_test(NAME branchforge_llama_cpp_validate_model
        COMMAND branchforge_llama_cpp_validate
          "${BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL}")
      set_tests_properties(branchforge_llama_cpp_validate_model
        PROPERTIES TIMEOUT 3600)
    else()
      message(WARNING "BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL is not an "
        "existing file (${BRANCHFORGE_LLAMA_CPP_VALIDATION_MODEL}); no "
        "validation test is added")
    endif()
  endif()
endif()
