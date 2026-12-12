# Optional llama.cpp backend (BRANCHFORGE_BACKEND_LLAMA_CPP). Included from the
# top-level CMakeLists.txt only when the option is ON. `cmake --install` then
# also installs the adapter as the llama_cpp component of the CMake package,
# with llama.cpp's static archives and licence notices but none of llama.cpp's
# headers or CMake files.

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
  # The common library is needed only by the test-model generator and, for
  # its build information, by the validation program and the benchmark.
  if(BUILD_TESTING OR BRANCHFORGE_BUILD_BENCHMARKS)
    set(LLAMA_BUILD_COMMON ON)
  else()
    set(LLAMA_BUILD_COMMON OFF)
  endif()

  FetchContent_MakeAvailable(llama_cpp)

  if(BUILD_TESTING)
    set(BRANCHFORGE_LLAMA_CPP_SOURCE_DIR "${llama_cpp_SOURCE_DIR}")
    add_subdirectory(tests/llama_cpp_model)
  endif()
endfunction()

branchforge_add_llama_cpp()

add_library(branchforge_llama_cpp STATIC src/llama_cpp.cpp)
add_library(branchforge::llama_cpp ALIAS branchforge_llama_cpp)
# llama is wrapped in BUILD_INTERFACE so the installed export does not name a
# target outside any export set; the installed package links the archives
# through branchforgeLlamaCppDeps.cmake instead.
target_link_libraries(branchforge_llama_cpp
  PUBLIC branchforge
  PRIVATE $<BUILD_INTERFACE:llama>)
set_target_properties(branchforge_llama_cpp PROPERTIES EXPORT_NAME llama_cpp)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(branchforge_llama_cpp PRIVATE -Wall -Wextra -Wpedantic)
elseif(MSVC)
  target_compile_options(branchforge_llama_cpp PRIVATE /W4)
endif()

# Installed llama_cpp package component: the adapter in its own export set,
# its header, the four llama.cpp archives it needs (installed as files, since
# llama.cpp's targets are EXCLUDE_FROM_ALL and not exported), a deps file that
# describes them to CMake, and llama.cpp's licence notices.
install(TARGETS branchforge_llama_cpp
  EXPORT branchforgeLlamaCppTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(FILES include/branchforge/llama_cpp.hpp
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/branchforge)
install(EXPORT branchforgeLlamaCppTargets
  FILE branchforgeLlamaCppTargets.cmake
  NAMESPACE branchforge::
  DESTINATION ${BRANCHFORGE_CMAKE_INSTALL_DIR}
)

# Fixed file names, so the deps file does not depend on llama.cpp's output
# names or a configuration postfix.
foreach(archive llama ggml ggml-cpu ggml-base)
  install(FILES $<TARGET_FILE:${archive}>
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/branchforge/llama.cpp
    RENAME ${CMAKE_STATIC_LIBRARY_PREFIX}${archive}${CMAKE_STATIC_LIBRARY_SUFFIX}
  )
endforeach()
configure_file(cmake/branchforgeLlamaCppDeps.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/branchforgeLlamaCppDeps.cmake
  @ONLY
)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/branchforgeLlamaCppDeps.cmake
  DESTINATION ${BRANCHFORGE_CMAKE_INSTALL_DIR})

# Licence notices for code compiled into the installed archives: llama.cpp's
# LICENSE, plus the notices that individual source files carry, copied from
# the pinned sources. A notice that is no longer found stops the configure
# step, so an update of the pin has to review this list.
FetchContent_GetProperties(llama_cpp SOURCE_DIR branchforge_llama_cpp_source)
file(STRINGS "${CMAKE_CURRENT_LIST_FILE}" branchforge_llama_cpp_commit
  REGEX "^  GIT_TAG [0-9a-f]+$")
string(REPLACE "  GIT_TAG " "" branchforge_llama_cpp_commit
  "${branchforge_llama_cpp_commit}")
set(branchforge_llama_notices "")
function(branchforge_llama_notice file pattern)
  file(READ "${branchforge_llama_cpp_source}/${file}" text)
  string(REGEX MATCH "${pattern}" text "${text}")
  if(NOT text MATCHES "MIT")
    message(FATAL_ERROR "Licence notice not found in llama.cpp's ${file}")
  endif()
  set(branchforge_llama_notices
    "${branchforge_llama_notices}From ${file}:\n\n${text}\n" PARENT_SCOPE)
endfunction()
# Mozilla Foundation, MIT: the leading comment, up to the first blank line.
branchforge_llama_notice(ggml/src/ggml-cpu/llamafile/sgemm.cpp
  "^(//[^\n]*\n)+")
# YaRN, MIT (Jeffrey Quesnelle and Bowen Peng).
branchforge_llama_notice(ggml/src/ggml-cpu/ops.cpp
  "// YaRN algorithm based on [^\n]*\n// MIT licensed\\.[^\n]*\n")
# BPE tokenizer adapted from ggllm.cpp, MIT.
branchforge_llama_notice(src/llama-vocab.cpp
  "// BPE tokenizer\n// adapted from [^\n]*MIT License[^\n]*\n")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_notices/NOTICES
  "Notices in llama.cpp source files compiled into the archives in\n"
  "<libdir>/branchforge/llama.cpp, in addition to llama.cpp's LICENSE.\n"
  "Copied verbatim from llama.cpp commit ${branchforge_llama_cpp_commit}.\n\n"
  "${branchforge_llama_notices}")
install(FILES
  ${branchforge_llama_cpp_source}/LICENSE
  ${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_notices/NOTICES
  DESTINATION ${CMAKE_INSTALL_DOCDIR}/third_party/llama.cpp
)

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

# Fork versus replay benchmark on a GGUF model; see docs/LLAMA_CPP.md. Built
# but not installed, like branchforge_benchmark. It links llama.cpp's
# build-info library to print the llama.cpp commit.
if(BRANCHFORGE_BUILD_BENCHMARKS)
  add_executable(branchforge_llama_cpp_benchmark benchmarks/llama_cpp_benchmark.cpp)
  # The internal sampling kernel (src) re-samples tokens from raw llama.cpp
  # logits when the fork arm does not run; tests holds the shared helpers.
  target_include_directories(branchforge_llama_cpp_benchmark PRIVATE src tests)
  target_link_libraries(branchforge_llama_cpp_benchmark
    PRIVATE branchforge_llama_cpp llama llama-common-base Threads::Threads)
  target_compile_definitions(branchforge_llama_cpp_benchmark PRIVATE
    BRANCHFORGE_BENCHMARK_BUILD_TYPE="$<IF:$<CONFIG:>,none,$<CONFIG>>"
  )
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(branchforge_llama_cpp_benchmark
      PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  if(BUILD_TESTING)
    add_dependencies(branchforge_llama_cpp_benchmark branchforge_llama_cpp_test_model)
    # Smoke run on the generated model (vocabulary 128, training context 256):
    # all four arms, two prompt lengths and two continuation counts, the
    # fork-versus-replay equality check and the --markdown path. No timing is
    # checked, and the figures say nothing about a real model.
    add_test(NAME branchforge_llama_cpp_benchmark_smoke
      COMMAND branchforge_llama_cpp_benchmark "${BRANCHFORGE_LLAMA_CPP_TEST_MODEL}"
        --prompt 7,40 --continuations 1,3 --tokens 5 --reps 2 --threads 2
        --markdown ${CMAKE_CURRENT_BINARY_DIR}/llama_cpp_benchmark_smoke.md)
  endif()
endif()
