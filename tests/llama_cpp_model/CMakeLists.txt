# llama.cpp's test-llama-archs tool, built from the pinned llama.cpp source.
# It writes small random-weight models for llama.cpp's own tests; the
# Branchforge llama.cpp tests use its LFM2 model. Added from
# cmake/BranchforgeLlamaCpp.cmake, so it is compiled with llama.cpp's warning
# settings rather than Branchforge's.
add_executable(branchforge_llama_model_generator
  "${BRANCHFORGE_LLAMA_CPP_SOURCE_DIR}/tests/test-llama-archs.cpp")
target_compile_features(branchforge_llama_model_generator PRIVATE cxx_std_17)
target_link_libraries(branchforge_llama_model_generator PRIVATE llama-common)
