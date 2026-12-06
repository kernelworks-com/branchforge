# Build help

Requires CMake 3.20 or newer and a C++20 compiler. The CPU examples need no GPU,
model downloads, account, or third-party runtime libraries.

For 0.6.x, GCC 13 and Clang 18 are checked in [CI](../.github/CI.md); local
checks were run with Apple Clang 17.

## Check your tools

```sh
cmake --version
c++ --version
```

On macOS, if CMake is missing and you use Homebrew:

```sh
brew install cmake
```

If the Apple compiler is missing, install the Command Line Tools with
`xcode-select --install`, then follow the installer before building.

On Ubuntu 24.04, install the build tools if needed:

```sh
sudo apt-get update
sudo apt-get install cmake g++ make
```

## Build from the repository root

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

## macOS: standard C++ headers not found

If compilation fails on a header such as `cstdint`, your compiler may not be
finding the SDK's standard library headers. Reconfigure with this single-line
command, then rerun the build and tests above:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-isystem$(xcrun --show-sdk-path)/usr/include/c++/v1"
```

If your terminal shows `dquote>`, a pasted double quote was left unclosed.
Press Ctrl+C and paste the complete single-line command again.

## Install and use from CMake

Install the static library, headers, CMake package, `branchforge_demo` and
documentation into a prefix of your choice:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
cmake --install build --prefix "$HOME/.local/branchforge"
```

In your project's `CMakeLists.txt`:

```cmake
find_package(branchforge 0.6 CONFIG REQUIRED)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE branchforge::branchforge)
```

Configure your project with `-DCMAKE_PREFIX_PATH="$HOME/.local/branchforge"`.
In the 0.x series a package only satisfies requests for its own major and minor
version. `#include <branchforge/version.hpp>` provides
`BRANCHFORGE_VERSION_STRING`. To check an install end to end, run
`python3 scripts/check_install.py --workdir build-install-check`; on macOS,
pass the `-isystem` flag shown above with `--cxx-flags` if you need it.

## Install with the llama.cpp backend

The experimental [llama.cpp backend](LLAMA_CPP.md) is off by default. A build
configured with `-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON` (CMake 3.28 or newer;
fetches llama.cpp) also installs it as the optional `llama_cpp` component of
the same CMake package:

```sh
cmake -S . -B build-llama -DCMAKE_BUILD_TYPE=Release -DBRANCHFORGE_BACKEND_LLAMA_CPP=ON
cmake --build build-llama --parallel 4
cmake --install build-llama --prefix "$HOME/.local/branchforge-llama"
```

Besides the files above, that install holds `include/branchforge/llama_cpp.hpp`,
the adapter library `libbranchforge_llama_cpp.a` next to `libbranchforge.a`
(in `lib/`, or `lib64/` on some Linux systems), the four llama.cpp static
libraries it needs in the private directory `lib/branchforge/llama.cpp/`
(`libllama.a`, `libggml.a`, `libggml-cpu.a`, `libggml-base.a`), and
llama.cpp's licence notices in `share/doc/branchforge/third_party/llama.cpp/`.
No llama.cpp header or CMake package is installed: the Branchforge header
exposes no llama.cpp types. On macOS arm64 the install is about 10 MB.

Request the component and link its target:

```cmake
find_package(branchforge 0.6 CONFIG REQUIRED COMPONENTS llama_cpp)
add_executable(app main.cpp)
target_link_libraries(app PRIVATE branchforge::llama_cpp)
```

```cpp
#include <branchforge/llama_cpp.hpp>

branchforge::LlamaCppConfig config;
config.model_path = "model.gguf";
auto runtime = branchforge::create_llama_cpp_runtime(config);
```

`branchforge::llama_cpp` brings `branchforge::branchforge` and the llama.cpp
libraries with it, in link order. Without `COMPONENTS llama_cpp` the package
loads only `branchforge::branchforge`. An install built without the backend
fails the request at configure time with a message saying so. Build your
program with the same compiler and C++ standard library as the install, and
read the [install limits](LLAMA_CPP.md#installed-package) before shipping it.
To check such an install end to end, see `--from-build` in
`python3 scripts/check_install.py --help`.

## Report a build issue

Include your operating system, compiler and CMake versions, the command you ran,
and its error output. Remove private paths, credentials, and customer data before
sharing logs. For the automated build matrix, see [CI details](../.github/CI.md).
