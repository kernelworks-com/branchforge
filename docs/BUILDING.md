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

## Report a build issue

Include your operating system, compiler and CMake versions, the command you ran,
and its error output. Remove private paths, credentials, and customer data before
sharing logs. For the automated build matrix, see [CI details](../.github/CI.md).
