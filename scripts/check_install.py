#!/usr/bin/env python3
"""Install Branchforge into a temporary prefix and use it from a CMake consumer.

Steps: configure, build and install this source tree into <workdir>/prefix;
check the installed layout; copy the prefix to a path containing a space;
configure, build and run an out-of-tree consumer that uses
find_package(branchforge CONFIG REQUIRED) and checks sample_and_advance
against the public one-token loop; confirm that a request for a
different minor version is rejected; run the installed branchforge_demo.

With --from-build, checks the llama_cpp package component instead: installs
an existing build tree configured with -DBRANCHFORGE_BACKEND_LLAMA_CPP=ON
(nothing is rebuilt) into <workdir>/prefix; checks the adapter, header,
llama.cpp archives and licence notices are installed and no llama.cpp or ggml
header or CMake file is; copies the prefix to a path containing a space;
configures, builds and runs a consumer that uses
find_package(branchforge CONFIG REQUIRED COMPONENTS llama_cpp) on the model
given with --llama-model; checks that the component stays unloaded unless
requested, and that requesting it from an install without the backend fails
at configure time.

Needs only Python's standard library, CMake and a C++20 compiler. Nothing is
installed outside the work directory. Exits non-zero on any failure.
"""
import argparse
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile


def run(*args, expected=0, cwd=None):
    command = [str(arg) for arg in args]
    print('+', shlex.join(command), flush=True)
    result = subprocess.run(command, cwd=cwd, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode != expected:
        raise RuntimeError(f'{command[0]} exited {result.returncode}, '
                           f'expected {expected}\n{result.stdout}')
    return result.stdout


def project_version(source):
    text = (source / 'CMakeLists.txt').read_text()
    match = re.search(r'project\(branchforge VERSION (\d+)\.(\d+)\.(\d+)', text)
    if not match:
        raise RuntimeError('could not read the project version from CMakeLists.txt')
    return tuple(int(part) for part in match.groups())


CONSUMER_CMAKE = '''cmake_minimum_required(VERSION 3.20)
project(branchforge_consumer LANGUAGES CXX)
find_package(branchforge ${BRANCHFORGE_REQUEST} CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE branchforge::branchforge)
target_compile_definitions(consumer PRIVATE
  EXPECTED_VERSION="${branchforge_VERSION}")
'''

CONSUMER_MAIN = '''#include <branchforge/branchforge.hpp>
#include <branchforge/version.hpp>

#include <array>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

namespace bf = branchforge;

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool same_model_state(const bf::StateView& a, const bf::StateView& b) {
  return a.position == b.position && a.attention_tokens == b.attention_tokens &&
         a.recurrent_state == b.recurrent_state && a.rng_state == b.rng_state &&
         a.window_state == b.window_state;
}

// sample_and_advance must equal the public one-token loop: advance(branch, {}),
// choose a token from the logits, advance(branch, {token}).
int check_sampling(const bf::Runtime& runtime, const bf::Snapshot& start) {
  const bf::ForkOptions clone{bf::StreamMode::Clone, 0};
  const bf::ForkOptions seeded{bf::StreamMode::Seed, 42};

  // Greedy: the loop can pick the token itself (largest logit, lowest id).
  auto g = runtime.fork(start, clone);
  auto l = runtime.fork(start, clone);
  if (!g || !l) return 10;
  bf::SamplingConfig greedy;
  greedy.temperature = 0.0;
  greedy.max_tokens = 4;
  auto generated = runtime.sample_and_advance(g.value(), greedy);
  if (!generated || generated.value().tokens.size() != 4) return 11;
  std::vector<bf::TokenId> chosen;
  std::vector<float> logits;
  for (int step = 0; step < 4; ++step) {
    auto current = runtime.advance(l.value(), {});
    if (!current) return 12;
    const std::vector<float>& z = current.value().logits;
    bf::TokenId best = 0;
    for (bf::TokenId t = 1; t < z.size(); ++t) {
      if (z[t] > z[best]) best = t;
    }
    chosen.push_back(best);
    const std::array<bf::TokenId, 1> one{best};
    auto next = runtime.advance(l.value(), one);
    if (!next) return 13;
    logits = next.value().logits;
  }
  auto gv = runtime.inspect(g.value());
  auto lv = runtime.inspect(l.value());
  auto sv = runtime.inspect(start);
  if (!gv || !lv || !sv) return 14;
  if (chosen != generated.value().tokens ||
      !same_bits(logits, generated.value().logits) ||
      !same_model_state(gv.value(), lv.value()) ||
      gv.value().sampling.draws != sv.value().sampling.draws + 4) return 15;

  // Temperature, top-k and top-p: one call of 6 equals 6 calls of 1 on the
  // same stream, and feeding the tokens one at a time gives the same state.
  auto a = runtime.fork(start, seeded);
  auto b = runtime.fork(start, seeded);
  auto c = runtime.fork(start, clone);
  if (!a || !b || !c) return 16;
  bf::SamplingConfig config;
  config.temperature = 0.8;
  config.top_k = 8;
  config.top_p = 0.9;
  config.max_tokens = 6;
  auto whole = runtime.sample_and_advance(a.value(), config);
  if (!whole || whole.value().tokens.size() != 6) return 17;
  config.max_tokens = 1;
  std::vector<bf::TokenId> pieces;
  std::vector<float> piece_logits;
  for (int step = 0; step < 6; ++step) {
    auto piece = runtime.sample_and_advance(b.value(), config);
    if (!piece || piece.value().tokens.size() != 1) return 18;
    pieces.push_back(piece.value().tokens[0]);
    piece_logits = piece.value().logits;
    const std::array<bf::TokenId, 1> one{pieces.back()};
    auto fed = runtime.advance(c.value(), one);
    if (!fed || !same_bits(fed.value().logits, piece_logits)) return 19;
  }
  auto av = runtime.inspect(a.value());
  auto bv = runtime.inspect(b.value());
  auto cv = runtime.inspect(c.value());
  if (!av || !bv || !cv) return 20;
  if (pieces != whole.value().tokens ||
      !same_bits(piece_logits, whole.value().logits) ||
      !same_model_state(av.value(), bv.value()) ||
      !same_model_state(av.value(), cv.value()) ||
      av.value().sampling.seed != 42 || av.value().sampling.draws != 6 ||
      bv.value().sampling.draws != 6) return 21;
  return 0;
}

int main() {
  if (std::strcmp(BRANCHFORGE_VERSION_STRING, EXPECTED_VERSION) != 0) {
    std::cerr << "version header " << BRANCHFORGE_VERSION_STRING
              << " differs from package " << EXPECTED_VERSION << '\\n';
    return 1;
  }
  branchforge::Runtime runtime;
  auto root = runtime.root_snapshot();
  if (!root) return 2;
  auto forked = runtime.fork(root.value());
  if (!forked) return 3;
  branchforge::Branch branch = std::move(forked).value();
  const std::array<branchforge::TokenId, 2> tokens{4, 8};
  if (!runtime.advance(branch, tokens)) return 4;
  auto kept = runtime.discard_or_keep(branch, branchforge::BranchDecision::Keep);
  if (!kept || !kept.value().has_value() || branch.valid()) return 5;
  auto view = runtime.inspect(*kept.value());
  if (!view || view.value().position != 2) return 6;
  if (const int failed = check_sampling(runtime, *kept.value())) return failed;
  std::cout << "consumer ok " << BRANCHFORGE_VERSION_STRING << '\\n';
  return 0;
}
'''

LLAMA_CONSUMER_CMAKE = '''cmake_minimum_required(VERSION 3.20)
project(branchforge_llama_consumer LANGUAGES CXX)
find_package(branchforge ${BRANCHFORGE_REQUEST} CONFIG REQUIRED COMPONENTS llama_cpp)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE branchforge::llama_cpp)
'''

# The package without the component: the adapter target must not be loaded.
LLAMA_UNREQUESTED_CMAKE = '''cmake_minimum_required(VERSION 3.20)
project(branchforge_llama_unrequested LANGUAGES CXX)
find_package(branchforge ${BRANCHFORGE_REQUEST} CONFIG REQUIRED)
if(NOT TARGET branchforge::branchforge OR TARGET branchforge::llama_cpp)
  message(FATAL_ERROR "llama_cpp targets loaded without being requested")
endif()
'''

LLAMA_CONSUMER_MAIN = '''#include <branchforge/branchforge.hpp>
#include <branchforge/llama_cpp.hpp>

#include <array>
#include <cstddef>
#include <iostream>
#include <utility>

namespace bf = branchforge;

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  bf::LlamaCppConfig config;
  config.model_path = argv[1];
  config.context_tokens = 64;
  config.max_states = 4;
  auto created = bf::create_llama_cpp_runtime(std::move(config));
  if (!created) {
    std::cerr << created.error().message << '\\n';
    return 2;
  }
  bf::Runtime runtime = std::move(created).value();
  const std::size_t vocabulary = runtime.config().vocabulary_size;
  if (vocabulary < 3) return 3;
  auto root = runtime.root_snapshot();
  if (!root) return 4;
  auto forked = runtime.fork(root.value());
  if (!forked) return 5;
  bf::Branch branch = std::move(forked).value();
  const std::array<bf::TokenId, 2> tokens{1, 2};
  auto advanced = runtime.advance(branch, tokens);
  if (!advanced || advanced.value().position != 2 ||
      advanced.value().logits.size() != vocabulary) return 6;
  // Greedy choice: the largest logit, lowest id on ties.
  const auto& z = advanced.value().logits;
  bf::TokenId best = 0;
  for (bf::TokenId t = 1; t < z.size(); ++t) {
    if (z[t] > z[best]) best = t;
  }
  bf::SamplingConfig greedy;
  greedy.temperature = 0.0;
  greedy.max_tokens = 1;
  auto sampled = runtime.sample_and_advance(branch, greedy);
  if (!sampled || sampled.value().position != 3 ||
      sampled.value().tokens.size() != 1 || sampled.value().tokens[0] != best ||
      sampled.value().logits.size() != vocabulary) return 7;
  auto view = runtime.inspect(branch);
  if (!view || view.value().position != 3) return 8;
  std::cout << "llama consumer ok vocabulary=" << vocabulary << '\\n';
  return 0;
}
'''


def check_manifest(build, prefix):
    """Returns the installed files; rejects files outside the prefix and
    private or hidden files."""
    manifest = [Path(line) for line in
                (build / 'install_manifest.txt').read_text().splitlines() if line]
    forbidden = {'agents.md', 'agent.md', 'plan.md'}
    for path in manifest:
        if not path.is_relative_to(prefix):
            raise RuntimeError(f'installed file outside the prefix: {path}')
        parts = [part.lower() for part in path.relative_to(prefix).parts]
        if forbidden.intersection(parts) or any(p.startswith('.') for p in parts):
            raise RuntimeError(f'private or hidden file was installed: {path}')
    return manifest


def package_libdir(prefix):
    libdirs = [d for d in ('lib', 'lib64') if (prefix / d / 'cmake/branchforge').is_dir()]
    if len(libdirs) != 1:
        raise RuntimeError('expected exactly one lib*/cmake/branchforge directory')
    return Path(libdirs[0])


def base_expected(libdir, demo_name):
    package_dir = libdir / 'cmake/branchforge'
    return [
        'include/branchforge/branchforge.hpp',
        'include/branchforge/version.hpp',
        package_dir / 'branchforgeConfig.cmake',
        package_dir / 'branchforgeConfigVersion.cmake',
        package_dir / 'branchforgeTargets.cmake',
        Path('bin') / demo_name,
        'share/doc/branchforge/LICENSE',
        'share/doc/branchforge/README.md',
        'share/doc/branchforge/CHANGELOG.md',
        'share/doc/branchforge/docs/BUILDING.md',
        'share/doc/branchforge/docs/SEMANTICS.md',
    ]


def require_files(prefix, expected):
    missing = [str(item) for item in expected if not (prefix / item).is_file()]
    if missing:
        raise RuntimeError('missing installed files: ' + ', '.join(missing))


def read_cache(build):
    cache = {}
    for line in (build / 'CMakeCache.txt').read_text().splitlines():
        match = re.match(r'([A-Za-z0-9_]+):[A-Z]+=(.*)$', line)
        if match:
            cache[match.group(1)] = match.group(2)
    return cache


def check_llama_component(args, source, work, major, minor, version):
    """The --from-build mode: the llama_cpp package component."""
    build = args.from_build.resolve()
    if args.llama_model is None:
        raise RuntimeError('--from-build needs --llama-model')
    model = args.llama_model.resolve()
    if not model.is_file():
        raise RuntimeError(f'--llama-model {model} is not a file')
    if not (build / 'CMakeCache.txt').is_file():
        raise RuntimeError(f'--from-build {build} is not a CMake build tree')
    cache = read_cache(build)
    if cache.get('BRANCHFORGE_BACKEND_LLAMA_CPP', '').upper() not in ('ON', 'TRUE', '1'):
        raise RuntimeError(f'{build} was not configured with '
                           '-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON')
    # The consumer must use the build's compiler and standard library.
    compiler = args.compiler or cache.get('CMAKE_CXX_COMPILER', 'c++')
    common = [f'-DCMAKE_CXX_COMPILER={compiler}',
              f'-DCMAKE_CXX_FLAGS={args.cxx_flags}']
    request = f'-DBRANCHFORGE_REQUEST={major}.{minor}'

    # Installs the existing build; nothing is compiled. A multi-config build
    # tree is installed in its Release configuration.
    prefix = work / 'prefix'
    config = ['--config', 'Release'] if cache.get('CMAKE_CONFIGURATION_TYPES') else []
    run(args.cmake, '--install', build, '--prefix', prefix, *config)
    manifest = check_manifest(build, prefix)

    libdir = package_libdir(prefix)
    demo_name = 'branchforge_demo.exe' if sys.platform == 'win32' else 'branchforge_demo'
    lib_prefix, lib_suffix = ('', '.lib') if sys.platform == 'win32' else ('lib', '.a')
    package_dir = libdir / 'cmake/branchforge'
    archive_dir = libdir / 'branchforge/llama.cpp'
    notices = Path('share/doc/branchforge/third_party/llama.cpp')
    llama_files = [
        'include/branchforge/llama_cpp.hpp',
        libdir / f'{lib_prefix}branchforge_llama_cpp{lib_suffix}',
        package_dir / 'branchforgeLlamaCppTargets.cmake',
        package_dir / 'branchforgeLlamaCppDeps.cmake',
        notices / 'LICENSE',
        notices / 'NOTICES',
    ] + [archive_dir / f'{lib_prefix}{name}{lib_suffix}'
         for name in ('llama', 'ggml', 'ggml-cpu', 'ggml-base')]
    require_files(prefix, base_expected(libdir, demo_name) + llama_files)
    notice_text = (prefix / notices / 'NOTICES').read_text()
    for holder in ('Mozilla Foundation', 'Jeffrey Quesnelle and Bowen Peng'):
        if holder not in notice_text:
            raise RuntimeError(f'NOTICES lacks the notice of {holder}')

    # Only Branchforge's own headers and CMake files are installed: no
    # llama.cpp or ggml header, CMake package or pkg-config file.
    own_headers = {'branchforge.hpp', 'llama_cpp.hpp', 'version.hpp'}
    for path in manifest:
        relative = path.relative_to(prefix)
        if relative.suffix in ('.h', '.hpp') and (
                relative.parts[:2] != ('include', 'branchforge') or
                relative.name not in own_headers):
            raise RuntimeError(f'third-party header was installed: {relative}')
        if 'pkgconfig' in relative.parts or (
                'cmake' in relative.parts and 'branchforge' not in relative.parts):
            raise RuntimeError(f'third-party package file was installed: {relative}')
    installed_bytes = sum(path.stat().st_size for path in manifest)

    relocated = work / 'relocated prefix'
    shutil.copytree(prefix, relocated, symlinks=True)

    consumer = work / 'llama-consumer'
    consumer.mkdir()
    (consumer / 'CMakeLists.txt').write_text(LLAMA_CONSUMER_CMAKE)
    (consumer / 'main.cpp').write_text(LLAMA_CONSUMER_MAIN)
    consumer_build = work / 'llama-consumer-build'
    run(args.cmake, '-S', consumer, '-B', consumer_build,
        f'-DCMAKE_PREFIX_PATH={relocated}', request,
        '-DCMAKE_BUILD_TYPE=Release', *common)
    run(args.cmake, '--build', consumer_build, '--parallel', '2')
    output = run(consumer_build / 'consumer', model)
    if 'llama consumer ok' not in output:
        raise RuntimeError(f'unexpected llama consumer output: {output!r}')

    # Without COMPONENTS, the same install loads only branchforge::branchforge.
    unrequested = work / 'llama-unrequested'
    unrequested.mkdir()
    (unrequested / 'CMakeLists.txt').write_text(LLAMA_UNREQUESTED_CMAKE)
    run(args.cmake, '-S', unrequested, '-B', work / 'llama-unrequested-build',
        f'-DCMAKE_PREFIX_PATH={relocated}', request, *common)

    # An install without the backend must reject the component at configure
    # time with a clear message.
    if args.default_prefix is not None:
        default_prefix = args.default_prefix.resolve()
    else:
        default_build, default_prefix = work / 'default-build', work / 'default-prefix'
        run(args.cmake, '-S', source, '-B', default_build, '-DCMAKE_BUILD_TYPE=Release',
            '-DBUILD_TESTING=OFF', '-DBRANCHFORGE_BUILD_BENCHMARKS=OFF', *common)
        run(args.cmake, '--build', default_build, '--parallel', '2')
        run(args.cmake, '--install', default_build, '--prefix', default_prefix)
    default_package = default_prefix / package_libdir(default_prefix) / 'cmake/branchforge'
    if (default_package / 'branchforgeLlamaCppTargets.cmake').exists():
        raise RuntimeError(f'{default_prefix} has the llama_cpp component')
    rejected = run(args.cmake, '-S', consumer, '-B', work / 'llama-consumer-rejected',
                   f'-DCMAKE_PREFIX_PATH={default_prefix}', request, *common,
                   expected=1)
    if 'no llama_cpp component' not in rejected:
        raise RuntimeError(f'unclear rejection of the llama_cpp component:\n{rejected}')

    print(f'PASS: {len(manifest)} installed files ({installed_bytes} bytes) with the '
          f'llama_cpp component; relocated CMake consumer built and ran a llama.cpp '
          f'runtime against branchforge {version}; component not loaded unless '
          'requested; install without the backend rejected the component')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path,
                        default=Path(__file__).resolve().parents[1],
                        help='source tree to install (default: this checkout)')
    parser.add_argument('--workdir', type=Path,
                        help='new or empty directory for all outputs '
                             '(default: a fresh temporary directory)')
    parser.add_argument('--cmake', default='cmake')
    parser.add_argument('--compiler',
                        help='C++ compiler (default: c++, or with --from-build '
                             'the compiler of that build)')
    parser.add_argument('--cxx-flags', default='',
                        help='CMAKE_CXX_FLAGS for the library and the consumer')
    parser.add_argument('--from-build', type=Path, metavar='DIR',
                        help='check the llama_cpp component by installing this '
                             'existing build tree, configured with '
                             '-DBRANCHFORGE_BACKEND_LLAMA_CPP=ON')
    parser.add_argument('--llama-model', type=Path, metavar='GGUF',
                        help='model for the llama_cpp consumer (with --from-build)')
    parser.add_argument('--default-prefix', type=Path, metavar='DIR',
                        help='with --from-build: an existing install without the '
                             'backend for the rejection check (default: build and '
                             'install one in the work directory)')
    args = parser.parse_args()
    if args.from_build is None and (args.llama_model or args.default_prefix):
        parser.error('--llama-model and --default-prefix need --from-build')

    source = args.source.resolve()
    if args.workdir is None:
        work = Path(tempfile.mkdtemp(prefix='branchforge-install-check-'))
    else:
        work = args.workdir.resolve()
        if work.exists() and any(work.iterdir()):
            raise RuntimeError(f'--workdir {work} is not empty')
        work.mkdir(parents=True, exist_ok=True)
    major, minor, patch = project_version(source)
    version = f'{major}.{minor}.{patch}'
    print(f'checking branchforge {version} install in {work}', flush=True)

    if args.from_build is not None:
        check_llama_component(args, source, work, major, minor, version)
        return

    build, prefix = work / 'build', work / 'prefix'
    common = [f'-DCMAKE_CXX_COMPILER={args.compiler or "c++"}',
              f'-DCMAKE_CXX_FLAGS={args.cxx_flags}']
    run(args.cmake, '-S', source, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_TESTING=OFF', *common)
    run(args.cmake, '--build', build, '--parallel', '2')
    run(args.cmake, '--install', build, '--prefix', prefix)

    manifest = check_manifest(build, prefix)
    libdir = package_libdir(prefix)
    demo_name = 'branchforge_demo.exe' if sys.platform == 'win32' else 'branchforge_demo'
    require_files(prefix, base_expected(libdir, demo_name))

    # A copied prefix whose path contains a space catches absolute build or
    # source paths leaking into the exported package files.
    relocated = work / 'relocated prefix'
    shutil.copytree(prefix, relocated, symlinks=True)

    consumer = work / 'consumer'
    consumer.mkdir()
    (consumer / 'CMakeLists.txt').write_text(CONSUMER_CMAKE)
    (consumer / 'main.cpp').write_text(CONSUMER_MAIN)
    consumer_build = work / 'consumer-build'
    run(args.cmake, '-S', consumer, '-B', consumer_build,
        f'-DCMAKE_PREFIX_PATH={relocated}', f'-DBRANCHFORGE_REQUEST={major}.{minor}',
        '-DCMAKE_BUILD_TYPE=Release', *common)
    run(args.cmake, '--build', consumer_build, '--parallel', '2')
    output = run(consumer_build / 'consumer')
    if output.strip() != f'consumer ok {version}':
        raise RuntimeError(f'unexpected consumer output: {output!r}')

    # SameMinorVersion: a request for the next minor version must not match.
    rejected = run(args.cmake, '-S', consumer, '-B', work / 'consumer-rejected',
                   f'-DCMAKE_PREFIX_PATH={relocated}',
                   f'-DBRANCHFORGE_REQUEST={major}.{minor + 1}', *common, expected=1)
    if 'branchforge' not in rejected:
        raise RuntimeError('version rejection did not mention the package')

    demo = run(relocated / 'bin' / demo_name)
    if 'kept position=3 tokens=[4,8,15]' not in demo:
        raise RuntimeError(f'unexpected installed demo output:\n{demo}')

    print(f'PASS: {len(manifest)} installed files; relocated CMake consumer built '
          f'and ran against branchforge {version} (sampling matched the one-token loop); {major}.{minor + 1} request '
          'rejected; installed demo ran')


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        print(f'FAIL: {error}', file=sys.stderr)
        sys.exit(1)
