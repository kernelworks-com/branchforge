#!/usr/bin/env python3
"""Install Branchforge into a temporary prefix and use it from a CMake consumer.

Steps: configure, build and install this source tree into <workdir>/prefix;
check the installed layout; copy the prefix to a path containing a space;
configure, build and run an out-of-tree consumer that uses
find_package(branchforge CONFIG REQUIRED) and checks sample_and_advance
against the public one-token loop; confirm that a request for a
different minor version is rejected; run the installed branchforge_demo.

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
    parser.add_argument('--compiler', default='c++', help='C++ compiler')
    parser.add_argument('--cxx-flags', default='',
                        help='CMAKE_CXX_FLAGS for the library and the consumer')
    args = parser.parse_args()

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

    build, prefix = work / 'build', work / 'prefix'
    common = [f'-DCMAKE_CXX_COMPILER={args.compiler}',
              f'-DCMAKE_CXX_FLAGS={args.cxx_flags}']
    run(args.cmake, '-S', source, '-B', build, '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_TESTING=OFF', *common)
    run(args.cmake, '--build', build, '--parallel', '2')
    run(args.cmake, '--install', build, '--prefix', prefix)

    manifest = [Path(line) for line in
                (build / 'install_manifest.txt').read_text().splitlines() if line]
    forbidden = {'agents.md', 'agent.md', 'plan.md'}
    for path in manifest:
        if not path.is_relative_to(prefix):
            raise RuntimeError(f'installed file outside the prefix: {path}')
        parts = [part.lower() for part in path.relative_to(prefix).parts]
        if forbidden.intersection(parts) or any(p.startswith('.') for p in parts):
            raise RuntimeError(f'private or hidden file was installed: {path}')

    libdirs = [d for d in ('lib', 'lib64') if (prefix / d / 'cmake/branchforge').is_dir()]
    if len(libdirs) != 1:
        raise RuntimeError('expected exactly one lib*/cmake/branchforge directory')
    package_dir = Path(libdirs[0]) / 'cmake/branchforge'
    demo_name = 'branchforge_demo.exe' if sys.platform == 'win32' else 'branchforge_demo'
    expected = [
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
    missing = [str(item) for item in expected if not (prefix / item).is_file()]
    if missing:
        raise RuntimeError('missing installed files: ' + ', '.join(missing))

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
