# Releasing

Releases are built by [`.github/workflows/release.yml`](../.github/workflows/release.yml)
and always start as a draft. Nothing is published until a maintainer does it.

1. **Prepare.** On a release pull request, set `project(branchforge VERSION X.Y.Z)`
   in `CMakeLists.txt` and move the `Unreleased` entries in
   [`CHANGELOG.md`](../CHANGELOG.md) under a dated `X.Y.Z` heading. Merge once CI
   is green.
2. **Tag.** Tag the merged commit on `main` and push the tag:

   ```sh
   git tag -a vX.Y.Z -m "Branchforge X.Y.Z"
   git push origin vX.Y.Z
   ```

   To rebuild a draft without a new tag, run the workflow manually with the tag
   as input; it builds the commit the workflow is dispatched on.
3. **Draft.** The workflow fails unless the tag equals the CMake project version.
   It then runs the four CPU test jobs of the CI matrix (without the llama.cpp
   backend build), builds `branchforge-X.Y.Z-<platform>.tar.gz`
   for `linux-x86_64`, `linux-arm64` and `macos-arm64` by installing into a staged
   prefix and running the staged `bin/branchforge_demo`, builds and tests the
   `git archive` source tarball `branchforge-X.Y.Z.tar.gz` after checking that it
   holds no local planning or tool files, and creates a draft release with all
   archives and `SHA256SUMS`. A test or bundle job that fails or is cancelled
   (for example when GitHub reports that no macOS runner was acquired) does
   not cancel the others; "Re-run failed jobs" repeats only that job and the
   jobs that depend on it.
4. **Verify.** Download the draft's files, run `sha256sum -c SHA256SUMS`, list each
   archive with `tar -tzf`, and on at least one platform extract a bundle and run
   its `bin/branchforge_demo`. Point a CMake project at the extracted bundle
   with `CMAKE_PREFIX_PATH` as described in [build help](BUILDING.md). Check the
   release notes against the changelog.
5. **Publish.** Edit the draft's notes if needed and publish it in the GitHub
   interface. If verification fails, delete the draft and the tag, fix the
   problem on `main`, and start again with a new commit.

The binary bundles contain a static library built with each runner's default
compiler; they make no ABI promise and are intended for evaluation of the CPU
reference runtime. They are built without the llama.cpp backend, so they do
not contain its `llama_cpp` package component.
