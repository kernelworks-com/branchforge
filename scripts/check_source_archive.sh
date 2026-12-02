#!/usr/bin/env bash
# Fail if a source archive contains local planning or tool files.
#
# Usage: scripts/check_source_archive.sh ARCHIVE [PREFIX/]
#
# ARCHIVE is a tar file, compressed or not, such as `git archive` output.
# PREFIX is the directory every entry is expected under, with its trailing
# slash, as given to `git archive --prefix`; omit it for an archive without
# one. Both workflows that build source archives run this script.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 ARCHIVE [PREFIX/]" >&2
  exit 2
fi
archive=$1
prefix=${2-}

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

tar -tf "$archive" > "$workdir/entries"
count=$(wc -l < "$workdir/entries" | tr -d ' ')
if [ "$count" -eq 0 ]; then
  echo "::error::source archive $archive has no entries"
  exit 1
fi

if [ -n "$prefix" ]; then
  if awk -v p="$prefix" 'index($0, p) != 1 { print; found = 1 } END { exit !found }' \
      "$workdir/entries"; then
    echo "::error::source archive entries outside $prefix (listed above)"
    exit 1
  fi
fi
# Paths relative to the archive's source root.
awk -v n="${#prefix}" '{ print substr($0, n + 1) }' "$workdir/entries" > "$workdir/paths"

if grep -Ei '(^|/)(agents\.md|agent\.md|plan\.md)$' "$workdir/paths" \
  || grep -E '(^|/)\.[^/]+' "$workdir/paths" \
     | grep -Ev '^(\.github/|\.gitignore$|\.gitattributes$)'; then
  echo "::error::source archive contains private files (listed above)"
  exit 1
fi
echo "no private files in $count archive entries"
