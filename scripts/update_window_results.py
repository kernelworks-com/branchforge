#!/usr/bin/env python3
"""Replace the sliding-window results in docs/BENCHMARKS.md.

Takes the file written by `branchforge_benchmark --window-only --markdown
FILE` and puts its contents between the window-results markers of
docs/BENCHMARKS.md, replacing what was there. Nothing outside the markers
changes; the environment table above them is edited by hand.

Needs only Python's standard library. Exits non-zero if a marker is missing
or appears more than once.
"""
import argparse
from pathlib import Path
import sys

BEGIN = '<!-- window-results:begin -->'
END = '<!-- window-results:end -->'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('markdown', type=Path,
                        help='file written by branchforge_benchmark --markdown')
    parser.add_argument('--doc', type=Path,
                        default=Path(__file__).resolve().parent.parent /
                        'docs' / 'BENCHMARKS.md',
                        help='document to update (default: docs/BENCHMARKS.md)')
    args = parser.parse_args()

    doc = args.doc.read_text(encoding='utf-8')
    if doc.count(BEGIN) != 1 or doc.count(END) != 1:
        sys.exit(f'{args.doc}: expected exactly one {BEGIN} and one {END}')
    start = doc.index(BEGIN) + len(BEGIN)
    end = doc.index(END)
    if end < start:
        sys.exit(f'{args.doc}: {END} comes before {BEGIN}')
    tables = args.markdown.read_text(encoding='utf-8').strip('\n')
    args.doc.write_text(doc[:start] + '\n' + tables + '\n' + doc[end:],
                        encoding='utf-8')
    print(f'updated {args.doc}')


if __name__ == '__main__':
    main()
