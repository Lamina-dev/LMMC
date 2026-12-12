#!/usr/bin/env python3
"""Fetch the public decTest input pinned by the Decimal reference runner."""

import argparse
import ast
import hashlib
from pathlib import Path
import sys
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--optional", action="store_true")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("destination must not already exist")
    runner = Path(__file__).resolve().parent.parent / "tests/decimal/dectest.py"
    tree = ast.parse(runner.read_text(encoding="utf-8"))
    expected = next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "ARCHIVE_SHA256"
                            for target in node.targets))
    try:
        with urllib.request.urlopen("https://speleotrove.com/decimal/dectest.zip", timeout=None) as response:
            archive = response.read(32 * 1024 * 1024 + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        print(("::warning::" if args.optional else "::error::") +
              "Pinned decTest dependency unavailable: " + str(error), file=sys.stderr)
        return 0 if args.optional else 1
    if len(archive) > 32 * 1024 * 1024 or hashlib.sha256(archive).hexdigest() != expected:
        print("::error::decTest archive does not match the pinned SHA-256", file=sys.stderr)
        return 1
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(archive)
    print("Pinned decTest archive:", args.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
