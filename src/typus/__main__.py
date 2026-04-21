"""Command-line entry point: ``python -m typus``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import Signature
from .driver import DriverError, process_program
from .elaborate import ElabError
from .lexer import LexError
from .parser import ParseError, parse
from .repl import run_repl


def _run_file(path: Path, sig: Signature, verbose: bool) -> Signature:
    src = path.read_text(encoding="utf-8")
    decls = parse(src, str(path))
    result = process_program(decls, sig=sig)
    if verbose:
        for line in result.outputs:
            print(line)
    return result.sig


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="typus",
        description="A small dependently-typed proof assistant.",
    )
    p.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Typus source files to load (.tp).",
    )
    p.add_argument(
        "--repl",
        action="store_true",
        help="Start an interactive REPL after loading files.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-declaration acceptance messages.",
    )
    args = p.parse_args(argv)

    sig = Signature()
    # Always load the prelude first unless disabled.
    prelude_path = Path(__file__).with_name("stdlib") / "prelude.tp"
    if prelude_path.exists():
        try:
            sig = _run_file(prelude_path, sig, verbose=False)
        except (LexError, ParseError, ElabError, DriverError) as e:
            print(f"error loading prelude: {e}", file=sys.stderr)
            return 1

    for fp in args.files:
        try:
            sig = _run_file(fp, sig, verbose=not args.quiet)
        except (LexError, ParseError, ElabError, DriverError) as e:
            print(f"{fp}: {e}", file=sys.stderr)
            return 1

    if args.repl or not args.files:
        return run_repl(sig)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
