"""Interactive REPL for Typus."""

from __future__ import annotations

import sys
from typing import Optional

from .core import Context, Env, Signature
from .driver import DriverError, process_program
from .elaborate import ElabError, ElabState, infer
from .lexer import LexError
from .normalize import MetaStore, normalize, quote
from .parser import ParseError, Parser, tokenize
from .pretty import pretty_term


BANNER = """\
Typus v{version} — a dependently-typed proof assistant
Type ':q' to quit, ':help' for commands.
"""


HELP = """\
Commands:
  :q, :quit             exit the REPL
  :help                 show this help
  :load <file>          parse and elaborate a .tp file
  :context              show current signature

Syntax:
  def  f (x : T) : U := body.
  axiom name : ty.
  inductive T : Type := | c1 | c2 args.
  theorem name : ty := proof_term.
  theorem name : ty.  proof  intro. exact ... qed.
  check expr.
  eval expr.
  print name.
"""


def _run_source(src: str, sig: Signature, label: str = "<repl>") -> Signature:
    decls = Parser(tokenize(src, label), label).parse_program()
    result = process_program(decls, sig=sig)
    for out in result.outputs:
        print(out)
    return result.sig


def run_repl(sig: Signature | None = None) -> int:
    from . import __version__

    print(BANNER.format(version=__version__))
    if sig is None:
        sig = Signature()

    buffer = ""
    prompt = "typus> "
    while True:
        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        stripped = line.strip()
        if stripped in (":q", ":quit"):
            return 0
        if stripped == ":help":
            print(HELP)
            continue
        if stripped.startswith(":load "):
            path = stripped[len(":load "):].strip()
            try:
                with open(path, "r", encoding="utf-8") as f:
                    src = f.read()
                sig = _run_source(src, sig, path)
            except FileNotFoundError:
                print(f"error: file not found: {path}")
            except (LexError, ParseError, ElabError, DriverError) as e:
                print(f"error: {e}")
            continue
        if stripped == ":context":
            for name in sig.inductives:
                print(f"inductive {name}")
            for name, d in sig.defs.items():
                print(f"{name} : {pretty_term(d.ty)}")
            continue

        # accumulate until we hit a terminating '.'
        buffer += line + "\n"
        if "." not in buffer:
            prompt = "  ... "
            continue
        prompt = "typus> "
        try:
            sig = _run_source(buffer, sig)
        except (LexError, ParseError, ElabError, DriverError) as e:
            print(f"error: {e}")
        buffer = ""
