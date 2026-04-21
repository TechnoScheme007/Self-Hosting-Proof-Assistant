"""Raw (surface-level) syntax.

This mirrors the core term language but:
 * uses string names rather than de Bruijn indices;
 * allows holes (``_``) to be inserted anywhere an argument may be inferred;
 * carries source positions for error reporting.

Elaboration takes a :class:`Raw` tree and produces a fully typed core term.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Pos:
    line: int
    col: int
    file: str = "<input>"


class Raw:
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RVar(Raw):
    name: str
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RUniverse(Raw):
    level: int
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RHole(Raw):
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RPi(Raw):
    name: str
    domain: Raw
    codomain: Raw
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RLam(Raw):
    name: str
    domain: Optional[Raw]
    body: Raw
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RApp(Raw):
    func: Raw
    arg: Raw
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RLet(Raw):
    name: str
    ty: Optional[Raw]
    value: Raw
    body: Raw
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RAnnot(Raw):
    term: Raw
    ty: Raw
    pos: Optional[Pos] = None


@dataclass(frozen=True)
class RMatch(Raw):
    """match scrutinee [as name] [return motive] with | pat => body ... end."""

    scrutinee: Raw
    as_name: Optional[str]
    motive: Optional[Raw]
    arms: Tuple  # ((ctor_name, binders, body), ...)
    pos: Optional[Pos] = None


# ---------------------------------------------------------------------------
# Top-level declarations
# ---------------------------------------------------------------------------


@dataclass
class RDef:
    name: str
    params: List[Tuple[str, Raw]]
    ty: Optional[Raw]
    value: Raw
    pos: Optional[Pos] = None


@dataclass
class RAxiom:
    name: str
    ty: Raw
    pos: Optional[Pos] = None


@dataclass
class RInductive:
    name: str
    params: List[Tuple[str, Raw]]
    universe: int
    ctors: List[Tuple[str, List[Tuple[str, Raw]]]]
    pos: Optional[Pos] = None


@dataclass
class RCheck:
    term: Raw
    pos: Optional[Pos] = None


@dataclass
class REval:
    term: Raw
    pos: Optional[Pos] = None


@dataclass
class RPrint:
    name: str
    pos: Optional[Pos] = None


@dataclass
class RTheorem:
    """theorem name : ty := proof_term. (tactic blocks reduce to a proof term
    in the elaborator — see tactics module)."""

    name: str
    ty: Raw
    proof: "Optional[object]" = None  # either Raw or list of tactic steps
    tactic_script: Optional[list] = None
    pos: Optional[Pos] = None
