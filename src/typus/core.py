"""Core syntax: terms, values, environments.

Terms are the raw syntactic objects produced by the parser and stored in the
global signature. Values are the semantic domain used by normalization-by-
evaluation: a mix of closures, neutral terms, and data constructors.

We use a mix of named variables (for free/global names) and de Bruijn indices
(for bound variables). The binder carries its original name for display only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


class Term:
    """Base class for all syntactic terms."""

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        from .pretty import pretty_term

        return pretty_term(self)


@dataclass(frozen=True)
class Var(Term):
    """Bound variable, referenced by de Bruijn index."""

    name: str
    idx: int


@dataclass(frozen=True)
class Const(Term):
    """Reference to a global definition."""

    name: str


@dataclass(frozen=True)
class Universe(Term):
    """Type universe at a given level. Type 0 : Type 1 : Type 2 ..."""

    level: int


@dataclass(frozen=True)
class Pi(Term):
    """Dependent function type: forall (name : domain), codomain."""

    name: str
    domain: Term
    codomain: Term


@dataclass(frozen=True)
class Lam(Term):
    """Lambda abstraction: fun (name : domain) => body. Domain may be None
    during elaboration (implicit domain to be inferred)."""

    name: str
    domain: Optional[Term]
    body: Term


@dataclass(frozen=True)
class App(Term):
    """Application."""

    func: Term
    arg: Term


@dataclass(frozen=True)
class Let(Term):
    """let name : ty := value in body."""

    name: str
    ty: Term
    value: Term
    body: Term


@dataclass(frozen=True)
class Meta(Term):
    """Metavariable — a hole to be solved by unification."""

    id: int


@dataclass(frozen=True)
class Ctor(Term):
    """Fully applied (or partially applied) data constructor reference.

    args are stored in application order; partial applications are represented
    by a Ctor plus a chain of App nodes if needed; but the elaborator prefers
    to keep them here for efficient reduction.
    """

    type_name: str  # e.g. "Nat"
    ctor_name: str  # e.g. "succ"
    params: tuple  # type parameters (Term, ...)
    args: tuple  # (Term, ...)


@dataclass(frozen=True)
class Elim(Term):
    """Eliminator application for an inductive type.

    We keep the motive, the methods (one per constructor) and the scrutinee.
    Reduction fires when the scrutinee is a canonical Ctor.
    """

    type_name: str
    params: tuple  # (Term, ...)
    motive: Term
    methods: tuple  # (Term, ...)
    scrutinee: Term


# ---------------------------------------------------------------------------
# Values (semantic domain for NbE)
# ---------------------------------------------------------------------------


class Value:
    """Base class for runtime values used during normalization."""


@dataclass
class VUniverse(Value):
    level: int


@dataclass
class VPi(Value):
    name: str
    domain: Value
    codomain: "Closure"


@dataclass
class VLam(Value):
    name: str
    body: "Closure"


@dataclass
class VNeutral(Value):
    neutral: "Neutral"
    ty: Optional[Value] = None


@dataclass
class VCtor(Value):
    type_name: str
    ctor_name: str
    params: tuple  # (Value, ...)
    args: tuple  # (Value, ...)


# Neutral terms: stuck computations waiting on a free variable or metavariable


class Neutral:
    pass


@dataclass
class NVar(Neutral):
    """Free variable / de Bruijn level used during read-back."""

    level: int
    name: str


@dataclass
class NConst(Neutral):
    """Opaque global reference (an axiom or a definition we chose not to
    unfold)."""

    name: str


@dataclass
class NMeta(Neutral):
    id: int


@dataclass
class NApp(Neutral):
    func: Neutral
    arg: Value


@dataclass
class NElim(Neutral):
    type_name: str
    params: tuple
    motive: Value
    methods: tuple
    scrutinee: Neutral


# ---------------------------------------------------------------------------
# Closures
# ---------------------------------------------------------------------------


@dataclass
class Closure:
    """A closure capturing an environment and a body term."""

    env: "Env"
    body: Term

    def apply(self, arg: Value, evaluator: Callable[[Term, "Env"], Value]) -> Value:
        new_env = self.env.extend(arg)
        return evaluator(self.body, new_env)


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Env:
    """Immutable cons-list of values, indexed from the tail (de Bruijn)."""

    values: tuple = ()

    def extend(self, v: Value) -> "Env":
        return Env(self.values + (v,))

    def lookup(self, idx: int) -> Value:
        n = len(self.values)
        if idx < 0 or idx >= n:
            raise IndexError(f"de Bruijn index {idx} out of range (env size {n})")
        return self.values[n - 1 - idx]

    def __len__(self) -> int:
        return len(self.values)


# ---------------------------------------------------------------------------
# Typing context
# ---------------------------------------------------------------------------


@dataclass
class Binding:
    name: str
    ty: Value
    value: Optional[Value] = None  # bound via `let`


@dataclass
class Context:
    """A typing context: a stack of named bindings with their types."""

    bindings: list = field(default_factory=list)

    def extend(self, name: str, ty: Value, value: Optional[Value] = None) -> "Context":
        return Context(self.bindings + [Binding(name, ty, value)])

    def lookup(self, idx: int) -> Binding:
        n = len(self.bindings)
        if idx < 0 or idx >= n:
            raise IndexError(f"de Bruijn index {idx} out of range (ctx size {n})")
        return self.bindings[n - 1 - idx]

    def find(self, name: str) -> Optional[int]:
        """Resolve a name to its de Bruijn index in the local context."""
        for i, b in enumerate(reversed(self.bindings)):
            if b.name == name:
                return i
        return None

    def to_env(self, eval_value: Callable[[Binding, int], Value]) -> Env:
        vals = tuple(eval_value(b, i) for i, b in enumerate(self.bindings))
        return Env(vals)

    def __len__(self) -> int:
        return len(self.bindings)


# ---------------------------------------------------------------------------
# Global signature
# ---------------------------------------------------------------------------


@dataclass
class Definition:
    name: str
    ty: Term
    value: Optional[Term]  # None for axioms


@dataclass
class InductiveType:
    """Declaration of an inductive type family.

    For simplicity we support non-dependent parameters (``params``) but no
    indices; each constructor's argument types may refer to the parameters
    and to preceding inductive occurrences. This is enough to encode Nat,
    Bool, List a, Prod a b, Sum a b, and the identity type ``Eq``.
    """

    name: str
    params: list  # list of (name, Term)
    universe: int
    # constructors: list of (name, arg_types) where arg_types may reference
    # params and earlier positions via de Bruijn indices.
    constructors: list


@dataclass
class Signature:
    """Global environment: definitions, axioms, inductive types."""

    defs: dict = field(default_factory=dict)  # name -> Definition
    inductives: dict = field(default_factory=dict)  # name -> InductiveType

    def add_def(self, d: Definition) -> None:
        if d.name in self.defs or d.name in self.inductives:
            raise ValueError(f"name '{d.name}' already declared")
        self.defs[d.name] = d

    def add_inductive(self, ind: InductiveType) -> None:
        if ind.name in self.defs or ind.name in self.inductives:
            raise ValueError(f"name '{ind.name}' already declared")
        self.inductives[ind.name] = ind

    def lookup_def(self, name: str) -> Optional[Definition]:
        return self.defs.get(name)

    def lookup_ind(self, name: str) -> Optional[InductiveType]:
        return self.inductives.get(name)

    def lookup_ctor(self, name: str) -> Optional[tuple]:
        """Return (inductive, index, arg_types) if ``name`` is a constructor."""
        for ind in self.inductives.values():
            for i, (cname, arg_tys) in enumerate(ind.constructors):
                if cname == name:
                    return ind, i, arg_tys
        return None
