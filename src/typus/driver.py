"""Top-level driver.

Turns a parsed program (list of declarations) into a processed signature
with all definitions and theorems accepted (i.e. type-checked).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .core import Context, Definition, Env, InductiveType, Signature
from .elaborate import (
    ElabError,
    ElabState,
    elab_axiom,
    elab_definition,
    elab_inductive,
    infer,
    infer_type,
)
from .normalize import MetaStore, eval_term, normalize, quote
from .pretty import pretty_term
from .raw import (
    RAxiom,
    RCheck,
    RDef,
    REval,
    RInductive,
    RPrint,
    RTheorem,
)


class DriverError(Exception):
    pass


@dataclass
class DriverResult:
    sig: Signature
    outputs: List[str]


def _auto_derive_eliminator(ind: InductiveType, st: ElabState) -> None:
    """Register ``{ind.name}_rec`` as an axiom of the generated eliminator
    type.  The actual reduction is handled by :mod:`typus.normalize` when an
    :class:`Elim` node fires — so the axiom is only used for external
    references (e.g. the ``rewrite`` tactic uses ``Eq_rec``)."""

    from .elaborate import _eliminator_type

    ty_t = _eliminator_type(ind)
    name = f"{ind.name}_rec"
    st.sig.add_def(Definition(name=name, ty=ty_t, value=None))


def _eliminator_beta(sig: Signature) -> dict:
    """Build a lookup: eliminator-constant-name -> (InductiveType). Used by
    the evaluator when it encounters ``Foo_rec`` applied to enough arguments
    to perform a reduction step. Currently we rely on ``Elim`` nodes
    directly; ``_rec`` axioms are applied manually by tactics only."""
    return {f"{ind.name}_rec": ind for ind in sig.inductives.values()}


def process_program(decls: list, sig: Optional[Signature] = None) -> DriverResult:
    sig = sig if sig is not None else Signature()
    metas = MetaStore()
    st = ElabState(sig=sig, metas=metas)
    outputs: List[str] = []

    for decl in decls:
        if isinstance(decl, RInductive):
            ind = elab_inductive(decl, st)
            _auto_derive_eliminator(ind, st)
            outputs.append(f"inductive {ind.name} accepted")
        elif isinstance(decl, RDef):
            d = elab_definition(decl, st)
            sig.add_def(d)
            outputs.append(f"def {d.name} accepted")
        elif isinstance(decl, RAxiom):
            d = elab_axiom(decl, st)
            sig.add_def(d)
            outputs.append(f"axiom {d.name} accepted")
        elif isinstance(decl, RTheorem):
            d = _elab_theorem(decl, st)
            sig.add_def(d)
            outputs.append(f"theorem {d.name} proved")
        elif isinstance(decl, RCheck):
            t, ty = infer(decl.term, Context(), st)
            outputs.append(f"check: {pretty_term(t)} : {pretty_term(quote(ty, 0, sig, metas))}")
        elif isinstance(decl, REval):
            t, ty = infer(decl.term, Context(), st)
            normal = normalize(t, Env(), sig, metas)
            outputs.append(
                f"eval: {pretty_term(normal)} : {pretty_term(quote(ty, 0, sig, metas))}"
            )
        elif isinstance(decl, RPrint):
            d = sig.lookup_def(decl.name)
            if d is None:
                ind = sig.lookup_ind(decl.name)
                if ind is None:
                    raise DriverError(f"print: unknown name {decl.name}")
                lines = [f"inductive {ind.name} : Type {ind.universe}"]
                for cname, args in ind.constructors:
                    arg_repr = " ".join(
                        f"({n} : {pretty_term(t)})" for n, t in args
                    )
                    lines.append(f"  | {cname} {arg_repr}".rstrip())
                outputs.append("\n".join(lines))
            else:
                body = "" if d.value is None else f" := {pretty_term(d.value)}"
                outputs.append(f"{d.name} : {pretty_term(d.ty)}{body}")
        else:
            raise DriverError(f"unknown declaration kind {type(decl).__name__}")

    return DriverResult(sig=sig, outputs=outputs)


def _elab_theorem(decl: RTheorem, st: ElabState) -> Definition:
    # Elaborate the type first.
    ty_t, _ = infer_type(decl.ty, Context(), st)
    ty_v = eval_term(ty_t, Env(), st.sig, st.metas)

    if decl.proof is not None:
        from .elaborate import check

        val_t = check(decl.proof, ty_v, Context(), st)
        return Definition(decl.name, ty_t, val_t)

    if decl.tactic_script is not None:
        from .tactics import run_proof_script

        proof_term = run_proof_script(ty_v, decl.tactic_script, Context(), st)
        return Definition(decl.name, ty_t, proof_term)

    raise DriverError(f"theorem {decl.name} has no proof")
