"""Pretty-printer for core terms.

Emits something close to the surface syntax so that error messages and
``eval`` output are readable.  Not round-trippable — binders carry only
their display name, and shadowed variables are disambiguated by index.
"""

from __future__ import annotations

from typing import List

from .core import (
    App,
    Const,
    Ctor,
    Elim,
    Lam,
    Let,
    Meta,
    Pi,
    Term,
    Universe,
    Var,
)


def pretty_term(t: Term, names: List[str] | None = None) -> str:
    names = names if names is not None else []
    return _pp(t, names, prec=0)


def _fresh(name: str, names: List[str]) -> str:
    if name == "_" or name not in names:
        return name
    k = 1
    while f"{name}{k}" in names:
        k += 1
    return f"{name}{k}"


def _pp(t: Term, names: List[str], prec: int) -> str:
    if isinstance(t, Var):
        if 0 <= t.idx < len(names):
            return names[len(names) - 1 - t.idx]
        return f"{t.name}#{t.idx}"
    if isinstance(t, Const):
        return t.name
    if isinstance(t, Universe):
        return "Type" if t.level == 0 else f"Type {t.level}"
    if isinstance(t, Meta):
        return f"?{t.id}"
    if isinstance(t, Pi):
        n = _fresh(t.name, names)
        dom = _pp(t.domain, names, prec=1)
        if t.name == "_" or not _body_uses_var(t.codomain, 0):
            cod = _pp(t.codomain, names + [n], prec=0)
            s = f"{dom} -> {cod}"
        else:
            cod = _pp(t.codomain, names + [n], prec=0)
            s = f"forall ({n} : {dom}), {cod}"
        return _paren(s, 0, prec)
    if isinstance(t, Lam):
        n = _fresh(t.name, names)
        dom = (
            f"({n} : {_pp(t.domain, names, prec=0)})"
            if t.domain is not None
            else n
        )
        body = _pp(t.body, names + [n], prec=0)
        return _paren(f"fun {dom} => {body}", 0, prec)
    if isinstance(t, App):
        f = _pp(t.func, names, prec=2)
        a = _pp(t.arg, names, prec=3)
        return _paren(f"{f} {a}", 2, prec)
    if isinstance(t, Let):
        n = _fresh(t.name, names)
        ty = _pp(t.ty, names, prec=0)
        val = _pp(t.value, names, prec=0)
        body = _pp(t.body, names + [n], prec=0)
        return _paren(f"let {n} : {ty} := {val} in {body}", 0, prec)
    if isinstance(t, Ctor):
        parts = [t.ctor_name]
        for a in t.args:
            parts.append(_pp(a, names, prec=3))
        if not t.args:
            return t.ctor_name
        return _paren(" ".join(parts), 2, prec)
    if isinstance(t, Elim):
        s = _pp(t.scrutinee, names, prec=3)
        return f"<{t.type_name}_rec {s}>"
    return f"<?{type(t).__name__}>"


def _body_uses_var(t: Term, idx: int) -> bool:
    if isinstance(t, Var):
        return t.idx == idx
    if isinstance(t, (Const, Universe, Meta)):
        return False
    if isinstance(t, Pi):
        return _body_uses_var(t.domain, idx) or _body_uses_var(
            t.codomain, idx + 1
        )
    if isinstance(t, Lam):
        dom_uses = t.domain is not None and _body_uses_var(t.domain, idx)
        return dom_uses or _body_uses_var(t.body, idx + 1)
    if isinstance(t, App):
        return _body_uses_var(t.func, idx) or _body_uses_var(t.arg, idx)
    if isinstance(t, Let):
        return (
            _body_uses_var(t.ty, idx)
            or _body_uses_var(t.value, idx)
            or _body_uses_var(t.body, idx + 1)
        )
    if isinstance(t, Ctor):
        return any(_body_uses_var(a, idx) for a in t.args) or any(
            _body_uses_var(p, idx) for p in t.params
        )
    if isinstance(t, Elim):
        return (
            any(_body_uses_var(p, idx) for p in t.params)
            or _body_uses_var(t.motive, idx)
            or any(_body_uses_var(m, idx) for m in t.methods)
            or _body_uses_var(t.scrutinee, idx)
        )
    return False


def _paren(s: str, this_prec: int, outer_prec: int) -> str:
    return f"({s})" if this_prec < outer_prec else s
