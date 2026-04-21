"""Normalization by evaluation.

Evaluation maps terms to values in an environment; read-back ("quoting") maps
values back to terms.  Conversion checking uses beta-eta normal forms via
this round trip.

This module implements ``eval_term``, ``quote``, and ``conv`` (definitional
equality) — the three operations the type checker repeatedly invokes.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .core import (
    App,
    Closure,
    Const,
    Ctor,
    Elim,
    Env,
    Lam,
    Let,
    Meta,
    Neutral,
    NApp,
    NConst,
    NElim,
    NMeta,
    NVar,
    Pi,
    Signature,
    Term,
    Universe,
    VCtor,
    VLam,
    VNeutral,
    VPi,
    VUniverse,
    Value,
    Var,
)


class EvalError(Exception):
    pass


class MetaStore:
    """Holds the solutions of metavariables discovered during unification."""

    def __init__(self) -> None:
        self._solved: Dict[int, Value] = {}
        self._types: Dict[int, Value] = {}
        self._next: int = 0

    def fresh(self, ty: Value) -> int:
        i = self._next
        self._next += 1
        self._types[i] = ty
        return i

    def solve(self, i: int, v: Value) -> None:
        if i in self._solved:
            raise EvalError(f"metavariable ?{i} already solved")
        self._solved[i] = v

    def lookup(self, i: int) -> Optional[Value]:
        return self._solved.get(i)

    def type_of(self, i: int) -> Value:
        return self._types[i]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def eval_term(
    term: Term,
    env: Env,
    sig: Signature,
    metas: MetaStore,
    *,
    unfold_consts: bool = False,
) -> Value:
    t = term
    if isinstance(t, Var):
        return env.lookup(t.idx)
    if isinstance(t, Universe):
        return VUniverse(t.level)
    if isinstance(t, Pi):
        dom = eval_term(t.domain, env, sig, metas, unfold_consts=unfold_consts)
        return VPi(t.name, dom, Closure(env, t.codomain))
    if isinstance(t, Lam):
        return VLam(t.name, Closure(env, t.body))
    if isinstance(t, App):
        f = eval_term(t.func, env, sig, metas, unfold_consts=unfold_consts)
        a = eval_term(t.arg, env, sig, metas, unfold_consts=unfold_consts)
        return apply_value(f, a, sig, metas, unfold_consts=unfold_consts)
    if isinstance(t, Let):
        v = eval_term(t.value, env, sig, metas, unfold_consts=unfold_consts)
        return eval_term(t.body, env.extend(v), sig, metas, unfold_consts=unfold_consts)
    if isinstance(t, Const):
        # 0-ary constructors evaluate directly to a :class:`VCtor`.  Other
        # constructors are left neutral until fully applied (the elaborator
        # folds fully-applied applications into a :class:`Ctor` node).
        cinfo = sig.lookup_ctor(t.name)
        if cinfo is not None:
            ind, _idx, arg_tys = cinfo
            if len(ind.params) + len(arg_tys) == 0:
                return VCtor(t.name if False else ind.name, t.name, (), ())
            return VNeutral(NConst(t.name))
        d = sig.lookup_def(t.name)
        if d is not None and d.value is not None and unfold_consts:
            # Unfold once; within the unfolded body we do NOT propagate
            # unfold_consts so recursive references stay opaque.  This
            # suffices for structurally-decreasing recursion via match
            # (which becomes an Elim firing on canonical scrutinees).
            return eval_term(d.value, Env(), sig, metas, unfold_consts=False)
        # opaque: defs kept folded, axioms, inductive type names, eliminators
        return VNeutral(NConst(t.name))
    if isinstance(t, Meta):
        sol = metas.lookup(t.id)
        if sol is not None:
            return sol
        return VNeutral(NMeta(t.id))
    if isinstance(t, Ctor):
        params = tuple(
            eval_term(p, env, sig, metas, unfold_consts=unfold_consts) for p in t.params
        )
        args = tuple(
            eval_term(a, env, sig, metas, unfold_consts=unfold_consts) for a in t.args
        )
        return VCtor(t.type_name, t.ctor_name, params, args)
    if isinstance(t, Elim):
        params = tuple(
            eval_term(p, env, sig, metas, unfold_consts=unfold_consts) for p in t.params
        )
        motive = eval_term(t.motive, env, sig, metas, unfold_consts=unfold_consts)
        methods = tuple(
            eval_term(m, env, sig, metas, unfold_consts=unfold_consts)
            for m in t.methods
        )
        scrut = eval_term(t.scrutinee, env, sig, metas, unfold_consts=unfold_consts)
        return apply_elim(
            t.type_name,
            params,
            motive,
            methods,
            scrut,
            sig,
            metas,
            unfold_consts=unfold_consts,
        )
    raise EvalError(f"cannot evaluate: {t!r}")


def apply_value(
    f: Value,
    a: Value,
    sig: Signature,
    metas: MetaStore,
    *,
    unfold_consts: bool = False,
) -> Value:
    if isinstance(f, VLam):
        return f.body.apply(
            a,
            lambda tm, env: eval_term(
                tm, env, sig, metas, unfold_consts=unfold_consts
            ),
        )
    if isinstance(f, VNeutral):
        return VNeutral(NApp(f.neutral, a))
    raise EvalError(f"cannot apply non-function value: {f!r}")


def apply_elim(
    type_name: str,
    params: tuple,
    motive: Value,
    methods: tuple,
    scrut: Value,
    sig: Signature,
    metas: MetaStore,
    *,
    unfold_consts: bool = False,
) -> Value:
    ind = sig.lookup_ind(type_name)
    if ind is None:
        raise EvalError(f"no such inductive type: {type_name}")
    if isinstance(scrut, VCtor) and scrut.type_name == type_name:
        # find constructor index
        idx = None
        for i, (cname, _args) in enumerate(ind.constructors):
            if cname == scrut.ctor_name:
                idx = i
                break
        if idx is None:
            raise EvalError(
                f"constructor {scrut.ctor_name} not in {type_name}"
            )
        method = methods[idx]
        _cname, arg_tys = ind.constructors[idx]
        # Apply all args first, then all IHs (one per recursive arg in order).
        result = method
        for arg in scrut.args:
            result = apply_value(
                result, arg, sig, metas, unfold_consts=unfold_consts
            )
        for j, arg in enumerate(scrut.args):
            if _is_recursive_arg(arg_tys[j][1], type_name):
                rec = apply_elim(
                    type_name,
                    params,
                    motive,
                    methods,
                    arg,
                    sig,
                    metas,
                    unfold_consts=unfold_consts,
                )
                result = apply_value(
                    result, rec, sig, metas, unfold_consts=unfold_consts
                )
        return result
    if isinstance(scrut, VNeutral):
        # Try to make progress by unfolding the scrutinee once.  This lets
        # nested recursive calls reduce (e.g. in ``plus (plus (succ k) b) c``
        # the inner ``plus (succ k) b`` reduces to a canonical ``succ _`` so
        # the outer elimination can fire).
        unfolded = _unfold_neutral(scrut.neutral, sig, metas)
        if unfolded is not None:
            unfolded = force(unfolded, metas)
            if not (isinstance(unfolded, VNeutral) and isinstance(
                unfolded.neutral, (NElim,)
            )):
                return apply_elim(
                    type_name,
                    params,
                    motive,
                    methods,
                    unfolded,
                    sig,
                    metas,
                    unfold_consts=unfold_consts,
                )
        return VNeutral(
            NElim(type_name, params, motive, methods, scrut.neutral)
        )
    raise EvalError(
        f"cannot eliminate value of shape {type(scrut).__name__} at {type_name}"
    )


def _is_recursive_arg(ty: Term, type_name: str) -> bool:
    """Heuristic: check whether a constructor argument type is the inductive
    type itself (possibly applied to parameters)."""

    cur = ty
    while isinstance(cur, App):
        cur = cur.func
    return isinstance(cur, Const) and cur.name == type_name


# ---------------------------------------------------------------------------
# Read-back (quote): Value -> Term
# ---------------------------------------------------------------------------


def quote(v: Value, level: int, sig: Signature, metas: MetaStore) -> Term:
    v = force(v, metas)
    if isinstance(v, VUniverse):
        return Universe(v.level)
    if isinstance(v, VPi):
        dom_t = quote(v.domain, level, sig, metas)
        cod_v = v.codomain.apply(
            VNeutral(NVar(level, v.name)),
            lambda tm, env: eval_term(tm, env, sig, metas),
        )
        cod_t = quote(cod_v, level + 1, sig, metas)
        return Pi(v.name, dom_t, cod_t)
    if isinstance(v, VLam):
        body_v = v.body.apply(
            VNeutral(NVar(level, v.name)),
            lambda tm, env: eval_term(tm, env, sig, metas),
        )
        return Lam(v.name, None, quote(body_v, level + 1, sig, metas))
    if isinstance(v, VNeutral):
        return quote_neutral(v.neutral, level, sig, metas)
    if isinstance(v, VCtor):
        params = tuple(quote(p, level, sig, metas) for p in v.params)
        args = tuple(quote(a, level, sig, metas) for a in v.args)
        return Ctor(v.type_name, v.ctor_name, params, args)
    raise EvalError(f"cannot quote value: {v!r}")


def quote_neutral(
    n: Neutral, level: int, sig: Signature, metas: MetaStore
) -> Term:
    if isinstance(n, NVar):
        return Var(n.name, level - n.level - 1)
    if isinstance(n, NConst):
        return Const(n.name)
    if isinstance(n, NMeta):
        return Meta(n.id)
    if isinstance(n, NApp):
        f = quote_neutral(n.func, level, sig, metas)
        a = quote(n.arg, level, sig, metas)
        return App(f, a)
    if isinstance(n, NElim):
        params = tuple(quote(p, level, sig, metas) for p in n.params)
        motive = quote(n.motive, level, sig, metas)
        methods = tuple(quote(m, level, sig, metas) for m in n.methods)
        scrut = quote_neutral(n.scrutinee, level, sig, metas)
        return Elim(n.type_name, params, motive, methods, scrut)
    raise EvalError(f"cannot quote neutral: {n!r}")


def force(v: Value, metas: MetaStore) -> Value:
    while isinstance(v, VNeutral) and isinstance(v.neutral, NMeta):
        sol = metas.lookup(v.neutral.id)
        if sol is None:
            return v
        v = sol
    return v


# ---------------------------------------------------------------------------
# Conversion (definitional equality)
# ---------------------------------------------------------------------------


def conv(a: Value, b: Value, level: int, sig: Signature, metas: MetaStore) -> bool:
    """Beta-eta equivalence of values (with delta unfolding of definitions).

    If one side is an unsolved bare metavariable, we solve it eagerly to
    equal the other side. This is a cheap first-order pattern unification
    step; it is sufficient for the tactics in this kernel."""

    a = force(a, metas)
    b = force(b, metas)

    # Pattern unification for bare metas.
    from .core import NMeta

    if isinstance(a, VNeutral) and isinstance(a.neutral, NMeta):
        try:
            metas.solve(a.neutral.id, b)
        except EvalError:
            pass
        return True
    if isinstance(b, VNeutral) and isinstance(b.neutral, NMeta):
        try:
            metas.solve(b.neutral.id, a)
        except EvalError:
            pass
        return True

    if isinstance(a, VUniverse) and isinstance(b, VUniverse):
        # This kernel uses Type-in-Type (all universes identified).
        # See README for the soundness caveat this implies.
        return True

    if isinstance(a, VPi) and isinstance(b, VPi):
        if not conv(a.domain, b.domain, level, sig, metas):
            return False
        dummy = VNeutral(NVar(level, a.name))
        a_cod = a.codomain.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        b_cod = b.codomain.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        return conv(a_cod, b_cod, level + 1, sig, metas)

    if isinstance(a, VLam) and isinstance(b, VLam):
        dummy = VNeutral(NVar(level, a.name))
        a_body = a.body.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        b_body = b.body.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        return conv(a_body, b_body, level + 1, sig, metas)

    # eta-expansion for lambdas
    if isinstance(a, VLam) and not isinstance(b, VLam):
        dummy = VNeutral(NVar(level, a.name))
        a_body = a.body.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        b_app = apply_value(b, dummy, sig, metas)
        return conv(a_body, b_app, level + 1, sig, metas)
    if isinstance(b, VLam) and not isinstance(a, VLam):
        dummy = VNeutral(NVar(level, b.name))
        b_body = b.body.apply(
            dummy, lambda tm, env: eval_term(tm, env, sig, metas)
        )
        a_app = apply_value(a, dummy, sig, metas)
        return conv(a_app, b_body, level + 1, sig, metas)

    if isinstance(a, VCtor) and isinstance(b, VCtor):
        if a.type_name != b.type_name or a.ctor_name != b.ctor_name:
            return False
        if len(a.args) != len(b.args):
            return False
        for x, y in zip(a.args, b.args):
            if not conv(x, y, level, sig, metas):
                return False
        return True

    if isinstance(a, VNeutral) and isinstance(b, VNeutral):
        if conv_neutral(a.neutral, b.neutral, level, sig, metas):
            return True
        # delta unfolding on either side if either is a defined constant
        a_un = _unfold_neutral(a.neutral, sig, metas)
        b_un = _unfold_neutral(b.neutral, sig, metas)
        if a_un is not None and b_un is not None:
            return conv(a_un, b_un, level, sig, metas)
        if a_un is not None:
            return conv(a_un, b, level, sig, metas)
        if b_un is not None:
            return conv(a, b_un, level, sig, metas)
        return False

    # mixed: neutral constant vs non-neutral — try unfolding
    if isinstance(a, VNeutral):
        a_un = _unfold_neutral(a.neutral, sig, metas)
        if a_un is not None:
            return conv(a_un, b, level, sig, metas)
    if isinstance(b, VNeutral):
        b_un = _unfold_neutral(b.neutral, sig, metas)
        if b_un is not None:
            return conv(a, b_un, level, sig, metas)

    return False


def conv_neutral(
    a: Neutral, b: Neutral, level: int, sig: Signature, metas: MetaStore
) -> bool:
    if isinstance(a, NVar) and isinstance(b, NVar):
        return a.level == b.level
    if isinstance(a, NConst) and isinstance(b, NConst):
        return a.name == b.name
    if isinstance(a, NMeta) and isinstance(b, NMeta):
        return a.id == b.id
    if isinstance(a, NApp) and isinstance(b, NApp):
        return conv_neutral(a.func, b.func, level, sig, metas) and conv(
            a.arg, b.arg, level, sig, metas
        )
    if isinstance(a, NElim) and isinstance(b, NElim):
        if a.type_name != b.type_name:
            return False
        if len(a.params) != len(b.params):
            return False
        for x, y in zip(a.params, b.params):
            if not conv(x, y, level, sig, metas):
                return False
        if not conv(a.motive, b.motive, level, sig, metas):
            return False
        if len(a.methods) != len(b.methods):
            return False
        for x, y in zip(a.methods, b.methods):
            if not conv(x, y, level, sig, metas):
                return False
        # Scrutinee comparison uses full ``conv`` (rather than structural
        # ``conv_neutral``) so that definitionally-equal scrutinees in
        # different representations — e.g. a raw ``plus k b`` neutral vs an
        # already-reduced ``Nat_rec k`` neutral — compare equal.
        return conv(
            VNeutral(a.scrutinee),
            VNeutral(b.scrutinee),
            level,
            sig,
            metas,
        )
    return False


def _unfold_neutral(
    n: Neutral, sig: Signature, metas: MetaStore
) -> Optional[Value]:
    """Attempt delta-reduction on a neutral spine headed by a defined
    constant.  We unfold the definition once and apply it to the stored
    spine; inside the unfolded body we do NOT propagate ``unfold_consts``
    — recursive self-references stay neutral, and iota reduction (on
    canonical scrutinees) handles structural recursion."""

    spine: List[Value] = []
    cur: Neutral = n
    while isinstance(cur, NApp):
        spine.append(cur.arg)
        cur = cur.func
    if not isinstance(cur, NConst):
        return None
    d = sig.lookup_def(cur.name)
    if d is None or d.value is None:
        return None
    head = eval_term(d.value, Env(), sig, metas, unfold_consts=False)
    for a in reversed(spine):
        head = apply_value(head, a, sig, metas, unfold_consts=False)
    return head


# ---------------------------------------------------------------------------
# Full beta-delta-iota normalization (for ``eval`` at the REPL)
# ---------------------------------------------------------------------------


def normalize(
    term: Term, env: Env, sig: Signature, metas: MetaStore
) -> Term:
    v = eval_term(term, env, sig, metas, unfold_consts=True)
    return quote(v, len(env), sig, metas)
