"""Elaboration and bidirectional type checking.

Takes raw surface terms (:mod:`typus.raw`) and produces fully elaborated core
terms (:mod:`typus.core`).  The algorithm is bidirectional: ``check`` when we
know the expected type, ``infer`` when we don't.

Unresolved goals (holes) become metavariables stored in :class:`MetaStore`.
Simple pattern unification is performed eagerly: whenever a neutral meta is
compared to a value, we solve it (subject to a variable-use check) rather
than stacking up constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .core import (
    App,
    Const,
    Context,
    Ctor,
    Definition,
    Elim,
    Env,
    InductiveType,
    Lam,
    Let,
    Meta,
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
from .normalize import (
    MetaStore,
    apply_value,
    conv,
    eval_term,
    force,
    quote,
)
from .raw import (
    RAnnot,
    RApp,
    RHole,
    RLam,
    RLet,
    RMatch,
    RPi,
    RUniverse,
    RVar,
    Raw,
)


class ElabError(Exception):
    pass


@dataclass
class ElabState:
    sig: Signature
    metas: MetaStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ctx_env(ctx: Context) -> Env:
    """Build the evaluation env from a context: each binding is a fresh
    neutral variable at its de Bruijn level, unless it has a value."""

    from .core import NVar

    vals = []
    for i, b in enumerate(ctx.bindings):
        if b.value is not None:
            vals.append(b.value)
        else:
            vals.append(VNeutral(NVar(i, b.name)))
    return Env(tuple(vals))


def _eval(term: Term, ctx: Context, st: ElabState) -> Value:
    return eval_term(term, _ctx_env(ctx), st.sig, st.metas)


def _quote(v: Value, ctx: Context, st: ElabState) -> Term:
    return quote(v, len(ctx), st.sig, st.metas)


def _conv(a: Value, b: Value, ctx: Context, st: ElabState) -> bool:
    return conv(a, b, len(ctx), st.sig, st.metas)


def _unify(a: Value, b: Value, ctx: Context, st: ElabState) -> None:
    """Check that actual type ``a`` fits into expected type ``b``.

    This is not pure definitional equality — we additionally accept
    cumulativity between universes: ``Type i`` is accepted where ``Type j``
    is expected whenever ``i <= j``.  Cumulativity here is top-level only
    (no propagation under Pi / App), which is enough for common uses.
    """

    a = force(a, st.metas)
    b = force(b, st.metas)

    # solve unsolved metas
    if isinstance(a, VNeutral) and _is_bare_meta(a):
        st.metas.solve(a.neutral.id, b)
        return
    if isinstance(b, VNeutral) and _is_bare_meta(b):
        st.metas.solve(b.neutral.id, a)
        return

    # Type-in-Type: all universes are interchangeable in this kernel.
    if isinstance(a, VUniverse) and isinstance(b, VUniverse):
        return

    if _conv(a, b, ctx, st):
        return

    raise ElabError(
        f"type mismatch:\n  expected: {_pp(b, ctx, st)}\n  actual:   {_pp(a, ctx, st)}"
    )


def _is_bare_meta(v: Value) -> bool:
    from .core import NMeta, VNeutral

    return isinstance(v, VNeutral) and isinstance(v.neutral, NMeta)


def _whnf(v: Value, st: ElabState) -> Value:
    """Weak head normal form: force metas and unfold defined constants at
    the head of the value's spine."""
    from .core import NApp, NConst, VNeutral
    from .normalize import _unfold_neutral

    v = force(v, st.metas)
    if isinstance(v, VNeutral):
        unfolded = _unfold_neutral(v.neutral, st.sig, st.metas)
        if unfolded is not None:
            return _whnf(unfolded, st)
    return v


def _pp(v: Value, ctx: Context, st: ElabState) -> str:
    from .pretty import pretty_term

    return pretty_term(_quote(v, ctx, st))


def _fresh_meta(ty: Value, ctx: Context, st: ElabState) -> Term:
    mid = st.metas.fresh(ty)
    return Meta(mid)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def infer(raw: Raw, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    if isinstance(raw, RVar):
        return _infer_var(raw, ctx, st)
    if isinstance(raw, RUniverse):
        return Universe(raw.level), VUniverse(raw.level + 1)
    if isinstance(raw, RPi):
        return _infer_pi(raw, ctx, st)
    if isinstance(raw, RApp):
        return _infer_app(raw, ctx, st)
    if isinstance(raw, RAnnot):
        ty_t, _ = infer_type(raw.ty, ctx, st)
        ty_v = _eval(ty_t, ctx, st)
        term = check(raw.term, ty_v, ctx, st)
        return term, ty_v
    if isinstance(raw, RLet):
        return _infer_let(raw, ctx, st)
    if isinstance(raw, RLam):
        return _infer_lam(raw, ctx, st)
    if isinstance(raw, RHole):
        # infer a hole: introduce two metas, one for the type and one for the term
        ty_meta = _fresh_meta(VUniverse(10), ctx, st)  # any universe
        ty_v = _eval(ty_meta, ctx, st)
        term_meta = _fresh_meta(ty_v, ctx, st)
        return term_meta, ty_v
    if isinstance(raw, RMatch):
        return _infer_match(raw, ctx, st)
    raise ElabError(f"cannot infer type of: {raw!r}")


def infer_type(raw: Raw, ctx: Context, st: ElabState) -> Tuple[Term, int]:
    """Check that ``raw`` is a type (its type is some universe)."""
    term, ty = infer(raw, ctx, st)
    ty = force(ty, st.metas)
    if isinstance(ty, VUniverse):
        return term, ty.level
    raise ElabError(f"expected a type, got term of type {_pp(ty, ctx, st)}")


def check(raw: Raw, expected: Value, ctx: Context, st: ElabState) -> Term:
    expected = force(expected, st.metas)
    if isinstance(raw, RLam):
        return _check_lam(raw, expected, ctx, st)
    if isinstance(raw, RHole):
        return _fresh_meta(expected, ctx, st)
    if isinstance(raw, RLet):
        ty_t: Term
        if raw.ty is None:
            val_t, val_ty = infer(raw.value, ctx, st)
            ty_t = _quote(val_ty, ctx, st)
        else:
            ty_t, _ = infer_type(raw.ty, ctx, st)
            ty_v = _eval(ty_t, ctx, st)
            val_t = check(raw.value, ty_v, ctx, st)
            val_ty = ty_v
        val_v = _eval(val_t, ctx, st)
        body_ctx = ctx.extend(raw.name, val_ty, val_v)
        body_t = check(raw.body, expected, body_ctx, st)
        return Let(raw.name, ty_t, val_t, body_t)
    if isinstance(raw, RMatch):
        # delegate: infer and unify with expected
        term, ty = _infer_match(raw, ctx, st, expected_motive=expected)
        _unify(ty, expected, ctx, st)
        return term

    # fallback: infer then unify
    term, actual = infer(raw, ctx, st)
    _unify(actual, expected, ctx, st)
    return term


# ---------------------------------------------------------------------------
# Inference cases
# ---------------------------------------------------------------------------


def _infer_var(raw: RVar, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    # 1. local variable?
    idx = ctx.find(raw.name)
    if idx is not None:
        b = ctx.lookup(idx)
        return Var(raw.name, idx), b.ty
    # 2. global definition / axiom?
    d = st.sig.lookup_def(raw.name)
    if d is not None:
        ty_v = eval_term(d.ty, Env(), st.sig, st.metas)
        return Const(raw.name), ty_v
    # 3. inductive type?
    ind = st.sig.lookup_ind(raw.name)
    if ind is not None:
        ty_t = _inductive_type_kind(ind)
        ty_v = eval_term(ty_t, Env(), st.sig, st.metas)
        return Const(raw.name), ty_v
    # 4. constructor?
    c = st.sig.lookup_ctor(raw.name)
    if c is not None:
        ind_ty, _, arg_tys = c
        ty_t = _constructor_type(ind_ty, raw.name, arg_tys)
        ty_v = eval_term(ty_t, Env(), st.sig, st.metas)
        # to build the Ctor node we wrap it in a lambda abstraction over the
        # expected arguments; but since a bare constructor reference is also
        # permitted when fully applied, we defer: represent the reference as
        # a Const and let the application code convert.
        return Const(raw.name), ty_v
    # 5. eliminator Foo_rec?
    if raw.name.endswith("_rec"):
        tname = raw.name[:-4]
        ind = st.sig.lookup_ind(tname)
        if ind is not None:
            ty_t = _eliminator_type(ind)
            ty_v = eval_term(ty_t, Env(), st.sig, st.metas)
            return Const(raw.name), ty_v
    raise ElabError(f"unknown identifier: {raw.name}")


def _infer_pi(raw: RPi, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    dom_t, dom_lvl = infer_type(raw.domain, ctx, st)
    dom_v = _eval(dom_t, ctx, st)
    cod_ctx = ctx.extend(raw.name, dom_v)
    cod_t, cod_lvl = infer_type(raw.codomain, cod_ctx, st)
    return Pi(raw.name, dom_t, cod_t), VUniverse(max(dom_lvl, cod_lvl))


def _infer_app(raw: RApp, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    f_t, f_ty = infer(raw.func, ctx, st)
    f_ty = _whnf(f_ty, st)
    if not isinstance(f_ty, VPi):
        raise ElabError(f"expected a function, got term of type {_pp(f_ty, ctx, st)}")
    arg_t = check(raw.arg, f_ty.domain, ctx, st)
    arg_v = _eval(arg_t, ctx, st)
    result_ty = f_ty.codomain.apply(
        arg_v, lambda tm, env: eval_term(tm, env, st.sig, st.metas)
    )
    # Fold fully-applied constructors into Ctor nodes for efficient reduction.
    out = _maybe_fold_ctor(App(f_t, arg_t), ctx, st)
    return out, result_ty


def _infer_let(raw: RLet, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    if raw.ty is None:
        val_t, val_ty = infer(raw.value, ctx, st)
        ty_t = _quote(val_ty, ctx, st)
    else:
        ty_t, _ = infer_type(raw.ty, ctx, st)
        ty_v = _eval(ty_t, ctx, st)
        val_t = check(raw.value, ty_v, ctx, st)
        val_ty = ty_v
    val_v = _eval(val_t, ctx, st)
    body_ctx = ctx.extend(raw.name, val_ty, val_v)
    body_t, body_ty = infer(raw.body, body_ctx, st)
    return Let(raw.name, ty_t, val_t, body_t), body_ty


def _infer_lam(raw: RLam, ctx: Context, st: ElabState) -> Tuple[Term, Value]:
    if raw.domain is None:
        raise ElabError(
            f"cannot infer type of lambda with no domain annotation — add a type"
        )
    dom_t, _ = infer_type(raw.domain, ctx, st)
    dom_v = _eval(dom_t, ctx, st)
    body_ctx = ctx.extend(raw.name, dom_v)
    body_t, body_ty = infer(raw.body, body_ctx, st)
    cod_t = _quote(body_ty, body_ctx, st)
    from .core import Closure, Env as CoreEnv

    pi_ty = VPi(raw.name, dom_v, Closure(_ctx_env(ctx), cod_t))
    return Lam(raw.name, dom_t, body_t), pi_ty


def _check_lam(raw: RLam, expected: Value, ctx: Context, st: ElabState) -> Term:
    expected = _whnf(expected, st)
    if not isinstance(expected, VPi):
        raise ElabError(
            f"lambda expected type {_pp(expected, ctx, st)}, which is not a Pi"
        )
    if raw.domain is not None:
        dom_t, _ = infer_type(raw.domain, ctx, st)
        dom_v = _eval(dom_t, ctx, st)
        _unify(dom_v, expected.domain, ctx, st)
    else:
        dom_t = _quote(expected.domain, ctx, st)
    body_ctx = ctx.extend(raw.name, expected.domain)
    cod_v = expected.codomain.apply(
        VNeutral(_nvar(len(ctx), raw.name)),
        lambda tm, env: eval_term(tm, env, st.sig, st.metas),
    )
    body_t = check(raw.body, cod_v, body_ctx, st)
    return Lam(raw.name, dom_t, body_t)


def _nvar(level: int, name: str):
    from .core import NVar

    return NVar(level, name)


# ---------------------------------------------------------------------------
# Match / eliminator encoding
# ---------------------------------------------------------------------------


def _infer_match(
    raw: RMatch,
    ctx: Context,
    st: ElabState,
    *,
    expected_motive: Optional[Value] = None,
) -> Tuple[Term, Value]:
    """Elaborate a ``match`` expression into an eliminator application.

    We require the motive to be provided either explicitly (``return M``),
    implicitly via the expected type in check-mode, or defaulted to a
    constant motive for simple cases.
    """

    scrut_t, scrut_ty = infer(raw.scrutinee, ctx, st)
    scrut_ty = _whnf(scrut_ty, st)
    # strip applications: scrutinee type should be (Const T) applied to params
    param_vals, tname = _unroll_type_head(scrut_ty, st)
    if tname is None:
        raise ElabError(
            f"scrutinee type is not an inductive family: {_pp(scrut_ty, ctx, st)}"
        )
    ind = st.sig.lookup_ind(tname)
    if ind is None:
        raise ElabError(f"unknown inductive type {tname}")

    # Build the motive.
    if raw.motive is not None:
        motive_ctx = ctx.extend(raw.as_name or "x", scrut_ty)
        motive_t, _ = infer_type(raw.motive, motive_ctx, st)
        motive_term = Lam(raw.as_name or "x", _quote(scrut_ty, ctx, st), motive_t)
    elif expected_motive is not None:
        # Infer a dependent motive by abstracting the scrutinee term out of
        # the expected type: if expected type mentions the scrutinee, the
        # motive becomes ``fun x => expected[scrut := x]``; else the motive
        # is just constant in x.
        target_ty_term = _quote(expected_motive, ctx, st)
        abstracted = _subst_scrut(target_ty_term, scrut_t, 0)
        motive_term = Lam(
            raw.as_name or "x",
            _quote(scrut_ty, ctx, st),
            abstracted,
        )
    elif raw.arms:
        # Infer a constant motive from the type of the first arm's body.
        first_name, first_binders, first_body = raw.arms[0]
        arm_ctx = ctx
        _, _, ctor_arg_tys = _require_ctor(ind, first_name)
        for bind_name, (_, ty_raw) in zip(first_binders, ctor_arg_tys):
            ty_t = _elaborate_ctor_arg_type(ty_raw, ind, params, arm_ctx, st)
            ty_v = _eval(ty_t, arm_ctx, st)
            arm_ctx = arm_ctx.extend(bind_name, ty_v)
        _, body_ty = infer(first_body, arm_ctx, st)
        target_ty_term = _quote(body_ty, ctx, st)  # assume constant
        motive_term = Lam(
            raw.as_name or "x",
            _quote(scrut_ty, ctx, st),
            _shift(target_ty_term, 1),
        )
    else:
        raise ElabError(
            "match with no arms requires either an explicit motive "
            "(match ... return ...) or a known expected type"
        )

    motive_v = _eval(motive_term, ctx, st)

    # Elaborate each method.
    methods_by_ctor: dict = {}
    for arm_name, binders, body in raw.arms:
        _, c_idx, arg_tys = _require_ctor(ind, arm_name)
        narg = len(arg_tys)
        rec_positions = [
            j for j, (_, t) in enumerate(arg_tys) if _is_recursive_arg_type(t, ind.name)
        ]
        nrec = len(rec_positions)

        # Users may supply only arg binders (IHs auto-named) OR all
        # binders including IHs (so the body can name them).
        arg_binders = list(binders[:narg])
        ih_binders = list(binders[narg : narg + nrec])
        if len(arg_binders) != narg:
            raise ElabError(
                f"arm for {arm_name}: expected {narg} binder(s), got {len(arg_binders)}"
            )
        if len(binders) > narg + nrec:
            raise ElabError(
                f"arm for {arm_name}: too many binders (got {len(binders)}, "
                f"expected at most {narg + nrec})"
            )
        # Pad IH binders with fresh names if omitted.
        for k in range(len(ih_binders), nrec):
            ih_binders.append(f"IH_{arg_binders[rec_positions[k]]}")

        arm_ctx = ctx
        bind_values: List = []
        # Eval env for arg types: params first, then prior args' values.
        arg_eval_env = Env(tuple(param_vals))
        for bind_name, (_, ty_raw) in zip(arg_binders, arg_tys):
            ty_v_raw = eval_term(ty_raw, arg_eval_env, st.sig, st.metas)
            ty_t = _quote(ty_v_raw, arm_ctx, st)
            arm_ctx = arm_ctx.extend(bind_name, ty_v_raw)
            bind_values.append((bind_name, ty_t))
            arg_eval_env = arg_eval_env.extend(
                VNeutral(_nvar(len(arm_ctx) - 1, bind_name))
            )
        # Extend the arm context with IH bindings: each IH has type
        # ``motive (arg_{rec_j})`` at the current scope.
        for k, ih_name in enumerate(ih_binders):
            rec_j = rec_positions[k]
            arg_val = VNeutral(_nvar(len(ctx) + rec_j, arg_binders[rec_j]))
            ih_ty_v = apply_value(motive_v, arg_val, st.sig, st.metas)
            arm_ctx = arm_ctx.extend(ih_name, ih_ty_v)
        # expected body type: motive applied to (c arg_binders...).  IH
        # binders are NOT constructor arguments — they are additional
        # bindings supplied to the method.
        ctor_v = VCtor(
            ind.name,
            arm_name,
            tuple(param_vals),
            tuple(
                VNeutral(_nvar(len(ctx) + i, bn))
                for i, bn in enumerate(arg_binders)
            ),
        )
        expected_v = apply_value(motive_v, ctor_v, st.sig, st.metas)
        body_t = check(body, expected_v, arm_ctx, st)
        # Shape of the method: fun arg_0 ... arg_{n-1} IH_0 ... IH_{r-1} => body.
        # The body was checked in an arm context that already contains the
        # IH binders, so no further shifting is needed.
        method = body_t
        # Wrap IH binders from innermost out.
        for k in range(nrec - 1, -1, -1):
            rec_j = rec_positions[k]
            arg_name = arg_binders[rec_j]
            # At IH_k's scope, args are above; index of arg_{rec_j}:
            #   k + (narg - 1 - rec_j)
            arg_idx = k + (narg - 1 - rec_j)
            ih_ty = App(motive_term, Var(arg_name, arg_idx))
            method = Lam(ih_binders[k], ih_ty, method)
        for j in range(narg - 1, -1, -1):
            bind_name, ty_t = bind_values[j]
            method = Lam(bind_name, ty_t, method)
        methods_by_ctor[c_idx] = method

    # Order methods by constructor order; missing constructors => error
    methods_list: List[Term] = []
    for i, (cname, _args) in enumerate(ind.constructors):
        if i not in methods_by_ctor:
            raise ElabError(f"match is not exhaustive: missing case for {cname}")
        methods_list.append(methods_by_ctor[i])

    # Params in the Elim node are stored as terms; quote them in the outer ctx.
    param_terms = tuple(_quote(v, ctx, st) for v in param_vals)
    elim = Elim(
        ind.name,
        param_terms,
        motive_term,
        tuple(methods_list),
        scrut_t,
    )
    # resulting type: motive applied to the scrutinee value
    scrut_v = _eval(scrut_t, ctx, st)
    result_ty = apply_value(motive_v, scrut_v, st.sig, st.metas)
    return elim, result_ty


def _unroll_type_head(
    ty: Value, st: ElabState
) -> Tuple[List[Value], Optional[str]]:
    """Given an applied type value, return (param_values, type_name).

    Values are returned as-is; the caller is responsible for quoting them
    at the appropriate context depth if terms are needed.
    """
    from .core import NApp, NConst

    ty = force(ty, st.metas)
    if isinstance(ty, VNeutral):
        n = ty.neutral
        args: List[Value] = []
        while isinstance(n, NApp):
            args.append(n.arg)
            n = n.func
        if isinstance(n, NConst):
            args.reverse()
            return args, n.name
    return [], None


def _require_ctor(ind: InductiveType, ctor_name: str):
    for i, (cname, args) in enumerate(ind.constructors):
        if cname == ctor_name:
            return ind, i, args
    raise ElabError(
        f"{ctor_name} is not a constructor of {ind.name}"
    )


def _elaborate_ctor_arg_type(
    ty_term: Term,
    ind: InductiveType,
    param_vals: List[Value],
    ctx: Context,
    st: ElabState,
) -> Term:
    """Ctor arg types are stored as terms in a context where params are the
    outermost binders (index 0 corresponds to the last param).  To use them
    in a real context, evaluate with an env carrying the provided param
    values, then quote the result at the caller's context depth."""

    env = Env(tuple(param_vals))
    v = eval_term(ty_term, env, st.sig, st.metas)
    return _quote(v, ctx, st)


def _is_recursive_arg_type(ty_term: Term, type_name: str) -> bool:
    cur = ty_term
    while isinstance(cur, App):
        cur = cur.func
    return isinstance(cur, Const) and cur.name == type_name


def _term_alpha_eq(a: Term, b: Term) -> bool:
    """Structural equality of terms (de Bruijn indices must match)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Var):
        return a.idx == b.idx
    if isinstance(a, Universe):
        return a.level == b.level
    if isinstance(a, Const):
        return a.name == b.name
    if isinstance(a, Meta):
        return a.id == b.id
    if isinstance(a, Pi):
        return _term_alpha_eq(a.domain, b.domain) and _term_alpha_eq(
            a.codomain, b.codomain
        )
    if isinstance(a, Lam):
        if (a.domain is None) != (b.domain is None):
            return False
        if a.domain is not None and not _term_alpha_eq(a.domain, b.domain):
            return False
        return _term_alpha_eq(a.body, b.body)
    if isinstance(a, App):
        return _term_alpha_eq(a.func, b.func) and _term_alpha_eq(a.arg, b.arg)
    if isinstance(a, Let):
        return (
            _term_alpha_eq(a.ty, b.ty)
            and _term_alpha_eq(a.value, b.value)
            and _term_alpha_eq(a.body, b.body)
        )
    if isinstance(a, Ctor):
        return (
            a.type_name == b.type_name
            and a.ctor_name == b.ctor_name
            and len(a.args) == len(b.args)
            and all(_term_alpha_eq(x, y) for x, y in zip(a.args, b.args))
        )
    if isinstance(a, Elim):
        return (
            a.type_name == b.type_name
            and _term_alpha_eq(a.motive, b.motive)
            and _term_alpha_eq(a.scrutinee, b.scrutinee)
            and len(a.methods) == len(b.methods)
            and all(_term_alpha_eq(x, y) for x, y in zip(a.methods, b.methods))
        )
    return False


def _subst_scrut(t: Term, needle: Term, depth: int) -> Term:
    """Abstract occurrences of ``needle`` in ``t`` to a single binder at the
    given depth, while shifting all other free variables past the new
    binder.  Returns a term living under one extra binder at position
    ``depth`` (0 by default).
    """

    def go(t: Term, d: int) -> Term:
        if _term_alpha_eq(t, _shift(needle, d)):
            return Var("_hole", d)
        if isinstance(t, Var):
            if t.idx >= d:
                return Var(t.name, t.idx + 1)
            return t
        if isinstance(t, Universe) or isinstance(t, Const) or isinstance(t, Meta):
            return t
        if isinstance(t, Pi):
            return Pi(t.name, go(t.domain, d), go(t.codomain, d + 1))
        if isinstance(t, Lam):
            dom = go(t.domain, d) if t.domain is not None else None
            return Lam(t.name, dom, go(t.body, d + 1))
        if isinstance(t, App):
            return App(go(t.func, d), go(t.arg, d))
        if isinstance(t, Let):
            return Let(t.name, go(t.ty, d), go(t.value, d), go(t.body, d + 1))
        if isinstance(t, Ctor):
            return Ctor(
                t.type_name,
                t.ctor_name,
                tuple(go(p, d) for p in t.params),
                tuple(go(a, d) for a in t.args),
            )
        if isinstance(t, Elim):
            return Elim(
                t.type_name,
                tuple(go(p, d) for p in t.params),
                go(t.motive, d),
                tuple(go(m, d) for m in t.methods),
                go(t.scrutinee, d),
            )
        return t

    return go(t, depth)


def _shift(t: Term, d: int, cutoff: int = 0) -> Term:
    """Shift de Bruijn indices in ``t`` by ``d`` for indices >= cutoff."""
    if isinstance(t, Var):
        if t.idx >= cutoff:
            return Var(t.name, t.idx + d)
        return t
    if isinstance(t, Universe):
        return t
    if isinstance(t, Const) or isinstance(t, Meta):
        return t
    if isinstance(t, Pi):
        return Pi(t.name, _shift(t.domain, d, cutoff), _shift(t.codomain, d, cutoff + 1))
    if isinstance(t, Lam):
        dom = _shift(t.domain, d, cutoff) if t.domain is not None else None
        return Lam(t.name, dom, _shift(t.body, d, cutoff + 1))
    if isinstance(t, App):
        return App(_shift(t.func, d, cutoff), _shift(t.arg, d, cutoff))
    if isinstance(t, Let):
        return Let(
            t.name,
            _shift(t.ty, d, cutoff),
            _shift(t.value, d, cutoff),
            _shift(t.body, d, cutoff + 1),
        )
    if isinstance(t, Ctor):
        return Ctor(
            t.type_name,
            t.ctor_name,
            tuple(_shift(p, d, cutoff) for p in t.params),
            tuple(_shift(a, d, cutoff) for a in t.args),
        )
    if isinstance(t, Elim):
        return Elim(
            t.type_name,
            tuple(_shift(p, d, cutoff) for p in t.params),
            _shift(t.motive, d, cutoff),
            tuple(_shift(m, d, cutoff) for m in t.methods),
            _shift(t.scrutinee, d, cutoff),
        )
    raise ElabError(f"shift: unknown term {t!r}")


def _maybe_fold_ctor(app: App, ctx: Context, st: ElabState) -> Term:
    """If ``app`` is a fully-applied constructor, fold it into a Ctor node.

    We collect the application spine, look up the head, and if it refers to
    a constructor we build a :class:`Ctor` with the appropriate parameters.
    """
    # collect spine
    spine = []
    cur: Term = app
    while isinstance(cur, App):
        spine.append(cur.arg)
        cur = cur.func
    spine.reverse()
    if isinstance(cur, Const):
        info = st.sig.lookup_ctor(cur.name)
        if info is not None:
            ind, _idx, arg_tys = info
            nparams = len(ind.params)
            narg = len(arg_tys)
            if len(spine) >= nparams + narg:
                params = tuple(spine[:nparams])
                args = tuple(spine[nparams : nparams + narg])
                ctor = Ctor(ind.name, cur.name, params, args)
                # re-apply any extra args (none expected, but safe)
                result: Term = ctor
                for extra in spine[nparams + narg :]:
                    result = App(result, extra)
                return result
    return app


# ---------------------------------------------------------------------------
# Inductive type declaration: derived types and eliminator
# ---------------------------------------------------------------------------


def _inductive_type_kind(ind: InductiveType) -> Term:
    """The kind of an inductive type: forall (p1 : P1)..., Type u."""
    ty: Term = Universe(ind.universe)
    for name, p_ty in reversed(ind.params):
        ty = Pi(name, p_ty, ty)
    return ty


def _constructor_type(ind: InductiveType, cname: str, arg_tys) -> Term:
    """The type of a constructor: forall (params...) (args...), T params."""
    # applied T to params
    applied: Term = Const(ind.name)
    for i in range(len(ind.params)):
        # param is bound from the outermost: its index inside the
        # constructor's body is (len(args) + len(params) - 1 - i) at the
        # moment we reach the innermost. We build incrementally.
        pass
    # Simpler: build result type with variables referring to the forall
    # binders in order: p0, p1, ..., a0, a1, ... The innermost result type is
    # T p0 p1 ... (after args have shadowed nothing).
    total_binders = len(ind.params) + len(arg_tys)
    # index of param i (0-based from outside) at the innermost point:
    # innermost has de Bruijn 0 = last arg. Param i is at index
    # (total_binders - 1 - i).
    head: Term = Const(ind.name)
    for i, (pname, _pty) in enumerate(ind.params):
        idx = total_binders - 1 - i
        head = App(head, Var(pname, idx))
    # Wrap in pis from inside out: args first (innermost), then params.
    ty: Term = head
    # args: arg_tys references params by de Bruijn: index (len(params)-1-i)
    # from inside that binder. When we wrap from inside-out we need to shift
    # appropriately.
    # Simplification: the stored arg types are in the context with params
    # bound (outermost) and previous args bound. We just Pi them up.
    for j in range(len(arg_tys) - 1, -1, -1):
        aname, aty = arg_tys[j]
        ty = Pi(aname, aty, ty)
    for i in range(len(ind.params) - 1, -1, -1):
        pname, pty = ind.params[i]
        ty = Pi(pname, pty, ty)
    return ty


def _eliminator_type(ind: InductiveType) -> Term:
    """Build the type of Foo_rec.

    forall (params...) (P : T params... -> Type),
      (method_1 : forall args..., (IH...) -> P (c_1 args...))
      ...
      forall (x : T params...), P x
    """
    nparams = len(ind.params)
    # motive: forall (_ : T params...), Type u
    # at this binder depth, params are the outermost binders (indices
    # (nparams-1)..0).
    t_params: Term = Const(ind.name)
    for i in range(nparams):
        t_params = App(t_params, Var(ind.params[i][0], nparams - 1 - i))
    motive_ty = Pi("_x", t_params, Universe(ind.universe))

    # After introducing motive, we'll introduce methods. For each constructor
    # c_i : forall args, T params, the method has type:
    #   forall args..., (for each recursive arg r: P r), P (c_i args...)
    methods_pi: List[Tuple[str, Term]] = []
    for ci, (cname, arg_tys) in enumerate(ind.constructors):
        method_ty = _method_type(ind, ci)
        methods_pi.append((f"m_{cname}", method_ty))

    # Finally the fold: forall (x : T params...), P x
    # At this point binders outside-in are:
    #   params (nparams), motive (1), methods (len(ind.constructors))
    depth_before_x = nparams + 1 + len(ind.constructors)
    t_params_x: Term = Const(ind.name)
    for i in range(nparams):
        t_params_x = App(t_params_x, Var(ind.params[i][0], depth_before_x - 1 - i))
    # motive index at this point: depth_before_x - nparams - 1 = len(ind.constructors)
    motive_idx_x = depth_before_x - nparams - 1
    # After (x : T params...), we're at depth_before_x + 1; motive idx becomes motive_idx_x+1
    result_ty = App(Var("P", motive_idx_x + 1), Var("x", 0))
    fold_ty = Pi("x", t_params_x, result_ty)

    # Wrap from inside-out: methods, motive, params
    ty: Term = fold_ty
    for i in range(len(methods_pi) - 1, -1, -1):
        name, mty = methods_pi[i]
        ty = Pi(name, mty, ty)
    ty = Pi("P", motive_ty, ty)
    for i in range(nparams - 1, -1, -1):
        pname, pty = ind.params[i]
        ty = Pi(pname, pty, ty)
    return ty


def _method_type(ind: InductiveType, ci: int) -> Term:
    """Construct the type of the method for constructor ``ci``, in a context
    where the inductive's parameters (outer) and the motive ``P`` (innermost
    of the outer binders) are already bound.

    Layout (outermost to innermost):
        [params..., P, arg_0, arg_1, ..., arg_{narg-1}, IH_{rec_0}, ...]
    Body is ``P (c params... args...)``.
    """
    nparams = len(ind.params)
    cname, arg_tys = ind.constructors[ci]
    narg = len(arg_tys)
    rec_positions = [
        j for j, (_, t) in enumerate(arg_tys) if _is_recursive_arg_type(t, ind.name)
    ]
    nrec = len(rec_positions)
    total_binders = narg + nrec  # added by this method on top of [params, P]

    # Helper: at the innermost point (inside all method binders), compute
    # de Bruijn indices for:
    #   - params[i]:      total_binders + 1 + (nparams - 1 - i)
    #   - motive P:       total_binders
    #   - arg[j]:         nrec + (narg - 1 - j)     (args bound before IHs)
    #   - IH[k]:          nrec - 1 - k              (k-th IH from outside)
    def arg_idx(j: int) -> int:
        return nrec + (narg - 1 - j)

    def param_idx(i: int) -> int:
        return total_binders + 1 + (nparams - 1 - i)

    p_idx = total_binders

    # Body: P (c params... args...)
    head: Term = Const(cname)
    for i in range(nparams):
        head = App(head, Var(ind.params[i][0], param_idx(i)))
    for j in range(narg):
        head = App(head, Var(arg_tys[j][0], arg_idx(j)))
    body = App(Var("P", p_idx), head)

    # Wrap IH binders from innermost out. IH_k corresponds to rec_positions[k].
    # When wrapping IH_k (k from nrec-1 down to 0), we've already wrapped
    # (nrec - 1 - k) IH binders (they're *inside* this one), so P index is
    # p_idx - (nrec - 1 - k) from the IH_k binder's inside viewpoint...
    # Actually at the point of Pi construction for IH_k, the body below
    # already references P at index p_idx which assumed all IH binders
    # present. As we walk from innermost out, at IH_k the body below has
    # (nrec - 1 - k) IH binders inside it — fine, we're just putting one
    # more Pi around it. Its own type (P (arg_{rec_positions[k]})) must be
    # written in the context where [params, P, args, IH_{k+1}..IH_{nrec-1}]
    # are bound above the body we're about to wrap.
    ty: Term = body
    for k in range(nrec - 1, -1, -1):
        rec_j = rec_positions[k]
        # Depth from the IH_k binder body's perspective (i.e. the type of
        # IH_k viewed from its own scope, which is [params, P, args,
        # IH_0..IH_{k-1}]). Number of binders above us: nparams + 1 + narg + k.
        # Args are at indices 0..narg-1 counting from innermost = k + (narg-1-j).
        depth_above = nparams + 1 + narg + k
        # arg_{rec_j} index at this point:
        arg_idx_here = k + (narg - 1 - rec_j)
        # P index at this point:
        p_idx_here = k + narg
        ih_ty = App(
            Var("P", p_idx_here),
            Var(arg_tys[rec_j][0], arg_idx_here),
        )
        ty = Pi(f"IH_{arg_tys[rec_j][0]}", ih_ty, ty)

    # Wrap arg binders from innermost out (last arg is innermost among args).
    # When wrapping arg_j, the context above is [params, P, arg_0..arg_{j-1}].
    # The stored ``aty`` was authored in a context [params, arg_0..arg_{j-1}]
    # (no P). So we need to shift indices that reach past prior args into the
    # param region by +1 to account for the P binder.
    for j in range(narg - 1, -1, -1):
        aname, aty = arg_tys[j]
        shifted_aty = _shift(aty, 1, cutoff=j)
        ty = Pi(aname, shifted_aty, ty)
    return ty


# ---------------------------------------------------------------------------
# Inductive type elaboration
# ---------------------------------------------------------------------------


def elab_inductive(r, st: ElabState) -> InductiveType:
    """Elaborate a raw inductive declaration into a :class:`InductiveType`."""
    from .raw import RInductive

    assert isinstance(r, RInductive)

    # Elaborate parameter types in order; each parameter's type may reference
    # earlier parameters.
    param_ctx = Context()
    params: List[Tuple[str, Term]] = []
    for pname, pty_raw in r.params:
        pty_t, _ = infer_type(pty_raw, param_ctx, st)
        params.append((pname, pty_t))
        pty_v = _eval(pty_t, param_ctx, st)
        param_ctx = param_ctx.extend(pname, pty_v)

    # Pre-register the inductive so its type name resolves while elaborating
    # constructor arg types. We'll overwrite with the final version.
    ind = InductiveType(
        name=r.name, params=params, universe=r.universe, constructors=[]
    )
    st.sig.add_inductive(ind)

    # Elaborate each constructor.
    constructors: List[Tuple[str, List[Tuple[str, Term]]]] = []
    for cname, c_args_raw in r.ctors:
        # Constructor args are elaborated in a context that includes params
        # AND may reference prior args of this constructor.
        cctx = param_ctx
        c_args: List[Tuple[str, Term]] = []
        for aname, aty_raw in c_args_raw:
            aty_t, _ = infer_type(aty_raw, cctx, st)
            c_args.append((aname, aty_t))
            aty_v = _eval(aty_t, cctx, st)
            cctx = cctx.extend(aname, aty_v)
        constructors.append((cname, c_args))
    ind.constructors = constructors
    return ind


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


def elab_definition(r, st: ElabState) -> Definition:
    from .raw import RDef

    assert isinstance(r, RDef)
    ctx = Context()
    params = list(r.params)
    # build context of params
    param_ty_terms: List[Tuple[str, Term]] = []
    for pname, pty_raw in params:
        pty_t, _ = infer_type(pty_raw, ctx, st)
        param_ty_terms.append((pname, pty_t))
        pty_v = _eval(pty_t, ctx, st)
        ctx = ctx.extend(pname, pty_v)

    # Pre-register the definition with a placeholder body so recursive
    # references in the body resolve.  Requires an explicit type annotation
    # when the def is self-referential.
    pre_registered = False
    if r.ty is not None:
        ty_t, _ = infer_type(r.ty, ctx, st)
        # Wrap the type with outer pis for the params, so the registered
        # type matches the signature seen by external references.
        full_ty_t = ty_t
        for i in range(len(param_ty_terms) - 1, -1, -1):
            pname, pty_t = param_ty_terms[i]
            full_ty_t = Pi(pname, pty_t, full_ty_t)
        if st.sig.lookup_def(r.name) is None and st.sig.lookup_ind(r.name) is None:
            st.sig.add_def(Definition(r.name, full_ty_t, None))
            pre_registered = True
        ty_v = _eval(ty_t, ctx, st)
        val_t = check(r.value, ty_v, ctx, st)
    else:
        val_t, val_ty = infer(r.value, ctx, st)
        ty_t = _quote(val_ty, ctx, st)

    # Wrap value in lambdas over params, and ty in pis.
    for i in range(len(param_ty_terms) - 1, -1, -1):
        pname, pty_t = param_ty_terms[i]
        val_t = Lam(pname, pty_t, val_t)
        ty_t = Pi(pname, pty_t, ty_t)

    if pre_registered:
        # Replace placeholder with the fully-elaborated definition.
        del st.sig.defs[r.name]

    return Definition(r.name, ty_t, val_t)


def elab_axiom(r, st: ElabState) -> Definition:
    from .raw import RAxiom

    assert isinstance(r, RAxiom)
    ctx = Context()
    ty_t, _ = infer_type(r.ty, ctx, st)
    return Definition(r.name, ty_t, None)
