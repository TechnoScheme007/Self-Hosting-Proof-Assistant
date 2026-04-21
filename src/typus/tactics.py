"""Tactic language.

A tactic is a function from a proof state to a proof state. A proof state is
a list of goals, each goal being a typing context together with a target
type (a :class:`Value`). Tactics terminate successfully when no goals remain,
at which point the accumulated proof term is returned.

Implemented tactics:

    intro [name]        - introduce a binder from a Pi goal
    exact e             - close goal with a term
    apply e             - apply e to the goal (arguments become new goals)
    assumption          - use a hypothesis of matching type
    refl                - close ``Eq A a a`` goal
    rewrite H           - rewrite using an equality hypothesis
    induction h         - eliminate inductive hypothesis h
    split               - for And / Sigma / record-like single-ctor types
    left / right        - for Or / Sum
    destruct h          - case-split on an inductive value

The implementation is intentionally minimal — it supports the proofs in the
example files and a few common moves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .core import (
    App,
    Const,
    Context,
    Ctor,
    Elim,
    Env,
    Lam,
    Meta,
    Pi,
    Signature,
    Term,
    Universe,
    VCtor,
    VNeutral,
    VPi,
    VUniverse,
    Value,
    Var,
    NVar,
)
from .elaborate import (
    ElabError,
    ElabState,
    _ctx_env,
    _fresh_meta,
    _quote,
    _shift,
    check,
    infer,
    infer_type,
)
from .normalize import apply_value, conv, eval_term, force, quote


class TacticError(Exception):
    pass


# ---------------------------------------------------------------------------
# Proof state
# ---------------------------------------------------------------------------


@dataclass
class Goal:
    ctx: Context
    target: Value
    name: str = ""  # for display


@dataclass
class ProofState:
    goals: List[Goal]
    # When a tactic produces a proof term for the first goal, the term is
    # recorded here keyed by the goal identity.
    solutions: List[Term] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pretty
# ---------------------------------------------------------------------------


def show_goal(g: Goal, st: ElabState) -> str:
    from .pretty import pretty_term

    lines = []
    for b in g.ctx.bindings:
        ty_t = quote(b.ty, len(g.ctx), st.sig, st.metas)
        lines.append(f"  {b.name} : {pretty_term(ty_t)}")
    tgt = quote(g.target, len(g.ctx), st.sig, st.metas)
    lines.append(f"  ⊢ {pretty_term(tgt)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tactic step parsing
# ---------------------------------------------------------------------------


@dataclass
class TacStep:
    name: str
    args: List  # either string tokens or parsed sub-expressions


def _tokens_to_step(tokens) -> TacStep:
    if not tokens:
        raise TacticError("empty tactic step")
    head = tokens[0]
    name = head.value
    args = tokens[1:]
    return TacStep(name, args)


def _parse_expr_from_tokens(tokens, st: ElabState):
    from .lexer import Token
    from .parser import Parser

    eof = Token("EOF", "", 0, 0)
    toks = list(tokens) + [eof]
    p = Parser(toks)
    return p._parse_expr()


# ---------------------------------------------------------------------------
# Running a proof script
# ---------------------------------------------------------------------------


def run_proof_script(
    target_ty: Value,
    script: list,
    ctx0: Context,
    st: ElabState,
) -> Term:
    """Run a list of tactic steps against the initial goal ``target_ty`` and
    return the fully elaborated proof term."""

    state = ProofState(goals=[Goal(ctx=ctx0, target=target_ty)])
    # The "hole" we need to fill for the top goal. We represent unfilled
    # subgoals as metavariables; each tactic resolves (or subdivides) the
    # current focus.
    top_mid = st.metas.fresh(target_ty)
    top_term: Term = Meta(top_mid)
    # A stack of (goal, meta_id, continuation-term-builder)
    goal_metas: List[int] = [top_mid]

    # Actually the simplest implementation: maintain a list of (goal, meta_id).
    # Each tactic focuses on the first goal and replaces it (and its meta
    # solution) with zero or more new goals.

    frames: List[Tuple[Goal, int]] = [(state.goals[0], top_mid)]

    step_idx = 0
    while step_idx < len(script):
        tokens = script[step_idx]
        step = _tokens_to_step(tokens)
        step_idx += 1
        if not frames:
            raise TacticError(
                f"tactic '{step.name}' applied but no goals remain"
            )
        g, mid = frames[0]
        new_frames = _apply_tactic(step, g, mid, st)
        frames = new_frames + frames[1:]

    if frames:
        remaining = "\n\n".join(show_goal(g, st) for g, _ in frames)
        raise TacticError(
            f"{len(frames)} subgoal(s) remain after proof script:\n{remaining}"
        )

    # All metas should be solved; read back the solution of top_mid.
    return _read_back_meta(top_mid, ctx0, st)


def _read_back_meta(mid: int, ctx: Context, st: ElabState) -> Term:
    v = st.metas.lookup(mid)
    if v is None:
        raise TacticError(f"meta ?{mid} was not solved by the proof script")
    return quote(v, len(ctx), st.sig, st.metas)


# ---------------------------------------------------------------------------
# Individual tactics
# ---------------------------------------------------------------------------


def _apply_tactic(
    step: TacStep, goal: Goal, mid: int, st: ElabState
) -> List[Tuple[Goal, int]]:
    tac = TACTICS.get(step.name)
    if tac is None:
        raise TacticError(f"unknown tactic: {step.name}")
    return tac(step, goal, mid, st)


def tac_intro(step, goal, mid, st):
    target = force(goal.target, st.metas)
    if not isinstance(target, VPi):
        raise TacticError(
            f"intro: goal is not a Pi, got {pretty(goal.target, goal.ctx, st)}"
        )
    name = step.args[0].value if step.args else target.name
    if name == "_":
        name = "H"
    new_ctx = goal.ctx.extend(name, target.domain)
    cod_v = target.codomain.apply(
        VNeutral(NVar(len(goal.ctx), name)),
        lambda tm, env: eval_term(tm, env, st.sig, st.metas),
    )
    # allocate meta for body, and solve our meta with lambda
    body_mid = st.metas.fresh(cod_v)
    body_term: Term = Meta(body_mid)
    dom_t = quote(target.domain, len(goal.ctx), st.sig, st.metas)
    lam = Lam(name, dom_t, body_term)
    st.metas.solve(mid, eval_term(lam, _ctx_env(goal.ctx), st.sig, st.metas))
    return [(Goal(new_ctx, cod_v, name), body_mid)]


def tac_intros(step, goal, mid, st):
    target = force(goal.target, st.metas)
    if not isinstance(target, VPi):
        return []
    # introduce binders one by one
    names = [a.value for a in step.args] if step.args else None
    result_frames: List[Tuple[Goal, int]] = []
    cur_goal = goal
    cur_mid = mid
    idx = 0
    while True:
        tgt = force(cur_goal.target, st.metas)
        if not isinstance(tgt, VPi):
            break
        nm = None
        if names is not None:
            if idx >= len(names):
                break
            nm = names[idx]
            idx += 1
        step_nm = type("T", (), {"value": nm})() if nm else type("T", (), {"value": tgt.name})()
        frames = tac_intro(TacStep("intro", [step_nm] if nm else []), cur_goal, cur_mid, st)
        cur_goal, cur_mid = frames[0]
    return [(cur_goal, cur_mid)]


def tac_exact(step, goal, mid, st):
    raw = _parse_expr_from_tokens(step.args, st)
    term = check(raw, goal.target, goal.ctx, st)
    v = eval_term(term, _ctx_env(goal.ctx), st.sig, st.metas)
    st.metas.solve(mid, v)
    return []


def tac_assumption(step, goal, mid, st):
    for i in range(len(goal.ctx)):
        b = goal.ctx.lookup(i)
        if conv(b.ty, goal.target, len(goal.ctx), st.sig, st.metas):
            v = VNeutral(NVar(len(goal.ctx) - 1 - i, b.name))
            # Actually we need the value at its binder index, which is
            # represented by a neutral NVar with level (len(ctx) - 1 - i)
            # when we think of de Bruijn levels. The env built by _ctx_env
            # already has those values in position, so just use Var(i) and
            # evaluate.
            tm = Var(b.name, i)
            val = eval_term(tm, _ctx_env(goal.ctx), st.sig, st.metas)
            st.metas.solve(mid, val)
            return []
    raise TacticError("assumption: no hypothesis matches the goal")


def tac_refl(step, goal, mid, st):
    """Close a goal of the form ``Eq A a b`` when ``a`` and ``b`` are
    definitionally equal.  Uses the Leibniz encoding in the prelude."""

    target = force(goal.target, st.metas)
    # Unfold the top-level application of Eq (which is a def) to inspect it.
    target_unfolded = _unfold_top(target, st)
    # Eq A a b unfolds to forall P, P a -> P b.
    # But we can also detect it pre-unfold: head const 'Eq' with 3 args.
    tname = _head_const(target, st.metas)
    if tname == "Eq":
        args = _collect_app_args(target, st)
        if len(args) != 3:
            raise TacticError(f"refl: expected Eq with 3 args, got {len(args)}")
        A, a, b = args
        if not conv(a, b, len(goal.ctx), st.sig, st.metas):
            raise TacticError(
                f"refl: sides not definitionally equal:\n"
                f"  lhs = {pretty(a, goal.ctx, st)}\n"
                f"  rhs = {pretty(b, goal.ctx, st)}"
            )
        A_t = quote(A, len(goal.ctx), st.sig, st.metas)
        a_t = quote(a, len(goal.ctx), st.sig, st.metas)
        term = App(App(Const("eq_refl"), A_t), a_t)
        v = eval_term(term, _ctx_env(goal.ctx), st.sig, st.metas)
        st.metas.solve(mid, v)
        return []
    raise TacticError(
        f"refl: goal is not an equality, got {pretty(goal.target, goal.ctx, st)}"
    )


def _unfold_top(v: Value, st: ElabState) -> Value:
    """Unfold the top-level definition (if any) of a value."""
    from .core import NApp, NConst, VNeutral
    from .normalize import _unfold_neutral

    v = force(v, st.metas)
    if isinstance(v, VNeutral):
        r = _unfold_neutral(v.neutral, st.sig, st.metas)
        if r is not None:
            return r
    return v


def tac_apply(step, goal, mid, st):
    """apply e: introduce subgoals for each Pi of e's type, then unify the
    result with the current goal."""

    raw = _parse_expr_from_tokens(step.args, st)
    term, ty = infer(raw, goal.ctx, st)
    ty_v = ty
    # peel off Pis, creating metas for each
    subgoals: List[Tuple[Goal, int]] = []
    applied_term: Term = term
    applied_val = eval_term(term, _ctx_env(goal.ctx), st.sig, st.metas)
    cur_ty = ty_v
    arg_metas: List[int] = []
    while True:
        cur_ty = force(cur_ty, st.metas)
        if not isinstance(cur_ty, VPi):
            break
        if conv(cur_ty, goal.target, len(goal.ctx), st.sig, st.metas):
            break
        a_mid = st.metas.fresh(cur_ty.domain)
        arg_metas.append(a_mid)
        arg_val = VNeutral(__import__("typus.core", fromlist=["NMeta"]).NMeta(a_mid))
        applied_val = apply_value(applied_val, arg_val, st.sig, st.metas)
        applied_term = App(applied_term, Meta(a_mid))
        cur_ty = cur_ty.codomain.apply(
            arg_val, lambda tm, env2: eval_term(tm, env2, st.sig, st.metas)
        )

    # Unify final type with goal target. This may solve some of the freshly
    # introduced metas — those that *are* solved are no longer subgoals.
    try:
        from .elaborate import _unify

        _unify(cur_ty, goal.target, goal.ctx, st)
    except Exception as e:
        raise TacticError(
            f"apply: cannot unify\n"
            f"  expected: {pretty(goal.target, goal.ctx, st)}\n"
            f"  actual:   {pretty(cur_ty, goal.ctx, st)}"
        ) from e

    st.metas.solve(mid, applied_val)

    # create a subgoal for each unsolved argument meta
    new_frames: List[Tuple[Goal, int]] = []
    for a_mid in arg_metas:
        if st.metas.lookup(a_mid) is None:
            a_ty = st.metas.type_of(a_mid)
            new_frames.append((Goal(goal.ctx, a_ty), a_mid))
    return new_frames


def tac_rewrite(step, goal, mid, st):
    """rewrite H: given ``H : Eq A a b``, transport the proof of ``P[b]`` to
    ``P[a]`` — or equivalently rewrite ``a`` into ``b`` in the goal.  We use
    the Leibniz encoding: ``H P x`` has type ``P b`` when ``x : P a``.

    Concretely: given goal ``G`` (viewed as ``P a`` with motive
    ``P := fun x => G[a := x]``), we build::

        H (fun x => G[a := x]) (? : G[a := b])

    which has type ``G`` = ``P a``, and leave a subgoal for the shifted
    target.
    """

    raw = _parse_expr_from_tokens(step.args, st)
    h_term, h_ty = infer(raw, goal.ctx, st)
    h_ty = force(h_ty, st.metas)
    if _head_const(h_ty, st.metas) != "Eq":
        raise TacticError("rewrite: argument is not an equality")
    A, a, b = _collect_app_args(h_ty, st)

    target_t = quote(goal.target, len(goal.ctx), st.sig, st.metas)
    a_t = quote(a, len(goal.ctx), st.sig, st.metas)
    b_t = quote(b, len(goal.ctx), st.sig, st.metas)
    A_t = quote(A, len(goal.ctx), st.sig, st.metas)

    # motive P := fun (x : A) => target[a := x]
    motive_body = _subst_term(target_t, a_t, 0)
    motive = Lam("x", A_t, motive_body)
    # Compute the new subgoal type: motive b = target[a := b]
    subst_target_t = _subst_with(target_t, a_t, b_t)
    new_goal_ty = eval_term(subst_target_t, _ctx_env(goal.ctx), st.sig, st.metas)
    sub_mid = st.metas.fresh(new_goal_ty)
    # Build the Leibniz transport: eq_sym(H) P x  rewrites P[a] to P[b].
    # Here we need P[a] from P[b]: use H directly with flipped motive.
    # Actually: H : Eq A a b = forall P, P a -> P b.
    # If current goal is P a and we have a subgoal ? : P b, we need to flip:
    #   use eq_sym H : Eq A b a, applied to motive and subgoal.
    sym_term: Term = App(
        App(App(App(Const("eq_sym"), A_t), a_t), b_t), h_term
    )
    applied: Term = App(App(sym_term, motive), Meta(sub_mid))
    v = eval_term(applied, _ctx_env(goal.ctx), st.sig, st.metas)
    st.metas.solve(mid, v)
    return [(Goal(goal.ctx, new_goal_ty), sub_mid)]


def _subst_with(t: Term, needle: Term, replacement: Term, depth: int = 0) -> Term:
    """Replace every occurrence of ``needle`` in ``t`` (respecting binders)
    with ``replacement``."""
    from .core import Const as _C, Meta as _M, Universe as _U

    if _alpha_eq(t, _shift(needle, depth)):
        return _shift(replacement, depth)
    if isinstance(t, Var):
        return t
    if isinstance(t, (_C, _U, _M)):
        return t
    if isinstance(t, Pi):
        return Pi(
            t.name,
            _subst_with(t.domain, needle, replacement, depth),
            _subst_with(t.codomain, needle, replacement, depth + 1),
        )
    if isinstance(t, Lam):
        dom = (
            _subst_with(t.domain, needle, replacement, depth)
            if t.domain is not None
            else None
        )
        return Lam(t.name, dom, _subst_with(t.body, needle, replacement, depth + 1))
    if isinstance(t, App):
        return App(
            _subst_with(t.func, needle, replacement, depth),
            _subst_with(t.arg, needle, replacement, depth),
        )
    if isinstance(t, Let):
        return Let(
            t.name,
            _subst_with(t.ty, needle, replacement, depth),
            _subst_with(t.value, needle, replacement, depth),
            _subst_with(t.body, needle, replacement, depth + 1),
        )
    if isinstance(t, Ctor):
        return Ctor(
            t.type_name,
            t.ctor_name,
            tuple(_subst_with(p, needle, replacement, depth) for p in t.params),
            tuple(_subst_with(a, needle, replacement, depth) for a in t.args),
        )
    if isinstance(t, Elim):
        return Elim(
            t.type_name,
            tuple(_subst_with(p, needle, replacement, depth) for p in t.params),
            _subst_with(t.motive, needle, replacement, depth),
            tuple(_subst_with(m, needle, replacement, depth) for m in t.methods),
            _subst_with(t.scrutinee, needle, replacement, depth),
        )
    return t


def _subst_term(t: Term, needle: Term, depth: int) -> Term:
    """Replace every occurrence of ``needle`` (compared structurally under
    current de Bruijn shifts) by Var(depth)."""

    if _alpha_eq(t, _shift(needle, depth)):
        return Var("_hole", depth)
    if isinstance(t, Var):
        return t
    if isinstance(t, (Const, Universe, Meta)):
        return t
    if isinstance(t, Pi):
        return Pi(
            t.name, _subst_term(t.domain, needle, depth), _subst_term(t.codomain, needle, depth + 1)
        )
    if isinstance(t, Lam):
        dom = _subst_term(t.domain, needle, depth) if t.domain is not None else None
        return Lam(t.name, dom, _subst_term(t.body, needle, depth + 1))
    if isinstance(t, App):
        return App(_subst_term(t.func, needle, depth), _subst_term(t.arg, needle, depth))
    if isinstance(t, Let):
        return Let(
            t.name,
            _subst_term(t.ty, needle, depth),
            _subst_term(t.value, needle, depth),
            _subst_term(t.body, needle, depth + 1),
        )
    if isinstance(t, Ctor):
        return Ctor(
            t.type_name,
            t.ctor_name,
            tuple(_subst_term(p, needle, depth) for p in t.params),
            tuple(_subst_term(a, needle, depth) for a in t.args),
        )
    if isinstance(t, Elim):
        return Elim(
            t.type_name,
            tuple(_subst_term(p, needle, depth) for p in t.params),
            _subst_term(t.motive, needle, depth),
            tuple(_subst_term(m, needle, depth) for m in t.methods),
            _subst_term(t.scrutinee, needle, depth),
        )
    return t


def _alpha_eq(a: Term, b: Term) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, Var):
        return a.idx == b.idx
    if isinstance(a, (Universe,)):
        return a.level == b.level
    if isinstance(a, Const):
        return a.name == b.name
    if isinstance(a, Meta):
        return a.id == b.id
    if isinstance(a, Pi):
        return _alpha_eq(a.domain, b.domain) and _alpha_eq(a.codomain, b.codomain)
    if isinstance(a, Lam):
        return (a.domain is None) == (b.domain is None) and (
            a.domain is None or _alpha_eq(a.domain, b.domain)
        ) and _alpha_eq(a.body, b.body)
    if isinstance(a, App):
        return _alpha_eq(a.func, b.func) and _alpha_eq(a.arg, b.arg)
    if isinstance(a, Let):
        return (
            _alpha_eq(a.ty, b.ty)
            and _alpha_eq(a.value, b.value)
            and _alpha_eq(a.body, b.body)
        )
    if isinstance(a, Ctor):
        return (
            a.type_name == b.type_name
            and a.ctor_name == b.ctor_name
            and len(a.args) == len(b.args)
            and all(_alpha_eq(x, y) for x, y in zip(a.args, b.args))
            and len(a.params) == len(b.params)
            and all(_alpha_eq(x, y) for x, y in zip(a.params, b.params))
        )
    if isinstance(a, Elim):
        return (
            a.type_name == b.type_name
            and _alpha_eq(a.motive, b.motive)
            and _alpha_eq(a.scrutinee, b.scrutinee)
            and len(a.methods) == len(b.methods)
            and all(_alpha_eq(x, y) for x, y in zip(a.methods, b.methods))
        )
    return False


def tac_induction(step, goal, mid, st):
    """induction h: eliminate on the inductive value ``h``.

    Translates to a call of the inductive type's recursor, producing one
    subgoal per constructor.
    """
    if not step.args:
        raise TacticError("induction: expected a hypothesis name")
    hyp_name = step.args[0].value
    idx = goal.ctx.find(hyp_name)
    if idx is None:
        raise TacticError(f"induction: no such hypothesis {hyp_name!r}")
    b = goal.ctx.lookup(idx)
    # identify the inductive type
    tname = _head_const(b.ty, st.metas)
    if tname is None:
        raise TacticError(
            f"induction: type of {hyp_name} is not an inductive family"
        )
    ind = st.sig.lookup_ind(tname)
    if ind is None:
        raise TacticError(f"induction: unknown inductive {tname}")
    params = _collect_app_args(b.ty, st)[: len(ind.params)]
    # Motive: fun (x : T params) => goal.target[x/hyp]
    # Build by abstracting over x. For simplicity, assume hyp is directly the
    # scrutinee (not stored in a dependent position); we build
    #   motive := fun (x : T params) => goal.target  (without substitution)
    # This works when goal.target does not depend on hyp. When it does, the
    # user can use explicit eliminators.
    target_t = quote(goal.target, len(goal.ctx), st.sig, st.metas)
    ty_t = quote(b.ty, len(goal.ctx), st.sig, st.metas)
    # The motive term. We place a placeholder binder; if target mentions hyp
    # we substitute Var(hyp)->Var(0) via de Bruijn: the hyp's index is
    # (len(ctx)-1-idx) no wait, find returns an index such that
    # ctx.lookup(idx) gives the binding with name. That index is the de
    # Bruijn index at the end of the context.
    target_with_x = _subst_term(target_t, Var(hyp_name, idx), 0)
    motive_t = Lam("x", ty_t, _shift(target_with_x, 1, cutoff=1))
    motive_v = eval_term(motive_t, _ctx_env(goal.ctx), st.sig, st.metas)

    # Build methods as fresh metas
    methods_terms: List[Term] = []
    new_frames: List[Tuple[Goal, int]] = []
    env = _ctx_env(goal.ctx)
    for ci, (cname, arg_tys) in enumerate(ind.constructors):
        # Compute the method type as a Value.
        # Build the core method type and evaluate.
        from .elaborate import _method_type as mtype

        mt = mtype(ind, ci)
        # mt is in a ctx of [params, P]; we need it in the current ctx.
        # Substitute params and P with concrete values.
        # Simpler: evaluate mt in an env that has params (as values) and P.
        m_env = Env()
        for p_val in params:
            m_env = m_env.extend(p_val)
        m_env = m_env.extend(motive_v)
        method_ty_v = eval_term(mt, m_env, st.sig, st.metas)
        m_mid = st.metas.fresh(method_ty_v)
        methods_terms.append(Meta(m_mid))
        new_frames.append((Goal(goal.ctx, method_ty_v, f"case_{cname}"), m_mid))

    # Build the recursor call: T_rec params motive method1 ... methodN hyp
    call: Term = Const(f"{ind.name}_rec")
    for p in params:
        call = App(call, quote(p, len(goal.ctx), st.sig, st.metas))
    call = App(call, motive_t)
    for mt_term in methods_terms:
        call = App(call, mt_term)
    call = App(call, Var(hyp_name, idx))
    v = eval_term(call, _ctx_env(goal.ctx), st.sig, st.metas)
    st.metas.solve(mid, v)
    return new_frames


def tac_split(step, goal, mid, st):
    target = force(goal.target, st.metas)
    tname = _head_const(target, st.metas)
    if tname is None:
        raise TacticError("split: goal is not an inductive type")
    ind = st.sig.lookup_ind(tname)
    if ind is None or len(ind.constructors) != 1:
        raise TacticError(
            f"split: {tname} does not have exactly one constructor"
        )
    return _ctor_tactic(ind, 0, goal, mid, st)


def tac_left(step, goal, mid, st):
    target = force(goal.target, st.metas)
    tname = _head_const(target, st.metas)
    ind = st.sig.lookup_ind(tname) if tname else None
    if ind is None or len(ind.constructors) != 2:
        raise TacticError("left: goal is not a 2-constructor type")
    return _ctor_tactic(ind, 0, goal, mid, st)


def tac_right(step, goal, mid, st):
    target = force(goal.target, st.metas)
    tname = _head_const(target, st.metas)
    ind = st.sig.lookup_ind(tname) if tname else None
    if ind is None or len(ind.constructors) != 2:
        raise TacticError("right: goal is not a 2-constructor type")
    return _ctor_tactic(ind, 1, goal, mid, st)


def _ctor_tactic(ind, ci, goal, mid, st):
    cname, arg_tys = ind.constructors[ci]
    params = _collect_app_args(goal.target, st)[: len(ind.params)]
    # Each arg becomes a subgoal.
    new_frames: List[Tuple[Goal, int]] = []
    # Prepare the constructor value step by step.
    arg_terms: List[Term] = []
    env = _ctx_env(goal.ctx)
    # Build eval env for arg types: params as values.
    param_env = Env()
    for p in params:
        param_env = param_env.extend(p)
    cur_env = param_env
    arg_values: List[Value] = []
    for aname, aty_t in arg_tys:
        aty_v = eval_term(aty_t, cur_env, st.sig, st.metas)
        a_mid = st.metas.fresh(aty_v)
        arg_terms.append(Meta(a_mid))
        new_frames.append((Goal(goal.ctx, aty_v, aname), a_mid))
        arg_val = VNeutral(__import__("typus.core", fromlist=["NMeta"]).NMeta(a_mid))
        arg_values.append(arg_val)
        cur_env = cur_env.extend(arg_val)
    # Build ctor value
    ctor_v = VCtor(ind.name, cname, tuple(params), tuple(arg_values))
    st.metas.solve(mid, ctor_v)
    return new_frames


def tac_destruct(step, goal, mid, st):
    """destruct h: like induction but without IHs (non-recursive arms get no
    inductive hypothesis, for types like Bool, Or, Prod this is equivalent).
    Our implementation reuses induction; the IH binders in recursive cases
    simply become unused binders the user must ignore.
    """
    return tac_induction(step, goal, mid, st)


def tac_unfold(step, goal, mid, st):
    """unfold name: delta-expand ``name`` in the goal."""
    if not step.args:
        raise TacticError("unfold: expected a name")
    name = step.args[0].value
    d = st.sig.lookup_def(name)
    if d is None or d.value is None:
        raise TacticError(f"unfold: {name} is not a defined constant")
    # Force unfolding by switching to the fully-normalized target with
    # definitions unfolded.
    new_target = eval_term(
        quote(goal.target, len(goal.ctx), st.sig, st.metas),
        _ctx_env(goal.ctx),
        st.sig,
        st.metas,
        unfold_consts=True,
    )
    # reallocate meta for new target and link
    new_mid = st.metas.fresh(new_target)
    # solving old mid with new meta value
    st.metas.solve(mid, VNeutral(__import__("typus.core", fromlist=["NMeta"]).NMeta(new_mid)))
    return [(Goal(goal.ctx, new_target), new_mid)]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _head_const(v: Value, metas=None) -> Optional[str]:
    """Return the head constant of an applied neutral, if any."""
    from .core import NApp, NConst, VNeutral

    if metas is not None:
        v = force(v, metas)
    if isinstance(v, VNeutral):
        n = v.neutral
        while isinstance(n, NApp):
            n = n.func
        if isinstance(n, NConst):
            return n.name
    return None


def _collect_app_args(v: Value, st: ElabState) -> List[Value]:
    """Given T arg1 arg2 ... argn as a Value, return [arg1,...,argn]."""
    from .core import NApp, NConst, VNeutral

    v = force(v, st.metas)
    if not isinstance(v, VNeutral):
        return []
    args: List[Value] = []
    n = v.neutral
    while isinstance(n, NApp):
        args.append(n.arg)
        n = n.func
    args.reverse()
    return args


def pretty(v: Value, ctx: Context, st: ElabState) -> str:
    from .pretty import pretty_term

    return pretty_term(quote(v, len(ctx), st.sig, st.metas))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


TACTICS: Dict[str, Callable] = {
    "intro": tac_intro,
    "intros": tac_intros,
    "exact": tac_exact,
    "assumption": tac_assumption,
    "refl": tac_refl,
    "reflexivity": tac_refl,
    "apply": tac_apply,
    "rewrite": tac_rewrite,
    "induction": tac_induction,
    "split": tac_split,
    "left": tac_left,
    "right": tac_right,
    "destruct": tac_destruct,
    "unfold": tac_unfold,
}
