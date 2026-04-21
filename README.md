# Typus

A small dependently-typed proof assistant in the style of Coq, Lean, and Agda — written from scratch in pure Python with no third-party dependencies.

Typus implements the core mechanisms that make real proof assistants work: a bidirectional type checker over a Calculus-of-Constructions-style kernel, normalization by evaluation, inductive types with automatically-derived recursors, a small tactic language, and an interactive REPL.

## What's inside

Kernel (`src/typus/`):

| Module          | Role                                                                    |
|-----------------|-------------------------------------------------------------------------|
| `core.py`       | Terms, values, environments, contexts, the global signature.            |
| `lexer.py`      | Hand-written lexer (line/block comments, keywords, operators).          |
| `parser.py`     | Recursive-descent parser into the `Raw` surface syntax.                 |
| `raw.py`        | Named, position-annotated surface AST (before elaboration).             |
| `elaborate.py`  | Bidirectional elaborator: surface → typed core terms.                   |
| `normalize.py`  | Normalization by evaluation; beta-delta-iota-eta conversion checking.   |
| `tactics.py`    | Tactic engine: `intro`, `exact`, `apply`, `refl`, `rewrite`, `induction`, … |
| `driver.py`     | Top-level runner that processes a file of declarations.                 |
| `pretty.py`     | Pretty-printer for core terms.                                          |
| `repl.py`       | Interactive REPL.                                                       |
| `stdlib/`       | Bundled prelude (`False`, `True`, `Bool`, `Nat`, `Eq`, `Or`, `And`, `List`, …). |

Example developments (`examples/`):

- **basics.tp** — smoke tests for elaboration and evaluation.
- **logic.tp** — propositional logic: modus ponens, explosion, de Morgan, and/or laws.
- **arith.tp** — natural numbers: `plus`, `mult`, `plus n zero = n`, `plus_assoc`.
- **lists.tp** — polymorphic lists: `append`, `reverse`, `append_nil_right`, `length_append`.
- **category.tp** — categories, functors, natural transformations, and a sketch of Yoneda.
- **tactics.tp** — the same sort of theorems proved via the tactic engine.

## Running it

No external dependencies. On any machine with Python 3.9+:

```bash
# Interactive REPL
python -m typus

# Type-check a file
python -m typus examples/arith.tp

# Type-check several files, then drop into the REPL
python -m typus examples/basics.tp examples/logic.tp --repl

# Install as a package (optional)
pip install -e .
typus examples/arith.tp
```

Run the test suite:

```bash
python -m unittest discover tests
```

## A taste of the language

```
inductive Nat : Type :=
  | zero
  | succ (n : Nat).

def plus (n : Nat) (m : Nat) : Nat :=
  match n with
  | zero => m
  | succ k ih_k => succ ih_k    -- ih_k is the recursive call's result
  end.

theorem plus_zero_right (n : Nat) : Eq Nat (plus n zero) n :=
  match n with
  | zero => eq_refl Nat zero
  | succ k ih_k => ap_succ (plus k zero) k ih_k
  end.

-- Or with the tactic engine:
theorem identity_nat (n : Nat) : Eq Nat n n.
proof
  intro n;
  refl
qed.

theorem modus_ponens (P : Type) (Q : Type) : (P -> Q) -> P -> Q.
proof
  intros P Q f p;
  apply f;
  exact p
qed.
```

## How the kernel works, briefly

- **Terms vs values.** Source code is parsed to `Raw` (named, positioned), elaborated to typed `Term` (de Bruijn indices), and evaluated via *normalization by evaluation* to `Value`s (closures plus neutrals).
- **Bidirectional type checking.** `infer` when the type is unknown, `check` when it's expected. Most surface code can be written without redundant annotations because the expected type guides elaboration — e.g. lambdas in checking mode don't need a domain annotation.
- **Inductive types.** A declaration like `inductive List (A : Type) : Type := nil | cons (x : A) (xs : List A)` registers the type, the constructors, and an automatically-generated recursor `List_rec`. `match` expressions compile to eliminator applications; recursive arms automatically receive induction hypotheses bound by name.
- **Recursion.** Definitions are pre-registered with their declared type before their body is elaborated, so self-references type-check. Reduction is iota-driven: a recursive call stays symbolic until its structural argument becomes canonical, at which point the eliminator fires.
- **Tactics.** Each tactic transforms a proof state — a list of goals plus a metavariable per outstanding obligation. A successful script ends with zero goals, and the top-level metavariable's solution is the proof term handed back to the kernel.

## Caveats and honest scope

This is an **educational** implementation — deliberately small enough to read end-to-end in a sitting, but non-trivial to get right. Some well-known simplifications:

- **Type-in-Type.** All universes are identified (`Type i : Type j` for any `i`, `j`). This sacrifices consistency (Girard's paradox is expressible) but means we don't have to thread universe polymorphism through every definition. Real systems like Coq, Lean, and Agda avoid this at considerable engineering cost.
- **No indexed inductive families.** Propositional equality is encoded à la Leibniz (`Eq A a b := forall P, P a -> P b`) rather than as a GADT. This works for most of what we want to do but rules out Coq-style dependent pattern matching with index refinement.
- **No implicit arguments.** Type arguments must be supplied explicitly. There is a placeholder (`_`) that becomes a metavariable, but the elaborator does not hunt for implicits across the context. Real systems do.
- **Simple unification.** The only non-trivial unification step is "solve a flex metavariable against anything". Pattern unification, higher-order matching, and constraint postponement are out of scope.
- **Tactic library is minimal.** `intro`, `intros`, `exact`, `apply`, `assumption`, `refl`, `rewrite`, `induction`, `destruct`, `split`, `left`, `right`, `unfold`. No `omega`, `ring`, `lia`, `polyrith`, etc. — those require substantial theory on top of the kernel.
- **Examples are representative, not encyclopaedic.** The original prompt mentions the Fundamental Theorem of Calculus, Cauchy's theorem, and a full proof of Yoneda. Those formalizations run to thousands of lines in mature systems and are not reproduced here; `examples/category.tp` sets up the relevant algebraic structure and states the Yoneda transport direction.
- **Not literally self-hosting.** A true self-hosting kernel (re-verifying its own implementation) requires significantly more machinery (a reflection framework and a model of the host language) than fits in this project. The tests do exercise the kernel against non-trivial proofs.

If you're looking for an industrial-strength assistant, use Coq, Lean, or Agda. Typus is here to make the ideas behind those systems concrete and hackable.

## Project layout

```
.
├── README.md
├── LICENSE
├── pyproject.toml
├── examples/
│   ├── basics.tp
│   ├── logic.tp
│   ├── arith.tp
│   ├── lists.tp
│   └── category.tp
├── src/typus/
│   ├── __init__.py
│   ├── __main__.py
│   ├── core.py
│   ├── driver.py
│   ├── elaborate.py
│   ├── lexer.py
│   ├── normalize.py
│   ├── parser.py
│   ├── pretty.py
│   ├── raw.py
│   ├── repl.py
│   ├── tactics.py
│   └── stdlib/prelude.tp
└── tests/
    ├── test_lexer.py
    ├── test_parser.py
    └── test_kernel.py
```

## License

MIT. See [LICENSE](LICENSE).
