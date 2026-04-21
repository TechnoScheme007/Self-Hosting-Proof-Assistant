"""End-to-end tests that exercise elaboration, normalization, and match
compilation against the prelude and example programs."""

import unittest
from pathlib import Path

from typus.core import Context, Env, Signature
from typus.driver import process_program
from typus.elaborate import ElabError, ElabState, infer, infer_type
from typus.normalize import MetaStore, eval_term, normalize
from typus.parser import parse, parse_expr
from typus.pretty import pretty_term


ROOT = Path(__file__).resolve().parent.parent


def _load_prelude() -> Signature:
    src = (ROOT / "src" / "typus" / "stdlib" / "prelude.tp").read_text(encoding="utf-8")
    return process_program(parse(src, "prelude")).sig


class TestPrelude(unittest.TestCase):
    def test_prelude_loads(self):
        sig = _load_prelude()
        # A handful of expected declarations:
        for name in ("Eq", "eq_refl", "eq_trans", "id", "compose", "not"):
            self.assertIn(name, sig.defs, f"missing def: {name}")
        for name in ("Nat", "Bool", "List", "True", "False", "Or", "And"):
            self.assertIn(name, sig.inductives, f"missing inductive: {name}")


class TestEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.sig = _load_prelude()

    def _eval(self, expr: str) -> str:
        metas = MetaStore()
        st = ElabState(sig=self.sig, metas=metas)
        raw = parse_expr(expr)
        term, _ = infer(raw, Context(), st)
        return pretty_term(normalize(term, Env(), self.sig, metas))

    def test_nat_literal(self):
        self.assertEqual(self._eval("3"), "succ (succ (succ zero))")

    def test_id_reduction(self):
        self.assertEqual(self._eval("id Nat zero"), "zero")

    def test_eq_refl_reduces(self):
        # eq_refl Nat n is a function (Leibniz encoding); under normalization
        # it becomes the identity-at-motive lambda.
        norm = self._eval("eq_refl Nat zero")
        self.assertIn("fun", norm)


class TestRecursiveDefinitionsViaMatch(unittest.TestCase):
    """Recursion via match-with-IH-binders should compute correctly and be
    usable in proofs."""

    def setUp(self) -> None:
        self.sig = _load_prelude()
        src = """
        def plus (n : Nat) (m : Nat) : Nat :=
          match n with
          | zero => m
          | succ k ih_k => succ ih_k
          end.
        """
        self.sig = process_program(parse(src, "setup"), sig=self.sig).sig

    def _eval(self, expr: str) -> str:
        metas = MetaStore()
        st = ElabState(sig=self.sig, metas=metas)
        raw = parse_expr(expr)
        term, _ = infer(raw, Context(), st)
        return pretty_term(normalize(term, Env(), self.sig, metas))

    def test_plus_zero_zero(self):
        self.assertEqual(self._eval("plus zero zero"), "zero")

    def test_plus_one_two(self):
        self.assertEqual(self._eval("plus 1 2"), "succ (succ (succ zero))")

    def test_plus_two_three(self):
        self.assertEqual(
            self._eval("plus 2 3"), "succ (succ (succ (succ (succ zero))))"
        )


class TestExampleFiles(unittest.TestCase):
    """Run each example file as a whole and verify it type-checks."""

    def setUp(self) -> None:
        self.sig = _load_prelude()

    def _run(self, rel_path: str) -> None:
        src = (ROOT / rel_path).read_text(encoding="utf-8")
        process_program(parse(src, rel_path), sig=self.sig)

    def test_basics(self):
        self._run("examples/basics.tp")

    def test_logic(self):
        self._run("examples/logic.tp")

    def test_arith(self):
        self._run("examples/arith.tp")

    def test_lists(self):
        self._run("examples/lists.tp")

    def test_category(self):
        self._run("examples/category.tp")

    def test_tactics(self):
        self._run("examples/tactics.tp")


class TestTypeErrors(unittest.TestCase):
    def setUp(self) -> None:
        self.sig = _load_prelude()

    def _reject(self, src: str) -> None:
        with self.assertRaises(ElabError):
            process_program(parse(src, "bad"), sig=self.sig)

    def test_wrong_argument_type(self):
        self._reject("def bad : Nat := zero zero.")

    def test_wrong_return_type(self):
        self._reject("def bad : Bool := zero.")

    def test_unknown_identifier(self):
        self._reject("def bad : Nat := gnarglepuff.")


if __name__ == "__main__":
    unittest.main()
