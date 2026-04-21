"""Tests for the parser."""

import unittest

from typus.parser import parse, parse_expr, ParseError
from typus.raw import (
    RApp,
    RAxiom,
    RDef,
    RInductive,
    RLam,
    RPi,
    RTheorem,
    RUniverse,
    RVar,
)


class TestExpressionParser(unittest.TestCase):
    def test_identifier(self):
        e = parse_expr("foo")
        self.assertIsInstance(e, RVar)
        self.assertEqual(e.name, "foo")

    def test_type(self):
        e = parse_expr("Type")
        self.assertIsInstance(e, RUniverse)
        self.assertEqual(e.level, 0)

    def test_type_at_level(self):
        e = parse_expr("Type 3")
        self.assertEqual(e.level, 3)

    def test_arrow_is_non_dependent_pi(self):
        e = parse_expr("A -> B")
        self.assertIsInstance(e, RPi)
        self.assertEqual(e.name, "_")

    def test_forall(self):
        e = parse_expr("forall (x : A), B x")
        self.assertIsInstance(e, RPi)
        self.assertEqual(e.name, "x")

    def test_lambda(self):
        e = parse_expr("fun (x : A) => x")
        self.assertIsInstance(e, RLam)

    def test_application_is_left_assoc(self):
        e = parse_expr("f a b")
        # f a b  ==  (f a) b
        self.assertIsInstance(e, RApp)
        self.assertIsInstance(e.func, RApp)

    def test_arrow_is_right_assoc(self):
        e = parse_expr("A -> B -> C")
        self.assertEqual(e.name, "_")
        self.assertIsInstance(e.codomain, RPi)

    def test_numeric_literal_desugars_to_succ_chain(self):
        e = parse_expr("3")
        # 3 desugars to succ (succ (succ zero)); walk down the argument
        # spine and verify three ``succ`` applications wrap ``zero``.
        depth = 0
        cur = e
        while isinstance(cur, RApp):
            self.assertIsInstance(cur.func, RVar)
            self.assertEqual(cur.func.name, "succ")
            cur = cur.arg
            depth += 1
        self.assertEqual(depth, 3)
        self.assertIsInstance(cur, RVar)
        self.assertEqual(cur.name, "zero")


class TestProgramParser(unittest.TestCase):
    def test_parses_prelude_shape(self):
        src = """
        def id (A : Type) (x : A) : A := x.
        axiom P : Type.
        inductive Bool : Type := false | true.
        theorem triv : Bool -> Bool := fun (b : Bool) => b.
        """
        decls = parse(src)
        self.assertEqual(len(decls), 4)
        self.assertIsInstance(decls[0], RDef)
        self.assertIsInstance(decls[1], RAxiom)
        self.assertIsInstance(decls[2], RInductive)
        self.assertIsInstance(decls[3], RTheorem)

    def test_empty_inductive(self):
        decls = parse("inductive False : Type := .")
        self.assertIsInstance(decls[0], RInductive)
        self.assertEqual(decls[0].ctors, [])

    def test_match_with_no_arms(self):
        # `match h with end` must parse
        decls = parse(
            "def crash (h : False) : Type := match h with end."
        )
        self.assertIsInstance(decls[0], RDef)

    def test_unexpected_token_raises(self):
        with self.assertRaises(ParseError):
            parse("def foo : Nat := ).")  # unexpected RPAREN in expression


if __name__ == "__main__":
    unittest.main()
