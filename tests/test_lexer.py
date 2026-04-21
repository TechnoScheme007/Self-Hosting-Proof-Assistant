"""Tests for the lexer."""

import unittest

from typus.lexer import tokenize, LexError


class TestLexer(unittest.TestCase):
    def _kinds(self, src):
        return [t.kind for t in tokenize(src)]

    def test_empty(self):
        self.assertEqual(self._kinds(""), ["EOF"])

    def test_keywords(self):
        self.assertEqual(
            self._kinds("def fun forall let in theorem"),
            ["DEF", "FUN", "FORALL", "LET", "IN", "THEOREM", "EOF"],
        )

    def test_identifiers(self):
        self.assertEqual(
            self._kinds("foo bar_baz x' y1"),
            ["IDENT", "IDENT", "IDENT", "IDENT", "EOF"],
        )

    def test_numbers(self):
        self.assertEqual(self._kinds("0 42 123"), ["NUMBER", "NUMBER", "NUMBER", "EOF"])

    def test_operators(self):
        self.assertEqual(
            self._kinds(":= -> => : , ."),
            ["ASSIGN", "ARROW", "FATARROW", "COLON", "COMMA", "DOT", "EOF"],
        )

    def test_line_comment(self):
        self.assertEqual(self._kinds("foo -- a comment\nbar"),
                         ["IDENT", "IDENT", "EOF"])

    def test_block_comment(self):
        self.assertEqual(
            self._kinds("foo (* inner (* nested *) outer *) bar"),
            ["IDENT", "IDENT", "EOF"],
        )

    def test_unterminated_block_comment(self):
        with self.assertRaises(LexError):
            tokenize("foo (* unterminated")

    def test_underscore_is_placeholder(self):
        self.assertEqual(self._kinds("_"), ["UNDERSCORE", "EOF"])

    def test_unknown_char(self):
        with self.assertRaises(LexError):
            tokenize("foo $ bar")


if __name__ == "__main__":
    unittest.main()
