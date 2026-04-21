"""Lexer for the Typus surface language."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List


KEYWORDS = {
    "fun",
    "forall",
    "let",
    "in",
    "def",
    "axiom",
    "theorem",
    "lemma",
    "inductive",
    "match",
    "with",
    "end",
    "Type",
    "Prop",
    "check",
    "eval",
    "print",
    "import",
    "proof",
    "qed",
    "by",
    "notation",
}


@dataclass
class Token:
    kind: str
    value: str
    line: int
    col: int

    def __repr__(self) -> str:  # pragma: no cover
        return f"Token({self.kind}, {self.value!r}, {self.line}:{self.col})"


class LexError(Exception):
    pass


_SINGLE = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACK",
    "]": "RBRACK",
    ",": "COMMA",
    ";": "SEMI",
    "|": "PIPE",
    "_": "UNDERSCORE",
}


class Lexer:
    def __init__(self, source: str, file: str = "<input>"):
        self.src = source
        self.file = file
        self.pos = 0
        self.line = 1
        self.col = 1

    def _peek(self, offset: int = 0) -> str:
        p = self.pos + offset
        if p >= len(self.src):
            return ""
        return self.src[p]

    def _advance(self) -> str:
        if self.pos >= len(self.src):
            return ""
        ch = self.src[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def _skip_ws_and_comments(self) -> None:
        while self.pos < len(self.src):
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
            elif ch == "-" and self._peek(1) == "-":
                # line comment
                while self.pos < len(self.src) and self._peek() != "\n":
                    self._advance()
            elif ch == "(" and self._peek(1) == "*":
                self._advance()
                self._advance()
                depth = 1
                while self.pos < len(self.src) and depth > 0:
                    if self._peek() == "*" and self._peek(1) == ")":
                        self._advance()
                        self._advance()
                        depth -= 1
                    elif self._peek() == "(" and self._peek(1) == "*":
                        self._advance()
                        self._advance()
                        depth += 1
                    else:
                        self._advance()
                if depth != 0:
                    raise LexError(f"{self.file}: unterminated block comment")
            else:
                return

    def _read_ident(self) -> Token:
        start_line, start_col = self.line, self.col
        start = self.pos
        while self.pos < len(self.src):
            ch = self._peek()
            if ch.isalnum() or ch in "_'":
                self._advance()
            else:
                break
        word = self.src[start : self.pos]
        if word in KEYWORDS:
            return Token(word.upper(), word, start_line, start_col)
        return Token("IDENT", word, start_line, start_col)

    def _read_number(self) -> Token:
        start_line, start_col = self.line, self.col
        start = self.pos
        while self.pos < len(self.src) and self._peek().isdigit():
            self._advance()
        return Token("NUMBER", self.src[start : self.pos], start_line, start_col)

    def next_token(self) -> Token:
        self._skip_ws_and_comments()
        if self.pos >= len(self.src):
            return Token("EOF", "", self.line, self.col)

        ch = self._peek()
        start_line, start_col = self.line, self.col

        if ch.isalpha() or ch == "_":
            # underscore-only is a placeholder meta
            if ch == "_" and not (self._peek(1).isalnum() or self._peek(1) == "_"):
                self._advance()
                return Token("UNDERSCORE", "_", start_line, start_col)
            return self._read_ident()

        if ch.isdigit():
            return self._read_number()

        # multi-char operators
        two = self.src[self.pos : self.pos + 2]
        three = self.src[self.pos : self.pos + 3]
        if three == ":=":
            # should not happen (only 2 chars) but keep for safety
            pass
        if two == "->":
            self._advance()
            self._advance()
            return Token("ARROW", "->", start_line, start_col)
        if two == "=>":
            self._advance()
            self._advance()
            return Token("FATARROW", "=>", start_line, start_col)
        if two == ":=":
            self._advance()
            self._advance()
            return Token("ASSIGN", ":=", start_line, start_col)
        if two == "::":
            self._advance()
            self._advance()
            return Token("DCOLON", "::", start_line, start_col)

        if ch in _SINGLE:
            self._advance()
            return Token(_SINGLE[ch], ch, start_line, start_col)

        if ch == ":":
            self._advance()
            return Token("COLON", ":", start_line, start_col)
        if ch == ".":
            self._advance()
            return Token("DOT", ".", start_line, start_col)
        if ch == "=":
            self._advance()
            return Token("EQ", "=", start_line, start_col)
        if ch == "@":
            self._advance()
            return Token("AT", "@", start_line, start_col)

        raise LexError(
            f"{self.file}:{self.line}:{self.col}: unexpected character {ch!r}"
        )

    def tokens(self) -> List[Token]:
        out: List[Token] = []
        while True:
            t = self.next_token()
            out.append(t)
            if t.kind == "EOF":
                return out


def tokenize(source: str, file: str = "<input>") -> List[Token]:
    return Lexer(source, file).tokens()
