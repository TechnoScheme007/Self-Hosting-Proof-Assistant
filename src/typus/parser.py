"""Recursive-descent parser for the Typus surface language.

Grammar (informal):

    program    ::= decl+
    decl       ::= def | axiom | inductive | theorem | check | eval | print
    def        ::= ('def' | 'lemma') ident params? (':' expr)? ':=' expr '.'
    axiom      ::= 'axiom' ident ':' expr '.'
    inductive  ::= 'inductive' ident params? (':' 'Type' level?)? ':=' '|'? ctor ('|' ctor)* '.'
    ctor       ::= ident params?
    theorem    ::= ('theorem' | 'lemma') ident params? ':' expr ('.' 'proof' tactics 'qed' '.' | ':=' expr '.')
    check      ::= 'check' expr '.'
    eval       ::= 'eval' expr '.'
    print      ::= 'print' ident '.'

    expr       ::= arrow
    arrow      ::= forall_or_fun | app ('->' arrow)?
    forall_or_fun ::= 'forall' binders ',' expr
                    | 'fun' binders '=>' expr
                    | 'let' ident (':' expr)? ':=' expr 'in' expr
                    | 'match' expr ('as' ident)? ('return' expr)? 'with' arms 'end'
    app        ::= atom (atom)*
    atom       ::= ident | '_' | 'Type' level? | 'Prop' | '(' expr ')' | '(' expr ':' expr ')'
    binders    ::= binder+
    binder     ::= '(' ident+ ':' expr ')' | ident

The ``proof`` / ``qed`` block parses a sequence of tactic invocations; it is
delivered as a list of tokens which the tactic module consumes.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from .lexer import LexError, Token, tokenize
from .raw import (
    Pos,
    RAnnot,
    RApp,
    RAxiom,
    RCheck,
    RDef,
    REval,
    RHole,
    RInductive,
    RLam,
    RLet,
    RMatch,
    RPi,
    RPrint,
    RTheorem,
    RUniverse,
    RVar,
    Raw,
)


class ParseError(Exception):
    pass


class Parser:
    def __init__(self, tokens: List[Token], file: str = "<input>"):
        self.tokens = tokens
        self.pos = 0
        self.file = file

    # -- helpers -----------------------------------------------------------

    def _peek(self, off: int = 0) -> Token:
        return self.tokens[min(self.pos + off, len(self.tokens) - 1)]

    def _advance(self) -> Token:
        t = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return t

    def _expect(self, kind: str) -> Token:
        t = self._peek()
        if t.kind != kind:
            raise ParseError(
                f"{self.file}:{t.line}:{t.col}: expected {kind}, found {t.kind} ({t.value!r})"
            )
        return self._advance()

    def _accept(self, kind: str) -> Optional[Token]:
        if self._peek().kind == kind:
            return self._advance()
        return None

    def _pos(self, tok: Token) -> Pos:
        return Pos(tok.line, tok.col, self.file)

    # -- top-level ---------------------------------------------------------

    def parse_program(self) -> list:
        decls = []
        while self._peek().kind != "EOF":
            decls.append(self._parse_decl())
        return decls

    def _parse_decl(self):
        t = self._peek()
        if t.kind in ("DEF",):
            return self._parse_def(kind="def")
        if t.kind == "AXIOM":
            return self._parse_axiom()
        if t.kind == "INDUCTIVE":
            return self._parse_inductive()
        if t.kind in ("THEOREM", "LEMMA"):
            return self._parse_theorem()
        if t.kind == "CHECK":
            return self._parse_check()
        if t.kind == "EVAL":
            return self._parse_eval()
        if t.kind == "PRINT":
            return self._parse_print()
        raise ParseError(
            f"{self.file}:{t.line}:{t.col}: expected a top-level declaration, found {t.kind} ({t.value!r})"
        )

    def _parse_def(self, kind: str):
        start = self._advance()  # 'def' or 'lemma'
        name_tok = self._expect("IDENT")
        params = self._parse_param_list(allow_empty=True)
        ty: Optional[Raw] = None
        if self._accept("COLON"):
            ty = self._parse_expr()
        self._expect("ASSIGN")
        value = self._parse_expr()
        self._expect("DOT")
        return RDef(name_tok.value, params, ty, value, self._pos(start))

    def _parse_axiom(self):
        start = self._advance()
        name_tok = self._expect("IDENT")
        self._expect("COLON")
        ty = self._parse_expr()
        self._expect("DOT")
        return RAxiom(name_tok.value, ty, self._pos(start))

    def _parse_inductive(self):
        start = self._advance()
        name_tok = self._expect("IDENT")
        params = self._parse_param_list(allow_empty=True)
        level = 0
        if self._accept("COLON"):
            self._expect("TYPE")
            level_tok = self._accept("NUMBER")
            if level_tok is not None:
                level = int(level_tok.value)
        self._expect("ASSIGN")
        self._accept("PIPE")
        ctors: list = []
        if self._peek().kind == "IDENT":
            ctors.append(self._parse_ctor())
            while self._accept("PIPE"):
                ctors.append(self._parse_ctor())
        self._expect("DOT")
        return RInductive(name_tok.value, params, level, ctors, self._pos(start))

    def _parse_ctor(self):
        name_tok = self._expect("IDENT")
        args = self._parse_param_list(allow_empty=True)
        return (name_tok.value, args)

    def _parse_theorem(self):
        start = self._advance()
        name_tok = self._expect("IDENT")
        params = self._parse_param_list(allow_empty=True)
        self._expect("COLON")
        ty = self._parse_expr()
        # bound params become a forall for the theorem statement
        if params:
            for pname, pty in reversed(params):
                ty = RPi(pname, pty, ty)
        if self._accept("ASSIGN"):
            value = self._parse_expr()
            # ...and binding lambdas for the proof body, matching the pis.
            if params:
                for pname, pty in reversed(params):
                    value = RLam(pname, pty, value)
            self._expect("DOT")
            return RTheorem(name_tok.value, ty, proof=value, pos=self._pos(start))
        self._expect("DOT")
        self._expect("PROOF")
        script = self._parse_tactic_script()
        self._expect("QED")
        self._expect("DOT")
        return RTheorem(
            name_tok.value, ty, proof=None, tactic_script=script, pos=self._pos(start)
        )

    def _parse_tactic_script(self) -> list:
        """Collect tokens up to the matching ``qed`` keyword.

        A tactic step is a semicolon- or period-terminated sequence of tokens.
        The tactic engine itself does the real parsing — we just slice.
        """
        steps = []
        buf: List[Token] = []
        while self._peek().kind not in ("QED", "EOF"):
            t = self._peek()
            if t.kind in ("SEMI", "DOT"):
                self._advance()
                if buf:
                    steps.append(buf)
                    buf = []
            else:
                buf.append(self._advance())
        if buf:
            steps.append(buf)
        return steps

    def _parse_check(self):
        start = self._advance()
        e = self._parse_expr()
        self._expect("DOT")
        return RCheck(e, self._pos(start))

    def _parse_eval(self):
        start = self._advance()
        e = self._parse_expr()
        self._expect("DOT")
        return REval(e, self._pos(start))

    def _parse_print(self):
        start = self._advance()
        ident = self._expect("IDENT")
        self._expect("DOT")
        return RPrint(ident.value, self._pos(start))

    # -- binders -----------------------------------------------------------

    def _parse_param_list(self, allow_empty: bool) -> List[Tuple[str, Raw]]:
        """Parses zero-or-more parenthesized binders ``(name : ty)``.

        Unparenthesized identifier-only binders are not permitted here (they
        may appear in ``fun`` / ``forall`` binders but those are handled by
        :meth:`_parse_binders`).
        """
        params: List[Tuple[str, Raw]] = []
        while self._peek().kind == "LPAREN":
            # lookahead: (a ... :   -> binder group, else stop (it's a paren expr)
            if not self._looks_like_binder_group():
                break
            self._advance()  # consume '('
            names: List[Token] = [self._expect("IDENT")]
            while self._peek().kind == "IDENT":
                names.append(self._advance())
            self._expect("COLON")
            ty = self._parse_expr()
            self._expect("RPAREN")
            for n in names:
                params.append((n.value, ty))
        if not params and not allow_empty:
            t = self._peek()
            raise ParseError(
                f"{self.file}:{t.line}:{t.col}: expected parameter binder"
            )
        return params

    def _looks_like_binder_group(self) -> bool:
        """Heuristic: is the upcoming ``(`` starting a ``(x y : T)`` binder?

        A binder group looks like ``( IDENT+ :`` before the matching paren.
        """
        if self._peek().kind != "LPAREN":
            return False
        i = self.pos + 1
        # at least one ident
        if i >= len(self.tokens) or self.tokens[i].kind != "IDENT":
            return False
        while i < len(self.tokens) and self.tokens[i].kind == "IDENT":
            i += 1
        return i < len(self.tokens) and self.tokens[i].kind == "COLON"

    def _parse_binders(self) -> List[Tuple[str, Optional[Raw]]]:
        """Binders in ``fun`` / ``forall``:

            binder ::= '(' name+ ':' expr ')' | name

        Returns a flat list of (name, type-or-None).
        """
        binders: List[Tuple[str, Optional[Raw]]] = []
        while True:
            t = self._peek()
            if t.kind == "LPAREN" and self._looks_like_binder_group():
                self._advance()
                names = [self._expect("IDENT")]
                while self._peek().kind == "IDENT":
                    names.append(self._advance())
                self._expect("COLON")
                ty = self._parse_expr()
                self._expect("RPAREN")
                for n in names:
                    binders.append((n.value, ty))
            elif t.kind == "IDENT":
                binders.append((self._advance().value, None))
            else:
                break
        if not binders:
            t = self._peek()
            raise ParseError(
                f"{self.file}:{t.line}:{t.col}: expected a binder"
            )
        return binders

    # -- expressions -------------------------------------------------------

    def _parse_expr(self) -> Raw:
        return self._parse_arrow()

    def _parse_arrow(self) -> Raw:
        left = self._parse_prefix()
        if self._accept("ARROW"):
            right = self._parse_arrow()
            return RPi("_", left, right)
        return left

    def _parse_prefix(self) -> Raw:
        t = self._peek()
        if t.kind == "FORALL":
            start = self._advance()
            binders = self._parse_binders()
            self._expect("COMMA")
            body = self._parse_expr()
            for name, ty in reversed(binders):
                if ty is None:
                    ty = RHole(self._pos(start))
                body = RPi(name, ty, body, self._pos(start))
            return body
        if t.kind == "FUN":
            start = self._advance()
            binders = self._parse_binders()
            self._expect("FATARROW")
            body = self._parse_expr()
            for name, ty in reversed(binders):
                body = RLam(name, ty, body, self._pos(start))
            return body
        if t.kind == "LET":
            start = self._advance()
            name = self._expect("IDENT").value
            ty: Optional[Raw] = None
            if self._accept("COLON"):
                ty = self._parse_expr()
            self._expect("ASSIGN")
            val = self._parse_expr()
            self._expect("IN")
            body = self._parse_expr()
            return RLet(name, ty, val, body, self._pos(start))
        if t.kind == "MATCH":
            start = self._advance()
            scrut = self._parse_expr()
            as_name: Optional[str] = None
            if self._accept("AT"):
                as_name = self._expect("IDENT").value
            motive: Optional[Raw] = None
            # allow "return EXPR"
            if self._peek().kind == "IDENT" and self._peek().value == "return":
                self._advance()
                motive = self._parse_expr()
            self._expect("WITH")
            arms = []
            if self._peek().kind != "END":
                self._accept("PIPE")
                arms.append(self._parse_match_arm())
                while self._accept("PIPE"):
                    arms.append(self._parse_match_arm())
            self._expect("END")
            return RMatch(scrut, as_name, motive, tuple(arms), self._pos(start))
        return self._parse_app()

    def _parse_match_arm(self):
        name = self._expect("IDENT").value
        binders: List[str] = []
        while self._peek().kind == "IDENT":
            binders.append(self._advance().value)
        self._expect("FATARROW")
        body = self._parse_expr()
        return (name, binders, body)

    def _parse_app(self) -> Raw:
        head = self._parse_atom()
        while self._at_atom_start():
            arg = self._parse_atom()
            head = RApp(head, arg)
        return head

    def _at_atom_start(self) -> bool:
        return self._peek().kind in {
            "IDENT",
            "NUMBER",
            "UNDERSCORE",
            "TYPE",
            "PROP",
            "LPAREN",
        }

    def _parse_atom(self) -> Raw:
        t = self._peek()
        if t.kind == "IDENT":
            self._advance()
            return RVar(t.value, self._pos(t))
        if t.kind == "NUMBER":
            self._advance()
            # desugar as iterated succ applied to zero
            return self._nat_literal(int(t.value), self._pos(t))
        if t.kind == "UNDERSCORE":
            self._advance()
            return RHole(self._pos(t))
        if t.kind == "TYPE":
            self._advance()
            lvl = 0
            if self._peek().kind == "NUMBER":
                lvl = int(self._advance().value)
            return RUniverse(lvl, self._pos(t))
        if t.kind == "PROP":
            self._advance()
            # We encode Prop as Type 0 for simplicity.
            return RUniverse(0, self._pos(t))
        if t.kind == "LPAREN":
            start = self._advance()
            e = self._parse_expr()
            if self._accept("COLON"):
                ty = self._parse_expr()
                self._expect("RPAREN")
                return RAnnot(e, ty, self._pos(start))
            self._expect("RPAREN")
            return e
        raise ParseError(
            f"{self.file}:{t.line}:{t.col}: unexpected {t.kind} ({t.value!r}) in expression"
        )

    def _nat_literal(self, n: int, pos: Pos) -> Raw:
        out: Raw = RVar("zero", pos)
        for _ in range(n):
            out = RApp(RVar("succ", pos), out, pos)
        return out


def parse(source: str, file: str = "<input>") -> list:
    tokens = tokenize(source, file)
    return Parser(tokens, file).parse_program()


def parse_expr(source: str, file: str = "<input>") -> Raw:
    tokens = tokenize(source, file)
    p = Parser(tokens, file)
    e = p._parse_expr()
    if p._peek().kind != "EOF":
        t = p._peek()
        raise ParseError(f"{file}:{t.line}:{t.col}: trailing tokens after expression")
    return e
