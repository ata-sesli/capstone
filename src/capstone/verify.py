"""Answer checks. `check_public` may be used while solving; `score_hidden` only by the evaluator."""

from __future__ import annotations

import ast
import itertools
import operator
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from math_verify import parse, verify

from capstone import sandbox

if TYPE_CHECKING:
    from capstone.data import Item, Key


@dataclass(frozen=True)
class Check:
    passed: bool
    problems: tuple[str, ...] = ()  # false equations, or the public tests that failed
    error: str = ""  # what the program raised

    @property
    def feedback(self) -> str:
        """What a system may read before it tries again."""
        if self.passed:
            return ""
        title = "These public tests failed:" if self.error else "This arithmetic is wrong:"
        listed = "\n".join([title, *self.problems]) if self.problems else ""
        return "\n\n".join(filter(None, (listed, self.error)))


def final_answer(text: str) -> str | None:
    r"""Return the last `\boxed{...}` content, or the text after the last `####`."""
    start = max(text.rfind(r"\boxed"), text.rfind(r"\fbox"))
    if start < 0:
        marked = re.findall(r"####[ \t]*(\S.*)", text)
        return marked[-1].strip() if marked else None
    rest = text[start:].removeprefix(r"\boxed").removeprefix(r"\fbox").lstrip()
    if not rest.startswith("{"):
        bare = re.match(r"[^\s$.]+", rest)
        return bare.group() if bare else None
    depth = 0
    for i, char in enumerate(rest):
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return rest[1:i]
    return None


def extract_code(response: str) -> str:
    """Return the last fenced block that defines something, else the last block. A cut-off block is kept as it is."""
    blocks = re.findall(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)(?:```|\Z)", response, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        defining = [b for b in blocks if re.search(r"^\s*(?:async\s+def|def|class)\s", b, flags=re.MULTILINE)]
        return (defining or blocks)[-1]
    return response if re.match(r"\s*(?:def|class|import|from|@)\s*\w", response) else ""


def score_hidden(item: Item, key: Key, response: str) -> bool:
    if item.domain == "code":
        if not key.tests:
            raise ValueError(f"{item.id} has no hidden tests")
        code = extract_code(response)
        return bool(code) and sandbox.run(code, key.tests, prelude=item.prelude, setup=item.setup).ok
    answer = final_answer(response)
    if not answer:
        return False
    reference, answer = key.answer.rstrip(". "), answer.rstrip(". ")
    bases = [re.search(r"\d_\{?(\d+)\}?$", a) for a in (reference, answer)]
    if all(bases) and bases[0].group(1) != bases[1].group(1):
        return False  # math-verify ignores the base
    return verify(parse(rf"\boxed{{{reference}}}"), parse(rf"\boxed{{{answer}}}"))


def check_public(item: Item, response: str) -> Check:
    """Code: run the public tests. Math: check that the plain arithmetic in a derivation is true, and ignore anything
    unreadable."""
    if item.domain == "code":
        code = extract_code(response)
        if not code:
            return Check(False, error="No Python code block was found in the answer.")
        result = sandbox.run(code, item.public_tests, prelude=item.prelude, setup=item.setup)
        failed = (t for t, passed in zip(item.public_tests, result.passed, strict=True) if not passed)
        return Check(result.ok, tuple(failed), result.error)
    problems = tuple(e for e in _equations(response) if _is_false(e))
    return Check(not problems, problems)


_LATEX = (
    (r"<<.*?>>", ""),  # GSM8K calculator notes repeat the equation around them
    (r"\\[dt]?frac\s*\{([\d.]+)\}\s*\{([\d.]+)\}", r"(\1/\2)"),
    (r"\\times|\\cdot|×", "*"),
    (r"\\div|÷", "/"),
    (r"−", "-"),
    (r"\\\$|\$|\\left|\\right|\\,|\\!", ""),
    (r"(?<=\d),(?=\d{3}(?!\d))", ""),
)
_ARITHMETIC = re.compile(r"[\d.+\-*/^()= \t]+")
# An equation is read only after a clear start, since "2x + 3 = 5" also contains "3 = 5".
_START = re.compile(r"""(?:^|[\n:;,.("'>]|(?<![\\A-Za-z])(?!of\s|mod\s)[A-Za-z]{2,}\s)\s*$""")
_AFTER = re.compile(r"\s*(?:remainder|mod\b|[A-Za-z](?![A-Za-z])|[\\_^%!{\[|(])")


def _equations(text: str) -> list[str]:
    for pattern, replacement in _LATEX:
        text = re.sub(pattern, replacement, text)
    found = []
    for run in _ARITHMETIC.finditer(text):
        indent = len(run.group()) - len(run.group().lstrip())
        before, after = text[max(0, run.start() - 30) : run.start() + indent], text[run.end() :]
        pieces = re.split(r"\.(?=\s|$)", run.group())
        for i, piece in enumerate(pieces):
            equation = piece.strip()
            if "=" not in equation or equation[0] in "=+-*/^." or equation[-1] in "=+-*/^":
                continue
            if i == 0 and not _START.search(before):
                continue
            if i == len(pieces) - 1 and _AFTER.match(after):
                continue
            found.append(equation)
    return found


def _is_false(equation: str) -> bool:
    sides = equation.split("=")
    if not any(re.search(r"\d\s*\)*\s*[+\-*/^]", side) for side in sides):
        return False
    if re.search(r"/\s*[\d.]+\s*/", equation):
        return False  # "60 / 3/4" usually means 60 divided by three quarters
    try:
        values = [_evaluate(ast.parse(s.strip().replace("^", "**"), mode="eval").body) for s in sides]
    except (SyntaxError, ValueError, ZeroDivisionError):
        return False
    if "." in equation:
        return any(abs(a - b) > max(abs(a), abs(b)) / 100 for a, b in itertools.pairwise(values))
    # An inexact division is often rounded to a whole number in words.
    tolerance = 0 if all(v.denominator == 1 for v in values) else 1
    return any(abs(a - b) > 0 and abs(a - b) >= tolerance for a, b in itertools.pairwise(values))


_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _evaluate(node: ast.expr) -> Fraction:
    """Evaluate arithmetic only. Model text must never reach `eval`."""
    match node:
        case ast.Constant(value=int() | float() as value):
            return Fraction(str(value))
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            base, power = _evaluate(left), _evaluate(right)
            if power.denominator == 1 and abs(power) <= 64 and max(abs(base.numerator), base.denominator) <= 10**6:
                return base ** int(power)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _OPERATORS:
            return _OPERATORS[type(op)](_evaluate(left), _evaluate(right))
    raise ValueError("not plain arithmetic")
