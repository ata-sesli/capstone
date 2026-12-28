import pytest

from capstone.data import Item, Key
from capstone.verify import check_public, extract_code, final_answer, score_hidden

ITEM = Item(id="i", source="t", domain="math", prompt="p")


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        (r"so \boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
        (r"\boxed{3}, no: \boxed{4}", "4"),
        (r"\boxed 7$", "7"),
        ("work\n#### 1,200", "1,200"),
        ("The result is 12.", None),
        (r"cut off \boxed{12", None),
    ],
)
def test_final_answer_needs_an_explicit_marker(text, answer):
    assert final_answer(text) == answer


@pytest.mark.parametrize(
    ("reference", "response"),
    [
        (r"\frac{1}{2}", "0.5"),
        ("1/2", r"\frac12"),
        ("18", "18.00"),
        ("1,000", "1000"),
        ("5", r"5\text{ cm}"),
        (r"\sqrt{8}", r"2\sqrt{2}"),
        ("2x+3", "3+2x"),
        (r"\text{Evelyn}", "Evelyn"),
    ],
)
def test_equivalent_answers_score(reference, response):
    assert score_hidden(ITEM, Key(solution="", answer=reference), rf"\boxed{{{response}}}")


@pytest.mark.parametrize(
    ("reference", "response"),
    [
        ("3", "2"),
        ("(1,2)", "(2,1)"),
        ("(1,2)", "[1,2]"),
        ("1/3", "0.333"),
        (r"\text{Evelyn}", "Briana"),
        ("7", ""),
        ("12_5", "12_6"),
        ("141_{13}", "141_{12}"),
        (r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}.", r"\begin{pmatrix} -2 & 0 \\ 0 & -1 \end{pmatrix}."),
    ],
)
def test_wrong_answers_do_not_score(reference, response):
    assert not score_hidden(ITEM, Key(solution="", answer=reference), rf"\boxed{{{response}}}")


def test_correct_number_without_a_final_answer_marker_does_not_score():
    assert not score_hidden(ITEM, Key(solution="", answer="12"), "The result is 12.")


@pytest.mark.parametrize(
    "text",
    [
        "48/2 = 24 clips, then 48+24 = 72.",
        r"$3 \times 4 = 12$ and $\frac{6}{4} = 1.5$",
        "She pays $5 * 3 = $15. 2 + 2 = 4",
        "10/3 = 3.33",
        "17 / 5 = 3 remainder 2",
        "2x + 3 = 5",
        "x - 3 = 5",
        "f(2) = 5 + 1",
        "20% of 50 + 10 = 20",
        r"5 \star 3 = 5*3 - 2*5 = 5 and 5☆3 = 5*3 - 2*5 = 5",
        "60 / 3/4 = 80",
        "no equations here",
    ],
)
def test_public_check_accepts_true_or_unreadable_equations(text):
    assert check_public(ITEM, text).passed


@pytest.mark.parametrize(
    "text",
    [
        "48/2 = 25",
        r"$3 \times 4 = 13$",
        "1 + 1 = 2 = 3",
        "(2+3)*4 = 24 eggs",
        "1,000 + 1 = 1,002",
        "2^3 = 9",
        "She sold 48/2 = 25 clips",
    ],
)
def test_public_check_rejects_false_arithmetic(text):
    result = check_public(ITEM, text)
    assert not result.passed
    assert result.problems


def test_huge_powers_are_skipped_instead_of_computed():
    assert check_public(ITEM, "9^9^9^9 = 5").passed


CODE = Item(id="c", source="t", domain="code", prompt="p", public_tests=("assert add(1, 2) == 3",))
ADD = "Here it is:\n```python\ndef add(a, b):\n    return a {} b\n```\nDone."


@pytest.mark.parametrize(
    ("response", "code"),
    [
        ("```python\ndef f():\n    pass\n```", "def f():\n    pass\n"),
        ("```python\ndef f():\n    pass\n```\nUse it:\n```python\nprint(f())\n```", "def f():\n    pass\n"),
        ("```py\ndef f(): return 1\n```\nBetter:\n```\ndef f(): return 2\n```", "def f(): return 2\n"),
        ("def f():\n    pass\n", "def f():\n    pass\n"),
        ("```python\ndef f():\n    pa", "def f():\n    pa"),
        ("I cannot do this.", ""),
    ],
)
def test_code_is_taken_from_the_response(response, code):
    assert extract_code(response) == code


def test_public_check_runs_the_public_tests_and_returns_the_error():
    assert check_public(CODE, ADD.format("+")).passed
    failed = check_public(CODE, ADD.format("-"))
    assert not failed.passed
    assert failed.problems == CODE.public_tests
    assert "AssertionError" in failed.feedback and CODE.public_tests[0] in failed.feedback


def test_a_response_without_code_fails_the_public_check():
    assert "No Python code" in check_public(CODE, "Sorry.").feedback


def test_hidden_score_needs_every_test():
    key = Key(solution="", tests=("assert add(1, 2) == 3", "assert add(2, 2) == 5"))
    assert not score_hidden(CODE, key, ADD.format("+"))
    assert score_hidden(CODE, Key(solution="", tests=key.tests[:1]), ADD.format("+"))
    with pytest.raises(ValueError, match="no hidden tests"):
        score_hidden(CODE, Key(solution=""), ADD.format("+"))


def test_math_feedback_lists_the_false_equations():
    assert "2 + 2 = 5" in check_public(ITEM, "So 2 + 2 = 5").feedback
    assert check_public(ITEM, "So 2 + 2 = 4").feedback == ""
