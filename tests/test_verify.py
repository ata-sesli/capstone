import pytest

from capstone.data import Item, Key
from capstone.verify import check_public, final_answer, score_hidden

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
    assert score_hidden(Key(solution="", answer=reference), rf"\boxed{{{response}}}")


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
    assert not score_hidden(Key(solution="", answer=reference), rf"\boxed{{{response}}}")


def test_correct_number_without_a_final_answer_marker_does_not_score():
    assert not score_hidden(Key(solution="", answer="12"), "The result is 12.")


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


def test_code_items_are_refused_until_the_sandbox_exists():
    code = Item(id="c", source="t", domain="code", prompt="p")
    with pytest.raises(NotImplementedError):
        check_public(code, "")
    with pytest.raises(NotImplementedError):
        score_hidden(Key(solution="", tests=("assert True",)), "")
