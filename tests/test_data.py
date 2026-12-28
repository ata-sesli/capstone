import ast

import pytest

from capstone.data import Example, Item, Key, docstring_tests, drop_near_duplicates, load_benchmarks


def example(id: str, prompt: str) -> Example:
    return Example(Item(id=id, source="t", domain="math", prompt=prompt), Key(solution=""))


@pytest.fixture(scope="session")
def benchmarks():
    return load_benchmarks()


def test_drops_items_that_only_change_a_number_and_keeps_different_questions():
    test = [example("test", "8 people attend a party and everyone shakes hands. How many handshakes take place?")]
    same = example("a", "10 people attend a party and everyone shakes hands. How many handshakes take place?")
    other = example("b", "How many ways can 8 people sit around a round table at a party?")
    assert drop_near_duplicates([same, other], test) == [other]


def test_shared_drawing_code_does_not_make_two_questions_duplicates():
    drawing = "[asy] size(150); draw((0,0)--(1,0)--(1,1)--cycle); label(A, (0,0), SW); dot((0,1)); [/asy]"
    train = [example("a", f"Find the area of the triangle. {drawing}")]
    test = [example("b", f"What is the length of the longest side? {drawing}")]
    assert drop_near_duplicates(train, test) == train


def test_official_test_sets_are_complete(benchmarks):
    counts: dict[str, int] = {}
    for e in benchmarks["test"]:
        counts[e.item.source] = counts.get(e.item.source, 0) + 1
    assert counts == {"humaneval": 164, "mbpp": 500, "gsm8k": 1319, "math": 5000}


def test_validation_holds_out_a_tenth_of_math_training_data(benchmarks):
    size = {
        (split, source): sum(e.item.source == source for e in benchmarks[split])
        for split in ("train", "validation")
        for source in ("gsm8k", "math", "mbpp", "humaneval")
    }
    # Near-duplicate removal takes a few items, so the sizes may only fall slightly.
    for source, official in {"gsm8k": 7473, "math": 7500}.items():
        assert 0.95 * official <= size["train", source] + size["validation", source] <= official
        assert 0.09 <= size["validation", source] / official <= 0.10
    assert 340 <= size["train", "mbpp"] <= 374
    assert 80 <= size["validation", "mbpp"] <= 90
    assert size["train", "humaneval"] == size["validation", "humaneval"] == 0


def test_no_held_out_question_is_near_the_training_data(benchmarks):
    train, validation, test = (benchmarks[s] for s in ("train", "validation", "test"))
    assert drop_near_duplicates(train, validation + test) == train
    assert drop_near_duplicates(validation, test) == validation


def test_split_is_the_same_every_time(benchmarks):
    again = load_benchmarks()
    assert {s: [e.item.id for e in v] for s, v in again.items()} == {
        s: [e.item.id for e in v] for s, v in benchmarks.items()
    }


def test_ids_are_unique_and_every_item_can_be_scored(benchmarks):
    everything = [e for split in benchmarks.values() for e in split]
    assert len({e.item.id for e in everything}) == len(everything)
    for e in everything:
        assert e.item.prompt.strip()
        assert e.key.answer if e.item.domain == "math" else e.key.tests


def test_mbpp_shows_only_its_first_assert(benchmarks):
    for e in benchmarks["test"]:
        if e.item.source == "mbpp":
            assert e.item.public_tests == e.key.tests[:1]
            assert all(t not in e.item.prompt for t in e.key.tests[1:] if t != e.key.tests[0])


@pytest.mark.parametrize(
    ("docstring", "tests"),
    [
        (
            ">>> f([1, 2], 3)\n    False\n    >>> f('a', 1)  # note\n    'b'",
            ("assert f([1, 2], 3) == False", "assert f('a', 1) == 'b'"),
        ),
        (">>> round(f(1), 2) # f(x) = 1\n    -0.5", ("assert round(f(1), 2) == -0.5",)),
        ('f((1, 2), (2, 3)) ==> "NO"', ("assert f((1, 2), (2, 3)) == 'NO'",)),
        ('f(15)   # returns "db1111db"', ("assert f(15) == 'db1111db'",)),
        ("For f([3, 1]) == [1, 3].", ("assert f([3, 1]) == [1, 3]",)),
        ("f(5) ➞ 25", ("assert f(5) == 25",)),
        ("f(x) = 3 for every x. f(grid) -> 6", ()),
        ("Return the sum. There are no examples.", ()),
    ],
)
def test_public_tests_come_from_the_docstring(docstring, tests):
    prompt = f'def f(a, b=0) -> bool:\n    """ Do it.\n    {docstring}\n    """\n'
    assert docstring_tests(prompt, "f") == tests


def test_humaneval_can_be_run_from_the_item_and_key(benchmarks):
    items = [e for e in benchmarks["test"] if e.item.source == "humaneval"]
    for e in items:
        assert e.item.prelude == e.item.prompt
        assert e.key.solution.startswith(e.item.prompt)
        assert e.key.tests[0].endswith(f"check({e.item.entry_point})")
        for code in (e.key.solution, *e.key.tests, *e.item.public_tests):
            ast.parse(code)  # parsed, never run
    assert sum(bool(e.item.public_tests) for e in items) > 100
