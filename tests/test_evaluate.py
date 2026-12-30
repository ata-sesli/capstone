import json

import pytest

from capstone import evaluate
from capstone.data import Example, Item, Key
from capstone.evaluate import Task, multistep_tasks, run_arm, summarize
from capstone.multistep import sample
from capstone.runtime import Generation
from capstone.validate import check_reference, empty_version

GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
SHOWN_ONLY = "```python\ndef add(a, b):\n    return 3\n```"  # passes the public test, fails the hidden ones
BAD = "```python\ndef add(a, b):\n    return a - b\n```"
TESTS = ("assert add(1, 2) == 3", "assert add(5, 5) == 10")


def task(number):
    item = Item(f"i{number}", "t", "code", f"Question {number}: write add.", public_tests=TESTS[:1])
    return Task.single(Example(item, Key("", tests=TESTS)))


class Fake:
    """Answers by question number and records the batch sizes."""

    def __init__(self, answers):
        self.answers, self.batches = answers, []

    def generate(self, prompts, sample=False):
        self.batches.append(len(prompts))
        found = []
        for (message,) in prompts:
            number = int(message["content"].split("Question ")[1].split(":")[0])
            retry = "Previous attempt" in message["content"]
            found.append(Generation(self.answers[number][retry], tokens_in=10, tokens_out=5, seconds=0.5))
        return found


ANSWERS = [(GOOD, GOOD), (SHOWN_ONLY, GOOD), (BAD, GOOD), (BAD, BAD)]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_every_item_gets_one_row_with_its_hidden_score(tmp_path):
    out, model = tmp_path / "b6.jsonl", Fake(ANSWERS)
    run_arm("B6", [task(i) for i in range(4)], {"runtime": model}, out, {"seed": 0}, batch=3)
    found = {row["id"]: row for row in rows(out)}
    assert {k: v["correct"] for k, v in found.items()} == {"i0": True, "i1": False, "i2": True, "i3": False}
    assert [t["correct"] for t in found["i2"]["steps"][0]["trials"]] == [False, True]
    assert len(found["i3"]["steps"][0]["trials"]) == 3
    assert found["i0"]["settings"] == {"seed": 0}
    call = found["i0"]["steps"][0]["trials"][0]["calls"][0]
    assert call == {"role": "runtime", "tokens_in": 10, "tokens_out": 5, "finished": True, "seconds": 0.5}
    assert max(model.batches) == 3


def test_a_second_run_only_does_what_is_missing(tmp_path):
    out = tmp_path / "b6.jsonl"
    run_arm("B6", [task(0)], {"runtime": Fake(ANSWERS)}, out, {"seed": 0}, batch=2)
    with out.open("a") as file:
        file.write('{"id": "i1", "corr')  # the session died in the middle of a row
    model = Fake(ANSWERS)
    run_arm("B6", [task(0), task(1)], {"runtime": model}, out, {"seed": 0}, batch=2)
    assert [r["id"] for r in rows(out)] == ["i0", "i1"] and model.batches == [1]
    with pytest.raises(ValueError, match="other settings"):
        run_arm("B6", [task(0)], {"runtime": model}, out, {"seed": 1}, batch=2)


def test_the_summary_shows_the_result_after_each_attempt(tmp_path):
    out = tmp_path / "b6.jsonl"
    run_arm("B6", [task(i) for i in range(4)], {"runtime": Fake(ANSWERS)}, out, {}, batch=4)
    summary = summarize(rows(out))
    assert summary["items"] == 4 and summary["accuracy"] == 0.5
    assert summary["accuracy_after_attempt"] == [0.25, 0.5, 0.5]
    assert summary["tokens_per_item"] == {"runtime": {"in": 17.5, "out": 8.75}}
    assert summary["cut_off"] == 0


@pytest.mark.parametrize("arm", ["B0", "B1", "B2", "B6"])
def test_every_arm_writes_results_for_code_and_math(tmp_path, arm):
    math = Task.single(Example(Item("m", "t", "math", "Question 1: what is 1 + 1?"), Key("", answer="2")))
    out, model = tmp_path / "x.jsonl", Fake([(GOOD, GOOD), (r"\boxed{2}", r"\boxed{2}")])
    run_arm(arm, [task(0), math], {"general": model, "runtime": model}, out, {}, batch=2)
    assert {r["id"]: r["correct"] for r in rows(out)} == {"i0": True, "m": True}


def test_all_steps_of_a_multi_step_task_must_be_right(tmp_path):
    (chosen,) = [t for t in sample() if t.template == "prices"][:1]
    keyed = Task.multi_step(chosen, rule_visible=True)

    class Reference:
        calls = 0

        def generate(self, prompts, sample=False):
            code = chosen.steps[self.calls].key.solution
            self.calls += 1
            return [Generation(f"```python\n{code}\n```")]

    run_arm("B6", [keyed], {"runtime": Reference()}, tmp_path / "x.jsonl", {}, batch=1)
    (row,) = rows(tmp_path / "x.jsonl")
    assert row["correct"] and len(row["steps"]) == len(chosen.steps)


def test_the_rule_is_hidden_from_the_runtime_only():
    shown, hidden = (multistep_tasks(1, "test", rule_visible=v)[0].work for v in (True, False))
    assert shown.general == hidden.general and "Rule:" in hidden.general
    assert "Rule:" in shown.runtime[0] and "Rule:" not in hidden.runtime[0]


def test_unusable_items_and_tests_are_left_out():
    items = [task(i).example for i in range(3)]
    kept = evaluate.apply_reference_check(items, {"excluded": ["i0"], "bad_public_tests": {"i1": [TESTS[0]]}})
    assert [e.item.id for e in kept] == ["i1", "i2"]
    assert kept[0].item.public_tests == () and kept[1].item.public_tests == TESTS[:1]


def test_reference_check_finds_bad_references_and_bad_examples():
    good = "def add(a, b):\n    return a + b\n"
    item = Item("x", "t", "code", "p", public_tests=("assert add(1, 1) == 3",))
    fine = check_reference(Example(item, Key(good, tests=TESTS)))
    assert fine["hidden_ok"] and fine["bad_public_tests"] == ["assert add(1, 1) == 3"] and fine["wrong_rejected"]
    assert not check_reference(Example(item, Key("def add(a, b):\n    return 0\n", tests=TESTS)))["hidden_ok"]
    weak = Example(Item("y", "t", "code", "p"), Key("def f():\n    return None\n", tests=("assert f() is None",)))
    assert not check_reference(weak)["wrong_rejected"]


def test_the_wrong_version_keeps_the_functions_but_not_their_work():
    source = "import math\n\nclass A:\n    def f(self):\n        return 1\n\ndef g(x):\n    return x\n"
    wrong = empty_version(source)
    assert "import math" in wrong and "def g(x):" in wrong and "return x" not in wrong and "return 1" not in wrong


def test_multi_step_tasks_come_from_the_requested_split():
    report = {"excluded": [], "bad_public_tests": {}}
    for split in ("validation", "test"):
        tasks = evaluate.load_tasks("multistep-hidden-rule", split, report, seed=0, limit=10)
        assert len(tasks) == 10 and all(f"/{split}" in t.work.id for t in tasks)


@pytest.mark.parametrize(
    ("domain", "decision", "revealed"),
    [
        ("math", "Take the fee first, then add the interest.", False),
        ("math", "Start from 2,000 and take 40.", False),  # both numbers are in the question
        ("math", "That gives 2,000 + 100 - 40 = **2,060**.", True),
        ("math", "The balance is $2{,}060$.", True),
        ("math", "Do not confuse it with 12060 or 2060.5.", False),
        ("code", "Use `sum` and skip negative prices.", False),
        ("code", "Write this:\n```python\nreturn a + b\n```", True),
        ("code", "Start with `def add(a, b):` and return the sum.", True),
    ],
)
def test_instructions_that_hold_the_solution_are_found(domain, decision, revealed):
    assert evaluate.reveals_solution(domain, decision, "2060", "Balance 2000, fee 40.") is revealed


def test_the_summary_counts_instructions_that_hold_the_solution(tmp_path):
    out = tmp_path / "b1.jsonl"
    models = {"general": Fake([(GOOD, GOOD), ("Add them.", "Add them.")]), "runtime": Fake([(GOOD, GOOD)] * 2)}
    run_arm("B1", [task(0), task(1)], models, out, {}, batch=2)
    assert summarize(rows(out))["instructions_with_solution"] == 0.5
    run_arm("B6", [task(0)], models, tmp_path / "b6.jsonl", {}, batch=1)
    assert "instructions_with_solution" not in summarize(rows(tmp_path / "b6.jsonl"))
