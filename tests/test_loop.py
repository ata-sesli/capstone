import dataclasses

import pytest

from capstone.baselines import ARMS, pipeline
from capstone.data import Item, Key
from capstone.loop import State, StepResult, TextMemory, Trial, Work, solve
from capstone.multistep import TEMPLATES, make_tasks
from capstone.runtime import Generation

ITEM = Item("i", "t", "code", "Write add(a, b).", public_tests=("assert add(1, 2) == 3",))
WORK = Work.single(ITEM)
GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD = "```python\ndef add(a, b):\n    return a - b\n```"


def play(program, answers):
    """Drive a program with fixed answers. Returns its result and every request it made."""
    answers, asked = iter(answers), []
    try:
        requests = next(program)
        while True:
            asked += requests
            requests = program.send([Generation(next(answers)) for _ in requests])
    except StopIteration as stop:
        return stop.value, asked


def text(request):
    return "\n".join(m["content"] for m in request.messages)


def test_a_rejected_attempt_is_retried_with_its_output_and_error():
    (step,), asked = play(solve(WORK, writer="runtime"), [BAD, GOOD])
    assert [t.passed for t in step.trials] == [False, True]
    assert step.accepted and step.answer == GOOD
    assert "return a - b" not in text(asked[0])
    assert "return a - b" in text(asked[1])
    assert "AssertionError" in text(asked[1]) and "returned -1" in text(asked[1])


def test_the_loop_stops_after_the_given_attempts_and_submits_the_latest():
    other = BAD.replace("a - b", "a * b")
    (step,), asked = play(solve(WORK, writer="runtime", attempts=3), [BAD, BAD, other])
    assert len(asked) == len(step.trials) == 3
    assert not step.accepted and step.answer == other


def test_an_answer_without_a_result_is_rejected():
    work = Work.single(Item("m", "t", "math", "What is 1 + 1?"))
    (step,), asked = play(solve(work, writer="runtime"), ["It is two.", r"\boxed{2}"])
    assert [t.passed for t in step.trials] == [False, True]
    assert "final answer" in step.trials[0].feedback and step.trials[0].feedback in text(asked[1])


def test_the_general_mind_decides_and_hears_what_went_wrong():
    (step,), asked = play(solve(WORK, writer="runtime", decides=True), ["Add them.", BAD, "Use plus.", GOOD])
    assert [r.role for r in asked] == ["general", "runtime", "general", "runtime"]
    assert "Add them." in text(asked[1])
    assert "return a - b" in text(asked[2]) and "AssertionError" in text(asked[2])
    assert "Use plus." in text(asked[3]) and "Add them." not in text(asked[3])
    assert [t.decision for t in step.trials] == ["Add them.", "Use plus."]


def test_the_general_mind_is_told_not_to_give_the_solution():
    math = Work.single(Item("m", "t", "math", "What is 1 + 1?"))
    assert "Do not calculate" in text(State(math).deciding())
    assert "Do not write any code" in text(State(WORK).deciding())


FIRST = "def one():\n    return 1\n"
SECOND = f"{FIRST}\n\ndef two():\n    return one() + 1\n"
STEPS = Work(
    id="w",
    domain="code",
    general="Rule: be brief.\nSteps: 1. one 2. two",
    runtime=("Add one().", "Add two()."),
    items=(
        Item("w/0", "t", "code", "", public_tests=("assert one() == 1",)),
        Item("w/1", "t", "code", "", public_tests=("assert one() == 1", "assert two() == 2")),
    ),
    titles=("Add one().", "Add two()."),
)


def fenced(code):
    return f"```python\n{code}```"


def test_the_next_step_continues_from_the_submitted_module_and_memory():
    memory = TextMemory("code")
    steps, asked = play(
        solve(STEPS, writer="runtime", decides=True, memory=memory), ["d1", fenced(FIRST), "d2", fenced(SECOND)]
    )
    assert all(s.accepted for s in steps)
    assert FIRST in text(asked[3])  # R continues from the module
    assert "symbol one" in text(asked[2])  # G reads the slots
    assert "symbol two" in memory.render()
    assert memory.slots.step == 2


def test_a_step_on_an_existing_module_asks_for_the_whole_module():
    _, asked = play(
        solve(dataclasses.replace(STEPS, start="x = 1\n"), writer="runtime"), [fenced(FIRST), fenced(SECOND)]
    )
    assert all("the whole module" in text(r) for r in asked)


def test_memory_stays_unchanged_when_no_attempt_is_accepted():
    memory = TextMemory("code")
    play(solve(STEPS, writer="runtime", memory=memory, attempts=2), [fenced("x = 1\n")] * 4)
    assert memory.slots.step == 0 and memory.slots.log == [] and memory.render() == ""


@pytest.mark.parametrize("template", TEMPLATES)
def test_memory_keeps_every_entry_of_a_generated_task(template):
    """Issue #8: a task must not push its own earlier entries out of memory."""
    task = make_tasks(template, 0)[0]
    work = Work.multi_step(task, rule_visible=True)
    memory = TextMemory(work.domain)
    state, stored = State(work, memory), set()
    for step in task.steps:
        answer = fenced(step.key.solution) if work.domain == "code" else rf"\boxed{{{step.key.answer}}}"
        state.finish(StepResult((Trial(answer, passed=True, feedback=""),), submitted=0))
        kept = {(kind, name) for kind, name in zip(memory.slots.types, memory.slots.names, strict=True) if name}
        assert stored <= kept
        stored = kept
    assert stored


def test_a_broken_module_does_not_stop_the_next_step():
    memory = TextMemory("code")
    broken, fixed = "```python\ndef one(:\n```", fenced(SECOND)
    steps, asked = play(solve(STEPS, writer="runtime", memory=memory, attempts=1), [broken, fixed])
    assert [s.accepted for s in steps] == [False, True]
    assert "def one(:" in text(asked[1]) and "symbol two" in memory.render()


def test_math_results_reach_the_next_step_and_the_memory():
    work = Work(
        id="m",
        domain="math",
        general="Find u and v.",
        runtime=("Find u.", "Find v."),
        items=(Item("m/0", "t", "math", ""), Item("m/1", "t", "math", "")),
        titles=("Find u.", "Find v."),
    )
    memory = TextMemory("math")
    _, asked = play(solve(work, writer="runtime", memory=memory), [r"\boxed{7}", r"\boxed{9}"])
    assert "Find u. Result: 7" in text(asked[1])
    assert "Find v. Result: 9" in memory.render()


def test_the_loop_cannot_reach_the_hidden_score(monkeypatch):
    def refuse(*_):
        raise AssertionError("the loop used the hidden score")

    monkeypatch.setattr("capstone.verify.score_hidden", refuse)
    play(solve(WORK, writer="runtime", decides=True), ["d", BAD, "d", BAD, "d", GOOD])
    play(pipeline(WORK), [BAD, BAD, GOOD])

    def types(cls, seen):
        for field in dataclasses.fields(cls):
            for part in getattr(field.type, "__args__", (field.type,)):
                if dataclasses.is_dataclass(part) and part not in seen:
                    seen.add(part)
                    types(part, seen)
        return seen

    assert Item in types(Work, set()) and Key not in types(Work, set())  # what the loop is given holds no keys


def test_the_pipeline_filters_and_then_takes_the_majority():
    same = "```python\ndef add(x, y):  # sum\n    return x + y\n```"
    rare = "```python\ndef add(a, b):\n    return b + a\n```"
    (step,), asked = play(pipeline(WORK, attempts=4), [BAD, rare, same, same.replace("  # sum", "")])
    assert len(asked) == 4 and all(r.sample and r.role == "general" for r in asked)
    assert step.submitted == 2 and step.accepted
    (step,), _ = play(pipeline(WORK, attempts=2), [BAD, BAD])
    assert not step.accepted and step.answer == BAD


@pytest.mark.parametrize(("arm", "roles"), [("B0", {"general"}), ("B1", {"general", "runtime"}), ("B6", {"runtime"})])
def test_each_arm_uses_its_own_models(arm, roles):
    _, asked = play(ARMS[arm](WORK, 3), [GOOD] * 6)
    assert {r.role for r in asked} == roles
