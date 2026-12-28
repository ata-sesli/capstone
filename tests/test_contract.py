import dataclasses

import pytest
import torch

from capstone import controller
from capstone.contract import FEEDBACK_LIMIT, Artifact, Attempt, CodeEvent, Entity, Runtime
from capstone.memory import SlotMemory


class EchoRuntime:
    """The smallest runtime: writes the task back and proposes nothing."""

    domain = "code"

    def execute(self, task, C, previous):
        return Artifact("code", task if previous is None else previous.artifact.text + "\n# retry")

    def encode(self, event):
        return torch.zeros(4)

    def propose(self, u, memory, C):
        return memory.propose([])


def test_a_minimal_runtime_satisfies_the_protocol():
    runtime = EchoRuntime()
    assert isinstance(runtime, Runtime)
    first = runtime.execute("def f(): pass", torch.zeros(8, 4), previous=None)
    second = runtime.execute("def f(): pass", torch.zeros(8, 4), previous=Attempt(first, "AssertionError"))
    assert second.text.endswith("# retry")
    memory = SlotMemory("code", dim=4)
    before = memory.values.clone()
    runtime.propose(runtime.encode(CodeEvent("", ())), memory, torch.zeros(8, 4))
    assert torch.equal(memory.values, before)


def test_an_object_missing_a_method_is_not_a_runtime():
    class NoPropose:
        domain = "code"

        def execute(self, task, C, previous): ...

        def encode(self, event): ...

    assert not isinstance(NoPropose(), Runtime)


def test_attempts_are_immutable_and_feedback_is_trimmed():
    attempt = Attempt(Artifact("code", "x = 1"), "E" * (FEEDBACK_LIMIT + 500))
    assert len(attempt.feedback) == FEEDBACK_LIMIT
    with pytest.raises(dataclasses.FrozenInstanceError):
        attempt.feedback = ""
    assert Attempt(Artifact("code", "x"), "short").feedback == "short"


def test_trimmed_feedback_keeps_the_error_at_the_end():
    error = "RecursionError: maximum recursion depth exceeded"
    trace = "Traceback (most recent call last):\n" + "    return f(n - 1)\n" * 200 + error
    feedback = Attempt(Artifact("code", "x"), trace).feedback
    assert len(feedback) == FEEDBACK_LIMIT
    assert feedback.startswith("...") and feedback.endswith(error)


def test_controller_uses_the_shared_event_types():
    assert controller.CodeEvent is CodeEvent
    assert controller.Entity is Entity
