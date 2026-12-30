"""The propose-check-retry loop with a text channel (Algorithm 1 without the trained parts).

A system is written as a generator: it yields the model calls it needs and receives the answers. The evaluator can
then run many tasks side by side and put their calls into one batch. Nothing here knows the reference answers.
"""

import ast
from collections.abc import Generator
from dataclasses import dataclass

import torch

from capstone.contract import Artifact, Attempt, CodeEvent, Entity, Event, MathEvent
from capstone.contract import Step as Derivation
from capstone.controller import code_candidates, code_graph, math_candidates, rule_proposal
from capstone.data import Item
from capstone.memory import SlotMemory
from capstone.multistep import MultiStepTask, general_view, runtime_view
from capstone.runtime import Generation, Request
from capstone.verify import check_public, extract_code, final_answer

ATTEMPTS = 3  # R in the plan


@dataclass(frozen=True)
class Work:
    """One task as the systems see it. A benchmark question is a task with one step."""

    id: str
    domain: str
    general: str  # what G reads
    runtime: tuple[str, ...]  # what R reads, one text per step
    items: tuple[Item, ...]  # what the public check needs, one per step
    titles: tuple[str, ...]  # the instruction of each step; empty for a benchmark question
    start: str = ""  # the code module before the first step

    @classmethod
    def single(cls, item: Item) -> "Work":
        return cls(item.id, item.domain, item.prompt, (item.prompt,), (item,), ("",))

    @classmethod
    def multi_step(cls, task: MultiStepTask, rule_visible: bool) -> "Work":
        items, tests = [], ()
        for i, step in enumerate(task.steps):
            tests += step.public_tests  # an edit must not break earlier steps
            items.append(Item(f"{task.id}/{i}", "multistep", task.domain, "", public_tests=tests))
        return cls(
            id=task.id,
            domain=task.domain,
            general=general_view(task),
            runtime=tuple(runtime_view(task, i, rule_visible) for i in range(len(task.steps))),
            items=tuple(items),
            titles=tuple(step.instruction for step in task.steps),
            start=task.start if task.domain == "code" else "",
        )


@dataclass(frozen=True)
class Trial:
    answer: str
    passed: bool  # by the public check
    feedback: str
    decision: str = ""  # G's instruction, if G only decides
    calls: tuple[tuple[str, Generation], ...] = ()


@dataclass(frozen=True)
class StepResult:
    trials: tuple[Trial, ...]
    submitted: int  # which trial counts as the answer

    @property
    def answer(self) -> str:
        return self.trials[self.submitted].answer

    @property
    def accepted(self) -> bool:
        return self.trials[self.submitted].passed


Program = Generator[list[Request], list[Generation], list[StepResult]]


# ---------------------------------------------------------------- memory


class TextMemory:
    """The slot memory of task 3 with a line of text per slot instead of a trained vector (rule controller, A4)."""

    def __init__(self, domain: str):
        self.slots = SlotMemory(domain, dim=1)
        self.lines: dict[tuple[str, str], str] = {}

    def write(self, event: Event, lines: dict[Entity, str]) -> None:
        """Call this only for an accepted attempt."""
        candidates = code_candidates(event) if isinstance(event, CodeEvent) else math_candidates(event)
        candidates = [entity for entity in candidates if entity in lines]
        proposal = rule_proposal(self.slots, candidates, lambda _: torch.zeros(1))
        self.slots.apply(proposal, accepted=True)
        for row, name in zip(proposal.rows, proposal.names, strict=True):
            kind = self.slots.types[row]
            self.lines[kind, name] = lines[Entity(kind, name)]

    def render(self) -> str:
        stored = zip(self.slots.types, self.slots.names, strict=True)
        return "\n".join(f"- {self.lines[kind, name]}" for kind, name in stored if name is not None)


def _code_event(before: str, after: str, item: Item) -> tuple[CodeEvent, dict[Entity, str]]:
    def definitions(source: str) -> dict[str, ast.AST]:
        kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        try:
            tree = ast.parse(source)
        except (SyntaxError, ValueError):
            return {}  # an earlier step may have submitted broken code
        return {node.name: node for node in ast.walk(tree) if isinstance(node, kinds)}

    old = {name: ast.dump(node) for name, node in definitions(before).items()}
    new, graph = definitions(after), code_graph(after)
    changed = tuple(name for name, node in new.items() if old.get(name) != ast.dump(node))
    lines = {Entity("module", "module"): f"module defines {', '.join(new) or 'nothing'}"}
    for name, node in new.items():
        if isinstance(node, ast.ClassDef):
            lines[Entity("type", name)] = f"type {name}"
        else:
            lines[Entity("symbol", name)] = f"symbol {name}({ast.unparse(node.args)})"
    for caller, callees in graph.calls.items():
        lines |= {Entity("call", f"{caller}->{callee}"): f"call {caller} uses {callee}" for callee in callees}
    lines |= {Entity("test", test): f"test passed: {test}" for test in item.public_tests}
    return CodeEvent(after, changed, tests=item.public_tests), lines


# ---------------------------------------------------------------- one task in progress


class State:
    """What the finished steps of one task left behind, and the prompts built from it."""

    def __init__(self, work: Work, memory: TextMemory | None = None):
        self.work, self.memory = work, memory
        self.step = 0
        self.module = work.start
        self.results: list[str] = []

    @property
    def item(self) -> Item:
        return self.work.items[self.step]

    def finish(self, result: StepResult) -> None:
        """Later steps continue from the submitted answer, right or wrong. Memory only takes accepted ones."""
        title = self.work.titles[self.step]
        if self.work.domain == "code":
            before, self.module = self.module, extract_code(result.answer) or self.module
            if result.accepted and self.memory:
                self.memory.write(*_code_event(before, self.module, self.item))
        else:
            line = f"{title} Result: {final_answer(result.answer) or 'none'}".strip()
            self.results.append(line)
            if result.accepted and self.memory:
                name = str(self.step)
                done = tuple(Derivation(str(i), "derivation") for i in range(self.step + 1))
                self.memory.write(MathEvent(done, changed=(name,)), {Entity("derivation", name): line})
        self.step += 1

    def _tests(self) -> str:
        return _section("Tests the code must pass", "\n".join(self.item.public_tests))

    def writing(self, role: str, decision: str = "", previous: Attempt | None = None, sample: bool = False) -> Request:
        """Ask for the code or the derivation of the current step."""
        work, code = self.work, self.work.domain == "code"
        title = work.titles[self.step]
        text = [work.runtime[self.step]]
        if role == "general":
            text = [work.general, _section("Current step", title)]
        if self.module != work.start:
            text.append(_section("Current module, after the steps so far", _fence(self.module)))
        text += [
            _section("Results so far", "\n".join(self.results)),
            self._tests(),
            _section("Instructions from the lead", decision),
            _previous(previous),
        ]
        if code and work.start:
            text.append(
                "Write the whole module after this step, with the parts that stay the same, in one ```python block."
            )
        elif code:
            text.append("Write the complete Python code, with everything it needs, in one ```python block.")
        else:
            text.append(r"Solve it step by step and end with the final answer in \boxed{}.")
        return Request(role, _user(text), sample)

    def deciding(self, previous: Attempt | None = None) -> Request:
        """Ask G for instructions. G reads the memory, not the module."""
        if self.work.domain == "code":
            product, limit = "code", "Do not write any code, not even one line"
        else:
            product, limit = "solution", "Do not calculate anything and do not state any result"
        text = [
            self.work.general,
            _section("Current step", self.work.titles[self.step]),
            _section("Memory of the accepted steps", self.memory.render() if self.memory else ""),
            self._tests(),
            _previous(previous),
            (
                f"You are the lead. A small model writes the {product}. Tell it in a few short sentences how to do "
                "this step: the approach, the rules it must follow and the mistakes to avoid"
                f"{', including what to correct now' if previous else ''}. State each rule with its exact values. "
                f"{limit}: the small model must do that itself."
            ),
        ]
        return Request("general", _user(text))


def _section(title: str, body: str) -> str:
    return f"{title}:\n{body}" if body else ""


def _fence(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def _previous(attempt: Attempt | None) -> str:
    if attempt is None:
        return ""
    answer = _section("Previous attempt, which was rejected", attempt.artifact.text or "(empty)")
    return f"{answer}\n\n{_section('Why it was rejected', attempt.feedback)}"


def _user(parts: list[str]) -> list[dict[str, str]]:
    return [{"role": "user", "content": "\n\n".join(filter(None, parts))}]


# ---------------------------------------------------------------- the loop


def judge(item: Item, calls: list[tuple[str, Generation]], decision: str = "") -> Trial:
    """Run the public check on the last answer. A math answer must also state a result."""
    generation = calls[-1][1]
    check = check_public(item, generation.text)
    problems = [] if generation.finished else ["The answer was cut off because it was too long."]
    if item.domain == "math" and final_answer(generation.text) is None:
        problems.append(r"There is no final answer in \boxed{}.")
        passed = False
    else:
        passed = check.passed
    feedback = "" if passed else "\n".join(filter(None, [*problems, check.feedback]))
    return Trial(generation.text, passed, feedback, decision, tuple(calls))


def solve(
    work: Work, writer: str, decides: bool = False, memory: TextMemory | None = None, attempts: int = ATTEMPTS
) -> Program:
    """Try each step until the public check passes, at most `attempts` times, and submit the latest attempt.

    `writer` is the model that writes the answer. With `decides`, G first sends it instructions in plain text.
    """
    state, results = State(work, memory), []
    while state.step < len(work.items):
        trials, previous = [], None
        for _ in range(attempts):
            calls, decision = [], ""
            if decides:
                (generation,) = yield [state.deciding(previous)]
                calls.append(("general", generation))
                decision = generation.text
            (generation,) = yield [state.writing(writer, decision, previous)]
            calls.append((writer, generation))
            trials.append(judge(state.item, calls, decision))
            if trials[-1].passed:
                break
            previous = Attempt(Artifact(work.domain, trials[-1].answer), trials[-1].feedback)
        results.append(StepResult(tuple(trials), len(trials) - 1))
        state.finish(results[-1])
    return results
