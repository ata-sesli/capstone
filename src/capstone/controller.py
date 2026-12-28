"""Rule layer of the controller: which slots an event may affect, in which order (ablation A4).

Code uses a call graph built with `ast`; mathematics uses the dependencies between derivation steps. Both return
candidate entities in priority order. The learned layer (task 7) re-ranks the same candidates; A4 takes the first k_s.
"""

import ast
from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from torch import Tensor

from capstone.contract import CodeEvent, Entity, MathEvent, Step
from capstone.memory import LAYOUTS, Proposal, SlotMemory

__all__ = [
    "CodeEvent",
    "Entity",
    "MathEvent",
    "Step",
    "code_candidates",
    "code_graph",
    "math_candidates",
    "rule_proposal",
    "select",
]


# ---------------------------------------------------------------- code


@dataclass
class CodeGraph:
    functions: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)
    calls: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))  # caller -> callees
    owner: dict[str, str] = field(default_factory=dict)  # method -> class


def _called_names(node: ast.AST) -> set[str]:
    """Names of called functions, including methods (`self.f()` counts as `f`)."""
    names = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                names.add(call.func.id)
            elif isinstance(call.func, ast.Attribute):
                names.add(call.func.attr)
    return names


def code_graph(source: str) -> CodeGraph:
    """Raises SyntaxError if the source does not parse.

    Names are not qualified: two functions or methods with the same name count as one symbol. Calling a class
    (creating an instance) counts as a call to it.
    """
    tree = ast.parse(source)
    graph = CodeGraph()
    definitions = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            graph.classes.add(node.name)
            for item in node.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    graph.owner[item.name] = node.name
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            graph.functions.add(node.name)
            definitions.append(node)
    for node in definitions:
        callees = (_called_names(node) & (graph.functions | graph.classes)) - {node.name}
        if callees:
            graph.calls[node.name] |= callees
    return graph


def _distances(start: Iterable[str], edges: dict[str, set[str]]) -> dict[str, int]:
    """Breadth-first distance from `start` along `edges`."""
    distance = {name: 0 for name in start}
    queue = deque(distance)
    while queue:
        name = queue.popleft()
        for nxt in sorted(edges.get(name, ())):
            if nxt not in distance:
                distance[nxt] = distance[name] + 1
                queue.append(nxt)
    return distance


# Lower comes first. [Choice] Changed code, then what failed, then the ripple effects, then the summary slot.
CHANGED, FAILED, RISK, CALLER, CALL, TEST, MODULE = range(7)


def code_candidates(event: CodeEvent) -> list[Entity]:
    """Everything the change may affect: the changed symbols, their callers (transitively), the call edges into
    them, the tests that reach them, a risk if anything failed, and the module summary."""
    ranked: dict[Entity, tuple[int, int]] = {}

    def add(entity: Entity, rank: int, distance: int = 0) -> None:
        ranked[entity] = min(ranked.get(entity, (rank, distance)), (rank, distance))

    try:
        graph = code_graph(event.source)
    except SyntaxError:
        graph = None
    if graph is None:
        for name in event.changed:
            add(Entity("symbol", name), CHANGED)
        add(Entity("risk", "risk"), RISK)
        add(Entity("module", "module"), MODULE)
        return _ordered(ranked)

    callers: dict[str, set[str]] = defaultdict(set)  # callee -> callers
    for caller, callees in graph.calls.items():
        for callee in callees:
            callers[callee].add(caller)
    affected = _distances(event.changed, callers)

    for name, distance in affected.items():
        if name in graph.classes:
            add(Entity("type", name), CHANGED if distance == 0 else CALLER, distance)
        else:
            add(Entity("symbol", name), CHANGED if distance == 0 else CALLER, distance)
        if name in graph.owner:
            add(Entity("type", graph.owner[name]), CALLER, distance + 1)
    for callee in affected:
        for caller in sorted(callers.get(callee, ())):
            add(Entity("call", f"{caller}->{callee}"), CALL, affected[callee])

    failed = set(event.failed)
    for test in event.tests:
        try:
            reached = _called_names(ast.parse(test)) & set(affected)
        except SyntaxError:
            reached = set()
        if test in failed:
            add(Entity("test", test), FAILED, min((affected[n] for n in reached), default=0))
        elif reached:
            add(Entity("test", test), TEST, min(affected[n] for n in reached))
    if failed or event.error:
        add(Entity("risk", "risk"), RISK)
    add(Entity("module", "module"), MODULE)
    return _ordered(ranked)


# ---------------------------------------------------------------- mathematics


def math_candidates(event: MathEvent) -> list[Entity]:
    """The changed steps, every step that depends on them (transitively), and the dependency summary slot."""
    kinds = {step.id: step.kind for step in event.steps}
    dependents: dict[str, set[str]] = defaultdict(set)
    for step in event.steps:
        for used in step.uses:
            dependents[used].add(step.id)
    known = [step_id for step_id in event.changed if step_id in kinds]  # ids from R may be wrong; ignore them
    affected = _distances(known, dependents)
    failed = set(event.failed)
    ranked: dict[Entity, tuple[int, int]] = {}
    for step_id, distance in affected.items():
        rank = CHANGED if distance == 0 else FAILED if step_id in failed else CALLER
        ranked[Entity(kinds[step_id], step_id)] = (rank, distance)
    for step_id in failed - set(affected):
        if step_id in kinds:
            ranked[Entity(kinds[step_id], step_id)] = (FAILED, 0)
    if any(dependents.get(step_id) for step_id in known):
        ranked[Entity("dependency", "dependencies")] = (CALL, 0)
    return _ordered(ranked)


# ---------------------------------------------------------------- selection


def _ordered(ranked: dict[Entity, tuple[int, int]]) -> list[Entity]:
    """A priority queue in list form: rank, then distance, then type and name so that the order is fixed."""
    return sorted(ranked, key=lambda e: (*ranked[e], e.kind, e.name))


def select(candidates: list[Entity], k_s: int, capacity: dict[str, int] | None = None) -> list[Entity]:
    """The first k_s candidates. With `capacity` (slots per type), a candidate whose type is already full is skipped,
    so the result always fits into the memory."""
    if capacity is None:
        return candidates[:k_s]
    chosen, used = [], defaultdict(int)
    for entity in candidates:
        if len(chosen) == k_s:
            break
        if used[entity.kind] < capacity.get(entity.kind, 0):
            chosen.append(entity)
            used[entity.kind] += 1
    return chosen


def rule_proposal(memory: SlotMemory, candidates: list[Entity], content: Callable[[Entity], Tensor]) -> Proposal:
    """A4 writer: set the first k_s candidate slots to `content(entity)`. The delta is the difference, so a slot that
    already holds that content gets a zero delta. A new entity's row is cleared first, so its delta is the content."""
    entries = []
    for entity in select(candidates, memory.k_s, LAYOUTS[memory.domain]):
        target = content(entity)
        row = memory.slot_of(entity.kind, entity.name)
        entries.append((entity.kind, entity.name, target if row is None else target - memory.values[row]))
    return memory.propose(entries)
