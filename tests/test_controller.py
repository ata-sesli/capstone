import torch

from capstone.controller import (
    CodeEvent,
    Entity,
    MathEvent,
    Step,
    code_candidates,
    code_graph,
    math_candidates,
    rule_proposal,
    select,
)
from capstone.memory import SlotMemory

SOURCE = """
class Order:
    def total(self):
        return price(self.items)


def price(items):
    return sum(tax(i) for i in items)


def tax(item):
    return item * 1.2


def unrelated():
    return 0
"""
TESTS = ("assert tax(10) == 12", "assert price([1]) == 1.2", "assert unrelated() == 0")


def kinds(entities):
    return [e.kind for e in entities]


def names(entities):
    return {e.name for e in entities}


def test_graph_finds_functions_classes_and_calls():
    graph = code_graph(SOURCE)
    assert graph.functions == {"total", "price", "tax", "unrelated"}
    assert graph.classes == {"Order"}
    assert graph.calls["price"] == {"tax"}
    assert graph.calls["total"] == {"price"}  # a method counts by its own name
    assert graph.owner["total"] == "Order"


def test_a_change_reaches_the_function_its_callers_and_their_tests():
    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS))
    assert {"tax", "price", "total"} <= names(found)
    assert {"assert tax(10) == 12", "assert price([1]) == 1.2"} <= names(found)
    assert "price->tax" in names(found)
    assert "unrelated" not in names(found)
    assert "assert unrelated() == 0" not in names(found)
    assert Entity("type", "Order") in found  # owns an affected method
    assert found[-1] == Entity("module", "module")


def test_the_changed_symbol_comes_first_and_callers_by_distance():
    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS))
    symbols = [e.name for e in found if e.kind == "symbol"]
    assert symbols == ["tax", "price", "total"]
    assert found[0] == Entity("symbol", "tax")


def test_failures_add_a_risk_and_come_before_passing_tests():
    passing = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS))
    assert "risk" not in kinds(passing)
    failing = code_candidates(
        CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS, failed=("assert price([1]) == 1.2",))
    )
    assert "risk" in kinds(failing)
    order = [e.name for e in failing]
    assert order.index("assert price([1]) == 1.2") < order.index("assert tax(10) == 12")
    assert order.index("assert price([1]) == 1.2") < order.index("price")


def test_an_error_alone_also_adds_a_risk():
    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS, error="TypeError: bad"))
    assert "risk" in kinds(found)


def test_code_that_does_not_parse_still_gives_the_changed_names_and_a_risk():
    found = code_candidates(CodeEvent(source="def f(:\n", changed=("f",), tests=("assert f() == 1",)))
    assert Entity("symbol", "f") in found
    assert "risk" in kinds(found)


def test_the_same_event_always_gives_the_same_order():
    event = CodeEvent(source=SOURCE, changed=("tax", "price"), tests=TESTS)
    assert code_candidates(event) == code_candidates(event)


def test_candidates_use_only_code_slot_types():
    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS, failed=TESTS[:1]))
    assert set(kinds(found)) <= {"module", "symbol", "call", "type", "test", "risk"}


DERIVATION = (
    Step("a1", "assumption"),
    Step("d1", "definition"),
    Step("s1", "derivation", uses=("a1", "d1")),
    Step("s2", "derivation", uses=("s1",)),
    Step("g1", "subgoal", uses=("s2",)),
    Step("i1", "identity"),
)


def test_math_reaches_the_step_and_everything_that_depends_on_it():
    found = math_candidates(MathEvent(steps=DERIVATION, changed=("s1",)))
    assert [e.name for e in found if e.kind != "dependency"] == ["s1", "s2", "g1"]
    assert "a1" not in names(found) and "i1" not in names(found)
    assert Entity("dependency", "dependencies") in found


def test_a_failed_math_step_comes_before_untouched_dependents():
    found = math_candidates(MathEvent(steps=DERIVATION, changed=("a1",), failed=("g1",)))
    order = [e.name for e in found]
    assert order[0] == "a1"
    assert order.index("g1") < order.index("s1")


def test_a_step_without_dependents_needs_no_dependency_slot():
    found = math_candidates(MathEvent(steps=DERIVATION, changed=("i1",)))
    assert found == [Entity("identity", "i1")]


def test_select_keeps_the_first_k_s():
    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS))
    assert len(found) > 3  # otherwise the learned layer would have nothing to choose
    assert select(found, 3) == found[:3]


def test_rule_proposal_writes_the_content_into_at_most_k_s_slots():
    memory = SlotMemory("code", dim=4, k_s=3)

    def content(entity):
        return torch.full((4,), float(len(entity.name)))

    found = code_candidates(CodeEvent(source=SOURCE, changed=("tax",), tests=TESTS))
    before = memory.values.clone()
    proposal = rule_proposal(memory, found, content)
    memory.apply(proposal, accepted=True)
    changed = [i for i in range(len(memory.types)) if not torch.equal(before[i], memory.values[i])]
    assert len(changed) <= 3
    for entity in select(found, 3):
        assert torch.equal(memory.values[memory.slot_of(entity.kind, entity.name)], content(entity))

    # Writing the same content again is a zero delta: the slot stays where it is.
    again = rule_proposal(memory, found, content)
    assert all(torch.equal(d, torch.zeros(4)) for d in again.deltas)


# Issue #5


def test_rule_proposal_fits_each_type_into_its_own_slots():
    source = "class A:\n    pass\n\n\nclass B:\n    pass\n"
    found = code_candidates(CodeEvent(source=source, changed=("A", "B")))
    memory = SlotMemory("code", dim=4, k_s=3)
    proposal = rule_proposal(memory, found, lambda entity: torch.ones(4))
    assert [memory.types[r] for r in proposal.rows].count("type") == 1  # "type" has one slot
    assert Entity("module", "module") in [Entity(memory.types[r], n) for r, n in zip(proposal.rows, proposal.names)]

    steps = (Step("a", "assumption"), Step("b", "assumption"), Step("c", "assumption"), Step("d", "definition"))
    found = math_candidates(MathEvent(steps=steps, changed=("a", "b", "c", "d")))
    memory = SlotMemory("math", dim=4, k_s=3)
    proposal = rule_proposal(memory, found, lambda entity: torch.ones(4))
    kinds_written = [memory.types[r] for r in proposal.rows]
    assert kinds_written.count("assumption") == 2 and "definition" in kinds_written


def test_select_with_capacity_skips_what_does_not_fit_and_keeps_the_order():
    found = [Entity("type", "A"), Entity("type", "B"), Entity("symbol", "f"), Entity("module", "module")]
    assert select(found, 3, capacity={"type": 1, "symbol": 4, "module": 1}) == [found[0], found[2], found[3]]


def test_unknown_math_step_ids_are_ignored():
    assert math_candidates(MathEvent(steps=DERIVATION, changed=("zzz",))) == []
    found = math_candidates(MathEvent(steps=DERIVATION, changed=("i1", "zzz"), failed=("yyy",)))
    assert found == [Entity("identity", "i1")]


def test_code_that_creates_a_changed_class_is_affected():
    source = "class Order:\n    pass\n\n\ndef make():\n    return Order()\n"
    found = code_candidates(CodeEvent(source=source, changed=("Order",), tests=("assert make() is not None",)))
    assert Entity("symbol", "make") in found
    assert Entity("call", "make->Order") in found
    assert Entity("test", "assert make() is not None") in found


def test_rule_proposal_keeps_a_stored_entity_that_a_new_one_could_replace():
    memory = SlotMemory("math", dim=4)
    for name in "bc":  # fills both assumption slots; "b" is the oldest
        memory.apply(memory.propose([("assumption", name, torch.ones(4))]), accepted=True)
    steps = tuple(Step(name, "assumption") for name in "abc")
    found = math_candidates(MathEvent(steps=steps, changed=("a", "b")))
    memory.apply(rule_proposal(memory, found, lambda entity: torch.full((4,), 2.0)), accepted=True)
    assert memory.slot_of("assumption", "a") is not None
    assert torch.equal(memory.values[memory.slot_of("assumption", "b")], torch.full((4,), 2.0))
