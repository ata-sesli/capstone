import copy
import random

import pytest
import torch

from capstone.contract import Sizes
from capstone.memory import LAYOUTS, SlotMemory

DIM = 8


def memory(domain="code", k_s=3):
    return SlotMemory(domain, dim=DIM, k_s=k_s)


def delta(seed):
    return torch.randn(DIM, generator=torch.Generator().manual_seed(seed))


def changed_rows(before, after):
    return [i for i in range(len(before)) if not torch.equal(before[i], after[i])]


def state(m):
    return m.values.clone(), list(m.names), list(m.last_used), m.step, len(m.log)


def same_state(a, b):
    return torch.equal(a[0], b[0]) and a[1:] == b[1:]


def test_layouts_match_the_plan():
    assert LAYOUTS["code"] == {"module": 1, "symbol": 6, "call": 3, "type": 1, "test": 4, "risk": 1}
    assert LAYOUTS["math"] == {
        "assumption": 2,
        "definition": 2,
        "identity": 2,
        "derivation": 6,
        "subgoal": 3,
        "dependency": 1,
    }
    for domain, counts in LAYOUTS.items():
        m = memory(domain)
        assert len(m.types) == sum(counts.values()) == Sizes().slots == 16
        assert m.values.shape == (16, DIM)
        assert all(m.types.count(kind) == n for kind, n in counts.items())


def test_slot_order_is_fixed_so_every_row_keeps_its_type():
    assert memory().types == memory().types
    assert memory().types[:2] == ("module", "symbol")


def test_the_same_entity_keeps_its_slot():
    m = memory()
    first = m.propose([("symbol", "f", delta(0))])
    m.apply(first, accepted=True)
    again = m.propose([("symbol", "f", delta(1))])
    assert again.rows == first.rows
    assert again.fresh == (False,)
    assert m.slot_of("symbol", "f") == first.rows[0]


def test_a_new_entity_takes_a_free_slot_of_its_type():
    m = memory()
    p = m.propose([("symbol", "f", delta(0)), ("test", "assert f(1) == 2", delta(1))])
    assert [m.types[r] for r in p.rows] == ["symbol", "test"]
    assert p.fresh == (True, True)


def test_an_accepted_update_changes_only_the_selected_rows():
    m = memory()
    m.apply(m.propose([("symbol", "g", delta(9))]), accepted=True)
    before = m.values.clone()
    p = m.propose([("symbol", "g", delta(0)), ("call", "g->f", delta(1)), ("risk", "risk", delta(2))])
    m.apply(p, accepted=True)
    assert changed_rows(before, m.values) == sorted(p.rows)
    for i in range(len(m.types)):
        if i not in p.rows:
            assert torch.equal(before[i], m.values[i])  # bit-identical
    assert torch.equal(m.values[p.rows[0]], before[p.rows[0]] + delta(0))


def test_more_than_k_s_rows_is_refused():
    m = memory(k_s=3)
    entries = [("symbol", name, delta(i)) for i, name in enumerate("abcd")]
    with pytest.raises(ValueError, match="k_s"):
        m.propose(entries)


def test_the_same_row_twice_is_refused():
    m = memory()
    with pytest.raises(ValueError, match="twice"):
        m.propose([("symbol", "f", delta(0)), ("symbol", "f", delta(1))])


def test_unknown_slot_type_and_bad_delta_are_refused():
    m = memory()
    with pytest.raises(ValueError, match="type"):
        m.propose([("assumption", "x > 0", delta(0))])  # a math type in the code memory
    with pytest.raises(ValueError, match="shape"):
        m.propose([("symbol", "f", torch.zeros(DIM + 1))])
    with pytest.raises(ValueError, match="finite"):
        m.propose([("symbol", "f", torch.full((DIM,), float("nan")))])


def test_a_rejected_proposal_changes_nothing():
    m = memory()
    m.apply(m.propose([("symbol", "f", delta(0))]), accepted=True)
    before = state(m)
    p = m.propose([("symbol", "f", delta(1)), ("symbol", "new", delta(2))])
    assert m.apply(p, accepted=False) is False
    assert same_state(before, state(m))


def test_proposing_alone_changes_nothing():
    m = memory()
    before = state(m)
    m.propose([("symbol", "f", delta(1))])
    assert same_state(before, state(m))


def test_a_stale_proposal_is_refused():
    m = memory()
    p = m.propose([("symbol", "f", delta(0))])
    m.apply(m.propose([("symbol", "g", delta(1))]), accepted=True)
    with pytest.raises(ValueError, match="stale"):
        m.apply(p, accepted=True)


def test_a_full_type_reuses_its_least_recently_used_slot():
    m = memory()
    for i, name in enumerate("abcdef"):  # fills the six symbol slots
        m.apply(m.propose([("symbol", name, delta(i))]), accepted=True)
    m.apply(m.propose([("symbol", "a", delta(10))]), accepted=True)  # "b" is now the oldest
    oldest = m.slot_of("symbol", "b")
    before = m.values.clone()
    p = m.propose([("symbol", "new", delta(20))])
    assert p.rows == (oldest,) and p.fresh == (True,)
    m.apply(p, accepted=True)
    assert changed_rows(before, m.values) == [oldest]  # counts as one changed row
    assert torch.equal(m.values[oldest], delta(20))  # the old entity's content is cleared
    assert m.slot_of("symbol", "b") is None
    assert m.slot_of("symbol", "new") == oldest


def test_two_new_entities_in_a_full_type_get_different_slots():
    m = memory()
    for i, name in enumerate("abcdef"):
        m.apply(m.propose([("symbol", name, delta(i))]), accepted=True)
    p = m.propose([("symbol", "x", delta(5)), ("symbol", "y", delta(6))])
    assert len(set(p.rows)) == 2


def test_a_new_entity_never_takes_the_slot_of_another_entity_in_the_proposal():
    m = memory()
    for i, name in enumerate("abcdef"):  # fills the six symbol slots; "a" is the oldest
        m.apply(m.propose([("symbol", name, delta(i))]), accepted=True)
    row_a, row_b = m.slot_of("symbol", "a"), m.slot_of("symbol", "b")
    p = m.propose([("symbol", "new", delta(5)), ("symbol", "a", delta(6))])
    assert p.rows == (row_b, row_a) and p.fresh == (True, False)


def test_replaying_the_log_rebuilds_the_memory_exactly():
    m = memory()
    rng = random.Random(0)
    names = {kind: [f"{kind}{i}" for i in range(8)] for kind in LAYOUTS["code"]}
    kinds = list(LAYOUTS["code"])
    for step in range(200):
        chosen = {}
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(kinds)
            chosen[(kind, rng.choice(names[kind]))] = delta(step * 10 + len(chosen))
        before = m.values.clone()
        try:
            p = m.propose([(kind, name, d) for (kind, name), d in chosen.items()])
        except ValueError:
            continue  # e.g. two new names competing for a type that has one slot
        accepted = rng.random() < 0.7
        m.apply(p, accepted=accepted)
        rows = changed_rows(before, m.values)
        assert len(rows) <= m.k_s
        assert set(rows) <= set(p.rows) if accepted else rows == []
    copy_ = SlotMemory.replay("code", dim=DIM, k_s=3, log=m.log)
    assert torch.equal(copy_.values, m.values)
    assert copy_.names == m.names and copy_.last_used == m.last_used and copy_.step == m.step


def test_the_log_is_not_affected_by_later_changes_to_a_delta():
    m = memory()
    d = delta(0)
    m.apply(m.propose([("symbol", "f", d)]), accepted=True)
    d.add_(100.0)
    assert torch.equal(SlotMemory.replay("code", dim=DIM, k_s=3, log=m.log).values, m.values)


def test_values_do_not_carry_gradients_into_the_log():
    m = memory()
    d = delta(0).requires_grad_()
    m.apply(m.propose([("symbol", "f", d * 2)]), accepted=True)
    assert not m.values.requires_grad
    assert all(not p.deltas.requires_grad for p in m.log)


def test_copies_are_independent():
    m = memory()
    m.apply(m.propose([("symbol", "f", delta(0))]), accepted=True)
    other = copy.deepcopy(m)
    other.apply(other.propose([("symbol", "f", delta(1))]), accepted=True)
    assert not torch.equal(other.values, m.values)
