"""Typed slot memory with sparse, all-or-nothing updates and a change log (Eq. 3).

Each row has a fixed type and holds one named entity at a time. A proposal names the entities it wants to change;
the memory finds their rows, and nothing changes until the loop accepts the proposal.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor

# [Choice] Slot counts per type, from the plan (task 3). Each domain has K = 16 rows (issue #8).
# The text loop stores every math step as a derivation, so that type gets most of the extra rows.
LAYOUTS = {
    "code": {"module": 1, "symbol": 6, "call": 3, "type": 1, "test": 4, "risk": 1},
    "math": {"assumption": 2, "definition": 2, "identity": 2, "derivation": 6, "subgoal": 3, "dependency": 1},
}


@dataclass(frozen=True)
class Proposal:
    """A change to at most k_s rows. `fresh` rows are taken by a new entity and cleared before the delta is added."""

    rows: tuple[int, ...]
    names: tuple[str, ...]
    deltas: Tensor  # [len(rows), dim]
    fresh: tuple[bool, ...]
    step: int  # the memory step it was made for; it may only be applied at that step


class SlotMemory:
    def __init__(self, domain: str, dim: int, k_s: int = 3):
        self.domain, self.dim, self.k_s = domain, dim, k_s
        self.types: tuple[str, ...] = tuple(kind for kind, n in LAYOUTS[domain].items() for _ in range(n))
        self.values = torch.zeros(len(self.types), dim)
        self.names: list[str | None] = [None] * len(self.types)
        self.last_used: list[int] = [-1] * len(self.types)  # step of the last accepted write, -1 if never
        self.step = 0  # number of accepted proposals
        self.log: list[Proposal] = []

    def slot_of(self, kind: str, name: str) -> int | None:
        for row, (k, n) in enumerate(zip(self.types, self.names, strict=True)):
            if k == kind and n == name:
                return row
        return None

    def propose(self, entries: Iterable[tuple[str, str, Tensor]]) -> Proposal:
        """Find a row for each (type, name, delta). Changes nothing."""
        entries = list(entries)
        # Rows of entities already stored are reserved first, so that a new entity cannot take one of them.
        reserved = [row for kind, name, _ in entries if (row := self.slot_of(kind, name)) is not None]
        rows, names, deltas, fresh = [], [], [], []
        seen = set()
        for kind, name, change in entries:
            if (kind, name) in seen:
                raise ValueError(f"{kind} {name!r} appears twice in one proposal")
            seen.add((kind, name))
            if kind not in LAYOUTS[self.domain]:
                raise ValueError(f"slot type {kind!r} is not in the {self.domain} memory")
            if change.shape != (self.dim,):
                raise ValueError(f"delta for {kind} {name!r} has shape {tuple(change.shape)}, expected ({self.dim},)")
            if not torch.isfinite(change).all():
                raise ValueError(f"delta for {kind} {name!r} is not finite")
            row = self.slot_of(kind, name)
            if row is None:
                row = self._free_row(kind, taken=rows + reserved)
            rows.append(row)
            names.append(name)
            deltas.append(change.detach().to(self.values.dtype).clone())
            fresh.append(self.names[row] != name)
        if len(rows) > self.k_s:
            raise ValueError(f"{len(rows)} rows proposed, but at most k_s = {self.k_s} may change")
        stacked = torch.stack(deltas) if deltas else torch.zeros(0, self.dim)
        return Proposal(tuple(rows), tuple(names), stacked, tuple(fresh), self.step)

    def _free_row(self, kind: str, taken: list[int]) -> int:
        """An empty row of this type, or else the least recently used one. Rows in `taken` are skipped."""
        candidates = [r for r, k in enumerate(self.types) if k == kind and r not in taken]
        if not candidates:
            raise ValueError(f"no {kind} row left for this proposal")
        empty = [r for r in candidates if self.names[r] is None]
        if empty:
            return empty[0]
        return min(candidates, key=lambda r: (self.last_used[r], r))

    def apply(self, proposal: Proposal, accepted: bool) -> bool:
        """Eq. 3: write the proposal if `accepted` (a_t = 1), otherwise leave everything exactly as it was."""
        if not accepted:
            return False
        if proposal.step != self.step:
            raise ValueError(f"stale proposal: made at step {proposal.step}, memory is at step {self.step}")
        self._write(proposal)
        self.log.append(proposal)
        return True

    def _write(self, proposal: Proposal) -> None:
        for row, name, change, fresh in zip(
            proposal.rows, proposal.names, proposal.deltas, proposal.fresh, strict=True
        ):
            base = torch.zeros(self.dim) if fresh else self.values[row]
            self.values[row] = base + change
            self.names[row] = name
            self.last_used[row] = self.step
        self.step += 1

    @classmethod
    def replay(cls, domain: str, dim: int, k_s: int, log: Iterable[Proposal]) -> "SlotMemory":
        """Rebuild a memory from its log of accepted proposals."""
        memory = cls(domain, dim, k_s)
        for proposal in log:
            memory.apply(proposal, accepted=True)
        return memory
