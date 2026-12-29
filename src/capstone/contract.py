"""Sizes and data types that G and every runtime must agree on (plan, section 4)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from torch import Tensor

if TYPE_CHECKING:
    from capstone.memory import Proposal, SlotMemory


@dataclass(frozen=True)
class Sizes:
    general: int = 4096  # d_G, hidden size of G
    runtime: int = 1536  # d_R, hidden size of the runtime
    decision: int = 32  # m, vectors in C
    decision_length: float = 0.95  # length of each vector in C, the median length of R's word vectors
    summary: int = 16  # n, vectors in Z
    slots: int = 16  # K, rows in the slot memory
    width: int = 1024  # inner width of all bridges
    heads: int = 16
    reading_layers: int = 4


# ---------------------------------------------------------------- what a runtime produces


@dataclass(frozen=True)
class Artifact:
    """The code or derivation that R wrote."""

    domain: str  # "code" or "math"
    text: str


FEEDBACK_LIMIT = 2000  # [Choice] characters of public-check output shown to R on a retry


@dataclass(frozen=True)
class Attempt:
    """One attempt within the current step. Only the latest is passed on, and it is never stored in slot memory."""

    artifact: Artifact
    feedback: str  # output of check_public only, never of score_hidden; may be empty

    def __post_init__(self) -> None:
        if len(self.feedback) > FEEDBACK_LIMIT:
            # Keep the end: Python prints the actual error last.
            object.__setattr__(self, "feedback", "..." + self.feedback[-(FEEDBACK_LIMIT - 3) :])


# ---------------------------------------------------------------- events, read by the encoder and the rule layer


@dataclass(frozen=True, order=True)
class Entity:
    kind: str  # a slot type of the domain
    name: str


@dataclass(frozen=True)
class CodeEvent:
    source: str  # the whole module after the change
    changed: tuple[str, ...]  # functions or classes the attempt changed
    tests: tuple[str, ...] = ()  # public test statements, such as "assert f(1) == 2"
    failed: tuple[str, ...] = ()  # the tests among them that failed
    error: str = ""  # error text from the public check, if any


@dataclass(frozen=True)
class Step:
    id: str
    kind: str  # assumption, definition, identity, derivation or subgoal
    uses: tuple[str, ...] = ()  # ids of the steps it depends on


@dataclass(frozen=True)
class MathEvent:
    steps: tuple[Step, ...]  # the whole derivation so far
    changed: tuple[str, ...]  # ids of the steps the attempt added or changed
    failed: tuple[str, ...] = ()  # ids of steps whose public check failed


Event = CodeEvent | MathEvent


# ---------------------------------------------------------------- the interface every runtime satisfies


@runtime_checkable
class Runtime(Protocol):
    domain: str

    def execute(self, task: str, C: Tensor, previous: Attempt | None) -> Artifact:
        """Write code or a derivation for `task`, guided by C [m, d_R]. `previous` is None on the first attempt."""
        ...

    def encode(self, event: Event) -> Tensor:
        """u = E(event), [d_R]."""
        ...

    def propose(self, u: Tensor, memory: "SlotMemory", C: Tensor) -> "Proposal":
        """Choose at most k_s slots and their deltas. Must not change `memory`."""
        ...
