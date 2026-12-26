"""Sizes that G and every runtime must agree on."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Sizes:
    general: int = 4096  # d_G, hidden size of G
    runtime: int = 1536  # d_R, hidden size of the runtime
    decision: int = 8  # m, vectors in C
    summary: int = 16  # n, vectors in Z
    slots: int = 12  # K, rows in the slot memory
    width: int = 1024  # inner width of all bridges
    heads: int = 16
    reading_layers: int = 4
