"""The trained interface between G and a runtime (Eq. 5-8).

All parameters stay in 32-bit. Inputs are converted on entry, so the frozen models may use any precision.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from capstone.contract import Sizes


def _attend(q: Tensor, k: Tensor, v: Tensor, heads: int, mask: Tensor | None = None) -> Tensor:
    """`mask` [B, T] is 0 for the rows of k and v that must not be read."""
    q, k, v = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    allowed = None if mask is None else mask[:, None, None].bool()
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed).transpose(1, 2).flatten(2)


class DownBridge(nn.Module):
    """P↓: each of the m decision vectors is a learned query that reads all of G's tokens.

    States of G [B, T, d_G] and mask [B, T] -> C [B, m, d_R]. This departs from Eq. 5, see issue #3.
    """

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.heads, self.length = sizes.heads, sizes.decision_length
        self.queries = nn.Parameter(torch.randn(sizes.decision, sizes.width))
        self.norm = nn.LayerNorm(sizes.general)
        self.key = nn.Linear(sizes.general, sizes.width, bias=False)
        self.value = nn.Linear(sizes.general, sizes.width, bias=False)
        self.out = nn.Linear(sizes.width, sizes.runtime, bias=False)

    def forward(self, states: Tensor, mask: Tensor) -> Tensor:
        states = self.norm(states.float())
        queries = self.queries.expand(len(states), -1, -1)
        read = _attend(queries, self.key(states), self.value(states), self.heads, mask)
        return F.normalize(self.out(read), dim=-1) * self.length


class WordBridge(DownBridge):
    """P↓ that also reads the input word vector of each of G's tokens.

    The last layer says what a token means in its context, the word vector says exactly which word it is. States and
    words of G [B, T, d_G] and mask [B, T] -> C [B, m, d_R]. The parameter names are those of the bridges trained on
    Colab (results/bridge-words-a100.json), so that their files load directly.
    """

    def __init__(self, sizes: Sizes):
        super().__init__(sizes)
        self.norm_k = nn.LayerNorm(sizes.general)
        self.key_k = nn.Linear(sizes.general, sizes.width, bias=False)
        self.value_k = nn.Linear(sizes.general, sizes.width, bias=False)

    def forward(self, states: Tensor, words: Tensor, mask: Tensor) -> Tensor:
        states, words = self.norm(states.float()), self.norm_k(words.float())
        queries = self.queries.expand(len(states), -1, -1)
        keys, values = self.key(states) + self.key_k(words), self.value(states) + self.value_k(words)
        return F.normalize(self.out(_attend(queries, keys, values, self.heads, mask)), dim=-1) * self.length


class LastTokenBridge(nn.Module):
    """P↓ as in Eq. 5, kept for comparison: all m vectors are made from G's last token.

    It has the same input norm and output length as DownBridge, so that only what is read differs.
    """

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.length = sizes.decision_length
        self.norm = nn.LayerNorm(sizes.general)
        self.inner = nn.Linear(sizes.general, sizes.width)
        self.outer = nn.Linear(sizes.width, sizes.decision * sizes.runtime)
        self.shape = (sizes.decision, sizes.runtime)

    def forward(self, states: Tensor, mask: Tensor) -> Tensor:
        h = self.norm(last_token(states, mask).float())
        return F.normalize(self.outer(F.gelu(self.inner(h))).unflatten(-1, self.shape), dim=-1) * self.length


def last_token(states: Tensor, mask: Tensor) -> Tensor:
    """The state of the last real token, whichever side the padding is on. [B, T, d] -> [B, d]"""
    last = mask.shape[1] - 1 - mask.flip(1).argmax(1)
    return states[torch.arange(len(states), device=states.device), last]


class UpBridge(nn.Module):
    """C↑ (Eq. 6): learned queries compress the memory and the event vector.

    M [B, K, d_R] and u [B, d_R] -> Z [B, n, d_G] and z_delta [B, d_G]. The last query makes z_delta.
    Each slot row gets its own learned mark, so G can tell which slot holds what (without it, shuffling the slots
    leaves Z unchanged). The queries start at scale 1 so that the summary vectors do not start out almost equal.
    """

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.heads = sizes.heads
        self.queries = nn.Parameter(torch.randn(sizes.summary + 1, sizes.width))
        self.slot_marks = nn.Parameter(torch.randn(sizes.slots, sizes.runtime) * 0.02)
        self.event_mark = nn.Parameter(torch.zeros(sizes.runtime))  # tells the event apart from a slot
        self.norm = nn.LayerNorm(sizes.runtime)
        self.key = nn.Linear(sizes.runtime, sizes.width, bias=False)
        self.value = nn.Linear(sizes.runtime, sizes.width, bias=False)
        self.out = nn.Linear(sizes.width, sizes.general, bias=False)

    def forward(self, memory: Tensor, event: Tensor) -> tuple[Tensor, Tensor]:
        slots = memory.float() + self.slot_marks
        rows = torch.cat([slots, (event.float() + self.event_mark).unsqueeze(1)], dim=1)
        rows = self.norm(rows)
        queries = self.queries.expand(len(rows), -1, -1)
        out = self.out(_attend(queries, self.key(rows), self.value(rows), self.heads))
        return out[:, :-1], out[:, -1]


class ReadingBlock(nn.Module):
    """Gated cross-attention (Eq. 7): h + tanh(alpha) * XAttn(h, Z). With alpha = 0, h is returned unchanged."""

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.heads = sizes.heads
        self.alpha = nn.Parameter(torch.zeros(()))
        self.norm_h = nn.LayerNorm(sizes.general)
        self.norm_z = nn.LayerNorm(sizes.general)
        self.query = nn.Linear(sizes.general, sizes.width, bias=False)
        self.key = nn.Linear(sizes.general, sizes.width, bias=False)
        self.value = nn.Linear(sizes.general, sizes.width, bias=False)
        self.out = nn.Linear(sizes.width, sizes.general, bias=False)

    def forward(self, h: Tensor, z: Tensor) -> Tensor:
        z = self.norm_z(z.float())
        read = self.out(_attend(self.query(self.norm_h(h.float())), self.key(z), self.value(z), self.heads))
        return h + (torch.tanh(self.alpha) * read).to(h.dtype)


class AcceptHead(nn.Module):
    """A (Eq. 8) without the final sigmoid. Pooled h [B, d_G] and z_delta [B, d_G] -> logit [B]"""

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.linear = nn.Linear(2 * sizes.general, 1)

    def forward(self, h_mean: Tensor, z_delta: Tensor) -> Tensor:
        return self.linear(torch.cat([h_mean.float(), z_delta.float()], dim=-1)).squeeze(-1)


class Bridges(nn.Module):
    """Everything that is shared by all runtimes and trained. `last_token_only` uses Eq. 5 for P↓."""

    def __init__(self, sizes: Sizes, last_token_only: bool = False):
        super().__init__()
        self.sizes = sizes
        self.down = LastTokenBridge(sizes) if last_token_only else DownBridge(sizes)
        self.up = UpBridge(sizes)
        self.reading = nn.ModuleList(ReadingBlock(sizes) for _ in range(sizes.reading_layers))
        self.accept = AcceptHead(sizes)


def prepend(decision: Tensor, embeds: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Put C in front of the runtime's input embeddings and extend its attention mask."""
    seen = mask.new_ones(decision.shape[:2])
    return torch.cat([decision.to(embeds.dtype), embeds], dim=1), torch.cat([seen, mask], dim=1)
