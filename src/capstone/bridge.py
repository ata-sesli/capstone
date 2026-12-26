"""The trained interface between G and a runtime (Eq. 5-8).

All parameters stay in 32-bit. Inputs are converted on entry, so the frozen models may use any precision.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from capstone.contract import Sizes


def _attend(q: Tensor, k: Tensor, v: Tensor, heads: int) -> Tensor:
    q, k, v = (x.unflatten(-1, (heads, -1)).transpose(1, 2) for x in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


class DownBridge(nn.Module):
    """P↓ (Eq. 5): one hidden state of G becomes m decision vectors. [B, d_G] -> [B, m, d_R]"""

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.inner = nn.Linear(sizes.general, sizes.width)
        self.outer = nn.Linear(sizes.width, sizes.decision * sizes.runtime)
        self.shape = (sizes.decision, sizes.runtime)

    def forward(self, h: Tensor) -> Tensor:
        return self.outer(F.gelu(self.inner(h.float()))).unflatten(-1, self.shape)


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
    """Everything that is shared by all runtimes and trained."""

    def __init__(self, sizes: Sizes):
        super().__init__()
        self.sizes = sizes
        self.down = DownBridge(sizes)
        self.up = UpBridge(sizes)
        self.reading = nn.ModuleList(ReadingBlock(sizes) for _ in range(sizes.reading_layers))
        self.accept = AcceptHead(sizes)


def prepend(decision: Tensor, embeds: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Put C in front of the runtime's input embeddings and extend its attention mask."""
    seen = mask.new_ones(decision.shape[:2])
    return torch.cat([decision.to(embeds.dtype), embeds], dim=1), torch.cat([seen, mask], dim=1)
