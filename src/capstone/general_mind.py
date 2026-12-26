"""The frozen general mind G with reading blocks attached through forward hooks."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import Tensor, nn

from capstone.bridge import ReadingBlock


def freeze(model: nn.Module) -> nn.Module:
    return model.requires_grad_(False).eval()


def reading_positions(layers: int, blocks: int) -> list[int]:
    """Spread the blocks evenly, with layers left after the last one so that G can still use what it read."""
    return [round(layers * (i + 1) / (blocks + 1)) - 1 for i in range(blocks)]


class GeneralMind:
    """Wraps a causal language model. The model itself is never changed."""

    def __init__(self, model: nn.Module, reading: nn.ModuleList):
        self.model = freeze(model)
        self._summary: Tensor | None = None
        layers = model.model.layers
        self.positions = reading_positions(len(layers), len(reading))
        self._hooks = [
            layers[i].register_forward_hook(self._hook(block)) for i, block in zip(self.positions, reading, strict=True)
        ]

    def _hook(self, block: ReadingBlock):
        def read(_module: nn.Module, _args: tuple, h: Tensor) -> Tensor | None:
            return None if self._summary is None else block(h, self._summary)

        return read

    @contextmanager
    def reading(self, summary: Tensor | None) -> Iterator[None]:
        """Let G see Z inside this block. With gradient checkpointing, `backward` must also run inside it."""
        previous, self._summary = self._summary, summary
        try:
            yield
        finally:
            self._summary = previous

    def think(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Return h_t (last token) and the pooled state, both [B, d_G].

        Both come from after the final layer, so they depend on Z. That is what makes a retry's C differ.
        """
        states = self.model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        last = mask.shape[1] - 1 - mask.flip(1).argmax(1)
        weights = mask.unsqueeze(-1).to(torch.float32)
        mean = (states.float() * weights).sum(1) / weights.sum(1)
        return states[torch.arange(len(states), device=states.device), last], mean

    def detach(self) -> None:
        """Remove the hooks, giving back the original model."""
        for hook in self._hooks:
            hook.remove()
