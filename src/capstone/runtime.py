"""Text generation with G or R. Until training starts (task 5), both are called with plain chat messages."""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

Message = dict[str, str]

MAX_NEW_TOKENS = 2048  # [Choice] reasoning and answer together
END_OF_MESSAGE = "<|ifm|im_end|>"  # ends a turn; the 0.9B model does not list it among its own stop tokens


@dataclass(frozen=True)
class Request:
    role: str  # "general" (G) or "runtime" (R)
    messages: list[Message]
    sample: bool = False  # draw a random answer instead of the most likely one


@dataclass(frozen=True)
class Generation:
    text: str  # the answer without the reasoning
    tokens_in: int = 0
    tokens_out: int = 0  # includes the reasoning
    finished: bool = True  # False if the token limit cut it off
    seconds: float = 0.0  # this answer's share of the time its batch took


def split_reasoning(text: str) -> tuple[str, bool]:
    """Return the text after the closing think tag, and whether there was one."""
    parts = re.split(r"</ifm\|think\w*>", text)
    return (parts[-1].strip(), True) if len(parts) > 1 else ("", False)


class ChatModel:
    def __init__(self, tokenizer, model: nn.Module, max_new_tokens: int = MAX_NEW_TOKENS, effort: str = "low"):
        self.tokenizer, self.model = tokenizer, model.eval()
        self.max_new_tokens, self.effort = max_new_tokens, effort
        self.stops = sorted({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(END_OF_MESSAGE)})

    def generate(self, prompts: Sequence[list[Message]], sample: bool = False) -> list[Generation]:
        """Answer all prompts in one batch. A batch that does not fit into GPU memory is split in half."""
        try:
            return self._batch(prompts, sample)
        except torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
        torch.cuda.empty_cache()  # outside `except`, so the failed batch is no longer referenced
        half = len(prompts) // 2
        return self.generate(prompts[:half], sample) + self.generate(prompts[half:], sample)

    @torch.no_grad()
    def _batch(self, prompts: Sequence[list[Message]], sample: bool) -> list[Generation]:
        started = time.perf_counter()
        ids = []
        for messages in prompts:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, reasoning_effort=self.effort
            )
            ids.append(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        width = max(map(len, ids))
        device = self.model.get_input_embeddings().weight.device
        choice = {"do_sample": True} if sample else {"do_sample": False, "temperature": None, "top_p": None}
        output = self.model.generate(
            input_ids=torch.tensor([[self.stops[0]] * (width - len(row)) + row for row in ids], device=device),
            attention_mask=torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids], device=device),
            max_new_tokens=self.max_new_tokens,
            eos_token_id=self.stops,
            pad_token_id=self.stops[0],
            **choice,
        )[:, width:].tolist()
        seconds = (time.perf_counter() - started) / len(prompts)
        return [self._generation(len(row), new, seconds) for row, new in zip(ids, output, strict=True)]

    def _generation(self, tokens_in: int, new: list[int], seconds: float) -> Generation:
        end = next((i for i, token in enumerate(new) if token in self.stops), None)
        text, closed = split_reasoning(self.tokenizer.decode(new[:end], skip_special_tokens=False))
        tokens_out = len(new) if end is None else end + 1
        return Generation(text, tokens_in, tokens_out, end is not None and closed, seconds)
