"""Trains the word bridge P↓ alone, with G and R frozen: first copying, then rules (plan, task 7).

The copying practice teaches the bridge to pass on exact words and numbers before it learns any task. Settings are
those of the Colab runs in results/bridge-words-a100.json. Runs on Colab only.
"""

import random
import re
import statistics
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.rnn import pad_sequence

from capstone.bridge import WordBridge, prepend
from capstone.runtime import END_OF_MESSAGE, Message

COPY_STEPS, COPY_BATCH = 4000, 32
RULE_STEPS, RULE_BATCH = 6000, 16
COPY_EVERY = 4  # one rule step in four also copies, so that copying is not forgotten
LEARNING_RATE = 1e-3
REPORT_EVERY = 250

Task = tuple[list[Message], list[Message], str]  # what G reads, what R reads, what R must write


# ---------------------------------------------------------------- the copying practice


def copy_words(runtime_tokenizer, general_tokenizer, held_out: Collection[str]) -> list[str]:
    """Words that are one token in both models. `held_out` are the lower-case words of the validation and test tasks."""

    def single(tokenizer, word: str) -> bool:
        plain = tokenizer(" " + word, add_special_tokens=False)["input_ids"]
        quoted = tokenizer('"' + word, add_special_tokens=False)["input_ids"]
        return len(plain) == 1 and len(quoted) == 2

    vocabulary = runtime_tokenizer.batch_decode([[i] for i in range(len(runtime_tokenizer))])
    return [
        word
        for word in sorted({token.strip() for token in vocabulary if token.startswith(" ")})
        if word.isascii() and word.isalpha() and 3 <= len(word) <= 12 and word.lower() not in held_out
        if single(runtime_tokenizer, word) and single(general_tokenizer, word)
    ]


def copy_number(rng: random.Random) -> int:
    """From 1 to 500, with one, two and three digits equally often."""
    return rng.choice((rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 500)))


def copy_list(rng: random.Random, words: Sequence[str]) -> list[str | int]:
    """One to four items, each a word or a number with equal chance."""
    return [copy_number(rng) if rng.random() < 0.5 else rng.choice(words) for _ in range(rng.randint(1, 4))]


def write_list(items: Sequence[str | int]) -> str:
    return ", ".join(str(item) if isinstance(item, int) else f'"{item}"' for item in items)


def read_list(text: str) -> list[str]:
    """The words and numbers that R wrote, in order."""
    return [word or number for word, number in re.findall(r'"([^"]*)"|(\d+)', text)]


def copy_task(items: Sequence[str | int]) -> Task:
    """Only G sees the items, so R can write them only from C."""
    general = "Pass on these words and numbers exactly: " + write_list(items)
    runtime = "Write the words and numbers you were given, in the same order. Put words in double quotes."
    return [{"role": "user", "content": general}], [{"role": "user", "content": runtime}], write_list(items)


# ---------------------------------------------------------------- the frozen models


@dataclass(frozen=True)
class Example:
    states: Tensor  # [T, d_G], G's last layer
    general_ids: Tensor  # [T], the tokens G read
    ids: Tensor  # [n], R's prompt and the answer it must write
    start: int  # where the answer starts in `ids`


def _prompt(tokenizer, messages: list[Message]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low")


def _tokens(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def target_tokens(tokenizer, messages: list[Message], answer: str) -> tuple[list[int], int]:
    """R's prompt followed by the answer, and where the answer starts. The answer skips R's reasoning."""
    prompt = _prompt(tokenizer, messages)
    think = re.search(r"<(ifm\|think\w*)>\s*$", prompt)[1]
    before = _tokens(tokenizer, prompt)
    return before + _tokens(tokenizer, f"</{think}>\n{answer}{END_OF_MESSAGE}"), len(before)


class FrozenPair:
    """G and R, each as the tokenizer and model that `models.load` returns. Both must already be frozen."""

    def __init__(self, general: tuple, runtime: tuple):
        self.general_tokenizer, self.general = general
        self.runtime_tokenizer, self.runtime = runtime
        self.device = self.runtime.get_input_embeddings().weight.device

    @torch.no_grad()
    def examples(self, tasks: Sequence[Task], batch: int = 32) -> list[Example]:
        """G reads every task once. The results are kept in normal memory, in the order of `tasks`."""
        rows = [torch.tensor(_tokens(self.general_tokenizer, _prompt(self.general_tokenizer, g))) for g, _, _ in tasks]
        found: list[Example | None] = [None] * len(tasks)
        order = sorted(range(len(tasks)), key=lambda i: len(rows[i]))  # similar lengths together, for less padding
        for first in range(0, len(order), batch):
            chosen = order[first : first + batch]
            ids, mask = self._pad([rows[i] for i in chosen])
            read = self.general.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            for i, states in zip(chosen, read.to(torch.bfloat16).cpu(), strict=True):
                target, start = target_tokens(self.runtime_tokenizer, *tasks[i][1:])
                found[i] = Example(states[: len(rows[i])].clone(), rows[i], torch.tensor(target), start)
        return found

    def _pad(self, rows: list[Tensor]) -> tuple[Tensor, Tensor]:
        mask = pad_sequence([torch.ones(len(row), dtype=torch.long) for row in rows], batch_first=True)
        return pad_sequence(rows, batch_first=True).to(self.device), mask.to(self.device)

    def loss(self, bridge: WordBridge, examples: Sequence[Example]) -> Tensor:
        """Cross-entropy of the answers R must write. It reaches the bridge through the frozen R."""
        states, seen = self._pad([e.states for e in examples])
        general_ids, _ = self._pad([e.general_ids for e in examples])
        ids, mask = self._pad([e.ids for e in examples])
        starts = torch.tensor([[e.start] for e in examples], device=self.device)
        answer = mask.bool() & (torch.arange(ids.shape[1], device=self.device) >= starts)
        decision = bridge(states, self.general.get_input_embeddings()(general_ids), seen)
        embeds, full_mask = prepend(decision, self.runtime.get_input_embeddings()(ids), mask)
        hidden = self.runtime.model(inputs_embeds=embeds, attention_mask=full_mask, use_cache=False).last_hidden_state
        before = hidden[:, decision.shape[1] - 1 : -1]  # the state before each token predicts that token
        return F.cross_entropy(self.runtime.lm_head(before[answer]).float(), ids[answer])


# ---------------------------------------------------------------- training


def _copy_loss(models: FrozenPair, bridge: nn.Module, words: Sequence[str], rng: random.Random, batch: int) -> Tensor:
    return models.loss(bridge, models.examples([copy_task(copy_list(rng, words)) for _ in range(batch)]))


def _fit(
    models: FrozenPair,
    bridge: nn.Module,
    step_loss: Callable[[int], Tensor],
    held_out: Sequence[Example],
    steps: int,
    name: str,
    report: Callable[[str], None],
) -> None:
    optimizer = torch.optim.AdamW(bridge.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / 50) * (1 - s / steps))
    started, losses = time.perf_counter(), []
    bridge.train()
    for step in range(steps):
        loss = step_loss(step)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
        if (step + 1) % REPORT_EVERY == 0:
            with torch.no_grad():
                groups = [held_out[i : i + RULE_BATCH] for i in range(0, len(held_out), RULE_BATCH)]
                unseen = statistics.mean(models.loss(bridge, group).item() for group in groups)
            recent, seconds = statistics.mean(losses[-REPORT_EVERY:]), time.perf_counter() - started
            report(f"{name} step {step + 1}: training {recent:.4f}  held out {unseen:.4f}  {seconds:.0f} s")
    bridge.eval()


def _print(line: str) -> None:
    print(line, flush=True)


def practise_copying(
    models: FrozenPair,
    bridge: nn.Module,
    words: Sequence[str],
    held_out: Sequence[Example],
    seed: int,
    steps: int = COPY_STEPS,
    report: Callable[[str], None] = _print,
) -> None:
    """Phase 1: every step copies new random lists. To repeat a run, also seed torch before making the bridge."""
    rng = random.Random(seed)
    _fit(models, bridge, lambda _: _copy_loss(models, bridge, words, rng, COPY_BATCH), held_out, steps, "copy", report)


def learn_rules(
    models: FrozenPair,
    bridge: nn.Module,
    words: Sequence[str],
    rules: Sequence[Example],
    held_out: Sequence[Example],
    seed: int,
    steps: int = RULE_STEPS,
    report: Callable[[str], None] = _print,
) -> None:
    """Phase 2: tasks whose rule only G sees, with a small copying batch every COPY_EVERY steps."""
    rng = random.Random(seed)

    def step_loss(step: int) -> Tensor:
        loss = models.loss(bridge, rng.sample(rules, RULE_BATCH))
        return loss + _copy_loss(models, bridge, words, rng, RULE_BATCH) if step % COPY_EVERY == 0 else loss

    _fit(models, bridge, step_loss, held_out, steps, "rules", report)
