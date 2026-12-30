"""The copying practice and the training loop of P↓. No language model runs here: the loop gets a stand-in."""

import random

import pytest
import torch
from torch import nn

from capstone import train

WORDS = ["Play", "after", "business", "index"]


def test_copy_lists_mix_words_and_numbers_and_repeat_with_the_seed():
    lists = [train.copy_list(z, WORDS) for z in [random.Random(0)] for _ in range(500)]
    items = [item for row in lists for item in row]
    numbers = [item for item in items if isinstance(item, int)]
    assert {len(row) for row in lists} == {1, 2, 3, 4}
    assert {item for item in items if isinstance(item, str)} == set(WORDS)
    assert 0.4 < len(numbers) / len(items) < 0.6
    assert min(numbers) >= 1 and max(numbers) <= 500
    assert {len(str(n)) for n in numbers} == {1, 2, 3}
    assert train.copy_list(random.Random(3), WORDS) == train.copy_list(random.Random(3), WORDS)


def test_a_copy_list_can_be_written_and_read_back():
    assert train.write_list(["Play", 72, "after"]) == '"Play", 72, "after"'
    assert train.read_list('"Play", 72, "after"') == ["Play", "72", "after"]
    assert train.read_list("nothing here") == []


def test_only_the_general_mind_sees_the_list():
    general, runtime, answer = train.copy_task(["Play", 72])
    assert '"Play", 72' in general[0]["content"]
    assert "Play" not in runtime[0]["content"] and "72" not in runtime[0]["content"]
    assert answer == '"Play", 72'


class Characters:
    """A tokenizer with one token per character, except for the words in `single`."""

    def __init__(self, vocabulary=(), single=()):
        self.vocabulary, self.single = list(vocabulary), set(single)

    def __len__(self):
        return len(self.vocabulary)

    def batch_decode(self, rows):
        return [self.vocabulary[row[0]] for row in rows]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, reasoning_effort):
        assert reasoning_effort == "low" and add_generation_prompt and not tokenize
        return messages[0]["content"] + "<ifm|think_faster>\n"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        if text[1:] in self.single:
            return {"input_ids": [0] if text[0] == " " else [0, 0]}
        return {"input_ids": [ord(c) for c in text]}


def test_practice_words_are_one_token_in_both_models_and_never_held_out():
    vocabulary = [" Play", " after", " Main", " ab", " x1y", "index", " split"]
    runtime = Characters(vocabulary, single={"Play", "after", "Main", "ab", "x1y", "index", "split"})
    general = Characters(single={"Play", "after", "Main", "ab", "x1y", "index"})
    # Out: "Main" is held out in lower case, "ab" is short, "x1y" has a digit, "index" never follows a space,
    # and "split" is several tokens for G.
    assert train.copy_words(runtime, general, held_out={"main"}) == ["Play", "after"]


def test_the_target_skips_the_reasoning_and_ends_the_turn():
    ids, start = train.target_tokens(Characters(), [{"role": "user", "content": "Go"}], "42")
    text = "".join(map(chr, ids))
    assert text[:start] == "Go<ifm|think_faster>\n"
    assert text[start:] == "</ifm|think_faster>\n42<|ifm|im_end|>"


class OneNumber(nn.Module):
    """Stands in for the bridge: a single number to learn."""

    def __init__(self):
        super().__init__()
        self.x = nn.Parameter(torch.zeros(()))


class Recorder:
    """Stands in for the frozen models: remembers what each step trained on."""

    def __init__(self):
        self.batches = []

    def examples(self, tasks):
        return [f"copy {i}" for i, _ in enumerate(tasks)]

    def loss(self, bridge, examples):
        if torch.is_grad_enabled():
            self.batches.append(examples)
        return (bridge.x - 1) ** 2


@pytest.fixture
def quiet():
    return {"seed": 0, "report": lambda line: None}


def test_copying_practice_trains_on_fresh_lists_only(quiet):
    models, bridge = Recorder(), OneNumber()
    train.practise_copying(models, bridge, WORDS, ["held out"], steps=60, **quiet)
    assert [len(batch) for batch in models.batches] == [train.COPY_BATCH] * 60
    assert 0 < float(bridge.x.detach()) < 1
    assert not bridge.training


def test_rule_training_keeps_copying_every_fourth_step(quiet):
    models, rules = Recorder(), [f"rule {i}" for i in range(40)]
    train.learn_rules(models, OneNumber(), WORDS, rules, ["held out"], steps=8, **quiet)
    kinds = [batch[0].split()[0] for batch in models.batches]
    assert kinds == ["rule", "copy", "rule", "rule", "rule", "rule", "copy", "rule", "rule", "rule"]
    assert all(len(batch) == train.RULE_BATCH for batch in models.batches)


def test_progress_reports_the_held_out_loss():
    lines = []
    train.practise_copying(Recorder(), OneNumber(), WORDS, ["held out"], steps=500, seed=0, report=lines.append)
    assert len(lines) == 2
    assert "step 250" in lines[0] and "held out" in lines[0]
