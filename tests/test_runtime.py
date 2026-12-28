import pytest
import torch

from capstone.models import GENERAL, RUNTIME, tiny
from capstone.runtime import ChatModel, split_reasoning


@pytest.mark.parametrize(
    ("text", "answer", "closed"),
    [
        ("hm</ifm|think_faster>\nThe answer.", "The answer.", True),
        ("a</ifm|think>b", "b", True),
        ("still thinking ```python\nx = 1\n```", "", False),
    ],
)
def test_reasoning_is_removed(text, answer, closed):
    assert split_reasoning(text) == (answer, closed)


class Letters:
    """A tokenizer with one token per character, small enough for the tiny models."""

    eos_token_id = 1
    unk_token_id = None

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, reasoning_effort):
        assert reasoning_effort == "low" and add_generation_prompt and not tokenize
        return "".join(m["content"] for m in messages)

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}

    def convert_tokens_to_ids(self, token):
        return {"<|ifm|im_end|>": 2}[token]

    def decode(self, ids, skip_special_tokens):
        return "</ifm|think_faster>" + " ".join(map(str, ids))


def ask(text):
    return [{"role": "user", "content": text}]


@pytest.mark.parametrize("name", [GENERAL, RUNTIME])
def test_a_batch_gives_the_same_answers_as_one_at_a_time(name):
    chat = ChatModel(Letters(), tiny(name, hidden=64, layers=4), max_new_tokens=12)
    prompts = [ask("a much longer question than the other one"), ask("short"), ask("middle size")]
    together = chat.generate(prompts)
    alone = [chat.generate([p])[0] for p in prompts]
    assert [g.text for g in together] == [g.text for g in alone]
    assert [g.tokens_in for g in together] == [41, 5, 11]


def test_generation_stops_at_the_end_of_the_message():
    chat = ChatModel(Letters(), tiny(RUNTIME, hidden=64, layers=2), max_new_tokens=8)
    assert chat.stops == [1, 2]
    first = int(chat.generate([ask("question")])[0].text.split()[0])
    chat.stops = [first]
    stopped = chat.generate([ask("question")])[0]
    assert stopped.tokens_out == 1 and stopped.text == "" and stopped.finished


def test_a_cut_off_answer_is_marked():
    chat = ChatModel(Letters(), tiny(RUNTIME, hidden=64, layers=2), max_new_tokens=3)
    assert not chat.generate([ask("question")])[0].finished


def test_a_batch_that_does_not_fit_is_split(monkeypatch):
    chat = ChatModel(Letters(), tiny(RUNTIME, hidden=64, layers=2), max_new_tokens=3)
    real, sizes = chat.model.generate, []

    def limited(input_ids, **kwargs):
        sizes.append(len(input_ids))
        if len(input_ids) > 1:
            raise torch.cuda.OutOfMemoryError
        return real(input_ids=input_ids, **kwargs)

    monkeypatch.setattr(chat.model, "generate", limited)
    assert len(chat.generate([ask("a"), ask("b"), ask("c")])) == 3
    assert sizes == [3, 1, 2, 1, 1]
