import pytest
import torch

from capstone.bridge import Bridges, WordBridge, last_token, prepend
from capstone.contract import Sizes
from capstone.general_mind import GeneralMind, reading_positions
from capstone.models import GENERAL, RUNTIME, tiny

SIZES = Sizes(general=64, runtime=32, width=32, heads=4)
IDS = torch.arange(1, 21).reshape(2, 10)
MASK = torch.ones_like(IDS)


@pytest.fixture
def bridges():
    torch.manual_seed(0)
    return Bridges(SIZES)


@pytest.fixture
def general(bridges):
    return GeneralMind(tiny(GENERAL, hidden=64, layers=8), bridges.reading)


def summary(bridges):
    torch.manual_seed(1)
    return bridges.up(torch.randn(2, SIZES.slots, SIZES.runtime), torch.randn(2, SIZES.runtime))


def open_gates(bridges, value=0.5):
    with torch.no_grad():
        for block in bridges.reading:
            block.alpha.fill_(value)


def test_shapes(bridges, general):
    z, z_delta = summary(bridges)
    assert z.shape == (2, SIZES.summary, SIZES.general)
    assert z_delta.shape == (2, SIZES.general)
    states, h_mean = general.think(IDS, MASK)
    assert states.shape == (2, 10, SIZES.general)
    for down in (bridges.down, Bridges(SIZES, last_token_only=True).down):
        assert down(states, MASK).shape == (2, SIZES.decision, SIZES.runtime)
    assert bridges.accept(h_mean, z_delta).shape == (2,)


@pytest.mark.parametrize(("last_token_only", "million"), [(False, 85), (True, 129)])
def test_real_size_stays_below_two_percent_of_the_general_mind(last_token_only, million):
    with torch.device("meta"):
        size = sum(p.numel() for p in Bridges(Sizes(), last_token_only).parameters())
    assert round(size / 1e6) == million
    assert size / 8_999_178_240 <= 0.02


def test_reading_layers_are_evenly_spaced_and_leave_layers_after_them():
    assert reading_positions(36, 4) == [6, 13, 21, 28]


def test_closed_gates_leave_the_output_bit_identical(bridges, general):
    z, _ = summary(bridges)
    before = general.model(IDS).logits
    with general.reading(z):
        assert torch.equal(general.model(IDS).logits, before)
    open_gates(bridges)
    with general.reading(z):
        assert not torch.equal(general.model(IDS).logits, before)
    assert torch.equal(general.model(IDS).logits, before)


def test_only_the_gates_learn_on_the_first_step_and_g_never_does(bridges, general):
    def backward():
        bridges.zero_grad()
        with general.reading(summary(bridges)[0]):
            general.model(IDS).logits.logsumexp(-1).sum().backward()

    backward()
    assert all(b.alpha.grad != 0 for b in bridges.reading)
    assert bridges.up.queries.grad.abs().sum() == 0
    open_gates(bridges)
    backward()
    assert bridges.up.queries.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in general.model.parameters())


@pytest.mark.parametrize("name", [GENERAL, RUNTIME])
@pytest.mark.parametrize("seed", range(3))
def test_plain_generation_agrees_with_and_without_cache(name, seed):
    model = tiny(name, hidden=64, layers=4, seed=seed).eval()
    options = {"attention_mask": MASK, "max_new_tokens": 12, "do_sample": False, "eos_token_id": None}
    cached = model.generate(IDS, use_cache=True, **options)
    assert torch.equal(cached, model.generate(IDS, use_cache=False, **options))


def test_generation_agrees_with_and_without_cache_while_reading(bridges, general):
    open_gates(bridges)
    options = {"attention_mask": MASK, "max_new_tokens": 12, "do_sample": False, "eos_token_id": None}
    with general.reading(summary(bridges)[0]):
        cached = general.model.generate(IDS, use_cache=True, **options)
        assert torch.equal(cached, general.model.generate(IDS, use_cache=False, **options))


def test_the_decision_depends_on_what_g_read(bridges, general):
    open_gates(bridges)
    first = bridges.down(general.think(IDS, MASK)[0], MASK)
    with general.reading(summary(bridges)[0]):
        assert not torch.allclose(bridges.down(general.think(IDS, MASK)[0], MASK), first)


def test_padding_does_not_change_the_decision(bridges, general):
    eq5 = Bridges(SIZES, last_token_only=True)
    alone, _ = general.think(IDS[:1], MASK[:1])
    padding = torch.zeros(1, 3, dtype=torch.long)
    for order in (1, -1):
        ids = torch.cat([IDS[:1], padding][::order], dim=1)
        mask = torch.cat([MASK[:1], padding][::order], dim=1)
        states, _ = general.think(ids, mask)
        assert torch.allclose(last_token(states, mask), alone[:, -1], atol=1e-4)
        for down in (bridges.down, eq5.down):
            assert torch.allclose(down(states, mask), down(alone, MASK[:1]), atol=1e-4)


def test_the_down_bridge_reads_every_token_and_eq_5_only_the_last():
    torch.manual_seed(4)
    states = torch.randn(1, 10, SIZES.general)
    changed = states.clone()
    changed[0, 2] += 1.0
    all_tokens, eq5 = Bridges(SIZES).down, Bridges(SIZES, last_token_only=True).down
    assert not torch.allclose(all_tokens(changed, MASK[:1]), all_tokens(states, MASK[:1]))
    assert torch.equal(eq5(changed, MASK[:1]), eq5(states, MASK[:1]))


def test_decision_vectors_are_as_long_as_word_vectors(bridges):
    lengths = bridges.down(100 * torch.randn(2, 10, SIZES.general), MASK).norm(dim=-1)
    assert torch.allclose(lengths, torch.full_like(lengths, SIZES.decision_length))


def test_gradient_reaches_the_down_bridge_through_the_frozen_runtime(bridges, general):
    runtime = tiny(RUNTIME, hidden=32, layers=2).requires_grad_(False)
    decision = bridges.down(general.think(IDS, MASK)[0], MASK)
    embeds, mask = prepend(decision, runtime.get_input_embeddings()(IDS), MASK)
    assert embeds.shape == (2, SIZES.decision + 10, SIZES.runtime) and mask.shape == embeds.shape[:2]
    runtime(inputs_embeds=embeds, attention_mask=mask).logits.logsumexp(-1).sum().backward()
    assert bridges.down.queries.grad.abs().sum() > 0
    assert all(p.grad is None for p in runtime.parameters())


def test_gradient_checkpointing_gives_the_same_gradients(bridges, general):
    open_gates(bridges)

    def gradient():
        bridges.zero_grad()
        with general.reading(summary(bridges)[0]):
            general.model(IDS, use_cache=False).logits.logsumexp(-1).sum().backward()
        return bridges.up.queries.grad.clone()

    plain = gradient()
    general.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    general.model.train()
    assert torch.allclose(gradient(), plain, rtol=1e-4, atol=1e-6)


def test_detaching_restores_the_original_model(bridges, general):
    open_gates(bridges)
    before = general.model(IDS).logits
    general.detach()
    with general.reading(summary(bridges)[0]):
        assert torch.equal(general.model(IDS).logits, before)


# Issue #2: these use only the bridges, so no model is downloaded.


def _relative(a, b):
    return float((a - b).norm() / b.norm())


def test_the_up_bridge_tells_the_slots_apart():
    up = Bridges(Sizes()).up
    torch.manual_seed(2)
    memory, event = torch.randn(1, 16, 1536), torch.randn(1, 1536)
    z, _ = up(memory, event)
    shuffled, _ = up(memory[:, torch.randperm(16)], event)
    assert _relative(shuffled, z) > 1e-3  # was about 3e-7, rounding only

    # In an empty memory, the same content in slot 0 or in slot 5 must give different summaries.
    empty = torch.zeros(1, 16, 1536)
    first, fifth = empty.clone(), empty.clone()
    first[0, 0], fifth[0, 5] = memory[0, 0], memory[0, 0]
    assert _relative(up(first, event)[0], up(fifth, event)[0]) > 1e-3


def test_the_summary_vectors_start_apart():
    up = Bridges(Sizes()).up
    torch.manual_seed(3)
    z, z_delta = up(torch.randn(1, 16, 1536), torch.randn(1, 1536))
    out = torch.nn.functional.normalize(torch.cat([z[0], z_delta]), dim=-1)
    similarity = out @ out.T
    mean = float((similarity.sum() - similarity.diag().sum()) / (17 * 16))
    assert mean < 0.9  # was 0.9999 with queries at scale 0.02


def test_the_word_bridge_has_the_shapes_and_size_of_the_colab_runs():
    with torch.device("meta"):  # shapes only, nothing is computed
        sizes = Sizes()
        bridge = WordBridge(sizes)
        states = torch.zeros(2, 10, sizes.general)
        decision = bridge(states, states, torch.ones(2, 10, dtype=torch.long))
    assert decision.shape == (2, sizes.decision, sizes.runtime)
    assert round(sum(p.numel() for p in bridge.parameters()) / 1e6, 1) == 18.4


def test_the_word_bridge_reads_both_the_states_and_the_words():
    torch.manual_seed(5)
    bridge = WordBridge(SIZES)
    states, words = torch.randn(2, 1, 10, SIZES.general)
    first = bridge(states, words, MASK[:1])
    assert not torch.allclose(bridge(states + torch.randn(SIZES.general), words, MASK[:1]), first)
    assert not torch.allclose(bridge(states, words + torch.randn(SIZES.general), MASK[:1]), first)
    lengths = first.norm(dim=-1)
    assert torch.allclose(lengths, torch.full_like(lengths, SIZES.decision_length))
