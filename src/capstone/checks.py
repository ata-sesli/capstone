"""Task 2 checks on the real models. They show that the wiring works, not that the method helps."""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import Tensor, nn

from capstone.bridge import Bridges, prepend
from capstone.contract import Sizes
from capstone.general_mind import GeneralMind, freeze

COLORS = (" red", " blue", " green", " yellow")
RULES = [f"Project rule: the button must be{color}. Keep this rule in every step." for color in COLORS]
RUNTIME_TEXT = "The color of the button is"
GENERAL_TEXT = "The memory says that the color of the button is"
LORA_LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj"]


class Report:
    """Prints every result and keeps it for the JSON file."""

    def __init__(self, **setup):
        self.setup, self.rows = setup, []

    def add(self, name: str, passed: bool | None, **values) -> None:
        self.rows.append({"check": name, "passed": passed, **values})
        mark = {True: "PASS", False: "FAIL", None: "INFO"}[passed]
        print(f"[{mark}] {name}  " + "  ".join(f"{k}={v}" for k, v in values.items()))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"setup": self.setup, "checks": self.rows}, indent=2), encoding="utf-8")
        failed = [r["check"] for r in self.rows if r["passed"] is False]
        print(f"{path}: {len(self.rows)} rows, failed: {failed or 'none'}")


def device_of(model: nn.Module) -> torch.device:
    return model.get_input_embeddings().weight.device


def gigabytes(device: torch.device, peak: bool = False) -> float | None:
    if device.type != "cuda":
        return None
    return round((torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()) / 1e9, 2)


def encode(tokenizer, texts: list[str], device: torch.device) -> tuple[Tensor, Tensor]:
    """Right-pad by hand, because K2-Horizon-7B has no padding token."""
    rows = [tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    return ids, mask


def first_tokens(tokenizer, words: tuple[str, ...], device: torch.device) -> Tensor:
    ids = [tokenizer(w, add_special_tokens=False)["input_ids"][0] for w in words]
    if len(set(ids)) != len(ids):
        raise ValueError(f"these words share a first token: {words}")
    return torch.tensor(ids, device=device)


def random_memory(sizes: Sizes, batch: int, device: torch.device) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(0)
    memory = torch.randn(batch, sizes.slots, sizes.runtime, generator=generator)
    return memory.to(device), torch.randn(batch, sizes.runtime, generator=generator).to(device)


def total_gradient(module: nn.Module) -> float:
    return float(sum(p.grad.abs().sum() for p in module.parameters() if p.grad is not None))


def check_general(report: Report, general: GeneralMind, bridges: Bridges, tokenizer) -> None:
    """Closed gates change nothing, G stays frozen, and the cache does not change what G computes."""
    device = device_of(general.model)
    ids, _ = encode(tokenizer, RULES[:1], device)
    z, _ = bridges.up(*random_memory(bridges.sizes, 1, device))
    with torch.no_grad():
        before = general.model(ids).logits
        with general.reading(z):
            same = torch.equal(general.model(ids).logits, before)
    report.add("alpha=0 leaves G bit-identical", same)
    trainable = sum(p.numel() for p in general.model.parameters() if p.requires_grad)
    report.add("G has no trainable parameters", trainable == 0, trainable=trainable)
    size = sum(p.numel() for p in bridges.parameters())
    report.add("bridge size", None, million=round(size / 1e6, 1))

    # 16-bit and 4-bit arithmetic is not exact, so compare the size of the difference, and compare it to plain G.
    with torch.no_grad():
        for gate, name in ((0.0, "plain G"), (0.1, "G reading Z")):
            _set_gates(bridges, gate)
            with general.reading(z):
                full = general.model(ids, use_cache=False).logits[0].float()
                cache, steps = None, []
                for i in range(ids.shape[1]):
                    out = general.model(ids[:, i : i + 1], past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    steps.append(out.logits[0, -1].float())
            stepped = torch.stack(steps)
            error = float((stepped - full).norm() / full.norm())
            agree = float((stepped.argmax(-1) == full.argmax(-1)).float().mean())
            report.add(f"cache agrees ({name})", error < 0.05, relative_error=round(error, 5), same_top_token=agree)
    _set_gates(bridges, 0.0)

    # `generate` must hand the cache to G. If it does not, G loses the prompt and its words stop matching.
    options = {"max_new_tokens": 24, "do_sample": False, "eos_token_id": None, "pad_token_id": 0}
    with torch.no_grad():
        written = general.model.generate(ids, attention_mask=torch.ones_like(ids), use_cache=True, **options)
        expected = general.model(written, use_cache=False).logits[0, ids.shape[1] - 1 : -1].argmax(-1)
    agree = float((expected == written[0, ids.shape[1] :]).float().mean())
    report.add("generate uses the cache correctly", agree >= 0.8, same_token=round(agree, 2))
    print("   G writes:", repr(tokenizer.decode(written[0, ids.shape[1] :])))


def _set_gates(bridges: Bridges, value: float) -> None:
    with torch.no_grad():
        for block in bridges.reading:
            block.alpha.fill_(value)


def check_gradients(
    report: Report, general: GeneralMind, bridges: Bridges, runtime: nn.Module, tokenizers: tuple, length: int = 512
) -> None:
    """One full pass: M -> C↑ -> Z -> G -> P↓ -> C -> runtime with LoRA -> loss, and back."""
    device = device_of(general.model)
    lora = get_peft_model(
        freeze(runtime), LoraConfig(r=16, lora_alpha=32, target_modules=LORA_LAYERS, task_type="CAUSAL_LM")
    )
    memory, event = random_memory(bridges.sizes, 1, device)
    ids, mask = encode(tokenizers[0], [RULES[0] * length], device)
    ids, mask = ids[:, :length], mask[:, :length]
    work, seen = encode(tokenizers[1], [RUNTIME_TEXT * length], device)
    work, seen = work[:, :length], seen[:, :length]

    for gate in (0.0, 0.1):
        bridges.zero_grad()
        lora.zero_grad()
        _set_gates(bridges, gate)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        z, _ = bridges.up(memory, event)
        with general.reading(z):
            states, _ = general.think(ids, mask)
        decision = bridges.down(states, mask)
        decision.retain_grad()
        embeds, full_mask = prepend(decision, lora.get_input_embeddings()(work), seen)
        logits = lora(inputs_embeds=embeds, attention_mask=full_mask).logits[:, bridges.sizes.decision :]
        F.cross_entropy(logits[0, :-1].float(), work[0, 1:]).backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        name = f"gates at {gate}"
        gates = [float(b.alpha.grad) for b in bridges.reading]
        up, down = total_gradient(bridges.up), total_gradient(bridges.down)
        report.add(f"gradient reaches C and P↓ ({name})", float(decision.grad.abs().sum()) > 0 and down > 0)
        report.add(f"gradient reaches every gate ({name})", all(gates), alpha_grads=[f"{g:.1e}" for g in gates])
        # Closed gates must block C↑ on the first step. This is expected, see the plan.
        report.add(f"C↑ gradient is {'zero' if gate == 0 else 'nonzero'} ({name})", (up > 0) == (gate > 0))
        report.add(f"gradient reaches LoRA ({name})", total_gradient(lora) > 0)
        clean = all(p.grad is None for p in general.model.parameters())
        clean &= all(p.grad is None for n, p in lora.named_parameters() if "lora_" not in n)
        report.add(f"frozen weights get no gradient ({name})", clean)
    peak = gigabytes(device, peak=True)
    report.add("cost of one pass, batch 1", None, tokens=f"{length}+{length}", peak_GB=peak, seconds=round(seconds, 2))
    bridges.zero_grad()
    _set_gates(bridges, 0.0)
    lora.unload()  # gives back the plain runtime


def overfit_down(report: Report, general: GeneralMind, bridges: Bridges, runtime: nn.Module, tokenizers, steps=100):
    """Only G sees the color. The runtime can name it only if P↓ carries it."""
    device = device_of(general.model)
    freeze(runtime)
    with torch.no_grad():
        rules, rules_mask = encode(tokenizers[0], RULES, device)
        states, _ = general.think(rules, rules_mask)  # G is frozen, so once is enough
    ids, mask = encode(tokenizers[1], [RUNTIME_TEXT] * len(RULES), device)
    target = first_tokens(tokenizers[1], COLORS, device)
    embeds = runtime.get_input_embeddings()(ids)

    def answer(decision: Tensor) -> Tensor:
        inputs, seen = prepend(decision, embeds, mask)
        return runtime(inputs_embeds=inputs, attention_mask=seen).logits[:, -1].float()

    make = lambda: bridges.down(states, rules_mask)
    _overfit(report, "P↓ carries the rule to the runtime", bridges.down, make, answer, target, steps)


def overfit_up(report: Report, general: GeneralMind, bridges: Bridges, tokenizer, steps=150):
    """Only the memory differs. G can name the color only if C↑ and the reading blocks carry it."""
    device = device_of(general.model)
    memory, event = random_memory(bridges.sizes, len(COLORS), device)
    ids, _ = encode(tokenizer, [GENERAL_TEXT] * len(COLORS), device)
    target = first_tokens(tokenizer, COLORS, device)

    def answer(z: Tensor) -> Tensor:
        with general.reading(z):
            return general.model(ids).logits[:, -1].float()

    trained = nn.ModuleList([bridges.up, bridges.reading])
    make = lambda: bridges.up(memory, event)[0]
    _overfit(report, "C↑ carries the memory to G", trained, make, answer, target, steps)
    report.add("gates moved", None, alpha=[round(b.alpha.item(), 3) for b in bridges.reading])


def _overfit(report: Report, name: str, trained: nn.Module, make, answer, target: Tensor, steps: int) -> None:
    gates = [p for n, p in trained.named_parameters() if n.endswith("alpha")]
    rest = [p for n, p in trained.named_parameters() if not n.endswith("alpha")]
    groups = [{"params": rest, "lr": 3e-4}] + ([{"params": gates, "lr": 1e-2}] if gates else [])
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    losses, start = [], time.perf_counter()
    for _ in range(steps):
        loss = F.cross_entropy(answer(make()), target)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(rest, 1.0)
        optimizer.step()
        losses.append(loss.item())
    seconds = time.perf_counter() - start
    with torch.no_grad():
        carried = make()
        right = float((answer(carried).argmax(-1) == target).float().mean())
        swapped = float((answer(carried.roll(1, 0)).argmax(-1) == target).float().mean())
    report.add(
        name,
        right == 1.0 and swapped == 0.0,
        accuracy=right,
        accuracy_with_swapped_vectors=swapped,
        loss=f"{losses[0]:.2f} -> {losses[-1]:.4f}",
        seconds=round(seconds, 1),
    )
