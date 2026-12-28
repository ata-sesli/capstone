"""Benchmarks in one format, split so that no training question resembles a held-out one."""

import ast
import doctest
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from datasets import load_dataset

from capstone.verify import final_answer

MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)
REVISIONS = {
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "google-research-datasets/mbpp": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
}
VALIDATION_SHARE = 0.1
SPLIT_SEED = 0
DUPLICATE_OVERLAP = 0.7


@dataclass(frozen=True)
class Item:
    """What a system may see while solving."""

    id: str
    source: str
    domain: str  # "code" or "math"
    prompt: str
    public_tests: tuple[str, ...] = ()
    prelude: str = ""  # code that runs before the solution
    setup: str = ""  # code that runs after the solution and before the tests
    entry_point: str | None = None


@dataclass(frozen=True)
class Key:
    """What only the evaluator and the training labels may see."""

    solution: str
    answer: str | None = None
    tests: tuple[str, ...] = ()


@dataclass(frozen=True)
class Example:
    item: Item
    key: Key


def _shingles(text: str) -> set[tuple[str, ...]]:
    text = re.sub(r"\[asy\].*?\[/asy\]", " ", text, flags=re.DOTALL).lower()
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?|[+\-*/^=<>()&]", text)
    return {tuple(words[i : i + 3]) for i in range(max(1, len(words) - 2))}


def drop_near_duplicates(candidates: list[Example], held_out: Iterable[Example]) -> list[Example]:
    """Drop candidates sharing most of their three-word sequences with a held-out question."""
    held = [_shingles(e.item.prompt) for e in held_out]
    containing = defaultdict(list)
    for i, shingles in enumerate(held):
        for s in shingles:
            containing[s].append(i)

    def is_duplicate(example: Example) -> bool:
        own = _shingles(example.item.prompt)
        shared = Counter(i for s in own for i in containing.get(s, ()))
        return any(n / (len(own) + len(held[i]) - n) >= DUPLICATE_OVERLAP for i, n in shared.items())

    return [e for e in candidates if not is_duplicate(e)]


_ARROW = re.compile(
    r"""\s*[`"']?\s*(?:\#\s*)?(?:==>|==|=>|->|➞|➡|=|should\s+return|returns?)\s*:?\s*(\S.*)""", re.VERBOSE
)


def docstring_tests(prompt: str, name: str) -> tuple[str, ...]:
    """Turn the examples in a HumanEval docstring into asserts. Examples that cannot be read are left out."""
    found = []
    try:
        examples = [(e.source, e.want) for e in doctest.DocTestParser().get_examples(prompt) if name in e.source]
    except ValueError:
        examples = []
    for line in prompt.splitlines():
        if not (start := re.search(rf"\b{name}\(", line)):
            continue
        for end in (m.end() for m in re.finditer(r"\)", line)):
            if (call := _literal_call(line[start.start() : end])) and (result := _ARROW.match(line[end:])):
                examples.append((call, result.group(1)))
                break
    for source, want in examples:
        for value in (want, want.split("\n")[0], want.split("#")[0], want.split("  ")[0]):
            try:
                expected = ast.literal_eval(value.strip().rstrip(".;,`"))
                found.append(f"assert {ast.unparse(ast.parse(source.strip(), mode='eval'))} == {expected!r}")
                break
            except (ValueError, SyntaxError):
                continue
    return tuple(dict.fromkeys(found))


def _literal_call(text: str) -> str | None:
    """Return `text` if it is a call with constant arguments, such as `f([1, 2], 3)`."""
    try:
        call = ast.parse(text, mode="eval").body
        for value in (*call.args, *(k.value for k in call.keywords)):
            ast.literal_eval(value)
    except (AttributeError, SyntaxError, ValueError):
        return None
    return text


def _humaneval(row: dict, id: str) -> Example:
    prompt, name = row["prompt"], row["entry_point"]
    # The prompt runs first, because it can hold imports and helper functions that a solution may leave out.
    item = Item(id, "humaneval", "code", prompt, docstring_tests(prompt, name), prelude=prompt, entry_point=name)
    return Example(item, Key(prompt + row["canonical_solution"], tests=(f"{row['test']}\n\ncheck({name})",)))


def _mbpp(row: dict, id: str) -> Example:
    tests = tuple(row["test_list"])
    item = Item(id, "mbpp", "code", row["text"], public_tests=tests[:1], setup=row["test_setup_code"])
    return Example(item, Key(row["code"].replace("\r\n", "\n"), tests=tests))


def _gsm8k(row: dict, id: str) -> Example:
    return Example(Item(id, "gsm8k", "math", row["question"]), Key(row["answer"], final_answer(row["answer"])))


def _math(row: dict, id: str) -> Example:
    return Example(Item(id, "math", "math", row["problem"]), Key(row["solution"], final_answer(row["solution"])))


def _load(path: str, config: str | None, split: str, convert: Callable[[dict, str], Example]) -> list[Example]:
    rows = load_dataset(path, config, split=split, revision=REVISIONS[path])
    name = "/".join(filter(None, (path.split("/")[1], config, split)))
    examples = [convert(row, f"{name}/{i}") for i, row in enumerate(rows)]
    # Two MATH training solutions end in an empty box, so they cannot be scored.
    return [e for e in examples if e.item.domain == "code" or e.key.answer]


def load_benchmarks() -> dict[str, list[Example]]:
    """Return the train, validation and test examples of all four benchmarks."""
    mbpp, gsm8k, math = "google-research-datasets/mbpp", "openai/gsm8k", "EleutherAI/hendrycks_math"
    test = [
        *_load("openai/openai_humaneval", None, "test", _humaneval),
        *_load(mbpp, "full", "test", _mbpp),
        *_load(gsm8k, "main", "test", _gsm8k),
        *(e for s in MATH_SUBJECTS for e in _load(math, s, "test", _math)),
    ]
    train = _load(mbpp, "full", "train", _mbpp)
    validation = _load(mbpp, "full", "validation", _mbpp)
    for source in (
        _load(gsm8k, "main", "train", _gsm8k),
        [e for s in MATH_SUBJECTS for e in _load(math, s, "train", _math)],
    ):
        chosen = set(random.Random(SPLIT_SEED).sample(range(len(source)), int(VALIDATION_SHARE * len(source))))
        validation += [e for i, e in enumerate(source) if i in chosen]
        train += [e for i, e in enumerate(source) if i not in chosen]

    validation = drop_near_duplicates(validation, test)
    train = drop_near_duplicates(train, validation + test)
    return {"train": train, "validation": validation, "test": test}
