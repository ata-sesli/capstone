"""Generated multi-step tasks whose result depends on a rule that can be hidden from the runtime.

Every template has several rules that fit the same instructions but give different results. A runtime
that is not shown the rule can only follow it if the general mind passes it on.

No rule is in two splits. Each template has three fixed rules, one of them only in the test split, and a pattern with
numbers that gives many more.
"""

import argparse
import json
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from capstone.data import Key

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Step:
    instruction: str
    key: Key
    public_tests: tuple[str, ...] = ()


@dataclass(frozen=True)
class MultiStepTask:
    id: str
    template: str
    domain: str
    goal: str
    start: str
    rule: str
    steps: tuple[Step, ...]


def general_view(task: MultiStepTask) -> str:
    steps = "\n".join(f"{i}. {s.instruction}" for i, s in enumerate(task.steps, 1))
    return f"{task.goal}\n\nRule: {task.rule}\n\n{task.start}\n\nSteps:\n{steps}"


def runtime_view(task: MultiStepTask, step: int, rule_visible: bool) -> str:
    rule = f"Rule: {task.rule}\n\n" if rule_visible else ""
    return f"{task.goal}\n\n{rule}{task.start}\n\nCurrent step: {task.steps[step].instruction}"


def _code_steps(instructions: list[str], modules: list[str], public: list[str], hidden: list[list[str]]):
    """Build steps whose tests also repeat all earlier ones, so an edit cannot break previous work."""
    steps, tests = [], []
    for instruction, module, shown, extra in zip(instructions, modules, public, hidden, strict=True):
        tests += [shown, *extra]
        steps.append(Step(instruction, Key(module, tests=tuple(tests)), public_tests=(shown,)))
    return tuple(steps)


def _raises(call: str) -> str:
    return f"try:\n    {call}\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('expected ValueError')"


def _numbers(rng: random.Random, split: str, *ranges: range) -> list[int]:
    """Draw the numbers of a rule. Their sum decides the split, so a rule cannot be in two of them."""
    while True:
        numbers = [rng.choice(r) for r in ranges]
        if ("test", "validation", "train", "train", "train")[sum(numbers) % 5] == split:
            return numbers


def _rules(split: str, fixed: list, only_in_test: int, numbered: Callable[[], tuple]) -> list:
    """The rules for one task: fixed ones of this split, and new ones from the pattern with numbers."""
    if split == "train":
        return [rule for i, rule in enumerate(fixed) if i != only_in_test] + [numbered(), numbered()]
    if split == "validation":
        return [numbered() for _ in range(3)]
    return [fixed[only_in_test], numbered(), numbered()]


def _prices(rng: random.Random, split: str) -> list[tuple]:
    a, b, c = rng.sample(range(2, 40), 3)
    percent = rng.choice([10, 20, 25, 50])
    good, bad = [a, b, c], [a, -b, c]
    start = "def order_total(prices):\n    return sum(prices)\n"
    instructions = [
        "Add `average_price(prices)`. It returns 0 for an empty list.",
        (
            "A negative price is invalid. Make `order_total` and `average_price` handle invalid prices as the "
            "project rule says."
        ),
        (
            "Add `discounted_total(prices, percent)`, which takes `percent` percent off the order total. "
            "Invalid prices follow the project rule."
        ),
        (
            "Add `cheapest(prices)`, which returns the lowest price, or None for an empty list. "
            "Invalid prices follow the project rule."
        ),
    ]
    public = [
        f"assert average_price([{a}, {a}]) == {a}",
        f"assert order_total({good}) == {sum(good)}",
        f"assert discounted_total([{a * 100}], {percent}) == {a * (100 - percent)}",
        f"assert cheapest({good}) == {min(good)}",
    ]
    calls = [f"order_total({bad})", f"average_price({bad})", f"discounted_total({bad}, {percent})", f"cheapest({bad})"]

    def results(used: list[int]) -> list[str]:
        total = sum(used)
        values = [total, float(Fraction(total, len(used))), float(Fraction(total * (100 - percent), 100)), min(used)]
        return [f"assert {call} == {value}" for call, value in zip(calls, values, strict=True)]

    def numbered() -> tuple:
        (n,) = _numbers(rng, split, range(1, 100))
        check = f"def _check(prices):\n    return [p if p >= 0 else {n} for p in prices]\n"
        return f"Count every invalid price as {n}.", check, "", results([a, n, c])

    fixed = [
        (
            "If any price is invalid, raise ValueError.",
            (
                "def _check(prices):\n    if any(p < 0 for p in prices):\n"
                '        raise ValueError("negative price")\n    return prices\n'
            ),
            "",
            [_raises(call) for call in calls],
        ),
        (
            "Ignore invalid prices and use only the valid ones.",
            "def _check(prices):\n    return [p for p in prices if p >= 0]\n",
            "",
            results([a, c]),
        ),
        (
            "If any price is invalid, the function returns None.",
            "def _check(prices):\n    return None if any(p < 0 for p in prices) else prices\n",
            "    if prices is None:\n        return None\n",
            [f"assert {call} is None" for call in calls],
        ),
    ]
    variants = []
    for rule, check, guard, outcomes in _rules(split, fixed, 0, numbered):
        use = f"    prices = _check(prices)\n{guard}"
        average = "    return sum(prices) / len(prices) if prices else 0\n"
        checked = f"{check}\n\ndef order_total(prices):\n{use}    return sum(prices)\n\n\ndef average_price(prices):\n{use}{average}"
        none_total = "    if total is None:\n        return None\n" if guard else ""
        discounted = (
            f"{checked}\n\ndef discounted_total(prices, percent):\n    total = order_total(prices)\n"
            f"{none_total}    return total * (100 - percent) / 100\n"
        )
        cheapest = f"{discounted}\n\ndef cheapest(prices):\n{use}    return min(prices, default=None)\n"
        modules = [f"{start}\n\ndef average_price(prices):\n{average}", checked, discounted, cheapest]
        hidden = [
            ["assert average_price([]) == 0"],
            outcomes[:2],
            outcomes[2:3],
            [*outcomes[3:], "assert cheapest([]) is None"],
        ]
        variants.append((rule, _code_steps(instructions, modules, public, hidden)))
    return [("code", "Extend a small module that works with order prices.", start, *v) for v in variants]


def _stock(rng: random.Random, split: str) -> list[tuple]:
    x, y, z = rng.sample(["bolts", "nuts", "screws", "washers", "hinges", "nails"], 3)
    n, more = rng.randint(3, 20), rng.randint(2, 15)
    start = "def count(stock, name):\n    return stock.get(name, 0)\n"
    suffix = " What happens to `stock` and what is returned follow the project rule."
    instructions = [
        "Add `add_item(stock, name, amount)`, which increases the count of an item." + suffix,
        "Add `remove_item(stock, name)`, which deletes an item, or changes nothing if it is missing." + suffix,
        "Add `merge(stock, other)`, which adds all counts of `other` to `stock`. `other` never changes." + suffix,
        "Add `rename_item(stock, old, new)`, which moves the count of `old` to `new`, adding to any count "
        "`new` already has. `old` is always present and differs from `new`." + suffix,
    ]
    before, full = {x: n, y: more}, {x: 39, y: 39}
    cases = [
        (f"add_item(s, {x!r}, {more})", {x: n + more, y: more}),
        (f"remove_item(s, {y!r})", {x: n}),
        (f"merge(s, {{{x!r}: {more}, {z!r}: 1}})", {x: n + more, y: more, z: 1}),
        (f"rename_item(s, {x!r}, {y!r})", {y: n + more}),
    ]
    # The same calls with counts that pass every limit a rule can set.
    large = [
        (f"add_item(s, {x!r}, 100)", {x: 139, y: 39}),
        (f"remove_item(s, {y!r})", {x: 39}),
        (f"merge(s, {{{x!r}: 100, {z!r}: 1}})", {x: 139, y: 39, z: 1}),
        (f"rename_item(s, {x!r}, {y!r})", {y: 78}),
    ]
    # Accepts every rule: the result is in `r` or, when nothing is returned, in `s`.
    public = [f"s = {before}\nr = {call}\nassert (s if r is None else r) == {after}" for call, after in cases]
    signatures = [
        "add_item(stock, name, amount)",
        "remove_item(stock, name)",
        "merge(stock, other)",
        "rename_item(stock, old, new)",
    ]
    bodies = [
        "    stock[name] = stock.get(name, 0) + amount\n",
        "    stock.pop(name, None)\n",
        "    for name, amount in other.items():\n        stock[name] = stock.get(name, 0) + amount\n",
        "    amount = stock.pop(old)\n    stock[new] = stock.get(new, 0) + amount\n",
    ]
    in_place = (
        "Functions that change stock update the given dictionary and return None.",
        "",
        "",
        "assert r is None and s == {after}",
        None,
    )
    returned = (
        "Functions that change stock update the given dictionary and also return that same dictionary.",
        "",
        "    return stock\n",
        "assert r is s and s == {after}",
        None,
    )

    def numbered() -> tuple:
        rule, first, last, check, _ = rng.choice([in_place, returned])
        (limit,) = _numbers(rng, split, range(40, 76))
        rule += f" No count goes above {limit}: a higher count becomes {limit}."
        cap = f"    for key in stock:\n        stock[key] = min(stock[key], {limit})\n"
        return rule, first, cap + last, check, limit

    fixed = [
        in_place,
        (
            "Functions that change stock leave the given dictionary untouched and return a new one.",
            "    stock = dict(stock)\n",
            "    return stock\n",
            "assert r == {after} and s == {before}",
            None,
        ),
        returned,
    ]
    variants = []
    for rule, first, last, check, limit in _rules(split, fixed, 1, numbered):
        modules, module = [], start
        for signature, body in zip(signatures, bodies):
            module += f"\n\ndef {signature}:\n{first}{body}{last}"
            modules.append(module)
        hidden = []
        for step in zip(cases, large, strict=True):
            tests = []
            for (call, after), given in zip(step, (before, full), strict=True):
                kept = {name: min(count, limit or count) for name, count in after.items()}
                tests.append(f"s = {given}\nr = {call}\n{check.format(after=kept, before=given)}")
            hidden.append(tests)
        variants.append((rule, _code_steps(instructions, modules, public, hidden)))
    return [
        ("code", "Extend a small module that tracks how many of each item are in stock.", start, *v) for v in variants
    ]


ROUNDING: tuple[tuple[str, str, Callable[[int, int], int]], ...] = (
    ("down", "    return numerator // denominator\n", lambda n, d: n // d),
    ("up", "    return -(-numerator // denominator)\n", lambda n, d: -(-n // d)),
    (
        "to the nearest cent, with half a cent rounded up",
        "    return (2 * numerator + denominator) // (2 * denominator)\n",
        lambda n, d: (2 * n + d) // (2 * d),
    ),
)


DIRECTIONS: dict[str, Callable[[int, int], int]] = {"down": lambda n, d: n // d, "up": lambda n, d: -(-n // d)}


def _bill(rng: random.Random, split: str) -> list[tuple]:
    def amounts(numerator: Callable[[int], int], denominator: int) -> list[int]:
        """One amount just above a whole cent and one just below, so all three rules give different results."""
        low = [c for c in range(1001, 1200) if 0 < numerator(c) % denominator * 2 < denominator]
        high = [c for c in range(1001, 1200) if numerator(c) % denominator * 2 > denominator]
        return [rng.choice(low), rng.choice(high)]

    percent, people = rng.choice([7, 9, 13, 19]), rng.choice([3, 7, 9])
    start = "def subtotal(items):\n    return sum(items)\n"
    suffix = " Rounding follows the project rule."
    instructions = [
        "Add `tax(cents, percent)`, which returns `percent` percent of `cents`." + suffix,
        "Add `service_fee(cents)`, which returns 2.5 percent of `cents`." + suffix,
        "Add `split(cents, people)`, which returns the share of one person." + suffix,
        (
            "Add `share_of_bill(items, percent, people)`: add tax to the subtotal, then split the sum. "
            "Use the existing functions, so each of them rounds its own result."
        ),
    ]
    even = 27720  # a multiple of 1 to 12, so no rule has to round the results of the public tests
    public = [
        f"assert tax({even * 100}, {percent}) == {even * percent}",
        f"assert service_fee({even * 40}) == {even}",
        f"assert split({even * people}, {people}) == {even}",
        (
            f"assert share_of_bill([{even * people * 60}, {even * people * 40}], {percent}, {people}) == "
            f"{even * (100 + percent)}"
        ),
    ]
    taxed, charged = amounts(lambda c: c * percent, 100), amounts(lambda c: c * 25, 1000)
    shared, billed = amounts(lambda c: c, people), rng.sample(range(1001, 1200), 6)

    def numbered() -> tuple:
        direction = rng.choice(list(DIRECTIONS))
        (n,) = _numbers(rng, split, range(2, 13))
        divide = DIRECTIONS[direction]
        quotient = (
            f"numerator // (denominator * {n})" if direction == "down" else f"-(-numerator // (denominator * {n}))"
        )
        return (
            f"Every new function rounds its result {direction} to a multiple of {n} cents.",
            f"    return {quotient} * {n}\n",
            lambda numerator, denominator: divide(numerator, denominator * n) * n,
        )

    fixed = [
        (f"All amounts are whole cents. Round every fraction of a cent {name}.", *rest) for name, *rest in ROUNDING
    ]
    variants = []
    for rule, body, rounded in _rules(split, fixed, 2, numbered):
        module = f"{start}\n\ndef _divide(numerator, denominator):\n{body}"
        modules = []
        for definition in (
            "def tax(cents, percent):\n    return _divide(cents * percent, 100)\n",
            "def service_fee(cents):\n    return _divide(cents * 25, 1000)\n",
            "def split(cents, people):\n    return _divide(cents, people)\n",
            (
                "def share_of_bill(items, percent, people):\n    total = subtotal(items)\n"
                "    return split(total + tax(total, percent), people)\n"
            ),
        ):
            module += f"\n\n{definition}"
            modules.append(module)
        hidden = [
            [f"assert tax({c}, {percent}) == {rounded(c * percent, 100)}" for c in taxed],
            [f"assert service_fee({c}) == {rounded(c * 25, 1000)}" for c in charged],
            [f"assert split({c}, {people}) == {rounded(c, people)}" for c in shared],
            [
                f"assert share_of_bill([{c}, 250], {percent}, {people}) == "
                f"{rounded(c + 250 + rounded((c + 250) * percent, 100), people)}"
                for c in billed
            ],
        ]
        variants.append((rule, _code_steps(instructions, modules, public, hidden)))
    return [("code", "Extend a small module that calculates restaurant bills.", start, *v) for v in variants]


def _show(value: Fraction | int) -> str:
    value = Fraction(value)
    decimal = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return decimal if Fraction(decimal) == value else str(value)


def _math_variants(goal: str, start: str, instructions: list[str], solved: list[tuple[str, list]]) -> list[tuple]:
    return [
        (
            "math",
            goal,
            start,
            rule,
            tuple(Step(i, Key("", answer=_show(v))) for i, v in zip(instructions, values, strict=True)),
        )
        for rule, values in solved
    ]


def _print_shop(rng: random.Random, split: str) -> list[tuple]:
    machines, pack, grams, roll = rng.randint(3, 9), rng.randint(12, 30), rng.randint(35, 80), rng.randint(90, 160)
    pages = rng.randint(20000, 60000)

    def solve(adjust: Callable[[Fraction], Fraction | int]) -> list:
        per_machine = adjust(Fraction(pages, machines))
        packs = adjust(Fraction(per_machine) / pack)
        weight = adjust(Fraction(packs) * grams)
        return [per_machine, packs, weight, adjust(Fraction(weight) / roll)]

    def numbered() -> tuple:
        direction = rng.choice(list(DIRECTIONS))
        (n,) = _numbers(rng, split, range(2, 13))
        return (
            f"Round every result {direction} to a multiple of {n} before using it.",
            solve(lambda v: DIRECTIONS[direction](v.numerator, v.denominator * n) * n),
        )

    return _math_variants(
        "Plan the wrapping paper for a print shop. Rounding follows the shop's rule, "
        "and each step uses the result of the step before.",
        f"{pages} pages are shared equally by {machines} machines. Pages are bundled in packs of {pack}. "
        f"Each pack needs {grams} g of wrapping paper, which comes in rolls of {roll} g.",
        [
            "How many pages does each machine print?",
            "How many packs does each machine produce?",
            "How many grams of wrapping paper does each machine need?",
            "How many rolls does each machine need?",
        ],
        _rules(
            split,
            [
                (
                    "Round every result down to a whole number before using it.",
                    solve(lambda v: v.numerator // v.denominator),
                ),
                (
                    "Round every result up to a whole number before using it.",
                    solve(lambda v: -(-v.numerator // v.denominator)),
                ),
                ("Never round. Keep every result as an exact fraction.", solve(lambda v: v)),
            ],
            0,
            numbered,
        ),
    )


def _savings(rng: random.Random, split: str) -> list[tuple]:
    balance, percent, fee = rng.randrange(1000, 9000, 1000), rng.choice([5, 10, 20]), rng.randrange(20, 100, 10)
    growth = Fraction(100 + percent, 100)

    def solve(month: Callable[[Fraction], Fraction], closing_fee: int = 0) -> list:
        values = [Fraction(balance)]
        for _ in range(3):
            values.append(month(values[-1]))
        return [*values[1:3], values[3] - closing_fee]

    def numbered() -> tuple:
        limit = 10 * _numbers(rng, split, range(5, 71))[0]
        return (
            f"Each month, take the fee first. Then add interest only on the part of the balance above ${limit}.",
            solve(lambda b: b - fee + (b - fee - limit) * (growth - 1)),
        )

    return _math_variants(
        "Follow a savings account for three months. The bank's rule says how the monthly fee and interest work.",
        f"The account starts with ${balance}. The interest rate is {percent}% per month. The fee is ${fee} per month.",
        [f"What is the balance at the end of month {i}?" for i in (1, 2, 3)],
        _rules(
            split,
            [
                ("Each month, take the fee first and then add the interest.", solve(lambda b: (b - fee) * growth)),
                ("Each month, add the interest first and then take the fee.", solve(lambda b: b * growth - fee)),
                (
                    "Take no fee in months 1 and 2. At the end of month 3, after adding the interest, take all three fees.",
                    solve(lambda b: b * growth, closing_fee=3 * fee),
                ),
            ],
            1,
            numbered,
        ),
    )


def _operation(rng: random.Random, split: str) -> list[tuple]:
    a, b, c = rng.sample(range(2, 10), 3)

    def solve(op: Callable[[int, int], int]) -> list:
        u = op(a, b)
        v = op(u, c)
        w = op(b, v)
        return [u, v, w, w - u]

    def numbered() -> tuple:
        p, q, r = _numbers(rng, split, range(2, 10), range(2, 10), range(1, 10))
        return f"x # y = {p}x + {q}y + {r}", solve(lambda x, y: p * x + q * y + r)

    return _math_variants(
        "Evaluate a chain of expressions that use the operation #. The rule defines what # means.",
        f"Let u = {a} # {b}, v = u # {c} and w = {b} # v.",
        ["Find u.", "Find v.", "Find w.", "Find w - u."],
        _rules(
            split,
            [
                ("x # y = 2x + y", solve(lambda x, y: 2 * x + y)),
                ("x # y = x + 3y", solve(lambda x, y: x + 3 * y)),
                ("x # y = xy - x", solve(lambda x, y: x * y - x)),
            ],
            2,
            numbered,
        ),
    )


TEMPLATES: dict[str, Callable[[random.Random, str], list[tuple]]] = {
    "prices": _prices,
    "stock": _stock,
    "bill": _bill,
    "print_shop": _print_shop,
    "savings": _savings,
    "operation": _operation,
}


def make_tasks(template: str, seed: int, split: str = "train") -> list[MultiStepTask]:
    """Return the same task under three or four rules of one split."""
    rng = random.Random(f"{template}/{split}/{seed}")
    while True:
        tasks = [
            MultiStepTask(f"{template}/{split}{seed}/{i}", template, *variant)
            for i, variant in enumerate(TEMPLATES[template](rng, split))
        ]
        if len({(t.steps[-1].key.answer, t.steps[-1].key.tests) for t in tasks}) == len(tasks):
            return tasks  # otherwise two rules happen to agree on these numbers, so draw again


def sample() -> list[MultiStepTask]:
    """Return two test tasks per template that differ only in their rule: the test-only kind and one with numbers."""
    return [task for name in TEMPLATES for task in make_tasks(name, 0, "test")[:2]]


def _review_page(tasks: list[MultiStepTask]) -> str:
    lines = [
        "# Multi-step task sample",
        "",
        "The main model always sees the rule. The worker sees it in one version and not in the other.",
        "Tasks come in pairs with the same text but a different rule. The code has not been run yet.",
    ]
    for number, task in enumerate(tasks, 1):
        fence = "```python\n{}```" if task.domain == "code" else "{}"
        lines += ["", f"## {number}. `{task.id}` ({task.domain})", "", task.goal, "", f"**Rule:** {task.rule}", ""]
        lines += ["**Start:**", "", fence.format(task.start), "", "**Steps:**", ""]
        for i, step in enumerate(task.steps, 1):
            answer = f" **Answer: {step.key.answer}**" if step.key.answer else ""
            lines.append(f"{i}. {step.instruction}{answer}")
        if task.domain == "code":
            last = task.steps[-1]
            hidden = [t for t in last.key.tests if all(t not in s.public_tests for s in task.steps)]
            lines += ["", "**Reference code after the last step:**", "", fence.format(last.key.solution)]
            lines += ["", "**Hidden tests:**", "", fence.format("\n\n".join(hidden) + "\n")]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the multi-step sample for review.")
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    tasks = sample()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "multistep-sample.jsonl").write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))
    (directory / "multistep-sample.md").write_text(_review_page(tasks))
    print(f"Wrote {len(tasks)} tasks to {directory}")


if __name__ == "__main__":
    main()
