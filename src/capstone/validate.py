"""Runs every reference solution through the real scorer, and lists what cannot be used.

    python -m capstone.validate results/reference_check.json

This executes code from the datasets, so run it on Colab.
"""

import argparse
import ast
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capstone import sandbox
from capstone.data import Example, Item, load_benchmarks
from capstone.loop import Work
from capstone.multistep import SPLITS, TEMPLATES, make_tasks
from capstone.verify import score_hidden

SEEDS = 25  # [Choice] variations of each multi-step template in each split


def empty_version(source: str) -> str:
    """The same code with every function body replaced by `return None`: a deliberately wrong solution."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            node.body = [ast.Return(ast.Constant(None))]
    return ast.unparse(ast.fix_missing_locations(tree))


def check_reference(example: Example) -> dict:
    item, key = example.item, example.key
    hidden = sandbox.run(key.solution, key.tests, prelude=item.prelude, setup=item.setup)
    public = sandbox.run(key.solution, item.public_tests, prelude=item.prelude, setup=item.setup)
    return {
        "id": item.id,
        "hidden_ok": hidden.ok and score_hidden(item, key, _fenced(key.solution)),
        "error": hidden.error,
        "bad_public_tests": [t for t, ok in zip(item.public_tests, public.passed, strict=True) if not ok],
        "wrong_rejected": not score_hidden(item, key, _fenced(empty_version(key.solution))),
    }


def _fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def code_examples() -> list[Example]:
    """All code items of the benchmarks, and every step of the multi-step code tasks."""
    examples = [e for split in load_benchmarks().values() for e in split if e.item.domain == "code"]
    for task in (t for name in TEMPLATES for split in SPLITS for i in range(SEEDS) for t in make_tasks(name, i, split)):
        if task.domain == "code":
            items: tuple[Item, ...] = Work.multi_step(task, rule_visible=True).items
            examples += [Example(item, step.key) for item, step in zip(items, task.steps, strict=True)]
    return examples


def validate(path: Path) -> dict:
    examples, rows = code_examples(), []
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for number, row in enumerate(pool.map(check_reference, examples), 1):
            rows.append(row)
            if number % 100 == 0 or number == len(examples):
                print(f"{number}/{len(examples)} reference solutions checked", flush=True)
    report = {
        "checked": len(rows),
        "excluded": [r["id"] for r in rows if not r["hidden_ok"]],
        "errors": {r["id"]: r["error"] for r in rows if not r["hidden_ok"]},
        "bad_public_tests": {r["id"]: r["bad_public_tests"] for r in rows if r["bad_public_tests"]},
        "accepts_wrong_code": [r["id"] for r in rows if not r["wrong_rejected"]],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Excluded, because the reference solution fails: {report['excluded'] or 'none'}")
    print(f"Public tests dropped, because the reference solution fails them: {report['bad_public_tests'] or 'none'}")
    print(f"Tests that also accept an empty solution: {report['accepts_wrong_code'] or 'none'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the reference solutions of all code items.")
    parser.add_argument("path", type=Path)
    validate(parser.parse_args().path)
