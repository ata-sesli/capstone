"""Runs the baselines and writes one JSON line per item. Only this file and `validate.py` use the hidden score.

    python -m capstone.evaluate results --limit 20

Running the same command again continues where it stopped. It executes model-written code, so run it on Colab.
"""

import argparse
import json
import random
import re
import subprocess
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path

from capstone import models
from capstone.baselines import ARMS
from capstone.data import Example, Key, load_benchmarks
from capstone.loop import ATTEMPTS, StepResult, Work
from capstone.multistep import TEMPLATES, MultiStepTask, make_tasks
from capstone.runtime import MAX_NEW_TOKENS, ChatModel
from capstone.validate import SEEDS, validate
from capstone.verify import score_hidden

DATASETS = ("humaneval", "mbpp", "gsm8k", "math", "multistep", "multistep-hidden-rule")
ROLES = {"B0": ("general",), "B1": ("general", "runtime"), "B2": ("general",), "B6": ("runtime",)}


@dataclass(frozen=True)
class Task:
    """What a system may see (`work`) next to what only the evaluator may see (`keys`)."""

    work: Work
    keys: tuple[Key, ...]
    example: Example | None = None

    @classmethod
    def single(cls, example: Example) -> "Task":
        return cls(Work.single(example.item), (example.key,), example)

    @classmethod
    def multi_step(cls, task: MultiStepTask, rule_visible: bool) -> "Task":
        return cls(Work.multi_step(task, rule_visible), tuple(step.key for step in task.steps))


# ---------------------------------------------------------------- tasks


def apply_reference_check(examples: Iterable[Example], report: dict) -> list[Example]:
    """Leave out items whose reference solution fails, and public tests that the reference solution fails."""
    kept = []
    for example in examples:
        item = example.item
        if item.id not in report["excluded"]:
            bad = report["bad_public_tests"].get(item.id, ())
            tests = tuple(t for t in item.public_tests if t not in bad)
            kept.append(replace(example, item=replace(item, public_tests=tests)))
    return kept


def multistep_tasks(seeds: int, split: str, rule_visible: bool) -> list[Task]:
    found = (task for name in TEMPLATES for seed in range(seeds) for task in make_tasks(name, seed, split))
    return [Task.multi_step(task, rule_visible) for task in found]


def load_tasks(dataset: str, split: str, report: dict, seed: int, limit: int | None) -> list[Task]:
    """A fixed random order, so a larger limit adds items and keeps the earlier ones."""
    if dataset.startswith("multistep"):
        broken = {id.rsplit("/", 1)[0] for id in report["excluded"]}
        tasks = [t for t in multistep_tasks(SEEDS, split, dataset == "multistep") if t.work.id not in broken]
    else:
        examples = [e for e in load_benchmarks()[split] if e.item.source == dataset]
        tasks = [Task.single(e) for e in apply_reference_check(examples, report)]
    random.Random(seed).shuffle(tasks)
    return tasks[:limit]


# ---------------------------------------------------------------- running


def _read(path: Path) -> list[dict]:
    """Read the finished rows. A half-written last line is cut off, so its item runs again."""
    if not path.exists():
        return []
    rows, lines = [], path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if line is not lines[-1]:
                raise
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def reveals_solution(domain: str, decision: str, answer: str | None, shown: str) -> bool:
    """Whether G's instruction already holds the solution, so that R could copy it.

    Code: a code block or a function definition. Math: the correct number, unless the question itself (`shown`)
    states it. Answers that are not numbers, and code described in words, are missed, so this is a lower bound.
    """
    if domain == "code":
        return bool(re.search(r"```|\bdef \w+\(", decision))

    def numbers(text: str) -> set[Fraction]:
        text = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text)
        text = re.sub(r"(?<=\d)(?:,|\{,\})(?=\d{3})", "", text)
        found = re.findall(r"\d+(?:\.\d+)?(?:/0*[1-9]\d*)?", text)
        return {Fraction(a) / Fraction(b or 1) for a, _, b in (n.partition("/") for n in found)}

    return bool(numbers(answer or "") & numbers(decision) - numbers(shown))


def _row(task: Task, arm: str, results: list[StepResult], settings: dict) -> dict:
    steps = []
    for item, key, result in zip(task.work.items, task.keys, results, strict=True):
        trials = []
        for trial in result.trials:
            calls = [{"role": role} | {k: v for k, v in asdict(g).items() if k != "text"} for role, g in trial.calls]
            trials.append(
                {
                    "correct": score_hidden(item, key, trial.answer),
                    "passed": trial.passed,
                    "decision": trial.decision,
                    "reveals_solution": reveals_solution(item.domain, trial.decision, key.answer, task.work.general),
                    "answer": trial.answer,
                    "feedback": trial.feedback,
                    "calls": calls,
                }
            )
        steps.append({"accepted": result.accepted, "submitted": result.submitted, "trials": trials})
    correct = all(step["trials"][step["submitted"]]["correct"] for step in steps)
    return {"id": task.work.id, "arm": arm, "correct": correct, "steps": steps, "settings": settings}


def run_arm(arm: str, tasks: list[Task], chat: dict, path: Path, settings: dict, batch: int) -> None:
    """Run many tasks side by side, so that their model calls share batches of at most `batch` prompts."""
    done = _read(path)
    if any(row["settings"] != settings for row in done):
        raise ValueError(f"{path} was made with other settings. Use another folder or delete the file.")
    finished = {row["id"] for row in done}
    waiting = [task for task in tasks if task.work.id not in finished]
    total, correct = len(tasks), sum(row["correct"] for row in done)
    count, started, printed = len(done), time.monotonic(), time.monotonic()
    active: list[dict] = []  # one entry per task in progress: its program, its requests and the answers so far

    with path.open("a", encoding="utf-8") as file:

        def advance(entry: dict, answers: list | None) -> bool:
            """Run the program up to its next model calls. Returns False after its row is written."""
            nonlocal count, correct
            try:
                entry["requests"] = entry["program"].send(answers)
                entry["answers"] = {}
                return True
            except StopIteration as stop:
                row = _row(entry["task"], arm, stop.value, settings)
            file.write(json.dumps(row) + "\n")
            file.flush()
            count, correct = count + 1, correct + row["correct"]
            return False

        while waiting or active:
            while waiting and len(active) < batch:
                task = waiting.pop(0)
                entry = {"task": task, "program": ARMS[arm](task.work, ATTEMPTS)}
                advance(entry, None)
                active.append(entry)

            groups = defaultdict(list)
            for entry in active:
                for i, request in enumerate(entry["requests"]):
                    if i not in entry["answers"]:
                        groups[request.role, request.sample].append((entry, i))
            (role, sample), group = max(groups.items(), key=lambda pair: len(pair[1]))
            group = group[:batch]
            generations = chat[role].generate([entry["requests"][i].messages for entry, i in group], sample=sample)
            for (entry, i), generation in zip(group, generations, strict=True):
                entry["answers"][i] = generation

            still_active = []
            for entry in active:
                answers = entry["answers"]
                ready = len(answers) == len(entry["requests"])
                if not ready or advance(entry, [answers[i] for i in range(len(answers))]):
                    still_active.append(entry)
            active = still_active
            if time.monotonic() - printed > 20 or not (waiting or active):
                printed = time.monotonic()
                print(f"  {path.stem}: {count}/{total} done, {correct} correct, {printed - started:.0f} s", flush=True)


# ---------------------------------------------------------------- results


def summarize(rows: list[dict]) -> dict:
    def right_after(row: dict, attempts: int) -> bool:
        """Whether the item would be right if the loop had stopped after this many attempts per step."""
        return all(s["trials"][min(attempts, len(s["trials"])) - 1]["correct"] for s in row["steps"])

    trials = [trial for row in rows for step in row["steps"] for trial in step["trials"]]
    steps = [step for row in rows for step in row["steps"]]
    calls = [call for trial in trials for call in trial["calls"]]
    n = len(rows)
    tokens = {
        role: {kind: sum(c[f"tokens_{kind}"] for c in calls if c["role"] == role) / n for kind in ("in", "out")}
        for role in sorted({c["role"] for c in calls})
    }
    summary = {
        "items": n,
        "accuracy": sum(row["correct"] for row in rows) / n,
        "step_accuracy": sum(s["trials"][s["submitted"]]["correct"] for s in steps) / len(steps),
        "attempts_per_step": len(trials) / len(steps),
        "accepted_but_wrong": sum(s["accepted"] and not s["trials"][s["submitted"]]["correct"] for s in steps),
        "cut_off": sum(not c["finished"] for c in calls),
        "tokens_per_item": tokens,
        "seconds_per_item": sum(c["seconds"] for c in calls) / n,
    }
    if told := [trial for trial in trials if trial["decision"]]:
        summary["instructions_with_solution"] = sum(t["reveals_solution"] for t in told) / len(told)
    if rows[0]["arm"] != "B2":  # its candidates are drawn side by side, not one after the other
        summary["accuracy_after_attempt"] = [sum(right_after(r, k) for r in rows) / n for k in range(1, ATTEMPTS + 1)]
    return summary


def write_summary(folder: Path) -> dict:
    """Summarize every result file in the folder."""
    summary = {path.stem: summarize(rows) for path in sorted(folder.glob("*.jsonl")) if (rows := _read(path))}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{'dataset-arm':<28}{'items':>6}{'correct':>9}{'attempts':>10}{'cut off':>9}{'s/item':>8}")
    for name, s in summary.items():
        print(
            f"{name:<28}{s['items']:>6}{s['accuracy']:>9.1%}{s['attempts_per_step']:>10.2f}"
            f"{s['cut_off']:>9}{s['seconds_per_item']:>8.1f}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baselines B0, B1, B2 and B6.")
    parser.add_argument("folder", type=Path, help="where the result files go")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--split", choices=("validation", "test"), default="test", help="HumanEval only has test")
    parser.add_argument("--limit", type=int, help="items per dataset; all if not given")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.folder.mkdir(parents=True, exist_ok=True)
    reference_file = args.folder / "reference_check.json"
    report = json.loads(reference_file.read_text()) if reference_file.exists() else validate(reference_file)

    import torch

    torch.manual_seed(args.seed)
    chat = {}
    for role in sorted({role for arm in args.arms for role in ROLES[arm]}):
        name, four_bit = (models.GENERAL, True) if role == "general" else (models.RUNTIME, False)
        print(f"Loading {name[0]}", flush=True)
        chat[role] = ChatModel(*models.load(name, four_bit=four_bit), args.max_new_tokens, args.effort)

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    settings = {
        "commit": head.stdout.strip(),
        "split": args.split,
        "seed": args.seed,
        "effort": args.effort,
        "max_new_tokens": args.max_new_tokens,
        "attempts": ATTEMPTS,
        "general": [*models.GENERAL, "4-bit"],
        "runtime": [*models.RUNTIME, "16-bit"],
    }
    for dataset in args.datasets:
        tasks = load_tasks(dataset, args.split, report, args.seed, args.limit)
        for arm in args.arms:
            print(f"{dataset}, {arm}: {len(tasks)} items", flush=True)
            run_arm(arm, tasks, chat, args.folder / f"{dataset}-{arm}.jsonl", settings, args.batch)
    write_summary(args.folder)


if __name__ == "__main__":
    main()
