"""Runs generated code in a separate process with time, memory and file limits.

This stops accidents such as endless loops. It is not a full security boundary, so model-written code runs on Colab
only, in a session without Google Drive mounted.
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

TIMEOUT = 10.0  # [Choice] seconds for one program with all its tests
MEMORY_MB = 2048  # [Choice]

# Runs in the child process. It writes one line when the code has loaded and one line per test, so a program that
# leaves early or hangs cannot look like one that passed.
_DRIVER = r'''
import ast, json, linecache, resource, sys, traceback, types

job = json.load(open(sys.argv[1], encoding="utf-8"))
out = open(sys.argv[2], "w", encoding="utf-8")
sys.argv = ["solution.py"]
for limit, value in (
    (resource.RLIMIT_AS, job["memory"]),
    (resource.RLIMIT_FSIZE, 10_000_000),
    (resource.RLIMIT_CPU, job["cpu"]),
    (resource.RLIMIT_CORE, 0),
):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass  # macOS refuses some of these

module = types.ModuleType("solution")
sys.modules["solution"] = module

def execute(name, source):
    linecache.cache[name] = (len(source), None, [line + "\n" for line in source.splitlines()], name)
    exec(compile(source, name, "exec", dont_inherit=True), module.__dict__)

def report(**row):
    out.write(json.dumps(row) + "\n")
    out.flush()

def describe(error):
    trace = error.__traceback__
    while trace and trace.tb_frame.f_code.co_filename == "driver":
        trace = trace.tb_next
    return "".join(traceback.format_exception(type(error), error, trace)).strip()

def actual_value(test):
    """For a failed `assert left == right`, show what the left side gave."""
    try:
        (node,) = ast.parse(test).body
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
            left = compile(ast.Expression(node.test.left), "test", "eval")
            return f"\n{ast.unparse(node.test.left)} returned {eval(left, module.__dict__)!r:.300}"
    except BaseException:
        pass
    return ""

try:
    for name in ("prelude", "solution.py", "setup"):
        execute(name, job[name])
except BaseException as error:
    report(loaded=False, error=describe(error))
    sys.exit()
report(loaded=True)
for number, test in enumerate(job["tests"]):
    try:
        execute("test", test)
    except BaseException as error:
        extra = actual_value(test) if isinstance(error, AssertionError) else ""
        report(test=number, passed=False, error=describe(error) + extra)
    else:
        report(test=number, passed=True)
report(finished=True)
'''


@dataclass(frozen=True)
class Run:
    loaded: bool  # the code itself ran without an error
    passed: tuple[bool, ...]  # one per test
    error: str = ""  # the first error

    @property
    def ok(self) -> bool:
        return self.loaded and all(self.passed)


def run(
    code: str,
    tests: Sequence[str],
    prelude: str = "",
    setup: str = "",
    timeout: float = TIMEOUT,
    memory_mb: int = MEMORY_MB,
) -> Run:
    """Run `prelude`, `code` and `setup` in one namespace, and then each test. All tests share the time limit."""
    job = {
        "prelude": prelude,
        "solution.py": code,
        "setup": setup,
        "tests": list(tests),
        "memory": memory_mb * 1024 * 1024,
        "cpu": int(timeout) + 1,
    }
    with tempfile.TemporaryDirectory(prefix="capstone-") as directory:
        folder = Path(directory)
        (folder / "work").mkdir()
        (folder / "driver").write_text(_DRIVER, encoding="utf-8")
        (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")
        starter = "import sys; path = sys.argv.pop(1); exec(compile(open(path).read(), 'driver', 'exec'))"
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", starter, *(str(folder / n) for n in ("driver", "job.json", "out.jsonl"))],
            cwd=folder / "work",
            env={"PATH": "/usr/bin:/bin", "HOME": str(folder / "work"), "PYTHONDONTWRITEBYTECODE": "1"},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(process.pid, signal.SIGKILL)  # also stops anything the program started
            process.wait()
        rows = _read(folder / "out.jsonl")

    loaded = any(row.get("loaded") for row in rows)
    results = {row["test"]: row["passed"] for row in rows if "test" in row}
    errors = [row["error"] for row in rows if row.get("error")]
    if timed_out:
        errors.append(f"Timed out after {timeout:g} seconds.")
    elif not errors and not any(row.get("finished") for row in rows):
        errors.append("The program stopped before the tests finished.")
        loaded = loaded and bool(tests)
    return Run(loaded, tuple(results.get(i, False) for i in range(len(tests))), errors[0] if errors else "")


def _read(path: Path) -> list[dict]:
    rows = []
    with suppress(OSError):
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            with suppress(json.JSONDecodeError):  # a killed program can leave half a line
                rows.append(json.loads(line))
    return rows
