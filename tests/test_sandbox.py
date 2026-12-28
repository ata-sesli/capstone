import sys

import pytest

from capstone.sandbox import run

ADD = "def add(a, b):\n    return a + b\n"


def test_passing_and_failing_tests_are_told_apart():
    result = run(ADD, ["assert add(1, 2) == 3", "assert add(1, 2) == 4", "assert add(0, 0) == 0"])
    assert result.passed == (True, False, True)
    assert not result.ok
    assert "AssertionError" in result.error and "returned 3" in result.error


def test_code_without_tests_only_has_to_load():
    assert run(ADD, []).ok
    broken = run("def add(a, b)\n    return a", [])
    assert not broken.ok and "SyntaxError" in broken.error


def test_a_traceback_names_the_failing_line_and_hides_the_driver():
    result = run("def f(x):\n    return 1 / x\n", ["assert f(0) == 0"])
    assert "return 1 / x" in result.error and "ZeroDivisionError" in result.error
    assert "driver" not in result.error


def test_an_endless_loop_is_stopped():
    result = run("def f():\n    while True:\n        pass\n", ["assert f() == 1", "assert True"], timeout=1)
    assert result.passed == (False, False)
    assert "Timed out" in result.error


def test_leaving_early_does_not_count_as_passing():
    for leave in ("import sys; sys.exit(0)", "import os; os._exit(0)"):
        assert not run(leave, ["assert True"]).ok
        assert not run(leave, []).ok


def test_prelude_runs_before_the_code_and_setup_after_it():
    result = run(
        "class Node:\n    value = LIMIT\n", ["assert root.value == 3"], prelude="LIMIT = 3", setup="root = Node()"
    )
    assert result.ok


def test_the_main_block_does_not_run():
    assert run(ADD + "\nif __name__ == '__main__':\n    input()\n", ["assert add(1, 1) == 2"]).ok


def test_the_program_sees_no_environment_variables_of_this_process(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-value")
    assert run("import os\nvalue = os.environ.get('HF_TOKEN')", ["assert value is None"]).ok


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not enforce this limit")
def test_memory_is_limited():
    result = run("def f():\n    return len(bytearray(4 * 10**9))\n", ["assert f() > 0"], memory_mb=512)
    assert "MemoryError" in result.error
