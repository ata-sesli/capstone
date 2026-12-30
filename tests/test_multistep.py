import ast

import pytest

from capstone import sandbox
from capstone.data import Item
from capstone.multistep import SPLITS, TEMPLATES, general_view, make_tasks, runtime_view, sample
from capstone.verify import score_hidden

SEEDS = range(25)
ITEM = Item(id="i", source="t", domain="math", prompt="p")


@pytest.fixture(params=[(name, split) for name in TEMPLATES for split in SPLITS], ids="-".join)
def variants(request):
    """The same task under several rules of one split, for several seeds."""
    name, split = request.param
    return [make_tasks(name, seed, split) for seed in SEEDS]


def test_only_the_rule_and_the_hidden_key_differ_between_variants(variants):
    for tasks in variants:
        assert len({t.rule for t in tasks}) == len(tasks) >= 3
        for step in range(len(tasks[0].steps)):
            assert len({runtime_view(t, step, rule_visible=False) for t in tasks}) == 1
            assert len({t.steps[step].public_tests for t in tasks}) == 1


def test_the_rule_changes_the_result(variants):
    for tasks in variants:
        assert len({(t.steps[-1].key.answer, t.steps[-1].key.tests) for t in tasks}) == len(tasks)


def test_views_show_the_rule_only_where_intended(variants):
    for task in (t for tasks in variants for t in tasks):
        assert task.rule in general_view(task)
        for step in range(len(task.steps)):
            assert task.rule in runtime_view(task, step, rule_visible=True)
            assert task.rule not in runtime_view(task, step, rule_visible=False)


def test_views_never_show_hidden_tests(variants):
    for task in (t for tasks in variants for t in tasks):
        views = general_view(task) + runtime_view(task, len(task.steps) - 1, rule_visible=True)
        for step in task.steps:
            assert not any(t in views for t in step.key.tests if t not in step.public_tests)


def test_each_task_has_three_to_five_scorable_steps(variants):
    for task in (t for tasks in variants for t in tasks):
        assert 3 <= len(task.steps) <= 5
        for step in task.steps:
            if task.domain == "math":
                assert score_hidden(ITEM, step.key, rf"\boxed{{{step.key.answer}}}")
            else:
                ast.parse(step.key.solution)  # parsed, never run
                assert step.key.tests
                for test in step.key.tests:
                    ast.parse(test)


def test_seeds_give_different_tasks(variants):
    assert len({(tasks[0].start, tasks[0].steps) for tasks in variants}) > len(SEEDS) / 2


def test_sample_covers_every_template_with_two_rules_each():
    tasks = sample()
    assert len(tasks) == 2 * len(TEMPLATES)
    assert len({t.id for t in tasks}) == len(tasks)
    assert {t.template for t in tasks} == set(TEMPLATES)


@pytest.mark.parametrize("template", TEMPLATES)
def test_no_rule_is_in_two_splits(template):
    rules = {split: {t.rule for seed in range(100) for t in make_tasks(template, seed, split)} for split in SPLITS}
    assert not rules["train"] & rules["validation"]
    assert not rules["train"] & rules["test"]
    assert not rules["validation"] & rules["test"]
    assert len(rules["train"]) >= 10


@pytest.mark.parametrize(
    ("template", "kind"),
    [
        ("prices", "raise ValueError"),
        ("stock", "return a new one"),
        ("bill", "nearest cent"),
        ("print_shop", "down to a whole number"),
        ("savings", "add the interest first"),
        ("operation", "xy"),
    ],
)
def test_one_kind_of_rule_per_template_is_only_in_the_test_split(template, kind):
    def found(split):
        return [any(kind in t.rule for t in make_tasks(template, seed, split)) for seed in SEEDS]

    assert all(found("test")) and not any(found("train") + found("validation"))


def test_task_ids_differ_between_splits():
    ids = [t.id for split in SPLITS for t in make_tasks("prices", 0, split)]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("split", SPLITS)
@pytest.mark.parametrize("template", ["prices", "stock", "bill"])
def test_reference_code_passes_its_own_tests_and_fails_those_of_another_rule(template, split):
    tasks = make_tasks(template, 0, split)
    for i, task in enumerate(tasks):
        for step in task.steps:
            assert sandbox.run(step.key.solution, step.key.tests).ok
        last = task.steps[-1].key
        for other in tasks[:i] + tasks[i + 1 :]:
            assert not sandbox.run(last.solution, other.steps[-1].key.tests).ok
