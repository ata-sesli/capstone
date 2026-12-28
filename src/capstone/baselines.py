"""Baselines that need no training. All of them get the same public information and the same number of attempts."""

import ast
from collections import Counter

from capstone.loop import ATTEMPTS, Program, State, StepResult, TextMemory, Work, judge, solve
from capstone.verify import extract_code, final_answer


def general_alone(work: Work, attempts: int = ATTEMPTS) -> Program:
    """B0: G writes everything itself."""
    return solve(work, writer="general", attempts=attempts)


def text_contract(work: Work, attempts: int = ATTEMPTS) -> Program:
    """B1: the full system, but G and R exchange plain text and the memory slots hold text."""
    return solve(work, writer="runtime", decides=True, memory=TextMemory(work.domain), attempts=attempts)


def pipeline(work: Work, attempts: int = ATTEMPTS) -> Program:
    """B2: G draws several answers at once, the public check filters them, and the most common one is submitted.

    This is the generate-filter-select part of Agentless. Its first part finds the place to edit in a large
    repository, which these tasks do not have.
    """
    state, results = State(work), []
    while state.step < len(work.items):
        generations = yield [state.writing("general", sample=True)] * attempts
        trials = tuple(judge(state.item, [("general", generation)]) for generation in generations)
        pool = [i for i, trial in enumerate(trials) if trial.passed] or range(len(trials))
        votes = Counter(_normal_form(work.domain, trials[i].answer) for i in pool)
        best = max(pool, key=lambda i: votes[_normal_form(work.domain, trials[i].answer)])  # the first one on a tie
        results.append(StepResult(trials, best))
        state.finish(results[-1])
    return results


def runtime_alone(work: Work, attempts: int = ATTEMPTS) -> Program:
    """B6: R writes everything without G."""
    return solve(work, writer="runtime", attempts=attempts)


ARMS = {"B0": general_alone, "B1": text_contract, "B2": pipeline, "B6": runtime_alone}


def _normal_form(domain: str, answer: str) -> str:
    """Equal for answers that differ only in comments, spacing or wording."""
    if domain == "math":
        return "".join((final_answer(answer) or "").split())
    code = extract_code(answer)
    try:
        return ast.dump(ast.parse(code))
    except (SyntaxError, ValueError):
        return code
