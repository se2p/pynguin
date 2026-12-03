#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
from __future__ import annotations

from unittest.mock import MagicMock

import libcst as cst
import pytest

import pynguin.configuration as config
import pynguin.ga.coveragegoals as bg
from pynguin.instrumentation.tracer import LineMetaData, SubjectProperties
from pynguin.large_language_model import population_tests
from pynguin.large_language_model.population_tests import (
    PopulationTest,
    context_budget,
    select_population_tests,
)

TARGET = MagicMock(name="target")
OTHER = MagicMock(name="other")


def _line_goal(line_id: int) -> MagicMock:
    fitness = MagicMock(name=f"line{line_id}")
    fitness.goal = bg.LineCoverageGoal(0, line_id)
    return fitness


def _branch_goal(predicate_id: int, *, value: bool) -> MagicMock:
    fitness = MagicMock(name=f"branch{predicate_id}{value}")
    fitness.goal = bg.BranchGoal(0, predicate_id, value=value)
    return fitness


UNLISTED = MagicMock(name="unlisted")


@pytest.fixture(autouse=True)
def _describable(monkeypatch):
    monkeypatch.setattr(
        population_tests, "describe_callable", lambda gao: None if gao is UNLISTED else "f"
    )


@pytest.fixture
def subject_properties() -> SubjectProperties:
    properties = SubjectProperties()
    for line_id, line_number in {0: 3, 1: 5, 2: 31}.items():
        properties.existing_lines[line_id] = LineMetaData(0, "module.py", line_number)
    predicate = MagicMock()
    predicate.line_no = 4
    properties.existing_predicates[0] = predicate
    return properties


LINE_3 = _line_goal(0)
LINE_5 = _line_goal(1)
LINE_31 = _line_goal(2)
TRUE_4 = _branch_goal(0, value=True)
FALSE_4 = _branch_goal(0, value=False)
GOALS = [LINE_3, LINE_5, LINE_31, TRUE_4, FALSE_4]
RANGES = {TARGET: (1, 10), OTHER: (30, 32)}


def _chromosome(
    code: str,
    calls: tuple[object, ...] = (),
    fitness: dict[MagicMock, float] | None = None,
    *,
    size: int = 1,
    executed: bool = True,
    changed: bool = False,
    raised_at: int | None = None,
    exception: BaseException | None = None,
    timed_out: bool = False,
) -> MagicMock:
    values = fitness or {}
    chromosome = MagicMock(name=code)
    chromosome.changed = changed
    result = MagicMock()
    result.timeout = timed_out
    result.get_first_position_of_thrown_exception.return_value = raised_at
    result.exceptions = {raised_at: exception}
    chromosome.get_last_execution_result.return_value = result if executed else None
    chromosome.get_fitness_for.side_effect = lambda goal: values.get(goal, 5.0)
    chromosome.get_is_covered.side_effect = lambda goal: values.get(goal, 5.0) == 0
    statements = []
    for index, line in enumerate(code.splitlines()):
        node = cst.parse_statement(line)
        statement = MagicMock(node=node, accessible=calls[index] if index < len(calls) else None)
        statement.is_raw_assertion = isinstance(node.body[0], cst.Assert)
        statements.append(statement)
    chromosome.test_case.statements.return_value = statements
    chromosome.size.return_value = size
    return chromosome


def _select(chromosomes, subject_properties, *, limit=5, max_chars=0, with_cards=()):
    return select_population_tests(
        RANGES,
        chromosomes,
        GOALS,
        {LINE_5, LINE_31, FALSE_4},
        subject_properties,
        set(with_cards),
        limit=limit,
        max_chars=max_chars,
    )


def _codes(selected) -> dict[object, list[str]]:
    return {target: [test.code.strip() for test in tests] for target, tests in selected.items()}


def test_select_ranks_callers_then_fitness_then_size(subject_properties):
    near = _chromosome("near", fitness={FALSE_4: 0.1, LINE_3: 0, TRUE_4: 0}, size=9)
    far = _chromosome("far", fitness={FALSE_4: 0.9, LINE_3: 0}, size=1)
    calling_long = _chromosome("calling_long", calls=(TARGET,), size=5)
    calling_short = _chromosome("calling_short", calls=(TARGET,), size=2)

    selected = _select([far, near, calling_long, calling_short], subject_properties, limit=3)

    assert _codes(selected) == {TARGET: ["calling_short", "calling_long", "near"]}
    near_test = selected[TARGET][2]
    assert near_test.covered_goals == ((3, None), (4, True))
    assert near_test.nearest_goal == (4, False)
    assert not near_test.calls_target


def test_label_leaves_out_locations_with_an_uncovered_goal(subject_properties):
    # A second predicate on line 4, as in a multi-line ``and`` condition.
    predicate = MagicMock()
    predicate.line_no = 4
    subject_properties.existing_predicates[1] = predicate
    other_false_4 = _branch_goal(1, value=False)
    test = _chromosome(
        "t", calls=(TARGET,), fitness={LINE_3: 0, TRUE_4: 0, FALSE_4: 0, other_false_4: 0.5}
    )

    selected = select_population_tests(
        RANGES,
        [test],
        [*GOALS, other_false_4],
        {LINE_5, LINE_31, other_false_4},
        subject_properties,
        set(),
        limit=1,
        max_chars=0,
    )

    shown = selected[TARGET][0]
    assert shown.covered_goals == ((3, None), (4, True))
    assert shown.nearest_goal == (4, False)


def test_select_skips_tests_that_do_not_reach_the_target(subject_properties):
    elsewhere = _chromosome("elsewhere", fitness={FALSE_4: 0.5})

    assert _select([elsewhere], subject_properties) == {}


def test_select_wraps_the_raising_statement_and_drops_the_rest(subject_properties):
    class CustomError(Exception):
        pass

    builtin = _chromosome(
        "a = 1\nb = f(a)\nc = 2", calls=(None, TARGET), raised_at=1, exception=ValueError()
    )
    custom = _chromosome("d = g()", calls=(TARGET,), raised_at=0, exception=CustomError(), size=2)

    first, second = _select([builtin, custom], subject_properties)[TARGET]

    assert first.code == "a = 1\nwith pytest.raises(ValueError):\n    b = f(a)\n"
    # A local class cannot be named in a test.
    assert second.code == "with pytest.raises(Exception):\n    d = g()\n"


class SutError(Exception):
    pass


@pytest.mark.parametrize(
    ("module_name", "expected"),
    [(__name__, "test_population_tests_.SutError"), ("other", f"{__name__}.SutError")],
)
def test_select_names_exceptions_of_the_module_under_test_by_alias(
    subject_properties, monkeypatch, module_name, expected
):
    monkeypatch.setattr(config.configuration, "module_name", module_name)
    chromosome = _chromosome("d = g()", calls=(TARGET,), raised_at=0, exception=SutError())

    (test,) = _select([chromosome], subject_properties)[TARGET]

    assert test.code == f"with pytest.raises({expected}):\n    d = g()\n"


def test_select_takes_nothing_when_disabled(subject_properties):
    chromosomes = [_chromosome("calling", calls=(TARGET,))]

    assert _select(chromosomes, subject_properties, limit=0) == {}


def test_select_shows_each_test_once_for_its_most_relevant_target(subject_properties):
    both = _chromosome("both", calls=(TARGET,), fitness={LINE_31: 0.5})
    other = _chromosome("other", calls=(OTHER,), size=3)

    selected = _select([both, other], subject_properties)

    assert _codes(selected) == {TARGET: ["both"], OTHER: ["other"]}


def test_select_serves_targets_without_card_first(subject_properties):
    for_target = _chromosome("for_target", calls=(TARGET,))
    for_other = _chromosome("for_other", calls=(OTHER,), size=4)

    selected = _select([for_target, for_other], subject_properties, limit=1, with_cards=[TARGET])

    assert _codes(selected) == {OTHER: ["for_other"]}


def test_select_skips_unexecuted_changed_irrelevant_and_duplicate_tests(subject_properties):
    chromosomes = [
        _chromosome("unexecuted", calls=(TARGET,), executed=False),
        _chromosome("changed", calls=(TARGET,), changed=True),
        _chromosome("irrelevant"),
        _chromosome("same", calls=(TARGET,)),
        _chromosome("same", calls=(TARGET,)),
    ]

    assert _codes(_select(chromosomes, subject_properties)) == {TARGET: ["same"]}


def test_select_keeps_within_the_character_budget(subject_properties):
    too_long = _chromosome("x" * 50, calls=(TARGET,), size=1)
    short = _chromosome("short", calls=(TARGET,), size=2)
    shorter = _chromosome("tiny", calls=(TARGET,), size=3)
    rendered = PopulationTest("", "short\n", calls_target=True, nearest_goal=(5, None))
    budget = len(rendered.render(1, "")) + 2

    selected = _select([too_long, short, shorter], subject_properties, max_chars=budget + 20)

    assert _codes(selected) == {TARGET: ["short"]}


def test_select_leaves_out_raw_assertions(subject_properties):
    chromosome = _chromosome("a = f()\nassert a == 1\nb = a", calls=(TARGET,))

    (test,) = _select([chromosome], subject_properties)[TARGET]

    assert test.code == "a = f()\nb = a\n"


def test_population_test_label_and_id_from_code(subject_properties):
    (test,) = _select([_chromosome("a = 1\n", calls=(TARGET,))], subject_properties)[TARGET]

    assert len(test.test_id) == 12
    assert test.label("f") == "Calls f. Nearly covers line 5."
    assert PopulationTest("i", "", calls_target=False, covered_goals=((3, None), (5, None))).label(
        "f"
    ) == ("Does not call f. Covers lines 3, 5.")


@pytest.mark.parametrize(("max_context_chars", "expected"), [(64000, 16000), (0, 0), (-1, 0)])
def test_context_budget(max_context_chars, expected):
    assert context_budget(max_context_chars) == expected


def test_select_serves_targets_without_card_before_callers_of_carded_ones(subject_properties):
    calls_carded = _chromosome("calls_carded", calls=(TARGET,))
    reaches_other = _chromosome("reaches_other", fitness={LINE_31: 0}, size=9)

    selected = _select(
        [calls_carded, reaches_other], subject_properties, limit=1, with_cards=[TARGET]
    )

    assert _codes(selected) == {OTHER: ["reaches_other"]}


def test_select_stops_at_a_raising_raw_assertion(subject_properties):
    chromosome = _chromosome(
        "a = f()\nassert a == 2\nb = g(a)", calls=(TARGET,), raised_at=1, exception=AssertionError()
    )

    (test,) = _select([chromosome], subject_properties)[TARGET]

    assert test.code == "a = f()\n"


def test_select_ignores_calls_after_the_raising_statement(subject_properties):
    chromosome = _chromosome(
        "a = f()\nb = g(a)", calls=(None, TARGET), raised_at=0, exception=ValueError()
    )

    assert _select([chromosome], subject_properties) == {}


def test_select_skips_timed_out_tests_and_unlisted_targets(subject_properties):
    timed_out = _chromosome("timed_out", calls=(TARGET,), timed_out=True)
    unlisted = _chromosome("unlisted", calls=(UNLISTED,))

    selected = select_population_tests(
        {**RANGES, UNLISTED: (40, 50)},
        [timed_out, unlisted],
        GOALS,
        set(GOALS),
        subject_properties,
        set(),
        limit=5,
        max_chars=0,
    )

    assert selected == {}


def test_select_lets_targets_take_turns(subject_properties):
    target_tests = [_chromosome(f"t{index}", calls=(TARGET,)) for index in range(3)]
    other_test = _chromosome("o", calls=(OTHER,), size=9)

    selected = _select([*target_tests, other_test], subject_properties, limit=2)

    assert _codes(selected) == {TARGET: ["t0"], OTHER: ["o"]}


def test_select_skips_tests_with_a_code_fence(subject_properties):
    fenced = _chromosome("a = '```'", calls=(TARGET,))

    assert _select([fenced], subject_properties) == {}


def test_select_names_local_base_exceptions_by_base_exception(subject_properties):
    class Stop(BaseException):
        pass

    chromosome = _chromosome("d = g()", calls=(TARGET,), raised_at=0, exception=Stop())

    (test,) = _select([chromosome], subject_properties)[TARGET]

    assert test.code == "with pytest.raises(BaseException):\n    d = g()\n"
