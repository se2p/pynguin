#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
import inspect
import sys
from unittest.mock import MagicMock

import libcst as cst
import pytest

import pynguin.ga.coveragegoals as bg
from pynguin.analyses.module import generate_test_cluster
from pynguin.configuration import ProblemCardType
from pynguin.instrumentation.tracer import CodeObjectMetaData, LineMetaData, SubjectProperties
from pynguin.large_language_model import targets
from pynguin.large_language_model.problem_cards import ProblemCard
from pynguin.large_language_model.targets import (
    TargetDiagnosis,
    accesses_target,
    collect_uncovered_goals,
    describe,
    describe_callable,
    describe_signature,
    describe_uncovered_code,
    format_goals,
    format_line_numbers,
    goals_by_target,
    goals_of_targets,
    property_targets,
    source_range,
)
from pynguin.testcase.testcase import Statement
from tests.fixtures.cluster import properties


def _line_goal(line_id: int) -> MagicMock:
    fitness = MagicMock()
    fitness.goal = bg.LineCoverageGoal(0, line_id)
    return fitness


def _branch_goal(predicate_id: int, *, value: bool) -> MagicMock:
    fitness = MagicMock()
    fitness.goal = bg.BranchGoal(0, predicate_id, value=value)
    return fitness


@pytest.fixture
def subject_properties() -> SubjectProperties:
    properties = SubjectProperties()
    for line_id, line_number in {0: 3, 1: 4, 2: 5, 3: 12, 4: 30}.items():
        properties.existing_lines[line_id] = LineMetaData(0, "module.py", line_number)
    for predicate_id, line_no in {0: 2, 1: 11}.items():
        predicate = MagicMock()
        predicate.line_no = line_no
        properties.existing_predicates[predicate_id] = predicate
    return properties


def test_collect_uncovered_goals_groups_lines_and_branches_by_callable(subject_properties):
    outer, inner = MagicMock(), MagicMock()
    ranges = {outer: (1, 20), inner: (10, 13)}
    goals = [
        _line_goal(1),
        _line_goal(0),
        _line_goal(2),
        _line_goal(3),
        _line_goal(4),  # line 30: in no callable
        _branch_goal(0, value=False),
        _branch_goal(1, value=True),
        MagicMock(goal=bg.BranchlessCodeObjectGoal(0)),
    ]

    result = collect_uncovered_goals(ranges, goals, subject_properties)

    assert result[outer] == TargetDiagnosis(
        uncovered_lines=(3, 4, 5), missing_branches=((2, False),)
    )
    # Goals inside the nested range belong to the innermost callable only.
    assert result[inner] == TargetDiagnosis(uncovered_lines=(12,), missing_branches=((11, True),))


def test_collect_uncovered_goals_skips_unknown_ids_and_callables_without_goals(
    subject_properties,
):
    covered = MagicMock()
    result = collect_uncovered_goals(
        {covered: (1, 20)},
        [_line_goal(99), _branch_goal(99, value=True)],
        subject_properties,
    )
    assert result == {}


def test_collect_uncovered_goals_caps_the_number_of_goals(monkeypatch, subject_properties):
    monkeypatch.setattr(targets, "MAX_GOALS_PER_TARGET", 2)
    gao = MagicMock()
    goals = [_line_goal(0), _line_goal(1), _line_goal(2), _branch_goal(0, value=True)]

    result = collect_uncovered_goals({gao: (1, 20)}, goals, subject_properties)

    # Branch outcomes are kept before lines.
    assert result[gao] == TargetDiagnosis(
        uncovered_lines=(3,), missing_branches=((2, True),), omitted_goals=2
    )


def test_goals_of_targets_returns_every_goal_in_the_ranges(monkeypatch, subject_properties):
    monkeypatch.setattr(targets, "MAX_GOALS_PER_TARGET", 1)
    gao = MagicMock()
    inside = [_line_goal(0), _line_goal(1), _branch_goal(0, value=True)]
    outside = [_line_goal(4), _line_goal(99), MagicMock(goal=bg.BranchlessCodeObjectGoal(0))]

    result = goals_of_targets({gao: (1, 20)}, inside + outside, subject_properties)

    # Not capped like the prompt's lists.
    assert result == frozenset(inside)


@pytest.mark.parametrize(
    "lines,expected",
    [
        ((), ""),
        ((4,), "4"),
        ((3, 7, 8, 9, 12), "3, 7-9, 12"),
        ((1, 2), "1-2"),
    ],
)
def test_format_line_numbers(lines, expected):
    assert format_line_numbers(lines) == expected


def test_describe_lists_goals_then_hints():
    card = ProblemCard(ProblemCardType.UNREACHED_CALLABLE, MagicMock(), None, "never reached")
    diagnosis = TargetDiagnosis(
        cards=(card,),
        uncovered_lines=(3, 4, 9),
        missing_branches=((2, False), (8, True)),
        omitted_goals=5,
    )
    assert describe(diagnosis) == [
        "Uncovered lines: 3-4, 9",
        "Branch outcomes never taken: line 2 (False), line 8 (True)",
        "... and 5 more uncovered goals",
        "Hint: never reached",
    ]


def test_describe_ends_with_the_previous_failure():
    diagnosis = TargetDiagnosis(previous_failure="`x = f()` raised KeyError: 'a'")

    assert bool(diagnosis)
    assert describe(diagnosis) == [
        "Your last tests for it all failed: `x = f()` raised KeyError: 'a' -- "
        "fix this setup instead of repeating it"
    ]


def test_empty_diagnosis_is_falsy():
    assert not TargetDiagnosis()
    assert not TargetDiagnosis(omitted_goals=1)
    assert TargetDiagnosis(
        cards=(ProblemCard(ProblemCardType.UNREACHED_CALLABLE, MagicMock(), None, "x"),)
    )
    assert TargetDiagnosis(missing_branches=((1, True),))


def _sample(value):
    return value


def test_source_range_of_python_function():
    gao = MagicMock()
    gao.callable = _sample
    start, end = source_range(gao)
    assert end == start + 1


def test_source_range_of_builtin_is_none():
    gao = MagicMock()
    gao.callable = len
    assert source_range(gao) is None


def test_goals_by_target_groups_goals_with_their_locations(subject_properties):
    outer, inner = MagicMock(), MagicMock()
    line_3, line_12, line_30 = _line_goal(0), _line_goal(3), _line_goal(4)
    branch = _branch_goal(0, value=False)
    unknown = _line_goal(99)

    grouped, locations = goals_by_target(
        {outer: (1, 20), inner: (10, 13)},
        [line_3, line_12, line_30, branch, unknown],
        subject_properties,
    )

    assert grouped == {outer: [line_3, branch], inner: [line_12]}
    assert locations == {line_3: (3, None), line_12: (12, None), branch: (2, False)}


@pytest.mark.parametrize(
    ("goals", "expected"),
    [
        ([], ""),
        ([(4, None)], "line 4"),
        ([(5, None), (3, None), (4, None), (9, None)], "lines 3-5, 9"),
        ([(4, True), (2, False), (7, None)], "line 7, line 2 (False), line 4 (True)"),
    ],
)
def test_format_goals(goals, expected):
    assert format_goals(goals) == expected


def test_diagnosis_with_only_population_tests_is_truthy():
    assert TargetDiagnosis(population_tests=(MagicMock(),))


@pytest.fixture
def property_cluster():
    return generate_test_cluster("tests.fixtures.cluster.properties")


def test_property_targets_lists_getters_and_setters_with_source(property_cluster):
    found = {(t.method_name, t.accessor) for t in property_targets(property_cluster)}
    # kelvin_offset's getter is no Python function and thus has no goals to target.
    assert found == {("fahrenheit", "getter"), ("celsius", "getter"), ("celsius", "setter")}


def test_property_targets_have_the_source_range_of_the_accessor(property_cluster):
    getter = next(t for t in property_targets(property_cluster) if t.method_name == "fahrenheit")
    lines, start = inspect.getsourcelines(properties.Temperature.fahrenheit.fget)
    assert source_range(getter) == (start, start + len(lines) - 1)


def test_property_targets_skip_classes_without_objects_under_test():
    cluster = MagicMock()
    function = MagicMock()
    function.owner = None
    cluster.accessible_objects_under_test = [function]
    assert property_targets(cluster) == []


def test_describe_property_getter_and_setter(property_cluster):
    targets_by_key = {(t.method_name, t.accessor): t for t in property_targets(property_cluster)}
    getter = targets_by_key["fahrenheit", "getter"]
    setter = targets_by_key["celsius", "setter"]
    assert describe_callable(getter) == "the property fahrenheit of class Temperature"
    assert describe_signature(getter) == (": float (read it as `obj.fahrenheit`, do not call it)")
    assert describe_callable(setter) == "the setter of the property celsius of class Temperature"
    assert describe_signature(setter) == " (assign it as `obj.celsius = value: float`)"


def test_describe_signature_of_a_method_is_its_inferred_signature():
    gao = MagicMock()
    assert describe_signature(gao) == str(gao.inferred_signature)


def test_property_target_equality(property_cluster):
    first = property_targets(property_cluster)
    second = property_targets(property_cluster)
    assert first == second
    assert len({*first, *second}) == len(first)
    getter, setter = (t for t in first if t.method_name == "celsius")
    assert getter != setter
    assert getter != MagicMock()
    assert "celsius" in repr(getter)
    assert "getter" in repr(getter)


def _statements(*lines: tuple[str, type | None]) -> list[Statement]:
    statements = []
    for code, bound_type in lines:
        node = cst.parse_statement(code)
        bound = None
        if isinstance(node, cst.SimpleStatementLine):
            small = node.body[0]
            if isinstance(small, cst.Assign) and isinstance(small.targets[0].target, cst.Name):
                bound = small.targets[0].target.value
        statements.append(Statement(node=node, bound_variable=bound, bound_type=bound_type))
    return statements


@pytest.mark.parametrize(
    "code, receiver_type, expected",
    [
        ("float_0 = temperature_0.fahrenheit", properties.Temperature, True),
        ("temperature_0.fahrenheit", properties.Temperature, True),
        ("float_0 = temperature_0.fahrenheit", None, True),
        ("float_0 = temperature_0.fahrenheit", int, False),
        ("float_0 = temperature_0.celsius", properties.Temperature, False),
        ("temperature_0.fahrenheit = 1.0", properties.Temperature, False),
        ("assert temperature_0.fahrenheit == 33.8", properties.Temperature, True),
        ("assert temperature_0.fahrenheit == 33.8", int, False),
        ("float_0 = round(temperature_0.fahrenheit)", properties.Temperature, True),
        (
            "with pytest.raises(ValueError):\n    temperature_0.fahrenheit\n",
            properties.Temperature,
            True,
        ),
        ("temperature_0.fahrenheit += 1.0", properties.Temperature, True),
        ("del temperature_0.fahrenheit", properties.Temperature, False),
    ],
)
def test_accesses_target_counts_a_read_of_a_property_getter(
    property_cluster, code, receiver_type, expected
):
    getter = next(t for t in property_targets(property_cluster) if t.method_name == "fahrenheit")
    statements = _statements(("temperature_0 = Temperature(1.0)", receiver_type), (code, float))
    assert accesses_target(statements, 1, getter) is expected


@pytest.mark.parametrize(
    "code, expected",
    [
        ("temperature_0.celsius = 1.0", True),
        ("float_0 = temperature_0.celsius", False),
        ("assert temperature_0.celsius == 1.0", False),
        ("temperature_0.celsius += 1.0", True),
        ("float_0 = temperature_0.celsius = 1.0", True),
        ("with pytest.raises(ValueError):\n    temperature_0.celsius = -300.0\n", True),
    ],
)
def test_accesses_target_counts_an_assignment_to_a_property_setter(
    property_cluster, code, expected
):
    setter = next(t for t in property_targets(property_cluster) if t.accessor == "setter")
    statements = _statements(
        ("temperature_0 = Temperature(1.0)", properties.Temperature), (code, None)
    )
    assert accesses_target(statements, 1, setter) is expected


def test_accesses_target_compares_the_accessible_of_a_callable():
    gao = MagicMock()
    statements = _statements(("int_0 = f()", int))
    assert not accesses_target(statements, 0, gao)
    statements[0].accessible = gao
    assert accesses_target(statements, 0, gao)


_UNCOVERED_CODE_MODULE = """\
def _helper(x):
    return sorted(x, key=lambda y: -y)


class Foo:
    def __eq__(self, other):
        return True
"""


def _code_objects_of_module() -> dict[str, CodeObjectMetaData]:
    module = compile(_UNCOVERED_CODE_MODULE, "module.py", "exec")
    helper = next(c for c in module.co_consts if getattr(c, "co_name", "") == "_helper")
    lambda_ = next(c for c in helper.co_consts if getattr(c, "co_name", "") == "<lambda>")
    foo = next(c for c in module.co_consts if getattr(c, "co_name", "") == "Foo")
    eq = next(c for c in foo.co_consts if getattr(c, "co_name", "") == "__eq__")
    parents = {"module": None, "helper": 0, "lambda": 1, "eq": 0}
    codes = {"module": module, "helper": helper, "lambda": lambda_, "eq": eq}
    return {
        name: CodeObjectMetaData(
            code_object=codes[name],
            parent_code_object_id=parents[name],
            cfg=MagicMock(),
            cdg=MagicMock(),
        )
        for name in codes
    }


def test_describe_uncovered_code_groups_goals_by_named_code_object(subject_properties):
    metas = _code_objects_of_module()
    for code_object_id, name in enumerate(("module", "helper", "lambda", "eq")):
        subject_properties.existing_code_objects[code_object_id] = metas[name]
    subject_properties.existing_lines[10] = LineMetaData(2, "module.py", 2)
    subject_properties.existing_lines[11] = LineMetaData(0, "module.py", 5)
    eq_never_called = MagicMock(goal=bg.BranchlessCodeObjectGoal(3))
    goals = [
        MagicMock(goal=bg.LineCoverageGoal(2, 10)),  # in the lambda, named after _helper
        MagicMock(goal=bg.BranchGoal(1, 1, value=False)),  # line 11
        MagicMock(goal=bg.LineCoverageGoal(0, 11)),
        eq_never_called,
        MagicMock(goal=bg.LineCoverageGoal(99, 10)),  # unknown code object
        MagicMock(goal=None),
    ]

    result = describe_uncovered_code(goals, subject_properties)

    eq_name = "Foo.__eq__" if sys.version_info >= (3, 11) else "__eq__"
    assert result == [
        "- Uncovered code in module-level code\n  - Uncovered lines: 5",
        "- Uncovered code in `_helper` (line 1)\n  - Uncovered lines: 2"
        "\n  - Branch outcomes never taken: line 11 (False)",
        f"- Uncovered code in `{eq_name}` (line 6)\n  - Never executed",
    ]


def test_describe_uncovered_code_leaves_out_goals_of_target_callables(subject_properties):
    metas = _code_objects_of_module()
    for code_object_id, name in enumerate(("module", "helper", "lambda", "eq")):
        subject_properties.existing_code_objects[code_object_id] = metas[name]
    subject_properties.existing_lines[10] = LineMetaData(2, "module.py", 2)
    subject_properties.existing_lines[11] = LineMetaData(0, "module.py", 5)
    goals = [
        MagicMock(goal=bg.LineCoverageGoal(2, 10)),  # in _helper, lines 1-2
        MagicMock(goal=bg.LineCoverageGoal(0, 11)),
        MagicMock(goal=bg.BranchlessCodeObjectGoal(3)),  # Foo.__eq__, lines 5-7
    ]

    result = describe_uncovered_code(goals, subject_properties, [(1, 2), (6, 7)])

    assert result == ["- Uncovered code in module-level code\n  - Uncovered lines: 5"]


def test_describe_uncovered_code_is_empty_without_goals(subject_properties):
    assert describe_uncovered_code([], subject_properties) == []
