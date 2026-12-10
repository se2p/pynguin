#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration tests for the per-statement execution core of :class:`TestCaseExecutor`.

These tests drive real fixture modules through the public ``TestCaseExecutor.execute``
entry point (statements run inside a watchdog thread, so internals must not be called
directly). They cover the per-statement execution core only:

* ``_build_namespace`` exposing the SUT module's members, its alias, ``pytest`` and
  builtins,
* the per-statement execution loop running each statement in order,
* an exception in a statement being captured and breaking the loop,
* the statement-execution counter incrementing correctly.

Disabled subsystems (return-type / type tracing, per-statement assertion execution,
dynamic slicing, subprocess execution) are intentionally out of scope.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import threading
import types
from typing import TYPE_CHECKING

import pytest

import pynguin.configuration as config
from pynguin.analyses.module import generate_test_cluster
from pynguin.analyses.seeding import parse_seed_module
from pynguin.ga.stoppingcondition import MaxStatementExecutionsStoppingCondition
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.testcase.execution import TestCaseExecutor
from tests.testcase._builders import assign, make_test_case, stmt

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pynguin.instrumentation.tracer import SubjectProperties

MODULE_ACCESSIBLE = "tests.fixtures.accessibles.accessible"
MODULE_TRIANGLE = "tests.fixtures.examples.triangle"
# A submodule whose name is shadowed by a re-exported function on its parent
# package (``from ...shadowed import shadowed``), mirroring ``python-slugify``.
MODULE_SHADOWED_SUBMODULE = "tests.fixtures.examples.shadowed_submodule.shadowed"


@contextlib.contextmanager
def _executor_for(
    module_name: str,
    subject_properties: SubjectProperties,
    maximum_test_execution_timeout: int = 5,
) -> Iterator[TestCaseExecutor]:
    """Install the import hook, (re)load *module_name* instrumented, yield an executor.

    Mirrors the canonical set-up: the module is imported and reloaded inside the
    instrumentation tracer context so the instrumentation is applied, while the
    executor itself runs afterwards (outside that context but inside the import hook).
    """
    config.configuration.module_name = module_name
    with install_import_hook(module_name, subject_properties):
        with subject_properties.instrumentation_tracer:
            module = importlib.import_module(module_name)
            importlib.reload(module)
        yield TestCaseExecutor(
            subject_properties, maximum_test_execution_timeout=maximum_test_execution_timeout
        )


# --------------------------------------------------------------------------- #
# _build_namespace: module members, module alias, pytest and builtins bindings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("module_name", "code"),
    [
        # Public members of the SUT module are bound directly.
        (MODULE_ACCESSIBLE, "obj = SomeType(1.0)"),
        (MODULE_ACCESSIBLE, "val = simple_function(2.0)"),
        # The SUT module is also reachable through its generated alias.
        (MODULE_ACCESSIBLE, "val = accessible_.simple_function(2.0)"),
        (MODULE_ACCESSIBLE, "obj = accessible_.SomeType(3.0)"),
        # pytest and builtins are always available in the namespace.
        (MODULE_ACCESSIBLE, "name = pytest.__name__"),
        (MODULE_ACCESSIBLE, "size = len((1, 2, 3))"),
        # The alias is derived from the configured module name, not hard-coded.
        (MODULE_TRIANGLE, "res = triangle_.triangle(1, 1, 1)"),
        (MODULE_TRIANGLE, "res = triangle(2, 3, 4)"),
    ],
)
def test_build_namespace_binding(
    module_name: str, code: str, subject_properties: SubjectProperties
) -> None:
    """Each statement resolves its names against the built namespace without error."""
    with _executor_for(module_name, subject_properties) as executor:
        result = executor.execute(make_test_case(stmt(code)))
    assert not result.has_test_exceptions()


# --------------------------------------------------------------------------- #
# Per-statement execution loop + statement-execution counter
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_per_statement_loop_runs_and_counts_each_statement(
    size: int, subject_properties: SubjectProperties
) -> None:
    """Every statement is executed once and the execution counter matches the size."""
    condition = MaxStatementExecutionsStoppingCondition(10_000)
    test_case = make_test_case(*(assign(f"var_{i}", str(i), bound_type=int) for i in range(size)))
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        executor.add_observer(condition)
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()
    assert result.num_executed_statements == size
    assert condition.current_value() == size


def test_execute_module_with_shadowed_submodule(
    subject_properties: SubjectProperties,
) -> None:
    """A SUT that is a submodule shadowed by a package attribute still executes.

    Regression for #277: ``ModuleProvider`` used to raise ``ModuleNotImportedError``
    for such modules, which the executor turned into a forced timeout, so no
    statement ever ran. The module must now resolve and its members execute.
    """
    with _executor_for(MODULE_SHADOWED_SUBMODULE, subject_properties) as executor:
        result = executor.execute(make_test_case(stmt('res = shadowed("Pynguin")')))
    assert not result.timeout
    assert not result.has_test_exceptions()


def test_empty_test_case_does_not_time_out(
    subject_properties: SubjectProperties,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An empty test case finishes without being reported as a timeout.

    The execution timeout scales with the number of statements, so an empty test case,
    e.g., one that minimization produces by removing its last statement, got a timeout
    of zero: the executor stopped waiting for its thread at once and reported a
    timeout for every empty test case.
    """
    with (
        _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor,
        caplog.at_level(logging.WARNING),
    ):
        result = executor.execute(make_test_case())
    assert not result.timeout
    assert "Experienced timeout" not in caplog.text


def test_clean_test_case_has_no_exceptions(
    subject_properties: SubjectProperties,
) -> None:
    """A test case whose statements all succeed reports no exceptions."""
    test_case = make_test_case(
        assign("var_0", "5", bound_type=int),
        assign("var_1", "var_0 + 1", bound_type=int),
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()
    assert result.exceptions == {}


# --------------------------------------------------------------------------- #
# Exception capture + break out of the execution loop
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("bad_code", "exc_type"),
    [
        ("bad = 1 / 0", ZeroDivisionError),
        ("bad = undefined_name_zzz", NameError),
        ("bad = [][5]", IndexError),
        ("bad = int('not-an-int')", ValueError),
    ],
)
def test_exception_captured_and_breaks_execution(
    bad_code: str, exc_type: type[BaseException], subject_properties: SubjectProperties
) -> None:
    """An exception is captured for its statement and stops the following statements."""
    condition = MaxStatementExecutionsStoppingCondition(10_000)
    test_case = make_test_case(
        assign("var_0", "1", bound_type=int),  # idx 0: succeeds
        stmt(bad_code),  # idx 1: raises
        assign("var_2", "2", bound_type=int),  # idx 2: must NOT run
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        executor.add_observer(condition)
        result = executor.execute(test_case)

    assert result.has_test_exceptions()
    assert result.get_first_position_of_thrown_exception() == 1
    assert isinstance(result.exceptions[1], exc_type)
    # The loop broke: the statement after the failing one was never reached.
    assert 2 not in result.exceptions
    # Counter: idx 0 and idx 1 started, idx 2 was skipped by the break.
    assert result.num_executed_statements == 2
    assert condition.current_value() == 2


def test_exception_at_first_statement_reports_index_zero(
    subject_properties: SubjectProperties,
) -> None:
    """A failure in the first statement is reported at index 0 and stops execution."""
    test_case = make_test_case(
        stmt("bad = 1 / 0"),  # idx 0: raises immediately
        assign("var_1", "1", bound_type=int),  # idx 1: must NOT run
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert result.get_first_position_of_thrown_exception() == 0
    assert set(result.exceptions) == {0}


def test_seeded_testcase_with_dependency_imports_executes(
    subject_properties: SubjectProperties,
) -> None:
    """Seeded testcase using external dependency imports runs without exceptions."""
    mod_name = "tests.fixtures.cluster.complex_dependencies"
    config.configuration.module_name = mod_name
    cluster = generate_test_cluster(mod_name)
    source = (
        "import tests.fixtures.cluster.complex_dependency as module0\n"
        "import tests.fixtures.cluster.complex_dependencies as module1\n\n\n"
        "def test_case_0():\n"
        "    int_0 = 42\n"
        "    yet_another_type_0 = module0.YetAnotherType(int_0)\n"
        "    some_other_type_0 = module0.SomeOtherType(yet_another_type_0)\n"
        "    some_class_0 = module1.SomeClass(some_other_type_0)\n"
    )
    testcases = parse_seed_module(source, cluster, create_assertions=False)
    assert len(testcases) == 1
    test_case = testcases[0]
    condition = MaxStatementExecutionsStoppingCondition(10_000)

    with _executor_for(mod_name, subject_properties) as executor:
        executor.add_observer(condition)
        result = executor.execute(test_case)

    assert not result.has_test_exceptions()
    assert result.num_executed_statements == 5
    assert condition.current_value() == 5


def test_execute_coroutine_call_runs_to_completion(subject_properties: SubjectProperties) -> None:
    """A coroutine call wrapped in ``asyncio.run(...)`` actually executes.

    Merely calling a coroutine function returns an unawaited coroutine object
    without running its body; comparing the *result* value proves the body
    (and thus asyncio.run) really ran instead of just constructing that object.
    """
    test_case = make_test_case(
        stmt("val = asyncio.run(simple_async_function(2.0))"),
        stmt("assert val == 2.0"),
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()


def test_execute_coroutine_method_call_runs_to_completion(
    subject_properties: SubjectProperties,
) -> None:
    """A coroutine *method* call wrapped in ``asyncio.run(...)`` actually executes."""
    test_case = make_test_case(
        assign("obj", "SomeType(3.0)", bound_type=object),
        stmt("val = asyncio.run(obj.simple_async_method(2))"),
        stmt("assert val == 30.0"),
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()


def test_execute_generator_function_call_advances(subject_properties: SubjectProperties) -> None:
    """A generator call advanced via next(...) executes its body."""
    test_case = make_test_case(
        assign("gen", "simple_generator_function(2.0)", bound_type=types.GeneratorType),
        stmt("val = next(gen)"),
        stmt("assert val == 2.0"),
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()


def test_execute_generator_method_call_advances(
    subject_properties: SubjectProperties,
) -> None:
    """A generator method call advanced via next(...) executes its body."""
    test_case = make_test_case(
        assign("obj", "SomeType(3.0)", bound_type=object),
        assign("gen", "obj.simple_generator_method(2)", bound_type=types.GeneratorType),
        stmt("val = next(gen)"),
        stmt("assert val == 30.0"),
    )
    with _executor_for(MODULE_ACCESSIBLE, subject_properties) as executor:
        result = executor.execute(test_case)
    assert not result.has_test_exceptions()


# --------------------------------------------------------------------------- #
# Timeouts in uninstrumented code (e.g., mutants)
# --------------------------------------------------------------------------- #
MODULE_LOOP = "tests.fixtures.examples.loop"


def test_timed_out_uninstrumented_thread_is_stopped(
    subject_properties: SubjectProperties,
) -> None:
    """A timed-out endless loop in uninstrumented code does not leak its thread.

    Regression for #296: mutants are executed uninstrumented, so stopping the
    tracer never killed their timed-out execution threads, which kept spinning.
    """
    config.configuration.module_name = MODULE_LOOP
    importlib.reload(importlib.import_module(MODULE_LOOP))
    executor = TestCaseExecutor(
        subject_properties,
        maximum_test_execution_timeout=1,
        test_execution_time_per_statement=1,
    )
    threads_before = set(threading.enumerate())

    result = executor.execute(make_test_case(stmt("loop_with_condition()")))

    assert result.timeout
    assert set(threading.enumerate()) <= threads_before


MODULE_LOGGING_REDIRECT = "tests.fixtures.examples.logging_redirect"


def test_timed_out_thread_that_cannot_be_stopped_does_not_reach_pynguin_logging(
    subject_properties: SubjectProperties, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pynguin logs nothing through a root logger handler that a stuck SUT thread installed.

    The SUT's handler is instrumented and aborts outside the test-execution thread.
    The thread cannot be stopped because no exception can be raised in it. A real
    pending exception would make Python 3.11 hang in ``join`` under coverage.
    """
    monkeypatch.setattr(
        "pynguin.testcase.execution._raise_in_thread", lambda _thread, _exception_type: False
    )
    with _executor_for(
        MODULE_LOGGING_REDIRECT, subject_properties, maximum_test_execution_timeout=1
    ) as executor:
        sut = importlib.import_module(MODULE_LOGGING_REDIRECT)
        try:
            result = executor.execute(make_test_case(stmt("redirect_root_logging_and_block()")))
        finally:
            sut.release.set()

    assert result.timeout
    assert not any(isinstance(handler, sut.RedirectingHandler) for handler in logging.root.handlers)
