#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration tests for LOGOS plateau seeding, re-insertion and lineage tracking."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import pynguin.configuration as config
import pynguin.ga.generationalgorithmfactory as gaf
from pynguin.analyses.module import generate_test_cluster
from pynguin.ga.algorithms.logosalgorithm import LogosDynaMOSAAlgorithm
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.utils import randomness
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pynguin.instrumentation.tracer import SubjectProperties

MODULE_NAME = "logos_plateau_subject"
SOURCE = (
    "def covered(x: int) -> int:\n"
    "    return x + 1\n"
    "\n"
    "\n"
    "def guarded(x: int) -> str:\n"
    "    if x * 7 == 864192:\n"
    "        return 'hit'\n"
    "    return 'miss'\n"
    "\n"
    "\n"
    "def infeasible(x: int) -> int:\n"
    "    if x != x:\n"
    "        return 1\n"
    "    return 0\n"
)


def _guarded_seed() -> TestCase:
    """The seed an LLM template would produce for ``guarded``: it takes the hidden branch."""
    test_case = TestCase()
    test_case.add_statement(Statement(cst.parse_statement(f"import {MODULE_NAME}\n")))
    test_case.add_statement(Statement(cst.parse_statement("var_0 = 123456\n"), "var_0", int))
    test_case.add_statement(
        Statement(cst.parse_statement(f"var_1 = {MODULE_NAME}.guarded(var_0)\n"), "var_1", str)
    )
    test_case.mark_llm_derived()
    return test_case


@pytest.fixture
def logos_algorithm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subject_properties: SubjectProperties,
) -> Iterator[tuple[LogosDynaMOSAAlgorithm, MagicMock]]:
    """A real LOGOS search on a small subject whose LLM templates are stubbed."""
    (tmp_path / f"{MODULE_NAME}.py").write_text(SOURCE, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    config.configuration.algorithm = config.Algorithm.LOGOS_DYNAMOSA
    config.configuration.module_name = MODULE_NAME
    config.configuration.project_path = str(tmp_path)
    config.configuration.search_algorithm.coverage_metrics = [config.CoverageMetric.BRANCH]
    config.configuration.search_algorithm.population = 6
    config.configuration.search_algorithm.test_insertion_probability = 0.5
    config.configuration.stopping.maximum_iterations = 12
    llm = config.configuration.large_language_model
    llm.logos_seeding_mode = config.LogosSeedingMode.PLATEAU
    llm.logos_reinsertion_probability = 1.0
    llm.stall_detection_window_seconds = 0
    llm.max_plateau_len = 1
    llm.min_remaining_budget_for_llm = 0
    randomness.RNG.seed(42)
    assembler = MagicMock()
    assembler.assemble_test_cases.side_effect = lambda target_callable, **_: (
        [_guarded_seed()] if target_callable.callable.__name__ == "guarded" else []
    )
    try:
        with install_import_hook(MODULE_NAME, subject_properties):
            with subject_properties.instrumentation_tracer:
                importlib.import_module(MODULE_NAME)
            executor = TestCaseExecutor(subject_properties)
            cluster = generate_test_cluster(MODULE_NAME)
            algorithm = gaf.TestSuiteGenerationAlgorithmFactory(
                executor, cluster
            ).get_search_algorithm()
            assert isinstance(algorithm, LogosDynaMOSAAlgorithm)
            monkeypatch.setattr(algorithm, "_get_assembler", lambda: assembler)
            monkeypatch.setattr(
                "pynguin.ga.algorithms.logosalgorithm.get_module_source_code", lambda: SOURCE
            )
            yield algorithm, assembler
    finally:
        sys.modules.pop(MODULE_NAME, None)


def test_plateau_seeding_targets_uncovered_callables_and_reinserts_seeds(
    logos_algorithm: tuple[LogosDynaMOSAAlgorithm, MagicMock],
) -> None:
    """A plateau seeds only uncovered callables; cached seeds are re-inserted afterwards."""
    algorithm, assembler = logos_algorithm
    tracked: dict[RuntimeVariable, float] = {}
    added: dict[RuntimeVariable, int] = {}

    def add(variable: RuntimeVariable, value: int) -> None:
        added[variable] = added.get(variable, 0) + value

    module = "pynguin.ga.algorithms.logosalgorithm.stat"
    with (
        patch(f"{module}.track_output_variable", side_effect=tracked.__setitem__),
        patch(f"{module}.add_to_runtime_variable", side_effect=add),
    ):
        algorithm.generate_tests()

    targeted = {
        call.kwargs["target_callable"].callable.__name__
        for call in assembler.assemble_test_cases.call_args_list
    }
    # The search covers `covered` itself; `infeasible` stays uncovered forever.
    assert "guarded" in targeted
    assert "infeasible" in targeted
    assert "covered" not in targeted
    assert added[RuntimeVariable.LogosPlateauInterventions] >= 1
    assert added[RuntimeVariable.LogosPlateauSeeds] >= 1
    assert added[RuntimeVariable.LogosReinsertedSeeds] >= 1
    # Only the LOGOS seed reaches the hidden branch of `guarded`.
    assert any(
        solution.lineage is not None and ".guarded(" in solution.test_case.to_code()
        for solution in algorithm._archive.solutions
    )
    injected = tracked[RuntimeVariable.LLMInjectedTests]
    assert injected == (
        added[RuntimeVariable.LogosPlateauSeeds] + added[RuntimeVariable.LogosReinsertedSeeds]
    )
    assert RuntimeVariable.LLMDerivedStatementShare in tracked


def test_uncovered_callables_include_branchless_code_objects(
    logos_algorithm: tuple[LogosDynaMOSAAlgorithm, MagicMock],
) -> None:
    """Before any test ran, every callable is uncovered, branch-less ones included."""
    algorithm, _ = logos_algorithm
    algorithm.before_search_start()
    names = [gao.callable.__name__ for gao in algorithm._uncovered_callables()]
    assert names == ["covered", "guarded", "infeasible"]
