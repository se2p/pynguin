# This file is part of Pynguin.
#
# SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
# SPDX-License-Identifier: MIT
#
"""Integration test: a failing answer of the async producer is repaired during the search."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import pynguin.configuration as config
import pynguin.ga.generationalgorithmfactory as gaf
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import generate_test_cluster
from pynguin.configuration import LLMMode
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.utils import randomness
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

MODULE = "tests.fixtures.examples.needs_setup"


def _answer(key: str) -> str:
    return (
        "```python\n"
        f"import {MODULE} as module_0\n\n\n"
        "def test_format_body():\n"
        f"    var_0 = '{key}'\n"
        "    var_1 = module_0.Formatter(var_0)\n"
        "    var_2 = 'body'\n"
        "    var_3 = var_1.format_body(var_2)\n"
        "```\n"
    )


class _Endpoint:
    """Answers with a test that raises, and with a working one when asked to repair."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def create(self, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        with self._lock:
            self.prompts.append(prompt)
        key = "s3cr3t-k3y" if "did not run cleanly" in prompt else "wrong"
        message = SimpleNamespace(content=_answer(key))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    def close(self) -> None:
        pass

    @property
    def repair_prompts(self) -> list[str]:
        return [prompt for prompt in self.prompts if "did not run cleanly" in prompt]


def _stat_value(variable):
    output_variable = stat.statistics_tracker.output_variables.get(variable.name)
    return None if output_variable is None else output_variable.value


@pytest.fixture(autouse=True)
def _api_key():
    with patch("pynguin.large_language_model.client.require_api_key") as mock:
        mock.return_value.get_secret_value.return_value = "test-api-key"
        yield


def test_async_producer_injects_the_repaired_test(subject_properties, tmp_path):
    configuration = config.configuration
    configuration.algorithm = config.Algorithm.LLDYNAMOSA
    configuration.project_path = str(Path(__file__).parents[3])
    configuration.module_name = MODULE
    configuration.statistics_output.report_dir = str(tmp_path)
    configuration.stopping.maximum_iterations = 500
    configuration.stopping.maximum_search_time = -1
    configuration.search_algorithm.population = 6
    configuration.local_search.local_search = False
    configuration.seeding.constant_seeding = False
    configuration.seeding.dynamic_constant_seeding = False
    llm_config = configuration.large_language_model
    llm_config.llm_mode = LLMMode.ASYNC
    llm_config.async_producer = True
    llm_config.call_llm_on_stall_detection = False
    llm_config.repair_attempts = 1
    llm_config.min_remaining_budget_for_llm = -1
    llm_config.enable_response_caching = False
    randomness.RNG.seed(42)
    endpoint = _Endpoint()

    with install_import_hook(MODULE, subject_properties):
        with subject_properties.instrumentation_tracer:
            module = importlib.import_module(MODULE)
            importlib.reload(module)
        algorithm = gaf.TestSuiteGenerationAlgorithmFactory(
            TestCaseExecutor(subject_properties), generate_test_cluster(MODULE)
        ).get_search_algorithm()
        algorithm.model.client._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=endpoint.create)),
            close=endpoint.close,
        )
        algorithm.generate_tests()

    assert endpoint.repair_prompts
    assert "raised ValueError: unknown key" in endpoint.repair_prompts[0]
    assert _stat_value(RuntimeVariable.LLMProducerTestsFailing) >= 1
    assert _stat_value(RuntimeVariable.LLMProducerRepairCalls) >= 1
    assert _stat_value(RuntimeVariable.LLMProducerTestsRepaired) >= 1
    # Only the repaired test constructs the Formatter: with it, every goal is covered.
    assert not algorithm._archive.uncovered_goals
