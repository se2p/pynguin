#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration test: the LLM algorithm runs its tests through the normal pipeline."""

from __future__ import annotations

import csv
import pathlib
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.generator as gen
from pynguin.large_language_model.client import OpenAIClient
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

if TYPE_CHECKING:
    from pynguin.large_language_model.request import RenderedRequest

MODULE_NAME = "tests.fixtures.examples.triangle"

FIRST_RESPONSE = f"""```python
from {MODULE_NAME} import triangle


def test_equilateral():
    result = triangle(1, 1, 1)
    assert result == "Equilateral triangle"
    assert result == "not what triangle returns"


def test_isosceles():
    assert triangle(2, 2, 3) == "a wrong expectation"
```"""

FOLLOW_UP_RESPONSE = f"""```python
from {MODULE_NAME} import triangle


def test_scalene():
    result = triangle(1, 2, 3)
    assert result == "Scalene triangle"
```"""


def _run(tmp_path: pathlib.Path, mode: config.LLMOnlyMode) -> tuple[list[str], dict[str, str], str]:
    configuration = config.Configuration(
        algorithm=config.Algorithm.LLM,
        stopping=config.StoppingConfiguration(maximum_search_time=10, maximum_iterations=3),
        module_name=MODULE_NAME,
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(tmp_path)),
        project_path=str(pathlib.Path().absolute()),
        statistics_output=config.StatisticsOutputConfiguration(
            report_dir=str(tmp_path),
            output_variables=[
                RuntimeVariable.TargetModule,
                RuntimeVariable.BranchCoverage,
                RuntimeVariable.LineCoverage,
                RuntimeVariable.CoverageTimeline,
                RuntimeVariable.TotalLLMCalls,
                RuntimeVariable.TotalLLMInputTokens,
                RuntimeVariable.TotalLLMOutputTokens,
                RuntimeVariable.LLMOnlyIterations,
                RuntimeVariable.Assertions,
            ],
        ),
        search_algorithm=config.SearchAlgorithmConfiguration(
            coverage_metrics=[config.CoverageMetric.LINE, config.CoverageMetric.BRANCH]
        ),
        seeding=config.SeedingConfiguration(seed=42),
        large_language_model=config.LLMConfiguration(llm_only_mode=mode),
    )
    gen.set_configuration(configuration)
    prompts: list[str] = []

    def answer(_client: OpenAIClient, request: RenderedRequest, **_kwargs) -> str:
        prompts.append(request.messages[-1]["content"])
        return FIRST_RESPONSE if len(prompts) == 1 else FOLLOW_UP_RESPONSE

    with (
        patch("pynguin.large_language_model.client.require_api_key") as mock_key,
        patch("pynguin.large_language_model.llmagent.openai.OpenAI"),
        patch.object(OpenAIClient, "send", autospec=True, side_effect=answer),
    ):
        mock_key.return_value = MagicMock()
        mock_key.return_value.get_secret_value.return_value = "test-api-key"
        assert gen.run_pynguin() == gen.ReturnCode.OK

    with (tmp_path / "statistics.csv").open(encoding="utf-8") as file:
        (row,) = csv.DictReader(file)
    test_file = (tmp_path / "test_triangle.py").read_text()
    return prompts, row, test_file


@pytest.mark.parametrize(
    "mode, expected_calls",
    [(config.LLMOnlyMode.ONE_SHOT, 1), (config.LLMOnlyMode.ITERATIVE, 3)],
)
def test_llm_algorithm_measures_its_tests(
    tmp_path: pathlib.Path, mode: config.LLMOnlyMode, expected_calls: int
) -> None:
    prompts, row, test_file = _run(tmp_path, mode)

    assert len(prompts) == expected_calls
    assert int(row["TotalLLMCalls"]) == expected_calls
    assert int(row["LLMOnlyIterations"]) == expected_calls
    assert "TotalLLMInputTokens" in row
    assert "TotalLLMOutputTokens" in row
    assert float(row["LineCoverage"]) > 0
    assert float(row["BranchCoverage"]) > 0
    assert any(column.startswith("CoverageTimeline_T") for column in row)
    # The LLM assertion that holds is kept, the one that does not is removed.
    assert 'assert result == "Equilateral triangle"' in test_file
    assert "not what triangle returns" not in test_file
    # A raw assert that does not hold loses the assert, but keeps its call.
    assert "triangle(2, 2, 3)" in test_file
    assert "a wrong expectation" not in test_file
    if mode is config.LLMOnlyMode.ITERATIVE:
        assert "### Coverage so far" in prompts[1]
        assert "- The function triangle" in prompts[1]
        assert 'assert result == "Scalene triangle"' in test_file
    else:
        assert "Scalene" not in test_file
