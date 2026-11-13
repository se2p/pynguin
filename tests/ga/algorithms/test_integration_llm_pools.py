#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration test for the LLM constant and object pool seeding."""

import importlib
from logging import Logger
from unittest.mock import MagicMock, patch

import pynguin.configuration as config
import pynguin.ga.generationalgorithmfactory as gaf
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import generate_test_cluster
from pynguin.instrumentation.machinery import install_import_hook
from pynguin.instrumentation.tracer import SubjectProperties
from pynguin.testcase.execution import TestCaseExecutor
from pynguin.utils.statistics.runtimevariable import RuntimeVariable

MODULE_NAME = "tests.fixtures.examples.llm_pools"

CONSTANTS_RESPONSE = """```python
{"int": [4242], "float": [], "str": ["swordfish"], "bytes": []}
```"""

OBJECTS_RESPONSE = f"""```python
from {MODULE_NAME} import Config


def test_build_0_0():
    config = Config("open sesame", 4242)
```"""


def test_llm_pools_seed_search(subject_properties: SubjectProperties):
    config.configuration.algorithm = config.Algorithm.LLMOSA
    config.configuration.module_name = MODULE_NAME
    config.configuration.stopping.maximum_iterations = 10
    config.configuration.search_algorithm.population = 10
    llm_config = config.configuration.large_language_model
    llm_config.enrich_constant_pool = True
    llm_config.enrich_object_pool = True
    llm_config.llm_object_pool_reuse_probability = 1.0
    model = MagicMock()
    model.generate_constants_for_module_under_test.return_value = CONSTANTS_RESPONSE
    model.generate_object_construction_sequences.return_value = OBJECTS_RESPONSE

    with install_import_hook(MODULE_NAME, subject_properties):
        with subject_properties.instrumentation_tracer:
            module = importlib.import_module(MODULE_NAME)
            importlib.reload(module)
        executor = TestCaseExecutor(subject_properties)
        cluster = generate_test_cluster(MODULE_NAME)
        with patch("pynguin.ga.algorithms.llmosalgorithm.LLMAgent", return_value=model):
            algorithm = gaf.TestSuiteGenerationAlgorithmFactory(
                executor, cluster
            ).get_search_algorithm()
        algorithm._logger = MagicMock(Logger)
        suite = algorithm.generate_tests()

    model.generate_object_construction_sequences.assert_called_once_with([
        f"{MODULE_NAME}.Config"
    ])
    code = "\n".join(chromosome.test_case.to_code() for chromosome in suite.test_case_chromosomes)
    assert "'open sesame'" in code or '"open sesame"' in code
    variables = dict(stat.statistics_tracker.variables_generator)
    assert variables[RuntimeVariable.LLMConstantsAdded] == 2
    assert variables[RuntimeVariable.LLMObjectPoolSequencesAdded] == 1
    assert variables[RuntimeVariable.LLMObjectPoolSequencesUsed] > 0
