#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM constant and object pool enrichment of LLMOSA and LLDynaMOSA."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import pynguin.configuration as config
import pynguin.utils.statistics.stats as stat
from pynguin.ga.algorithms.lldynamosaalgorithm import LLDynaMOSAAlgorithm
from pynguin.ga.algorithms.llmosalgorithm import LLMOSAAlgorithm
from pynguin.large_language_model.llmseeding import LLMObjectPool
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from tests.fixtures.examples.llm_pools import Config

CONSTANTS_RESPONSE = '```python\n{"int": [4242], "str": ["swordfish"]}\n```'


@pytest.fixture
def algorithm() -> LLMOSAAlgorithm:
    with patch("pynguin.ga.algorithms.llmosalgorithm.LLMAgent"):
        alg = LLMOSAAlgorithm()
    alg.model = MagicMock()
    alg.model.generate_constants_for_module_under_test.return_value = CONSTANTS_RESPONSE
    alg._logger = MagicMock()
    alg._test_factory = MagicMock()
    alg.test_cluster = MagicMock()
    alg.executor = MagicMock()
    alg.resources_left = MagicMock(return_value=True)
    return alg


@pytest.fixture
def llm_config(monkeypatch) -> config.LLMConfiguration:
    llm = config.LLMConfiguration()
    monkeypatch.setattr(config.configuration, "large_language_model", llm)
    return llm


def _tracked() -> dict:
    return dict(stat.statistics_tracker.variables_generator)


def test_enrich_pools_disabled_by_default(algorithm, llm_config):
    assert not llm_config.enrich_constant_pool
    assert not llm_config.enrich_object_pool
    algorithm._enrich_pools_from_llm()
    algorithm.model.generate_constants_for_module_under_test.assert_not_called()
    algorithm.model.generate_object_construction_sequences.assert_not_called()


def test_enrich_constant_pool_only(algorithm, llm_config):
    llm_config.enrich_constant_pool = True
    llm_config.llm_constant_reuse_probability = 0.3
    algorithm._enrich_pools_from_llm()

    pool, probability = algorithm._test_factory.add_constant_pool.call_args.args
    assert list(pool.get_all_constants_for(int)) == [4242]
    assert list(pool.get_all_constants_for(str)) == ["swordfish"]
    assert probability == pytest.approx(0.3)
    algorithm.model.generate_object_construction_sequences.assert_not_called()
    assert _tracked()[RuntimeVariable.LLMConstantsAdded] == 2


def test_enrich_constant_pool_without_usable_constants(algorithm, llm_config):
    llm_config.enrich_constant_pool = True
    algorithm.model.generate_constants_for_module_under_test.return_value = None
    algorithm._enrich_pools_from_llm()
    algorithm._test_factory.add_constant_pool.assert_not_called()
    assert _tracked()[RuntimeVariable.LLMConstantsAdded] == 0


def test_enrich_object_pool_only(algorithm, llm_config):
    llm_config.enrich_object_pool = True
    llm_config.llm_object_pool_max_types = 4
    pool = LLMObjectPool()
    pool.add(Config, MagicMock())
    algorithm.model.generate_object_construction_sequences.return_value = "response"
    with (
        patch(
            "pynguin.ga.algorithms.llmosalgorithm.select_object_pool_types",
            return_value=[Config],
        ) as select,
        patch(
            "pynguin.ga.algorithms.llmosalgorithm.build_object_pool", return_value=pool
        ) as build,
    ):
        algorithm._enrich_pools_from_llm()

    select.assert_called_once_with(algorithm.test_cluster, 4)
    algorithm.model.generate_object_construction_sequences.assert_called_once_with([
        "tests.fixtures.examples.llm_pools.Config"
    ])
    build.assert_called_once_with("response", [Config], algorithm.test_cluster, algorithm.executor)
    assert algorithm._test_factory.object_pool is pool
    algorithm.model.generate_constants_for_module_under_test.assert_not_called()
    assert _tracked()[RuntimeVariable.LLMObjectPoolSequencesAdded] == 1


def test_enrich_object_pool_empty_pool_is_not_installed(algorithm, llm_config):
    llm_config.enrich_object_pool = True
    sentinel = object()
    algorithm._test_factory.object_pool = sentinel
    with (
        patch(
            "pynguin.ga.algorithms.llmosalgorithm.select_object_pool_types",
            return_value=[Config],
        ),
        patch(
            "pynguin.ga.algorithms.llmosalgorithm.build_object_pool",
            return_value=LLMObjectPool(),
        ),
    ):
        algorithm._enrich_pools_from_llm()
    assert algorithm._test_factory.object_pool is sentinel
    assert _tracked()[RuntimeVariable.LLMObjectPoolSequencesAdded] == 0


def test_enrich_object_pool_without_types(algorithm, llm_config):
    llm_config.enrich_object_pool = True
    with patch(
        "pynguin.ga.algorithms.llmosalgorithm.select_object_pool_types", return_value=[]
    ):
        algorithm._enrich_pools_from_llm()
    algorithm.model.generate_object_construction_sequences.assert_not_called()
    assert _tracked()[RuntimeVariable.LLMObjectPoolSequencesAdded] == 0


def test_enrich_pools_both_options(algorithm, llm_config):
    llm_config.enrich_constant_pool = True
    llm_config.enrich_object_pool = True
    with patch(
        "pynguin.ga.algorithms.llmosalgorithm.select_object_pool_types", return_value=[]
    ) as select:
        algorithm._enrich_pools_from_llm()
    algorithm._test_factory.add_constant_pool.assert_called_once()
    select.assert_called_once()


def test_enrich_pools_skipped_without_budget(algorithm, llm_config):
    llm_config.enrich_constant_pool = True
    llm_config.enrich_object_pool = True
    algorithm.resources_left = MagicMock(return_value=False)
    algorithm._enrich_pools_from_llm()
    algorithm.model.generate_constants_for_module_under_test.assert_not_called()
    algorithm.model.generate_object_construction_sequences.assert_not_called()


def test_enrich_pools_skipped_for_islands(algorithm, llm_config, monkeypatch):
    llm_config.enrich_constant_pool = True
    monkeypatch.setattr(config.configuration.island, "num_islands", 2)
    algorithm._enrich_pools_from_llm()
    algorithm.model.generate_constants_for_module_under_test.assert_not_called()
    algorithm._logger.warning.assert_called_once()


@pytest.mark.parametrize("algorithm_class", [LLMOSAAlgorithm, LLDynaMOSAAlgorithm])
@pytest.mark.parametrize("hybrid", [True, False])
def test_generate_tests_enriches_pools_before_seeding(algorithm_class, hybrid, llm_config):
    llm_config.hybrid_initial_population = hybrid
    with patch("pynguin.ga.algorithms.llmosalgorithm.LLMAgent"):
        alg = algorithm_class()
    calls: list[str] = []
    alg.before_search_start = MagicMock(side_effect=lambda: calls.append("start"))
    alg._enrich_pools_from_llm = MagicMock(side_effect=lambda: calls.append("enrich"))
    alg._seed_archive_from_llm = MagicMock(side_effect=lambda: calls.append("seed"))
    alg._get_random_population = MagicMock(
        side_effect=lambda: calls.append("population") or []
    )
    alg._test_case_fitness_functions = []
    alg._archive = MagicMock()
    alg.executor = MagicMock()
    alg._target_initial_uncovered_goals = MagicMock()
    alg._compute_dominance = MagicMock()
    alg._ranking_function = MagicMock()
    alg.before_first_search_iteration = MagicMock()
    alg.create_test_suite = MagicMock()
    alg.resources_left = MagicMock(return_value=False)
    alg._finalize_generation = MagicMock()

    alg.generate_tests()

    expected = ["start", "enrich", "seed", "population"] if hybrid else [
        "start",
        "enrich",
        "population",
    ]
    assert calls == expected
