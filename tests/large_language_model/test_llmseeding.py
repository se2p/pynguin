#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the LLM-based seeding of the constant and object pools."""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
import pynguin.testcase.testcase as tc
import pynguin.utils.statistics.stats as stat
from pynguin.analyses.module import generate_test_cluster
from pynguin.large_language_model import llmseeding
from pynguin.large_language_model.llmseeding import (
    LLMObjectPool,
    PooledSequence,
    build_object_pool,
    parse_llm_constants,
    qualified_type_name,
    select_object_pool_types,
)
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from tests.fixtures.cluster.dependency import SomeArgumentType
from tests.fixtures.examples.llm_pools import Config
from tests.testcase._builders import assign, make_test_case, stmt

MODULE_NAME = "tests.fixtures.examples.llm_pools"


def _fenced(code: str) -> str:
    return f"```python\n{code}\n```"


class _SpecialConfig(Config):
    pass


# ---------------------------------------------------------------------------
# Constant pool
# ---------------------------------------------------------------------------


def test_parse_llm_constants_all_types():
    pool = parse_llm_constants(
        _fenced('{"int": [1, 2], "float": [0.5], "str": ["GET"], "bytes": [b"\\x89PNG"]}'),
        max_per_type=10,
    )
    assert list(pool.get_all_constants_for(int)) == [1, 2]
    assert list(pool.get_all_constants_for(float)) == [0.5]
    assert list(pool.get_all_constants_for(str)) == ["GET"]
    assert list(pool.get_all_constants_for(bytes)) == [b"\x89PNG"]
    assert len(pool) == 5


def test_parse_llm_constants_caps_per_type_and_skips_duplicates():
    pool = parse_llm_constants(_fenced('{"int": [1, 1, 2, 3, 4]}'), max_per_type=3)
    assert list(pool.get_all_constants_for(int)) == [1, 2, 3]


def test_parse_llm_constants_rejects_wrong_types():
    pool = parse_llm_constants(
        _fenced('{"int": [True, 1.5, "x", 7], "float": [1], "list": [1], 3: [4], "str": "abc"}'),
        max_per_type=10,
    )
    assert list(pool.get_all_constants_for(int)) == [7]
    assert len(pool) == 1


@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        "Sorry, I cannot help with that.",
        _fenced("[1, 2, 3]"),
        _fenced("{'int': [__import__('os').getpid()]}"),
        _fenced("{'int': [1,"),
    ],
)
def test_parse_llm_constants_unusable_answer(response):
    assert len(parse_llm_constants(response, max_per_type=10)) == 0


# ---------------------------------------------------------------------------
# Type selection
# ---------------------------------------------------------------------------


def _current_config_class() -> type:
    # Other tests reload the fixture module, so look the class up afresh.
    return importlib.import_module(MODULE_NAME).Config


def test_select_object_pool_types():
    cluster = generate_test_cluster(MODULE_NAME)
    assert select_object_pool_types(cluster, max_types=5) == [_current_config_class()]
    assert select_object_pool_types(cluster, max_types=0) == []


def test_select_object_pool_types_counts_union_members():
    cluster = generate_test_cluster("tests.fixtures.cluster.typing_parameters")
    assert select_object_pool_types(cluster, max_types=10) == [SomeArgumentType]


def test_qualified_type_name():
    assert qualified_type_name(Config) == f"{MODULE_NAME}.Config"


# ---------------------------------------------------------------------------
# Object pool
# ---------------------------------------------------------------------------


def _sequence(variable: str = "config") -> PooledSequence:
    return PooledSequence(
        make_test_case(assign(variable, "Config('a', 1)", bound_type=Config)), variable
    )


def test_object_pool_lookup_matches_subclasses():
    pool = LLMObjectPool()
    special = _sequence()
    pool.add(_SpecialConfig, special)
    assert pool.has_sequence_for(Config)
    assert pool.has_sequence_for(_SpecialConfig)
    assert not pool.has_sequence_for(int)
    assert pool.random_sequence_for(Config) is special
    assert pool.random_sequence_for(int) is None
    assert len(pool) == 1


def test_object_pool_lookup_ignores_non_class_requests():
    pool = LLMObjectPool()
    pool.add(Config, _sequence())
    assert not pool.has_sequence_for(MagicMock())  # type: ignore[arg-type]


def test_object_pool_record_use_tracks_statistic():
    pool = LLMObjectPool()
    pool.record_use()
    pool.record_use()
    assert pool.used == 2
    tracked = dict(stat.statistics_tracker.variables_generator)
    assert tracked[RuntimeVariable.LLMObjectPoolSequencesUsed] == 2


def test_to_candidate_drops_asserts_and_trailing_statements():
    test_case = make_test_case(
        assign("config", "Config('a', 1)", bound_type=Config),
        stmt("assert config.limit == 1"),
        stmt("print(config)"),
    )
    candidate = llmseeding._to_candidate(test_case, Config)
    assert candidate is not None
    assert candidate.variable == "config"
    assert candidate.test_case.size() == 1


@pytest.mark.parametrize(
    "statements",
    [
        [stmt("print(1)")],
        [assign("number", "1", bound_type=int)],
        [stmt("for i in range(2):\n    pass\n"), assign("config", "Config('a', 1)")],
    ],
)
def test_to_candidate_rejects_unusable_functions(statements):
    assert llmseeding._to_candidate(make_test_case(*statements), Config) is None


def test_to_candidate_accepts_unknown_type():
    candidate = llmseeding._to_candidate(make_test_case(assign("config", "make()")), Config)
    assert candidate is not None


def test_to_candidate_prefers_binding_of_requested_type():
    test_case = make_test_case(
        assign("config", "Config('a', 1)", bound_type=Config),
        assign("limit", "config.limit"),
        assign("number", "1", bound_type=int),
    )
    candidate = llmseeding._to_candidate(test_case, Config)
    assert candidate is not None
    assert candidate.variable == "config"
    assert candidate.test_case.size() == 1


def test_to_candidate_rejects_non_class_bound_type():
    test_case = make_test_case(assign("config", "make()"))
    test_case.get_statement(0).bound_type = MagicMock()  # type: ignore[assignment]
    assert llmseeding._to_candidate(test_case, Config) is None


def test_split_build_functions():
    code = (
        "import os\n"
        f"from {MODULE_NAME} import Config\n"
        "HELPER = 1\n"
        "def test_build_1_0():\n    config = Config('a', 1)\n"
        "def test_other():\n    pass\n"
        "def test_build_0_2():\n    config = Config('b', 2)\n"
    )
    functions = llmseeding._split_build_functions(code)
    assert [index for index, _ in functions] == [1, 0]
    first = functions[0][1]
    assert "import os" in first
    assert f"from {MODULE_NAME} import Config" in first
    assert "HELPER" not in first
    assert "test_build_0_2" not in first


def test_split_build_functions_unparseable():
    assert llmseeding._split_build_functions("def broken(:\n") == []


OBJECTS_RESPONSE = _fenced(
    f"from {MODULE_NAME} import Config\n\n"
    "def test_build_0_0():\n"
    "    name = 'open sesame'\n"
    "    config = Config(name, 4242)\n"
    "    assert config.limit == 4242\n\n"
    "def test_build_0_1():\n"
    "    config = Config('x', 1)\n\n"
    "def test_build_5_0():\n"
    "    config = Config('out of range', 1)\n\n"
    "def test_build_0_2():\n"
    "    assert True\n"
)


@pytest.fixture
def llm_pools_module(monkeypatch):
    monkeypatch.setattr(config.configuration, "module_name", MODULE_NAME)
    return generate_test_cluster(MODULE_NAME)


def _executor(*failures: bool, returned: type | None = None) -> MagicMock:
    executor = MagicMock()
    results = []
    for failed in failures:
        result = MagicMock()
        result.has_test_exceptions.return_value = failed
        result.timeout = False
        result.raw_return_types = dict.fromkeys(range(10), returned)
        results.append(result)
    executor.execute_multiple.return_value = results
    return executor


def test_build_object_pool(llm_pools_module):
    config_class = _current_config_class()
    executor = _executor(*[False, True], returned=config_class)
    pool = build_object_pool(OBJECTS_RESPONSE, [config_class], llm_pools_module, executor)
    assert len(pool) == 1
    sequence = pool.random_sequence_for(config_class)
    assert sequence is not None
    assert sequence.test_case.size() == 2
    assert "'open sesame'" in sequence.test_case.to_code()
    assert "assert" not in sequence.test_case.to_code()
    assert all(
        statement.llm_lineage == tc.UNTRACKED_LLM_LINEAGE
        for statement in sequence.test_case.statements()
    )
    executed = list(executor.execute_multiple.call_args.args[0])
    assert len(executed) == 2


def test_build_object_pool_drops_timeouts(llm_pools_module):
    executor = _executor(*[False, False], returned=_current_config_class())
    executor.execute_multiple.return_value[0].timeout = True
    pool = build_object_pool(
        OBJECTS_RESPONSE, [_current_config_class()], llm_pools_module, executor
    )
    assert len(pool) == 1


@pytest.mark.parametrize("returned", [int, None])
def test_build_object_pool_drops_wrong_runtime_type(llm_pools_module, returned):
    executor = _executor(*[False, False], returned=returned)
    pool = build_object_pool(
        OBJECTS_RESPONSE, [_current_config_class()], llm_pools_module, executor
    )
    assert len(pool) == 0


@pytest.mark.parametrize("response", [None, _fenced("def test_build_0_0(:\n")])
def test_build_object_pool_without_candidates(response, llm_pools_module):
    executor = _executor()
    assert len(build_object_pool(response, [Config], llm_pools_module, executor)) == 0
    executor.execute_multiple.assert_not_called()


def test_build_object_pool_unparseable_function(llm_pools_module, monkeypatch):
    unparseable = MagicMock(status=llmseeding.ParseStatus.UNPARSEABLE, test_cases=[])
    monkeypatch.setattr(llmseeding, "deserialize_code_to_testcases", lambda *_, **__: unparseable)
    executor = _executor()
    assert len(build_object_pool(OBJECTS_RESPONSE, [Config], llm_pools_module, executor)) == 0


def test_pooled_sequence_is_reusable_test_case():
    sequence = _sequence()
    assert isinstance(sequence.test_case, tc.TestCase)
