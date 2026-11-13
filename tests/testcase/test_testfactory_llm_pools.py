#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the test factory's use of the LLM constant and object pools."""

from __future__ import annotations

from unittest import mock
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
import pynguin.testcase.testcase as tc
import pynguin.testcase.testfactory as tf
from pynguin.analyses.constants import ConstantPool, DelegatingConstantProvider
from pynguin.analyses.module import ModuleTestCluster
from pynguin.analyses.typesystem import Instance, TypeInfo, TypeSystem
from pynguin.large_language_model.llmseeding import LLMObjectPool, PooledSequence
from tests.fixtures.examples.llm_pools import Config
from tests.testcase._builders import assign, make_test_case


def _factory(generators=()) -> tf.TestFactory:
    cluster = MagicMock(ModuleTestCluster)
    cluster.type_system = TypeSystem()
    cluster.get_generators_for = lambda _: list(generators)
    return tf.TestFactory(cluster)


def _pool() -> LLMObjectPool:
    pool = LLMObjectPool()
    pool.add(
        Config,
        PooledSequence(
            make_test_case(
                assign("name", "'open sesame'", bound_type=str),
                assign("config", "Config(name, 4242)", bound_type=Config),
            ),
            "config",
        ),
    )
    return pool


def test_object_pool_defaults_to_none():
    assert _factory().object_pool is None


def test_add_constant_pool_takes_precedence_with_probability():
    factory = _factory()
    pool = ConstantPool()
    pool.add_constant(4242)
    factory.add_constant_pool(pool, 1.0)
    provider = factory._constant_provider
    assert isinstance(provider, DelegatingConstantProvider)
    assert provider.get_constant_for(int) == 4242
    assert provider.get_constant_for(str) is None


def test_create_or_reuse_var_uses_object_pool(monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "llm_object_pool_reuse_probability", 1.0
    )
    factory = _factory()
    factory.object_pool = _pool()
    test_case = tc.TestCase()
    test_case.next_var_name()

    name, cursor = factory._create_or_reuse_var(test_case, Instance(TypeInfo(Config)), Config, 0, 0)

    assert name == "var_2"
    assert cursor == 2
    assert test_case.to_code().splitlines() == [
        "var_1 = 'open sesame'",
        "var_2 = Config(var_1, 4242)",
    ]
    assert factory.object_pool is not None
    assert factory.object_pool.used == 1


@pytest.mark.parametrize("probability", [0.0, 0.5])
def test_create_or_reuse_var_skips_object_pool_by_probability(monkeypatch, probability):
    monkeypatch.setattr(
        config.configuration.large_language_model,
        "llm_object_pool_reuse_probability",
        probability,
    )
    factory = _factory()
    factory.object_pool = _pool()
    test_case = tc.TestCase()
    with mock.patch.object(tf.randomness, "next_float", return_value=0.5):
        name, _ = factory._create_or_reuse_var(test_case, Instance(TypeInfo(Config)), Config, 0, 0)
    assert name is None
    assert test_case.size() == 0


def test_create_or_reuse_var_without_matching_sequence(monkeypatch):
    monkeypatch.setattr(
        config.configuration.large_language_model, "llm_object_pool_reuse_probability", 1.0
    )
    factory = _factory()
    factory.object_pool = LLMObjectPool()
    name, _ = factory._create_or_reuse_var(tc.TestCase(), Instance(TypeInfo(Config)), Config, 0, 0)
    assert name is None


def test_create_var_of_type_uses_object_pool_for_receivers(monkeypatch):
    # Method receivers are created via _create_var_of_type directly.
    monkeypatch.setattr(
        config.configuration.large_language_model, "llm_object_pool_reuse_probability", 1.0
    )
    factory = _factory()
    factory.object_pool = _pool()
    test_case = tc.TestCase()

    name, cursor = factory._create_var_of_type(test_case, Instance(TypeInfo(Config)), Config, 0, 0)

    assert name == "var_1"
    assert cursor == 2
    assert factory.object_pool is not None
    assert factory.object_pool.used == 1
