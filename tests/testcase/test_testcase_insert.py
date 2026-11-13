#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for inserting a self-contained test case into another one."""

from __future__ import annotations

from unittest.mock import MagicMock

import pynguin.testcase.testcase as tc
from tests.fixtures.examples.llm_pools import Config
from tests.testcase._builders import assign, int_stmt, make_test_case, stmt


def test_insert_test_case_renames_and_keeps_attributes_and_keywords():
    host = make_test_case(int_stmt("var_0", 1), stmt("print(var_0)"))
    host.next_var_name()  # var_0 is taken
    other = make_test_case(
        assign("name", "'x'", bound_type=str),
        assign("config", "Config(name=name, limit=2)", bound_type=Config),
        assign("limit", "config.limit", bound_type=int),
    )
    other.get_statement(1).assertions.append(MagicMock())
    other.external_imports.add("import os")

    rename = host.insert_test_case(other, 1)

    assert rename == {"name": "var_1", "config": "var_2", "limit": "var_3"}
    assert host.size() == 5
    assert host.to_code().splitlines() == [
        "var_0 = 1",
        "var_1 = 'x'",
        "var_2 = Config(name=var_1, limit=2)",
        "var_3 = var_2.limit",
        "print(var_0)",
    ]
    assert host.get_statement(2).assertions == []
    assert host.variables_of_type(Config) == ["var_2"]
    assert "import os" in host.external_imports
    # The source test case is left untouched.
    assert other.get_statement(0).bound_variable == "name"


def test_insert_test_case_copies_statements_without_binding():
    host = tc.TestCase()
    other = make_test_case(stmt("print(1)"))
    assert host.insert_test_case(other, 0) == {}
    assert host.to_code() == "print(1)\n"
