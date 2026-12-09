#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Integration test: the search reads properties to cover their getters (#359)."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pynguin.configuration as config
from pynguin.generator import ReturnCode, run_pynguin, set_configuration

if TYPE_CHECKING:
    from pathlib import Path

_MODULE = "pynguin_property_getter_sut"

_SOURCE = """
class Temperature:
    def __init__(self, celsius: float):
        self._celsius = celsius

    @property
    def fahrenheit(self) -> float:
        if self._celsius < -273.15:
            raise ValueError("below absolute zero")
        return self._celsius * 9 / 5 + 32
"""


def test_run_pynguin_reads_property_to_cover_its_getter(tmp_path: Path) -> None:
    """With field statements on, an exported test reads ``fahrenheit``."""
    project = tmp_path / "project"
    project.mkdir()
    (project / f"{_MODULE}.py").write_text(_SOURCE)
    output = tmp_path / "out"
    conf = config.Configuration(
        algorithm=config.Algorithm.DYNAMOSA,
        project_path=str(project),
        test_case_output=config.TestCaseOutputConfiguration(output_path=str(output)),
        module_name=_MODULE,
        seeding=config.SeedingConfiguration(seed=0),
    )
    conf.stopping.maximum_search_time = 10
    conf.test_creation.generate_field_statements = True
    conf.test_case_output.assertion_generation = config.AssertionGenerator.NONE
    set_configuration(conf)
    try:
        assert run_pynguin() == ReturnCode.OK
        exported = (output / f"test_{_MODULE}.py").read_text()
        assert ".fahrenheit" in exported
    finally:
        sys.modules.pop(_MODULE, None)
        if str(project) in sys.path:
            sys.path.remove(str(project))
