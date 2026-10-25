# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for template selection, bounded repair, and seed admission."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.parsing.template_validator import ValidationResult
from pynguin.testcase.testcase import TestCase
from pynguin.utils.generic.genericaccessibleobject import GenericFunction

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def assembler(tmp_path: Path) -> TestCaseAssembler:
    """Build an assembler with isolated persistence and mocked external collaborators."""
    config.configuration.statistics_output.report_dir = str(tmp_path)
    return TestCaseAssembler(MagicMock(), MagicMock(), MagicMock())


@pytest.mark.parametrize("type_name", ["Any", "None", "Unknown", "Optional[Any]", "list[int]"])
def test_cache_key_scope(assembler: TestCaseAssembler, type_name: str) -> None:
    """Scope unresolved types to a parameter and reuse concrete types across methods."""
    expected = "consume.value" if type_name != "list[int]" else type_name
    assert assembler._build_cache_key("consume", "value", type_name) == expected


@pytest.mark.parametrize("header", ["TYPE", "PARAMETER", "VAR"])
def test_split_multiple_variants(assembler: TestCaseAssembler, header: str) -> None:
    """Keep multiple variants per parameter and remove Markdown fences."""
    response = (
        f"--- TEMPLATE FOR {header}: value ---\n```python\nEXECUTION:\nvalue = []\n```\n"
        f"--- TEMPLATE FOR {header}: value ---\nEXECUTION:\nvalue = list()\n"
        f"--- TEMPLATE FOR {header}: ignored ---\nANALYSIS: no execution"
    )
    assert assembler._split_stf_response(response) == {
        "value": ["EXECUTION:\nvalue = []", "EXECUTION:\nvalue = list()"]
    }


def test_split_headerless_response_uses_expected_parameter(assembler: TestCaseAssembler) -> None:
    """Associate a headerless single-parameter response with its requested parameter."""
    assert assembler._split_stf_response("EXECUTION:\nvalue = []", "items") == {
        "items": ["EXECUTION:\nvalue = []"]
    }
    assert assembler._split_stf_response("No template") == {}


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [("int", int), ("float", float), ("bool", bool), ("str", str), ("None", type(None))],
)
def test_primitive_injection(assembler: TestCaseAssembler, type_name: str, expected: type) -> None:
    """Primitive setup allocates a bound variable with correct native type metadata."""
    test_case = TestCase()
    variable = assembler._inject_primitive(test_case, type_name)
    assert test_case.size() == 1
    assert test_case.statements()[0].bound_variable == variable
    assert test_case.statements()[0].bound_type is expected


@pytest.mark.parametrize(
    ("valid", "position", "ordinary", "accepted"),
    [
        (True, None, False, True),
        (False, 2, True, True),
        (False, 1, True, False),
        (False, 2, False, False),
        (False, None, False, False),
    ],
)
def test_seed_admission(
    assembler: TestCaseAssembler,
    *,
    valid: bool,
    position: int | None,
    ordinary: bool,
    accepted: bool,
) -> None:
    """Keep clean seeds and ordinary target-call errors; reject broken setup and timeouts."""
    test_case = MagicMock()
    test_case.size.return_value = 3
    assembler.validator = MagicMock()
    assembler.validator.validate_test_case.return_value = ValidationResult(
        valid, "error", position, ordinary
    )
    seeds = []
    assembler._validate_and_store_tc(test_case, seeds)
    assert seeds == ([test_case] if accepted else [])


def test_repair_exhaustion_does_not_cache(assembler: TestCaseAssembler) -> None:
    """Stop after three repairs and never persist an invalid candidate."""
    candidate = "EXECUTION:\nvalue = missing()"
    assembler.validator = MagicMock()
    assembler.validator.validate_test_case.return_value = ValidationResult(
        is_valid=False, exception="missing"
    )
    assembler.template_manager.get_or_generate_template.return_value = candidate
    target = MagicMock()
    target.callable.__name__ = "consume"
    result = assembler._generate_and_repair_parameter(
        "value", "source", "module.py", target, "consume.value", [candidate], 1, "Any"
    )
    assert result is None
    assert assembler.template_manager.get_or_generate_template.call_count == 3
    assert assembler.type_cache.get("consume.value") is None
    assert not assembler.type_cache.cache_file.exists()
    for call in assembler.template_manager.get_or_generate_template.call_args_list:
        assert "missing" in call.kwargs["error_feedback"]
        assert call.kwargs["n_templates"] == 1


def test_repair_preserves_valid_sibling_candidate(assembler: TestCaseAssembler) -> None:
    """Repair only the failed variant and cache it alongside the original valid variant."""
    good = "EXECUTION:\nvalue = []"
    bad = "EXECUTION:\nvalue = missing()"
    repaired = "EXECUTION:\nvalue = list()"
    assembler.validator = MagicMock()
    assembler.validator.validate_test_case.side_effect = [
        ValidationResult(is_valid=True),
        ValidationResult(is_valid=False, exception="missing constructor"),
        ValidationResult(is_valid=True),
    ]
    assembler.template_manager.get_or_generate_template.return_value = repaired
    target = MagicMock()
    target.callable.__name__ = "consume"
    result = assembler._generate_and_repair_parameter(
        "value", "source", "module.py", target, "consume.value", [good, bad], 2, "Any"
    )
    assert result == [good, repaired]
    assembler.template_manager.get_or_generate_template.assert_called_once()
    feedback = assembler.template_manager.get_or_generate_template.call_args.kwargs[
        "error_feedback"
    ]
    assert bad in feedback
    assert "missing constructor" in feedback
    cached = assembler.type_cache.get("consume.value")
    assert good in cached
    assert repaired in cached
    assert bad not in cached


@pytest.mark.parametrize("inferred", ["int", "string", "boolean"])
def test_inferred_primitive_bypasses_object_validation(
    assembler: TestCaseAssembler, inferred: str
) -> None:
    """Store inferred primitive markers without executing an object setup template."""
    assembler.validator = MagicMock()
    normalized = {"string": "str", "boolean": "bool"}.get(inferred, inferred)
    result = assembler._generate_and_repair_parameter(
        "value",
        "source",
        "module.py",
        MagicMock(),
        "consume.value",
        [f"INFERRED_TYPE: {inferred}\nEXECUTION:\nvalue = INT"],
        1,
        "Any",
    )
    assert result == [f"PRIMITIVE:{normalized}"]
    assert assembler.type_cache.get("consume.value") == result[0]
    assembler.validator.validate_test_case.assert_not_called()


def test_required_parameter_options_form_cartesian_product(assembler: TestCaseAssembler) -> None:
    """Preserve every combination of variants for required parameters."""
    target = MagicMock(spec=GenericFunction)
    target.function_name = "consume"
    target.inferred_signature.original_parameters = {"left": "int", "right": "int"}
    assembler.validator = MagicMock()
    assembler.validator.validate_test_case.return_value = ValidationResult(is_valid=True)
    options = []
    for name in ["left", "right"]:
        variants = []
        for type_name in ["int", "float"]:
            test_case = TestCase()
            variable = assembler._inject_primitive(test_case, type_name)
            variants.append((test_case, name, variable))
        options.append(variants)
    cases = assembler._build_cartesian_product(options, target)
    assert len(cases) == 4
    assert {
        tuple(statement.bound_type for statement in case.statements()[:-1]) for case in cases
    } == {(int, int), (int, float), (float, int), (float, float)}


def test_nonimportable_function_is_skipped_before_generation(assembler: TestCaseAssembler) -> None:
    """Skip anonymous or invalid function identifiers before spending an LLM request."""
    target = MagicMock(spec=GenericFunction)
    target.function_name = "<lambda>"
    assert assembler.assemble_test_cases(target, "source", "module.py") == []
    assembler.template_manager.get_or_generate_template.assert_not_called()
