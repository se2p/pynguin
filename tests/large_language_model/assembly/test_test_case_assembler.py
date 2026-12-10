# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for template selection, bounded repair, and seed admission."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import libcst as cst
import pytest
from tests.fixtures.cluster.properties import Temperature

import pynguin.configuration as config
from pynguin.analyses.constants import EmptyConstantProvider
from pynguin.analyses.module import generate_test_cluster
from pynguin.analyses.typesystem import ANY, InferredSignature, Instance, TypeInfo, TypeSystem
from pynguin.ga.operators.mutation import TestCaseMutation
from pynguin.ga.testcasechromosome import TestCaseChromosome
from pynguin.large_language_model.assembly.test_case_assembler import TestCaseAssembler
from pynguin.large_language_model.parsing.template_validator import ValidationResult
from pynguin.large_language_model.targets import property_targets
from pynguin.testcase.testcase import UNTRACKED_LLM_LINEAGE, Statement, TestCase
from pynguin.testcase.testfactory import TestFactory
from pynguin.utils.generic.genericaccessibleobject import (
    GenericConstructor,
    GenericField,
    GenericFunction,
    GenericMethod,
)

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
    target = _function_argument_target(_ordinary_target)
    expected = (
        f"target:{_ordinary_target.__module__}.{_ordinary_target.__qualname__}.value"
        if type_name != "list[int]"
        else type_name
    )
    assert assembler._build_cache_key(target, "value", type_name) == expected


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
    [
        ("int", int),
        ("float", float),
        ("bool", bool),
        ("str", str),
        ("None", type(None)),
        ("bytes", bytes),
        ("complex", complex),
        ("type", type),
    ],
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


@pytest.mark.parametrize("inferred", ["int", "string", "boolean", "bytes", "complex", "type"])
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
    assembler.validator.validate_test_case = MagicMock(return_value=ValidationResult(is_valid=True))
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


@pytest.mark.parametrize(("name", "expected"), [("<lambda>", False), ("target", True)])
def test_can_assemble_requires_importable_function_name(
    assembler: TestCaseAssembler, name: str, *, expected: bool
) -> None:
    """A function is callable from an assembled test case only by a valid name."""
    target = MagicMock(spec=GenericFunction)
    target.function_name = name
    assert assembler.can_assemble(target) is expected


def test_can_assemble_methods(receiver_assembler) -> None:
    """Methods are called through their receiver, whatever their name."""
    assert receiver_assembler.can_assemble(_receiver_method("instance"))


class RequiredReceiver:
    def __init__(self, callback):
        """Require a callback so parameterless construction is invalid."""
        self.callback = callback

    def consume(self):
        return self.callback()

    @classmethod
    def class_target(cls):
        return cls.__name__

    @staticmethod
    def static_target():
        return 1


class EmptyReceiver:
    def consume(self):
        return 1


GOOD = (
    "--- TEMPLATE FOR PARAMETER: self ---\n"
    "INFERRED_TYPE: RequiredReceiver\nEXECUTION:\n"
    "callback_0 = lambda: True\nself_0 = RequiredReceiver(callback_0)\n"
    "PLACEHOLDERS:\n"
)


BAD = GOOD.replace("RequiredReceiver(callback_0)", "RequiredReceiver()")


def _receiver_validation(test_case):
    """Execute the actual parsed/assembled statements without instrumenting a SUT."""
    namespace = {"RequiredReceiver": RequiredReceiver, "EmptyReceiver": EmptyReceiver}
    namespace["sut"] = SimpleNamespace(
        RequiredReceiver=RequiredReceiver, EmptyReceiver=EmptyReceiver
    )
    for position, statement in enumerate(test_case.statements()):
        try:
            code = compile(cst.Module([statement.node]).code, "<receiver-test>", "exec")
            exec(code, namespace)  # noqa: S102 -- execute fixed, local test fixtures only
        except (TypeError, NameError, AttributeError) as error:  # noqa: PERF203
            return SimpleNamespace(
                is_valid=False,
                exception=str(error),
                exception_position=position,
                ordinary_runtime_exception=True,
            )
    return SimpleNamespace(
        is_valid=True, exception=None, exception_position=None, ordinary_runtime_exception=False
    )


def _receiver_method(kind="instance", owner_class=RequiredReceiver):
    target = MagicMock(spec=GenericMethod)
    target.owner.name = owner_class.__name__
    target.owner.full_name = f"{owner_class.__module__}.{owner_class.__qualname__}"
    target.owner.raw_type = owner_class
    target.instantiated_owner = None
    target.is_static.return_value = kind == "static"
    target.is_classmethod.return_value = kind == "class"
    name = {"instance": "consume", "class": "class_target", "static": "static_target"}[kind]
    target.callable = getattr(owner_class, name)
    target.method_name = name
    target.inferred_signature.original_parameters = {}
    target.generated_type.return_value = None
    return target


@pytest.fixture
def receiver_assembler(tmp_path, monkeypatch):
    monkeypatch.setattr(config.configuration.statistics_output, "report_dir", str(tmp_path))
    monkeypatch.setattr(config.configuration.large_language_model, "logos_n_templates", 1)
    monkeypatch.setattr(config.configuration, "module_name", __name__)
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    manager = MagicMock()
    manager.get_or_generate_template.return_value = GOOD
    result = TestCaseAssembler(MagicMock(), manager, MagicMock())
    result.validator = MagicMock()
    result.validator.validate_test_case.side_effect = _receiver_validation
    return result


def test_required_constructor_receiver_is_generated_and_executed(receiver_assembler):
    target = _receiver_method()
    original = dict(target.inferred_signature.original_parameters)
    cases = receiver_assembler.assemble_test_cases(
        target, inspect.getsource(RequiredReceiver), "sut.py"
    )
    assert len(cases) == 1
    assert _receiver_validation(cases[0]).is_valid
    assert ".consume(" in cases[0].to_code()
    assert "RequiredReceiver()" not in cases[0].to_code()
    assert target.inferred_signature.original_parameters == original
    request = receiver_assembler.template_manager.get_or_generate_template.call_args.kwargs
    assert request["unknown_parameters"] == ["self"]
    assert "callback" in request["parameter_context"]["self"]


def test_receiver_repair_preserves_type_context(receiver_assembler):
    receiver_assembler.template_manager.get_or_generate_template.side_effect = [BAD, GOOD]
    assert len(receiver_assembler.assemble_test_cases(_receiver_method(), "source", "sut.py")) == 1
    request = receiver_assembler.template_manager.get_or_generate_template.call_args.kwargs
    assert "callback" in request["error_feedback"]
    assert "RequiredReceiver" in request["parameter_context"]["self"]


def test_exhausted_receiver_repair_produces_no_seed(receiver_assembler):
    receiver_assembler.template_manager.get_or_generate_template.return_value = BAD
    assert receiver_assembler.assemble_test_cases(_receiver_method(), "source", "sut.py") == []
    assert receiver_assembler.template_manager.get_or_generate_template.call_count == 4


@pytest.mark.parametrize("kind", ["class", "static"])
def test_class_and_static_targets_do_not_construct_receiver(receiver_assembler, kind):
    cases = receiver_assembler.assemble_test_cases(_receiver_method(kind), "source", "sut.py")
    assert len(cases) == 1
    assert _receiver_validation(cases[0]).is_valid
    receiver_assembler.template_manager.get_or_generate_template.assert_not_called()
    assert "RequiredReceiver()" not in cases[0].to_code()


def test_no_argument_owner_still_uses_validated_setup(receiver_assembler):
    receiver_assembler.template_manager.get_or_generate_template.return_value = GOOD.replace(
        "callback_0 = lambda: True\nself_0 = RequiredReceiver(callback_0)",
        "self_0 = EmptyReceiver()",
    )
    cases = receiver_assembler.assemble_test_cases(
        _receiver_method(owner_class=EmptyReceiver), "source", "sut.py"
    )
    assert len(cases) == 1
    assert _receiver_validation(cases[0]).is_valid


def test_missing_receiver_never_falls_back_to_invalid_constructor(receiver_assembler):
    assert receiver_assembler._assemble_tc({}, _receiver_method()) is None


def test_receiver_stays_required_and_signature_is_unchanged(receiver_assembler):
    target = _receiver_method()
    parameters = receiver_assembler._get_setup_parameters(target)
    options = [[(MagicMock(), "self", "receiver")]]
    required, optional, _ = receiver_assembler._prepare_param_options(
        parameters,
        options,
        {"self": inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None)},
    )
    assert required == ["self"]
    assert optional == []
    assert target.inferred_signature.original_parameters == {}


def test_constructor_does_not_receive_synthetic_self(receiver_assembler):
    target = MagicMock(spec=GenericConstructor)
    target.inferred_signature.original_parameters = {"callback": object()}
    assert set(receiver_assembler._get_setup_parameters(target)) == {"callback"}


def _variadic_target(*values, **options):
    return values, options


def _mixed_target(first, /, second, *values, enabled=True, **options):
    return first, second, values, enabled, options


def _ordinary_target(first, *, enabled=True):
    return first, enabled


class VariadicReceiver:
    def __init__(self, callback):
        """Store a callback requiring valid receiver construction."""
        self.callback = callback

    def get(self, *args):
        return self.callback(*args)


class VariadicConstructor:
    def __init__(self, *values, **options):
        """Record unpacked positional and keyword arguments."""
        self.values = values
        self.options = options


def _execute_target_statement(assembler, target, variables, namespace, monkeypatch):
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    statement = assembler._create_target_call_statement(target, variables, TestCase())
    assert statement is not None
    code = cst.Module([statement.node]).code
    exec(compile(code, "<argument-test>", "exec"), namespace)  # noqa: S102
    return namespace[statement.bound_variable], code


def _function_argument_target(function):
    target = MagicMock(spec=GenericFunction)
    target.callable = function
    target.function_name = "target"
    target.generated_type.return_value = None
    return target


@pytest.mark.parametrize("values", [(), (1,), (1, 2)])
def test_variadic_function_unpacks_collections(assembler, monkeypatch, values):
    target = _function_argument_target(_variadic_target)
    result, code = _execute_target_statement(
        assembler,
        target,
        {"values": "values_0", "options": "options_0"},
        {
            "sut": SimpleNamespace(target=_variadic_target),
            "values_0": values,
            "options_0": {"label": "example"},
        },
        monkeypatch,
    )
    assert result == (values, {"label": "example"})
    assert "*values_0" in code
    assert "**options_0" in code
    assert "values =" not in code
    assert "options =" not in code


def test_mixed_arguments_follow_signature_order(assembler, monkeypatch):
    target = _function_argument_target(_mixed_target)
    # Deliberately shuffled bindings: assembly order is not the call signature.
    variables = {
        "options": "options_0",
        "enabled": "enabled_0",
        "values": "values_0",
        "second": "second_0",
        "first": "first_0",
    }
    namespace = {
        "sut": SimpleNamespace(target=_mixed_target),
        "first_0": 1,
        "second_0": 2,
        "values_0": (3, 4),
        "enabled_0": False,
        "options_0": {"label": "example"},
    }
    result, _ = _execute_target_statement(assembler, target, variables, namespace, monkeypatch)
    assert result == (1, 2, (3, 4), False, {"label": "example"})


def test_ordinary_and_keyword_only_arguments_stay_keywords(assembler, monkeypatch):
    target = _function_argument_target(_ordinary_target)
    result, code = _execute_target_statement(
        assembler,
        target,
        {"first": "first_0", "enabled": "enabled_0"},
        {"sut": SimpleNamespace(target=_ordinary_target), "first_0": 5, "enabled_0": False},
        monkeypatch,
    )
    assert result == (5, False)
    assert "first = first_0" in code
    assert "enabled = enabled_0" in code


def test_positional_only_argument_without_varargs(assembler, monkeypatch):
    def positional(first, /, *, enabled=True):
        return first, enabled

    target = _function_argument_target(positional)
    result, code = _execute_target_statement(
        assembler,
        target,
        {"first": "first_0", "enabled": "enabled_0"},
        {"sut": SimpleNamespace(target=positional), "first_0": 5, "enabled_0": False},
        monkeypatch,
    )
    assert result == (5, False)
    assert "first =" not in code


@pytest.mark.parametrize("values", [(), (1, 2)])
def test_instance_receiver_with_star_args(assembler, monkeypatch, values):
    target = MagicMock(spec=GenericMethod)
    target.callable = VariadicReceiver.get
    target.method_name = "get"
    target.is_static.return_value = False
    target.is_classmethod.return_value = False
    target.generated_type.return_value = None
    receiver = VariadicReceiver(lambda *args: args)
    result, code = _execute_target_statement(
        assembler,
        target,
        {"self": "receiver_0", "args": "args_0"},
        {"receiver_0": receiver, "args_0": values},
        monkeypatch,
    )
    assert result == values
    assert "receiver_0.get(*args_0)" in code
    assert "self =" not in code


def test_constructor_unpacks_variadic_arguments(assembler, monkeypatch):
    target = MagicMock(spec=GenericConstructor)
    target.owner.name = "VariadicConstructor"
    target.callable = VariadicConstructor.__init__
    target.generated_type.return_value = None
    result, _ = _execute_target_statement(
        assembler,
        target,
        {"values": "values_0", "options": "options_0"},
        {
            "sut": SimpleNamespace(VariadicConstructor=VariadicConstructor),
            "values_0": (1, 2),
            "options_0": {"label": "example"},
        },
        monkeypatch,
    )
    assert result.values == (1, 2)
    assert result.options == {"label": "example"}


def test_unavailable_signature_preserves_keyword_fallback(assembler, monkeypatch):
    target = _function_argument_target(_ordinary_target)
    monkeypatch.setattr(assembler, "_get_signature_parameters", lambda _: {})
    result, _ = _execute_target_statement(
        assembler,
        target,
        {"first": "first_0"},
        {"sut": SimpleNamespace(target=_ordinary_target), "first_0": 5},
        monkeypatch,
    )
    assert result == (5, True)


def _parse_setup(assembler, code):
    setup = TestCase()
    for statement in assembler.parser.parse_content(f"EXECUTION:\n{code}\nPLACEHOLDERS:\n"):
        setup.add_statement(statement)
    return setup


def _execute_setup_code(code, namespace=None):
    namespace = {} if namespace is None else namespace
    exec(compile(code, "<fixed-setup-fixture>", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize(
    "code",
    [
        "value = 0\nvalue = value + 1900\nresult = value\n",
        "value = 1\ndef read():\n    return value\nvalue = 2\nresult = read()\n",
        "value = 10\nfunction = lambda value: value + 1\nresult = function(2)\n",
        "value = 10\nresult = [value for value in range(3)]\n",
        "value = 10\nclass Holder:\n    value = 3\n"
        "    def get(self, value):\n        return self.value + value\n"
        "result = Holder().get(value=2)\n",
        "value = 1\ndef change():\n    global value\n    value += 1\nchange()\nresult = value\n",
        "values = []\nfor index in range(3):\n    values.append(index)\nresult = values\n",
        "value = 1\ndel value\nresult = True\n",
        "import math\nresult = math.sqrt(4)\n",
        "from math import sqrt\nresult = sqrt(4)\n",
        "import os.path\nresult = (os.name, os.path.basename('/a/b'))\n",
    ],
)
def test_setup_copy_preserves_execution_and_scopes(assembler, code):
    setup = _parse_setup(assembler, code)
    before = setup.to_code()
    expected = _execute_setup_code(before)["result"]
    combined = TestCase()
    result_variable = assembler._append_setup(combined, setup, "result")
    assert _execute_setup_code(combined.to_code())[result_variable] == expected
    assert setup.to_code() == before


def test_setup_copy_keeps_attribute_and_keyword_names(assembler):
    code = (
        "value = 5\nobj = type('Holder', (), {})()\nobj.value = value\n"
        "result = dict(value=obj.value)\n"
    )
    setup = _parse_setup(assembler, code)
    combined = TestCase()
    result_variable = assembler._append_setup(combined, setup, "result")
    assert _execute_setup_code(combined.to_code())[result_variable] == {"value": 5}
    assert ".value" in combined.to_code()
    assert "value=" in combined.to_code()


def test_two_setups_with_same_names_remain_independent(assembler):
    first = _parse_setup(assembler, "value = 1\nresult = [value]\n")
    second = _parse_setup(assembler, "value = 2\nresult = [value]\n")
    combined = TestCase()
    first_variable = assembler._append_setup(combined, first, "result")
    second_variable = assembler._append_setup(combined, second, "result")
    namespace = _execute_setup_code(combined.to_code())
    assert first_variable != second_variable
    assert namespace[first_variable] == [1]
    assert namespace[second_variable] == [2]


def test_import_aliases_and_deferred_callbacks_do_not_interfere(assembler):
    first = _parse_setup(assembler, "import math as shared\ncallback = lambda: shared.sqrt(4)\n")
    second = _parse_setup(assembler, "import cmath as shared\ncallback = lambda: shared.sqrt(4)\n")
    combined = TestCase()
    first_variable = assembler._append_setup(combined, first, "callback")
    second_variable = assembler._append_setup(combined, second, "callback")
    namespace = _execute_setup_code(combined.to_code())
    assert type(namespace[first_variable]()) is float
    assert type(namespace[second_variable]()) is complex


def test_helper_definitions_do_not_overwrite_previous_setup(assembler):
    first = _parse_setup(assembler, "def helper():\n    return 1\ncallback = lambda: helper()\n")
    second = _parse_setup(assembler, "def helper():\n    return 2\ncallback = lambda: helper()\n")
    combined = TestCase()
    first_variable = assembler._append_setup(combined, first, "callback")
    second_variable = assembler._append_setup(combined, second, "callback")
    namespace = _execute_setup_code(combined.to_code())
    assert namespace[first_variable]() == 1
    assert namespace[second_variable]() == 2


def test_setup_copy_avoids_existing_manually_added_binding(assembler):
    combined = TestCase()
    for statement in assembler.parser.parse_content("EXECUTION:\nvar_0 = 99\n"):
        combined.add_statement(statement)
    setup = _parse_setup(assembler, "result = 1\n")
    result_variable = assembler._append_setup(combined, setup, "result")
    namespace = _execute_setup_code(combined.to_code())
    assert namespace["var_0"] == 99
    assert namespace[result_variable] == 1


def test_setup_copy_preserves_selected_binding_and_metadata(assembler):
    setup = _parse_setup(assembler, "result = INT\nhelper = STRING\n")
    original = setup.statements()[0]
    accessible = MagicMock()
    original.accessible = accessible
    combined = TestCase()
    result_variable = assembler._append_setup(combined, setup, "result")
    assert _execute_setup_code(combined.to_code())[result_variable] == 0
    assert combined.statements()[0].bound_type is int
    assert combined.statements()[0].accessible is accessible
    assert combined.statements()[0] is not original


def test_assembly_uses_logos_setup_copier_not_general_append(assembler, monkeypatch):
    def general_append_must_not_run(*_args):
        pytest.fail("LOGOS assembly must not use the general crossover copier")

    monkeypatch.setattr(TestCase, "append_test_case", general_append_must_not_run)
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    target = _function_argument_target(_ordinary_target)
    setup = _parse_setup(assembler, "value = 0\nvalue = value + 1900\nresult = value\n")
    test_case = assembler._assemble_tc({"first": (setup, "first", "result")}, target)
    assert test_case is not None
    namespace = _execute_setup_code(
        test_case.to_code(), {"sut": SimpleNamespace(target=_ordinary_target)}
    )
    assert namespace[test_case.statements()[-1].bound_variable] == (1900, True)


def _default_delta_target(required, first=10, second=20, third=30, fourth=40):
    return required, first, second, third, fourth


def _default_variants(assembler, name, values):
    return [(_parse_setup(assembler, f"value = {value!r}\n"), name, "value") for value in values]


def test_delta_basis_and_pairs_use_defaults_without_full_product(assembler, monkeypatch):
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    target = _function_argument_target(_default_delta_target)
    names = ["required", "first", "second", "third", "fourth"]
    target.inferred_signature.original_parameters = dict.fromkeys(names, "int")
    options = [_default_variants(assembler, "required", [7])]
    options.extend(_default_variants(assembler, name, [1, 2, 3]) for name in names[1:])
    assembler.validator.validate_test_case = MagicMock(return_value=ValidationResult(is_valid=True))
    cases = assembler._build_cartesian_product(options, target)
    # Basis + four single deltas + six pairs, with three options per selected argument.
    assert len(cases) == 1 + 4 * 3 + 6 * 9
    results = [
        _execute_setup_code(case.to_code(), {"sut": SimpleNamespace(target=_default_delta_target)})[
            case.statements()[-1].bound_variable
        ]
        for case in cases
    ]
    assert results[0] == (7, 10, 20, 30, 40)
    assert (7, 1, 20, 30, 40) in results
    assert (7, 10, 1, 30, 40) in results
    assert all(
        sum(value != default for value, default in zip(result[1:], (10, 20, 30, 40), strict=True))
        <= 2
        for result in results
    )
    assert all("None" not in case.to_code() for case in cases)


def test_nullable_parameter_without_default_is_required(assembler):
    def target_function(value: int | None, limit=10):
        return value, limit

    target = _function_argument_target(target_function)
    parameters = {"value": "Optional[int]", "limit": "int"}
    target.inferred_signature.original_parameters = parameters
    required, optional, _ = assembler._prepare_param_options(
        parameters, [[], []], inspect.signature(target_function).parameters
    )
    assert required == ["value"]
    assert optional == ["limit"]
    assert assembler._build_cartesian_product([[], []], target) == []


def test_optional_without_generated_setup_still_uses_default(assembler, monkeypatch):
    def default_only(limit=10):
        return limit

    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    target = _function_argument_target(default_only)
    param_type = MagicMock()
    param_type.accept.return_value = False
    target.inferred_signature.original_parameters = {"limit": param_type}
    assembler.template_manager.get_or_generate_template.return_value = None
    assembler.validator.validate_test_case = MagicMock(return_value=ValidationResult(is_valid=True))
    cases = assembler.assemble_test_cases(target, "source", "sut.py")
    assert len(cases) == 1
    assert "limit" not in cases[0].to_code()
    namespace = _execute_setup_code(
        cases[0].to_code(), {"sut": SimpleNamespace(target=default_only)}
    )
    assert namespace[cases[0].statements()[-1].bound_variable] == 10


def test_default_none_is_omitted_rather_than_a_synthetic_setup(assembler, monkeypatch):
    def default_none(value=None):
        return value

    target = _function_argument_target(default_none)
    target.inferred_signature.original_parameters = {"value": "Optional[int]"}
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    assembler.validator.validate_test_case = MagicMock(return_value=ValidationResult(is_valid=True))
    cases = assembler._build_cartesian_product([[]], target)
    assert len(cases) == 1
    assert cases[0].size() == 1
    namespace = _execute_setup_code(
        cases[0].to_code(), {"sut": SimpleNamespace(target=default_none)}
    )
    assert namespace[cases[0].statements()[-1].bound_variable] is None


def test_varargs_do_not_fill_omitted_positional_defaults(assembler, monkeypatch):
    default_object = object()

    def with_default(first=default_object, *values, enabled=True):
        return first, values, enabled

    target = _function_argument_target(with_default)
    result, _ = _execute_target_statement(
        assembler,
        target,
        {"values": "values_0", "enabled": "enabled_0"},
        {"sut": SimpleNamespace(target=with_default), "values_0": (1, 2), "enabled_0": False},
        monkeypatch,
    )
    assert result[0] is default_object
    assert result[1:] == ((1, 2), False)


def test_positional_only_gap_uses_actual_default(assembler, monkeypatch):
    def positional(first=10, second=20, /):
        return first, second

    target = _function_argument_target(positional)
    result, _ = _execute_target_statement(
        assembler,
        target,
        {"second": "second_0"},
        {"sut": SimpleNamespace(target=positional), "second_0": 99},
        monkeypatch,
    )
    assert result == (10, 99)


@pytest.mark.parametrize("raw_type", [int, float, bool, str, bytes, complex, type])
def test_required_primitive_parameters_produce_executable_candidates(
    assembler: TestCaseAssembler, monkeypatch: pytest.MonkeyPatch, raw_type: type
) -> None:
    """Every built-in primitive reaches the target without LLM object construction."""
    target = _function_argument_target(_ordinary_target)
    target.inferred_signature.original_parameters = {
        "first": TypeSystem().convert_type_hint(raw_type)
    }
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )

    def validate(test_case):
        namespace = _execute_setup_code(
            test_case.to_code(), {"sut": SimpleNamespace(target=_ordinary_target)}
        )
        result = namespace[test_case.statements()[-1].bound_variable]
        assert type(result[0]) is raw_type
        return ValidationResult(is_valid=True)

    assembler.validator.validate_test_case = MagicMock(side_effect=validate)
    cases = assembler.assemble_test_cases(target, "source", "sut.py")
    assert len(cases) == 1
    assert cases[0].statements()[0].bound_type is raw_type
    assembler.validator.validate_test_case.assert_called_once()
    assembler.template_manager.get_or_generate_template.assert_not_called()


@pytest.mark.parametrize("raw_type", [bytes, complex, type])
@pytest.mark.parametrize("cached", [False, True])
def test_primitive_markers_produce_executable_required_candidates(
    assembler: TestCaseAssembler,
    monkeypatch: pytest.MonkeyPatch,
    raw_type: type,
    *,
    cached: bool,
) -> None:
    """Freshly inferred and cached primitive markers both survive full assembly."""
    target = _function_argument_target(_ordinary_target)
    target.inferred_signature.original_parameters = {"first": ANY}
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.get_module_alias",
        lambda _: "sut",
    )
    key = assembler._build_cache_key(target, "first", "Any")
    if cached:
        assembler.type_cache.set(key, f"PRIMITIVE:{raw_type.__name__}")
    else:
        assembler.template_manager.get_or_generate_template.return_value = (
            f"--- TEMPLATE FOR PARAMETER: first ---\n"
            f"INFERRED_TYPE: {raw_type.__name__}\nEXECUTION:\nvalue = unused()"
        )
    assembler.validator.validate_test_case = MagicMock(return_value=ValidationResult(is_valid=True))
    cases = assembler.assemble_test_cases(target, "source", "sut.py")
    assert len(cases) == 1
    namespace = _execute_setup_code(
        cases[0].to_code(), {"sut": SimpleNamespace(target=_ordinary_target)}
    )
    assert type(namespace[cases[0].statements()[-1].bound_variable][0]) is raw_type
    assert assembler.type_cache.get(key) == f"PRIMITIVE:{raw_type.__name__}"
    if cached:
        assembler.template_manager.get_or_generate_template.assert_not_called()
    else:
        assembler.template_manager.get_or_generate_template.assert_called_once()


@pytest.mark.parametrize("type_name", ["print", "constraint", "integer_wrapper", "list[int]"])
def test_primitive_names_do_not_match_substrings(
    assembler: TestCaseAssembler, type_name: str
) -> None:
    """Unrelated type names must not silently become int or str values."""
    test_case = TestCase()
    assert assembler._inject_primitive(test_case, type_name) is None
    assert test_case.size() == 0


@pytest.mark.parametrize("class_type", [int, bytes, type(None), RequiredReceiver])
def test_parameterized_type_uses_the_requested_class(
    assembler: TestCaseAssembler, class_type: type
) -> None:
    """A type[T] argument is a class object compatible with T, not an arbitrary int."""
    parameter = Instance(TypeInfo(type), (Instance(TypeInfo(class_type)),))
    test_case = TestCase()
    variable = assembler._inject_primitive(test_case, parameter)
    assert variable is not None
    assert _execute_setup_code(test_case.to_code())[variable] is class_type
    assert test_case.statements()[0].bound_type is type


def test_unimportable_type_constraint_uses_template_generation(
    assembler: TestCaseAssembler,
) -> None:
    """Do not bypass templates when type[T] has no importable class expression."""

    class LocalClass:
        pass

    parameter = Instance(TypeInfo(type), (Instance(TypeInfo(LocalClass)),))
    assert not assembler._is_injectable_primitive(parameter)
    assert assembler._get_missing_cache_parameters(
        _function_argument_target(_ordinary_target), {"value": parameter}
    ) == ["value"]


@pytest.mark.parametrize("unresolved", ["Any", "None", "Unknown", "Optional[Any]"])
def test_unresolved_cache_keys_separate_modules_and_owner_classes(
    assembler: TestCaseAssembler,
    unresolved: str,
) -> None:
    """Same method/parameter names on unrelated owners must not share fallback entries."""
    keys = []
    for module, name in [("first", "Reader"), ("second", "Reader"), ("first", "Writer")]:
        owner = type(name, (), {"__module__": module})
        target = MagicMock(spec=GenericMethod)
        target.callable = RequiredReceiver.consume
        target.method_name = "consume"
        target.owner = TypeInfo(owner)
        keys.append(assembler._build_cache_key(target, "value", unresolved))
    assert len(set(keys)) == 3
    assembler.type_cache.set(keys[0], "PRIMITIVE:bytes")
    assert assembler.type_cache.get(keys[1]) is None
    assert assembler.type_cache.get(keys[2]) is None


def test_unresolved_cache_keys_separate_function_modules(assembler: TestCaseAssembler) -> None:
    """Functions named consume in different modules have separate unresolved parameters."""
    targets = []
    for module in ["first", "second"]:
        target = MagicMock(spec=GenericFunction)
        target.callable = SimpleNamespace(
            __name__="consume", __qualname__="consume", __module__=module
        )
        targets.append(target)
    assert assembler._build_cache_key(targets[0], "value", "Any") != assembler._build_cache_key(
        targets[1], "value", "Any"
    )


def test_concrete_type_cache_reuses_templates_across_targets(assembler: TestCaseAssembler) -> None:
    """Concrete object setups remain reusable across different methods and parameters."""
    concrete = Instance(TypeInfo(list), (Instance(TypeInfo(int)),))
    first = _function_argument_target(_ordinary_target)
    second = _function_argument_target(_variadic_target)
    first_key = assembler._build_cache_key(first, "first", str(concrete))
    second_key = assembler._build_cache_key(second, "values", str(concrete))
    assert first_key == second_key
    assembler.type_cache.set(
        first_key, "--- TEMPLATE FOR TYPE: list[int] ---\nEXECUTION:\nvalue = []"
    )
    assert assembler._get_missing_cache_parameters(second, {"values": concrete}) == []
    options = assembler._process_single_parameter(
        "values", concrete, "_variadic_target", "source", "sut.py", second, [], {}, 1
    )
    assert len(options) == 1
    assembler.template_manager.get_or_generate_template.assert_not_called()


def test_concrete_class_names_are_module_qualified(assembler: TestCaseAssembler) -> None:
    """Classes sharing a short name in different modules do not share a type key."""
    target = _function_argument_target(_ordinary_target)
    classes = [type("Reader", (), {"__module__": module}) for module in ["first", "second"]]
    keys = [
        assembler._build_cache_key(target, "value", str(Instance(TypeInfo(cls)))) for cls in classes
    ]
    assert keys == ["first.Reader", "second.Reader"]


def test_legacy_unqualified_fallback_is_not_reused(assembler: TestCaseAssembler) -> None:
    """Ambiguous entries from the old disk cache cannot satisfy a scoped lookup."""
    target = _function_argument_target(_ordinary_target)
    assembler.type_cache.set(f"{_ordinary_target.__name__}.first", "PRIMITIVE:bytes")
    assert assembler._get_missing_cache_parameters(target, {"first": ANY}) == ["first"]


@pytest.mark.parametrize("kind", ["constructor", "method"])
def test_generation_and_repair_identify_target_owner(
    assembler: TestCaseAssembler,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """All requests identify the owner even for a callable inherited from a base."""
    targets = []
    # Both owners use the same underlying base callable; __qualname__ alone would
    # identify the base, and __name__ would identify neither concrete owner.
    for owner_name in ["Reader", "Writer"]:
        owner = type(owner_name, (), {"__module__": "example.subject"})
        target = MagicMock(spec=GenericConstructor if kind == "constructor" else GenericMethod)
        target.owner = TypeInfo(owner)
        target.callable = (
            RequiredReceiver.__init__ if kind == "constructor" else RequiredReceiver.consume
        )
        if kind == "method":
            target.method_name = "consume"
            target.is_static.return_value = True
            target.is_classmethod.return_value = False
        param_type = MagicMock()
        param_type.accept.return_value = False
        target.inferred_signature.original_parameters = {"value": param_type}
        targets.append(target)
    # No final candidates are needed to inspect the requests. Template execution
    # fails once then succeeds, forcing one real repair request per target.
    monkeypatch.setattr(assembler, "_build_cartesian_product", lambda *_: [])
    monkeypatch.setattr(
        assembler,
        "_validate_template_candidate",
        MagicMock(
            side_effect=[
                (False, "bad setup"),
                (True, ""),
                (False, "bad setup"),
                (True, ""),
            ]
        ),
    )
    for target in targets:
        assembler.template_manager.get_or_generate_template.side_effect = [
            "--- TEMPLATE FOR PARAMETER: value ---\nEXECUTION:\nvalue = broken()",
            "--- TEMPLATE FOR PARAMETER: value ---\nEXECUTION:\nvalue = []",
        ]
        assembler.assemble_test_cases(target, "source", "subject.py")
        requests = assembler.template_manager.get_or_generate_template.call_args_list[-2:]
        suffix = "__init__" if kind == "constructor" else "consume"
        expected = f"{target.owner.full_name}.{suffix}"
        assert len(requests) == 2
        assert [request.kwargs["target_method"] for request in requests] == [expected, expected]
        assert not requests[0].kwargs["error_feedback"]
        assert "bad setup" in requests[1].kwargs["error_feedback"]


def test_nonbatch_parameter_request_identifies_constructor_owner(
    assembler: TestCaseAssembler,
) -> None:
    """A separately requested parameter retains the constructor identity too."""
    target = MagicMock(spec=GenericConstructor)
    target.owner = TypeInfo(RequiredReceiver)
    target.callable = RequiredReceiver.__init__
    assembler.template_manager.get_or_generate_template.return_value = None
    assert (
        assembler._generate_and_repair_parameter(
            "callback", "source", "subject.py", target, "key", [], 1, "Any"
        )
        is None
    )
    request = assembler.template_manager.get_or_generate_template.call_args
    assert request.kwargs["target_method"] == f"{target.owner.full_name}.__init__"


def _primitive_code(assembler: TestCaseAssembler, type_name: str) -> str:
    test_case = TestCase()
    assembler._inject_primitive(test_case, type_name)
    return cst.Module(body=[test_case.statements()[0].node]).code.strip()


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [("int", "0"), ("float", "0.0"), ("str", '""'), ("bool", "True")],
)
def test_default_placeholder_init_uses_fixed_values(
    assembler: TestCaseAssembler, type_name: str, expected: str
) -> None:
    """DEFAULT placeholders keep the fixed baseline values."""
    assert assembler.placeholder_init is config.LogosPlaceholderInit.DEFAULT
    assert _primitive_code(assembler, type_name) == f"var_0 = {expected}"


@pytest.mark.parametrize(
    ("type_name", "raw"), [("int", int), ("float", float), ("str", str), ("bool", bool)]
)
def test_random_placeholder_init_samples_with_constant_provider(
    type_name: str, raw: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RANDOM placeholders draw their value from Pynguin's literal generator."""
    provider = MagicMock()
    generate = MagicMock(return_value=cst.Integer("42"))
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.literalgen.generate_literal",
        generate,
    )
    assembler = TestCaseAssembler(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        placeholder_init=config.LogosPlaceholderInit.RANDOM,
        constant_provider=provider,
    )
    assert _primitive_code(assembler, type_name) == "var_0 = 42"
    generate.assert_called_once_with(raw, provider)


@pytest.mark.parametrize(("type_name", "expected"), [("bytes", 'b""'), ("None", "None")])
def test_random_placeholder_init_keeps_other_primitives_fixed(
    type_name: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only int, float, str and bool placeholders are sampled."""
    generate = MagicMock()
    monkeypatch.setattr(
        "pynguin.large_language_model.assembly.test_case_assembler.literalgen.generate_literal",
        generate,
    )
    assembler = TestCaseAssembler(
        MagicMock(), MagicMock(), MagicMock(), placeholder_init=config.LogosPlaceholderInit.RANDOM
    )
    assert _primitive_code(assembler, type_name) == f"var_0 = {expected}"
    generate.assert_not_called()


def test_random_placeholder_init_without_provider_produces_valid_literals() -> None:
    """Without a constant provider, RANDOM values are purely random literals."""
    assembler = TestCaseAssembler(
        MagicMock(), MagicMock(), MagicMock(), placeholder_init=config.LogosPlaceholderInit.RANDOM
    )
    namespace: dict = {}
    exec(_primitive_code(assembler, "int"), namespace)  # noqa: S102 -- generated int literal
    assert isinstance(namespace["var_0"], int)


def test_assembled_test_cases_are_marked_llm_derived(
    assembler: TestCaseAssembler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every statement of an assembled seed is tagged as untracked LLM output."""
    test_case = TestCase()
    assembler._inject_primitive(test_case, "int")
    assembler._inject_primitive(test_case, "str")
    monkeypatch.setattr(assembler, "_qualified_target_name", lambda _target: "target")
    monkeypatch.setattr(assembler, "_get_setup_parameters", lambda _target: {})
    monkeypatch.setattr(assembler, "_get_signature_parameters", lambda _target: {})
    monkeypatch.setattr(assembler, "_get_missing_cache_parameters", lambda *_args: [])
    monkeypatch.setattr(assembler, "_generate_batch_templates", lambda *_args: {})
    monkeypatch.setattr(assembler, "_build_cartesian_product", lambda *_args: [test_case])
    cases = assembler.assemble_test_cases(MagicMock(), "source", "module.py")
    assert cases == [test_case]
    assert all(
        statement.llm_lineage == UNTRACKED_LLM_LINEAGE for statement in test_case.statements()
    )


@pytest.mark.parametrize(
    ("parameters", "expected"),
    [
        ({}, False),
        ({"count": Instance(TypeInfo(int)), "name": Instance(TypeInfo(str))}, False),
        ({"count": Instance(TypeInfo(int)), "values": Instance(TypeInfo(list))}, True),
        ({"value": ANY}, True),
    ],
)
def test_needs_object_setup_for_functions(
    assembler: TestCaseAssembler, parameters: dict, *, expected: bool
) -> None:
    """Only parameters without a primitive initial value need a LOGOS template."""
    target = _function_argument_target(_ordinary_target)
    target.inferred_signature.original_parameters = parameters
    assert assembler.needs_object_setup(target) is expected


@pytest.mark.parametrize(("kind", "expected"), [("instance", True), ("static", False)])
def test_needs_object_setup_for_receiver(receiver_assembler, kind: str, *, expected: bool) -> None:
    """An instance-method receiver needs a template, a static method's owner does not."""
    assert receiver_assembler.needs_object_setup(_receiver_method(kind)) is expected


def test_setup_parameters_skip_variadic_and_collect_mro_required_init_params(
    assembler: TestCaseAssembler, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skips *args/**kwargs and collects required parent __init__ params along MRO."""

    class BaseStream:
        def __init__(self, msg, with_headers="yes"):
            self.msg = msg
            self.with_headers = with_headers

    class EncodedStream(BaseStream):
        def __init__(self, env="default", *args, **kwargs):
            super().__init__(**kwargs)
            self.env = env
            self.args = args

    inferred = InferredSignature(
        signature=inspect.signature(EncodedStream.__init__),
        original_parameters={
            "env": Instance(TypeInfo(str)),
            "args": ANY,
            "kwargs": ANY,
        },
        original_return_type=Instance(TypeInfo(EncodedStream)),
        type_system=assembler.test_cluster.type_system,
    )
    target = GenericConstructor(owner=TypeInfo(EncodedStream), inferred_signature=inferred)

    params = assembler._get_setup_parameters(target)
    assert "args" not in params
    assert "kwargs" not in params
    assert "env" in params
    assert "msg" in params
    assert "with_headers" not in params

    result, _ = _execute_target_statement(
        assembler,
        target,
        {"msg": "msg_0"},
        {"sut": SimpleNamespace(EncodedStream=EncodedStream), "msg_0": "hello"},
        monkeypatch,
    )
    assert isinstance(result, EncodedStream)
    assert result.msg == "hello"
    assert result.env == "default"
    assert result.with_headers == "yes"


def _property_target(name, accessor):
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    return next(
        target
        for target in property_targets(cluster)
        if target.method_name == name and target.accessor == accessor
    )


def test_property_getter_is_read_not_called(assembler, monkeypatch):
    """LOGOS reads a property instead of calling its getter (#359)."""
    target = _property_target("fahrenheit", "getter")
    receiver = Temperature(100.0)

    result, code = _execute_target_statement(
        assembler, target, {"self": "temperature_0"}, {"temperature_0": receiver}, monkeypatch
    )

    assert code.strip().endswith("= temperature_0.fahrenheit")
    assert result == pytest.approx(212.0)
    assert assembler.needs_object_setup(target)


def test_property_read_is_mutated_as_a_field_read(assembler, monkeypatch):
    """Mutating the LOGOS read of a property keeps it a read, not a literal (#359)."""
    monkeypatch.setattr(
        config.configuration.search_algorithm, "change_statement_type_probability", 0.0
    )
    cluster = generate_test_cluster("tests.fixtures.cluster.properties")
    target = _property_target("fahrenheit", "getter")
    test_case = TestCase()
    test_case.add_statement(
        Statement(node=cst.parse_statement("temperature_0 = 0"), bound_variable="temperature_0")
    )
    statement = assembler._create_target_call_statement(
        target, {"self": "temperature_0"}, test_case
    )
    assert statement is not None
    test_case.add_statement(statement)
    assert isinstance(statement.accessible, GenericField)
    assert statement.accessible.field == "fahrenheit"

    chromosome = TestCaseChromosome(test_case, TestFactory(cluster, EmptyConstantProvider()))
    for _ in range(20):
        TestCaseMutation()._mutate_statement(chromosome, 1, test_case.get_statement(1))
        mutated = test_case.get_statement(1).node.body[0]
        assert isinstance(mutated, cst.Assign)
        assert isinstance(mutated.value, cst.Attribute)


def test_property_setter_is_assigned_not_called(assembler):
    """LOGOS assigns a property instead of calling its setter (#359)."""
    target = _property_target("celsius", "setter")
    receiver = Temperature(0.0)

    statement = assembler._create_target_call_statement(
        target, {"self": "temperature_0", "value": "float_0"}, TestCase()
    )

    assert statement is not None
    code = cst.Module([statement.node]).code
    assert code.strip() == "temperature_0.celsius = float_0"
    assert statement.accessible is None
    exec(compile(code, "<setter-test>", "exec"), {"temperature_0": receiver, "float_0": 5.0})  # noqa: S102
    assert receiver.celsius == pytest.approx(5.0)


def test_property_access_needs_a_receiver(assembler):
    target = _property_target("fahrenheit", "getter")

    assert assembler._create_target_call_statement(target, {}, TestCase()) is None
