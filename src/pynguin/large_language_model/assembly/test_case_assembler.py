#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Assembles LLM-generated templates into valid Pynguin TestCases."""

from __future__ import annotations

import itertools
import logging
import re
from typing import TYPE_CHECKING, Any

import libcst as cst

import pynguin.configuration as config
from pynguin.analyses.typesystem import Instance, TupleType, is_primitive_type
from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache
from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
    GenericConstructor,
    GenericFunction,
    GenericMethod,
)
from pynguin.utils.naming import get_module_alias
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from pynguin.utils.statistics.stats import add_to_runtime_variable

if TYPE_CHECKING:
    from pynguin.analyses.module import TestCluster
    from pynguin.large_language_model.generation.template_generator import TemplateGenerator
    from pynguin.testcase.execution import TestCaseExecutor

_logger = logging.getLogger(__name__)


class TestCaseAssembler:
    """Assembles Pynguin TestCases based on LLM generated templates."""

    def __init__(
        self,
        test_cluster: TestCluster,
        template_manager: TemplateGenerator,
        executor: TestCaseExecutor,
    ) -> None:
        """Initializes the assembler.

        Args:
            test_cluster: The test cluster representing the module under test.
            template_manager: The manager to fetch or generate LLM templates.
            executor: The test case executor for validation.
        """
        self.test_cluster = test_cluster
        self.template_manager = template_manager
        self.executor = executor
        self.parser = STFTemplateParser(test_cluster=self.test_cluster)
        self.validator = STFTemplateValidator(
            test_cluster=self.test_cluster, executor=self.executor
        )
        self.type_cache = TypeKnowledgeCache()

    def assemble_test_cases(
        self,
        target_callable: GenericCallableAccessibleObject,
        module_code: str,
        module_path: str,
    ) -> list[TestCase]:
        """Builds a list of TestCases (Cartesian product) from generated templates.

        Args:
            target_callable: The method or function to generate tests for.
            module_code: The source code of the module.
            module_path: The file path of the module.

        Returns:
            A list of constructed and validated TestCase objects.
        """
        method_name = target_callable.callable.__name__
        n_templates = getattr(config.configuration.large_language_model, "logos_n_templates", 2)
        parameters = target_callable.inferred_signature.original_parameters

        _logger.info("BUILDING TEST CASES FOR METHOD: %s", method_name)
        _logger.info("REQUIRED PARAMETERS: %s", list(parameters.keys()))

        missing_params = self._get_missing_cache_parameters(method_name, parameters)
        batch_templates = self._generate_batch_templates(
            missing_params, method_name, module_code, module_path, n_templates
        )

        param_options: list[list[tuple[TestCase, str, str]]] = []
        for param_name, param_type in parameters.items():
            options = self._process_single_parameter(
                param_name,
                param_type,
                method_name,
                module_code,
                module_path,
                target_callable,
                missing_params,
                batch_templates,
                n_templates,
            )
            if not options:
                _logger.info("ERROR: Could not extract statements. Aborting.")
                return []
            param_options.append(options)

        final_test_cases = self._build_cartesian_product(param_options, target_callable)

        _logger.info("Successfully created %d combination(s)!", len(final_test_cases))

        for i, tc in enumerate(final_test_cases):
            _logger.info("\n---> FINISHED TEST CASE %d <---", i + 1)
            for stmt in tc.statements():
                _logger.debug("    %s", stmt)

        return final_test_cases

    def _get_missing_cache_parameters(self, method_name: str, parameters: dict) -> list[str]:
        """Identifies which complex parameters are not yet cached."""
        missing_params = []
        for param_name, param_type in parameters.items():
            if param_type.accept(is_primitive_type):
                continue
            cache_key = self._build_cache_key(method_name, param_name, str(param_type))
            if not self.type_cache.get(cache_key):
                missing_params.append(param_name)
        return missing_params

    def _generate_batch_templates(
        self,
        missing_params: list[str],
        method_name: str,
        module_code: str,
        module_path: str,
        n_templates: int,
    ) -> dict[str, list[str]]:
        """Performs a batch LLM request to generate templates for missing parameters."""
        batch_templates: dict[str, list[str]] = {}
        if missing_params:
            _logger.debug("Batch generation started for %s.", missing_params)
            raw_batch = self.template_manager.get_or_generate_template(
                module_code=module_code,
                module_path=module_path,
                target_method=method_name,
                unknown_parameters=missing_params,
                error_feedback="",
                n_templates=n_templates,
            )
            if raw_batch:
                fallback_param = missing_params[0] if len(missing_params) == 1 else None
                batch_templates = self._split_stf_response(raw_batch, expected_param=fallback_param)
                _logger.debug(
                    "Successfully split batch parameters: %s",
                    list(batch_templates.keys()),
                )
        return batch_templates

    def _process_single_parameter(  # noqa: C901, PLR0917
        self,
        param_name: str,
        param_type: Any,
        method_name: str,
        module_code: str,
        module_path: str,
        target_callable: GenericCallableAccessibleObject,
        missing_params: list[str],
        batch_templates: dict[str, list[str]],
        n_templates: int,
    ) -> list[tuple[TestCase, str, str]]:
        """Processes a single parameter, utilizing cache or triggering the LLM repair loop."""
        current_param_options = []
        type_str = str(param_type)
        cache_key = self._build_cache_key(method_name, param_name, type_str)

        _logger.info(
            "-> Examining parameter: '%s' (Type: %s) | Cache-Key: '%s'",
            param_name,
            type_str,
            cache_key,
        )

        if param_type.accept(is_primitive_type):
            temp_tc = TestCase()
            var_name = self._inject_primitive(temp_tc, param_type)
            if var_name:
                current_param_options.append((temp_tc, param_name, var_name))
            _logger.info("   Is a primitive. Skipped.")
            return current_param_options

        cached_val = self.type_cache.get(cache_key)

        if cached_val:
            _logger.info("   Successfully found in cache!")
            add_to_runtime_variable(RuntimeVariable.LogosCacheHits, 1)
            if cached_val.startswith("PRIMITIVE:"):
                valid_templates = [cached_val]
            else:
                split_cached = self._split_stf_response(cached_val)
                valid_templates = split_cached.get(param_name, split_cached.get("UNKNOWN", []))
                if not valid_templates and split_cached:
                    valid_templates = next(iter(split_cached.values()))

        else:
            add_to_runtime_variable(RuntimeVariable.LogosCacheMisses, 1)
            _logger.info("   Not in cache! Fetching from LLM...")
            pre_gen_list = batch_templates.get(param_name, [])
            if not pre_gen_list and len(missing_params) == 1 and "UNKNOWN" in batch_templates:
                pre_gen_list = batch_templates["UNKNOWN"]

            valid_templates = self._generate_and_repair_parameter(
                param_name,
                module_code,
                module_path,
                target_callable,
                cache_key,
                pre_gen_list,
                n_templates,
                type_str,
            )

        if not valid_templates:
            _logger.info(
                "   ERROR: No valid template generated for '%s'. Aborting test case.",
                param_name,
            )
            return []

        for tpl in valid_templates:
            temp_tc = TestCase()
            if tpl.startswith("PRIMITIVE:"):
                var_name = self._inject_primitive(temp_tc, tpl.split(":")[1])
                if var_name:
                    current_param_options.append((temp_tc, param_name, var_name))
            else:
                try:
                    for stmt in self.parser.parse_content(tpl):
                        temp_tc.add_statement(stmt)

                    renamed_var = None
                    for stmt in reversed(temp_tc.statements()):
                        if stmt.bound_variable is not None:
                            renamed_var = stmt.bound_variable
                            break

                    if renamed_var:
                        current_param_options.append((temp_tc, param_name, renamed_var))
                    else:
                        _logger.info("   ERROR: No variable assignment found in %s!", param_name)

                except Exception as error:  # noqa: BLE001
                    _logger.info("   ERROR during AST parsing for '%s': %s", param_name, error)

        return current_param_options

    def _build_cartesian_product(
        self,
        param_options: list[list[tuple[TestCase, str, str]]],
        target_callable: GenericCallableAccessibleObject,
    ) -> list[TestCase]:
        """Combines parameter options into a Cartesian product of valid test cases."""
        final_test_cases = []
        for combination in itertools.product(*param_options):
            main_test_case = TestCase()
            param_vars = {}

            # B007: Rename original_var to _original_var
            for temp_tc, p_name, _original_var in combination:
                start_idx = len(main_test_case.statements())
                main_test_case.append_test_case(temp_tc)
                renamed_var = None
                for stmt in reversed(main_test_case.statements()[start_idx:]):
                    if stmt.bound_variable:
                        renamed_var = stmt.bound_variable
                        break
                param_vars[p_name] = renamed_var

            if isinstance(target_callable, GenericMethod) and "self" not in param_vars:
                receiver_var = main_test_case.next_var_name()
                class_name = target_callable.owner.name if target_callable.owner else "object"
                instantiate_node = cst.SimpleStatementLine(
                    body=[
                        cst.Assign(
                            targets=[cst.AssignTarget(target=cst.Name(receiver_var))],
                            value=cst.Call(
                                func=cst.Attribute(
                                    value=cst.Name(
                                        get_module_alias(config.configuration.module_name)
                                    ),
                                    attr=cst.Name(class_name),
                                )
                            ),
                        )
                    ]
                )
                main_test_case.add_statement(
                    Statement(
                        node=instantiate_node,
                        bound_variable=receiver_var,
                        bound_type=target_callable.owner,
                    )
                )
                param_vars["self"] = receiver_var

            final_call_stmt = self._create_target_call_statement(
                target_callable, param_vars, main_test_case
            )
            if final_call_stmt:
                main_test_case.add_statement(final_call_stmt)
                final_test_cases.append(main_test_case)
            else:
                _logger.info("ERROR: final_call_stmt was None! Method call could not be generated.")

        if final_test_cases:
            add_to_runtime_variable(
                RuntimeVariable.LogosTotalCombinedTestCases, len(final_test_cases)
            )
        for tc in final_test_cases:
            validation_result = self.validator.validate_test_case(tc)
            if not validation_result.is_valid:
                # Counts, how often a combined testcase has an error.
                add_to_runtime_variable(RuntimeVariable.LogosIntegrationFailures, 1)
        return final_test_cases

    def _generate_and_repair_parameter(  # noqa: C901, PLR0917, PLR0915
        self,
        param_name: str,
        module_code: str,
        module_path: str,
        target_callable: GenericCallableAccessibleObject,
        cache_key: str,
        pre_generated_templates: list[str],
        n_templates: int,
        original_type_str: str,
    ) -> list[str] | None:
        """Runs the validation and repair loop for a specific parameter."""
        error_feedback = ""
        effective_cache_key = cache_key

        for attempt in range(1, 5):
            _logger.info(
                "   -> Starting generation loop for '%s' (Attempt %d/4)",
                param_name,
                attempt,
            )
            raw_templates = []

            if attempt == 1 and pre_generated_templates:
                _logger.info("      Using pre-generated batch template for attempt 1.")
                raw_templates = pre_generated_templates
            else:
                _logger.info("      Generating new template via LLM (including error feedback).")
                raw_response = self.template_manager.get_or_generate_template(
                    module_code=module_code,
                    module_path=module_path,
                    target_method=target_callable.callable.__name__,
                    unknown_parameters=[param_name],
                    error_feedback=error_feedback,
                    n_templates=n_templates,
                )
                if not raw_response:
                    return None
                split_res = self._split_stf_response(raw_response, expected_param=param_name)
                raw_templates = split_res.get(param_name, split_res.get("UNKNOWN", []))
                if not raw_templates and split_res:
                    raw_templates = next(iter(split_res.values()))

            if not raw_templates:
                _logger.info("      ERROR: No usable raw_templates found.")
                continue

            add_to_runtime_variable(RuntimeVariable.LogosTemplatesGenerated, len(raw_templates))

            match = re.search(r"INFERRED_TYPE:\s*([a-zA-Z0-9_\[\]\.\, ]+)", raw_templates[0])
            if match:
                inf_type = match.group(1).strip()

                if original_type_str in {"Any", "None", "Unknown", "Optional[Any]"}:
                    if inf_type and inf_type not in {"Any", "None", "Unknown"}:
                        effective_cache_key = inf_type
                        _logger.info(
                            "   -> LLM inferred real type '%s' for Any/None, updating cache key.",
                            effective_cache_key,
                        )
                else:
                    _logger.info(
                        "   -> Explicit Type Hint '%s' exists. Retaining original cache key.",
                        original_type_str,
                    )

                inf_type_lower = inf_type.lower()
                if inf_type_lower in {
                    "str",
                    "string",
                    "int",
                    "float",
                    "bool",
                    "boolean",
                    "bytes",
                    "complex",
                }:
                    if inf_type_lower == "string":
                        inf_type_lower = "str"
                    if inf_type_lower == "boolean":
                        inf_type_lower = "bool"
                    marker = f"PRIMITIVE:{inf_type_lower}"
                    self.type_cache.set(cache_key, marker)
                    return [marker]

            valid_templates = []
            last_error = ""

            for i, tpl in enumerate(raw_templates):
                try:
                    temp_tc = TestCase()
                    for stmt in self.parser.parse_content(tpl):
                        temp_tc.add_statement(stmt)

                    validation_result = self.validator.validate_test_case(temp_tc)

                    if validation_result.is_valid:
                        valid_templates.append(tpl)
                        _logger.info("      Template %d successfully validated!", i + 1)
                    else:
                        last_error = str(validation_result.exception)
                        _logger.info(
                            "      ERROR during validation of Template %d: %s",
                            i + 1,
                            last_error,
                        )
                except Exception as error:  # noqa: BLE001, PERF203
                    last_error = str(error)
                    _logger.info("      CRITICAL ERROR parsing Template %d: %s", i + 1, error)

            if valid_templates:
                if attempt == 1:
                    add_to_runtime_variable(RuntimeVariable.LogosFirstTrySuccesses, 1)
                elif attempt == 2:
                    add_to_runtime_variable(RuntimeVariable.LogosRepairLoop1, 1)
                elif attempt == 3:
                    add_to_runtime_variable(RuntimeVariable.LogosRepairLoop2, 1)
                elif attempt == 4:
                    add_to_runtime_variable(RuntimeVariable.LogosRepairLoop3, 1)
                _logger.info(
                    "   -> SAVING '%s' in cache under key: '%s'", param_name, effective_cache_key
                )
                formatted_templates = [
                    f"--- TEMPLATE FOR TYPE: {effective_cache_key} ---\n{tpl}"
                    for tpl in valid_templates
                ]
                self.type_cache.set(effective_cache_key, "\n\n".join(formatted_templates))
                if cache_key != effective_cache_key:
                    self.type_cache.set(cache_key, "\n\n".join(formatted_templates))

                return valid_templates
            error_feedback = last_error
            _logger.warning(
                "LOGOS REPAIR LOOP for '%s' (Attempt %d/3): %s",
                param_name,
                attempt,
                error_feedback,
            )

        _logger.info("   -> ERROR: All 3 repair attempts for '%s' failed.", param_name)
        add_to_runtime_variable(RuntimeVariable.LogosRepairLoopFailed, 1)
        return None

    def _build_cache_key(self, method_name: str, param_name: str, type_str: str) -> str:
        """Builds a standardized cache key based on type presence."""
        # PLR6201: Using set literal for membership check
        if type_str in {"Any", "None", "Unknown", "Optional[Any]"}:
            return f"{method_name}.{param_name}"
        return type_str

    def _split_stf_response(
        self, stf_string: str, expected_param: str | None = None
    ) -> dict[str, list[str]]:
        """Splits a multi-parameter STF string into distinct blocks."""
        template_dict: dict[str, list[str]] = {}
        parts = re.split(r"---\s*TEMPLATE FOR TYPE:\s*(.+?)\s*---", stf_string)

        for i in range(1, len(parts), 2):
            param_name = parts[i].strip()
            content = parts[i + 1].strip()
            if "EXECUTION:" in content:
                if param_name not in template_dict:
                    template_dict[param_name] = []
                template_dict[param_name].append(content)

        if not template_dict and "EXECUTION:" in stf_string:
            target_key = expected_param or "UNKNOWN"
            return {target_key: [stf_string.strip()]}

        return template_dict

    def _inject_primitive(self, test_case: TestCase, param_type: Any) -> str | None:
        """Injects a basic primitive type instantiation into the test case."""
        type_str = str(param_type).lower()
        cst_node = None
        raw_type = None

        if "int" in type_str:
            cst_node, raw_type = cst.Integer("0"), int
        elif "float" in type_str:
            cst_node, raw_type = cst.Float("0.0"), float
        elif "bool" in type_str:
            cst_node, raw_type = cst.Name("True"), bool
        elif "str" in type_str or "string" in type_str:
            cst_node, raw_type = cst.SimpleString('""'), str
        elif "none" in type_str:
            cst_node, raw_type = cst.Name("None"), type(None)
        else:
            return None

        var_name = test_case.next_var_name()
        assign_node = cst.SimpleStatementLine(
            body=[cst.Assign(targets=[cst.AssignTarget(target=cst.Name(var_name))], value=cst_node)]
        )

        test_case.add_statement(
            Statement(node=assign_node, bound_variable=var_name, bound_type=raw_type)
        )
        return var_name

    def _create_target_call_statement(
        self,
        target_callable: GenericCallableAccessibleObject,
        param_vars: dict[str, str],
        test_case: TestCase,
    ) -> Statement | None:
        """Creates the final method/function call statement."""
        module_alias = get_module_alias(config.configuration.module_name)
        args = []
        receiver_var = None

        for param_name, var_name in param_vars.items():
            if param_name == "self":
                receiver_var = var_name
            else:
                args.append(cst.Arg(keyword=cst.Name(param_name), value=cst.Name(var_name)))

        if isinstance(target_callable, GenericFunction):
            func_name = target_callable.function_name
            if not func_name:
                return None
            func = cst.Attribute(value=cst.Name(module_alias), attr=cst.Name(func_name))

        elif isinstance(target_callable, GenericMethod):
            method_name = target_callable.method_name
            if not method_name or not receiver_var:
                return None
            func = cst.Attribute(value=cst.Name(receiver_var), attr=cst.Name(method_name))

        elif isinstance(target_callable, GenericConstructor):
            class_name = target_callable.owner.name if target_callable.owner else "object"
            func = cst.Attribute(value=cst.Name(module_alias), attr=cst.Name(class_name))
        else:
            return None

        call_node = cst.Call(func=func, args=args)
        result_var = test_case.next_var_name()
        assign_node = cst.SimpleStatementLine(
            body=[
                cst.Assign(
                    targets=[cst.AssignTarget(target=cst.Name(result_var))],
                    value=call_node,
                )
            ]
        )

        raw_type = self._extract_raw_type(target_callable.generated_type())

        return Statement(
            node=assign_node,
            bound_variable=result_var,
            bound_type=raw_type,
            accessible=target_callable,
        )

    def _extract_raw_type(self, proper_type: Any) -> type | None:
        """Extracts the underlying python native type from a ProperType."""
        if isinstance(proper_type, Instance):
            raw = proper_type.type.raw_type
            return raw if isinstance(raw, type) else None
        if isinstance(proper_type, TupleType):
            return tuple
        return None
