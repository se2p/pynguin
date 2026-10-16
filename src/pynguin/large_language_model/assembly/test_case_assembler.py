#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Assembles LLM-generated templates into valid Pynguin TestCases."""

from __future__ import annotations

import contextlib
import inspect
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

    @staticmethod
    def _importable_function_name(target_callable: GenericFunction) -> str | None:
        """Return the module-level identifier used to call a function, if valid."""
        name = target_callable.function_name or getattr(target_callable.callable, "__name__", None)
        return name if isinstance(name, str) and name.isidentifier() else None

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
        if (
            isinstance(target_callable, GenericFunction)
            and self._importable_function_name(target_callable) is None
        ):
            _logger.warning(
                "Skipping LOGOS template generation for non-importable function name %r.",
                target_callable.function_name,
            )
            return []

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
        """Combines parameters intelligently."""
        final_test_cases: list[TestCase] = []
        parameters = target_callable.inferred_signature.original_parameters

        sig_params = self._get_signature_parameters(target_callable)
        required_params, optional_params, param_options_map = self._prepare_param_options(
            parameters, param_options, sig_params
        )

        if required_params and any(not param_options_map[p] for p in required_params):
            return []

        req_combinations = self._get_required_combinations(required_params, param_options_map)

        for req_combo in req_combinations:
            req_dict = {required_params[i]: req_combo[i] for i in range(len(required_params))}
            none_options = self._build_none_options(optional_params)

            # 1. Base combination (all optional parameters set to None)
            base_dict = {**req_dict, **none_options}
            base_tc = self._assemble_tc(base_dict, target_callable)
            if base_tc:
                self._validate_and_store_tc(base_tc, final_test_cases)

            # 2. Single delta combinations
            self._process_delta_combinations(
                required_params,
                optional_params,
                param_options_map,
                req_dict,
                none_options=none_options,
                target_callable=target_callable,
                final_test_cases=final_test_cases,
            )

            # 3. Pairwise interactions
            if len(optional_params) >= 2:
                self._process_pairwise_combinations(
                    optional_params,
                    param_options_map,
                    req_dict,
                    none_options,
                    target_callable=target_callable,
                    final_test_cases=final_test_cases,
                )

        _logger.info(
            "Successfully created %d valid combination(s) via "
            "Smart Delta Strategy with Pairwise Interactions!",
            len(final_test_cases),
        )
        return final_test_cases

    @staticmethod
    def _get_signature_parameters(target_callable: GenericCallableAccessibleObject) -> dict:
        """Safely extracts signature parameters using contextlib.suppress."""
        sig_params = {}
        if hasattr(target_callable, "callable") and callable(target_callable.callable):
            with contextlib.suppress(ValueError, TypeError):
                sig_params = inspect.signature(target_callable.callable).parameters
        return sig_params

    def _prepare_param_options(
        self,
        parameters: dict,
        param_options: list[list[tuple[TestCase, str, str]]],
        sig_params: dict,
    ) -> tuple[list[str], list[str], dict[str, list[tuple[TestCase, str, str]]]]:
        """Classifies parameters into required/optional and prepares options."""
        required_params = []
        optional_params = []
        param_options_map = {}

        for idx, (param_name, param_type) in enumerate(parameters.items()):
            options = param_options[idx] if idx < len(param_options) else []

            is_optional = False
            sig_param = sig_params.get(param_name)
            if sig_param is not None and sig_param.default != inspect.Parameter.empty:
                is_optional = True
            type_str = str(param_type)
            if "None" in type_str or "Optional" in type_str:
                is_optional = True

            if not options and is_optional:
                temp_tc = TestCase()
                var_name = self._inject_none(temp_tc)
                options = [(temp_tc, param_name, var_name)]

            param_options_map[param_name] = options

            if is_optional:
                optional_params.append(param_name)
            else:
                required_params.append(param_name)
                if not options:
                    _logger.info(
                        "ERROR: Required parameter '%s' has no options. Aborting.", param_name
                    )

        return required_params, optional_params, param_options_map

    @staticmethod
    def _get_required_combinations(required_params: list[str], param_options_map: dict) -> list:
        """Generates the Cartesian product for required parameters."""
        req_options_lists = [param_options_map[p] for p in required_params]
        return list(itertools.product(*req_options_lists)) if req_options_lists else [()]

    def _build_none_options(self, optional_params: list[str]) -> dict:
        """Creates a dictionary with None options for all optional parameters."""
        none_options = {}
        for opt_p in optional_params:
            temp_tc = TestCase()
            var_name = self._inject_none(temp_tc)
            none_options[opt_p] = (temp_tc, opt_p, var_name)
        return none_options

    def _assemble_tc(
        self,
        chosen_options_dict: dict[str, tuple[TestCase, str, str]],
        target_callable: GenericCallableAccessibleObject,
    ) -> TestCase | None:
        """Assembles a complete test case from the selected parameter options."""
        main_test_case = TestCase()
        param_vars = {}

        for p_name, (temp_tc, _, _) in chosen_options_dict.items():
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
                                value=cst.Name(get_module_alias(config.configuration.module_name)),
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
            return main_test_case
        return None

    def _validate_and_store_tc(self, tc: TestCase, final_test_cases: list[TestCase]) -> None:
        """Classifies and stores a combined test case if it is admissible."""
        add_to_runtime_variable(RuntimeVariable.LogosTotalCombinedTestCases, 1)
        val_res = self.validator.validate_test_case(tc)
        if val_res.is_valid:
            final_test_cases.append(tc)
            add_to_runtime_variable(RuntimeVariable.LogosIntegrationSuccesses, 1)
        elif val_res.exception_position == tc.size() - 1 and val_res.ordinary_runtime_exception:
            # The final statement is the target call. Keeps this seed so DynaMOSA
            # can mutate its inputs, but count it separately from clean executions.
            final_test_cases.append(tc)
            add_to_runtime_variable(RuntimeVariable.LogosIntegrationTargetExceptions, 1)
        else:
            add_to_runtime_variable(RuntimeVariable.LogosIntegrationFailures, 1)

    def _process_delta_combinations(
        self,
        required_params: list[str],
        optional_params: list[str],
        param_options_map: dict,
        req_dict: dict,
        *,
        none_options: dict,
        target_callable: GenericCallableAccessibleObject,
        final_test_cases: list[TestCase],
    ) -> None:
        """Performs delta combinations for individual optional parameters."""
        for opt_p in optional_params:
            for opt_item in param_options_map[opt_p]:
                is_none_val = any("None" in str(stmt.node) for stmt in opt_item[0].statements())
                if is_none_val:
                    continue

                delta_dict = {**req_dict}
                for other_p in optional_params:
                    if other_p == opt_p:
                        delta_dict[other_p] = opt_item
                    else:
                        delta_dict[other_p] = none_options[other_p]

                delta_tc = self._assemble_tc(delta_dict, target_callable)
                if delta_tc:
                    self._validate_and_store_tc(delta_tc, final_test_cases)

    def _process_pairwise_combinations(
        self,
        optional_params: list[str],
        param_options_map: dict,
        req_dict: dict,
        none_options: dict,
        *,
        target_callable: GenericCallableAccessibleObject,
        final_test_cases: list[TestCase],
    ) -> None:
        """Performs pairwise combinations for optional parameters."""
        for pair in itertools.combinations(optional_params, 2):
            for item1 in param_options_map[pair[0]]:
                if any("None" in str(stmt.node) for stmt in item1[0].statements()):
                    continue
                for item2 in param_options_map[pair[1]]:
                    if any("None" in str(stmt.node) for stmt in item2[0].statements()):
                        continue

                    pair_dict = {**req_dict}
                    for other_p in optional_params:
                        if other_p == pair[0]:
                            pair_dict[other_p] = item1
                        elif other_p == pair[1]:
                            pair_dict[other_p] = item2
                        else:
                            pair_dict[other_p] = none_options[other_p]

                    pair_tc = self._assemble_tc(pair_dict, target_callable)
                    if pair_tc:
                        self._validate_and_store_tc(pair_tc, final_test_cases)

    def _inject_none(self, test_case: TestCase) -> str:
        """Injects a None declaration."""
        var_name = test_case.next_var_name()
        assign_node = cst.SimpleStatementLine(
            body=[
                cst.Assign(
                    targets=[cst.AssignTarget(target=cst.Name(var_name))],
                    value=cst.Name("None"),
                )
            ]
        )
        test_case.add_statement(
            Statement(node=assign_node, bound_variable=var_name, bound_type=type(None))
        )
        return var_name

    def _validate_template_candidate(self, template: str) -> tuple[bool, str]:
        """Parse and execute one template candidate."""
        try:
            test_case = TestCase()
            for statement in self.parser.parse_content(template):
                test_case.add_statement(statement)
            result = self.validator.validate_test_case(test_case)
            if result.is_valid:
                return True, ""
            return False, str(result.exception or "Template validation failed.")
        except Exception as error:  # noqa: BLE001
            return False, str(error)

    def _generate_and_repair_parameter(  # noqa: C901, PLR0914, PLR0917, PLR0915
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
        """Repairs each initial template candidate independently."""
        effective_cache_key = cache_key

        if pre_generated_templates:
            initial_templates = pre_generated_templates
        else:
            response = self.template_manager.get_or_generate_template(
                module_code=module_code,
                module_path=module_path,
                target_method=target_callable.callable.__name__,
                unknown_parameters=[param_name],
                error_feedback="",
                n_templates=n_templates,
            )
            if not response:
                return None
            split_response = self._split_stf_response(response, expected_param=param_name)
            initial_templates = split_response.get(param_name, split_response.get("UNKNOWN", []))
            if not initial_templates and split_response:
                initial_templates = next(iter(split_response.values()))

        if not initial_templates:
            return None

        primitive_marker = None
        executable_templates = []
        for candidate in initial_templates:
            match = re.search(r"INFERRED_TYPE:\s*([a-zA-Z0-9_\[\]\.\, ]+)", candidate)
            if match:
                inferred_type = match.group(1).strip()
                if (
                    original_type_str in {"Any", "None", "Unknown", "Optional[Any]"}
                    and inferred_type
                    and inferred_type not in {"Any", "None", "Unknown"}
                ):
                    effective_cache_key = inferred_type

                inferred_lower = inferred_type.lower()
                if inferred_lower in {
                    "str",
                    "string",
                    "int",
                    "float",
                    "bool",
                    "boolean",
                    "bytes",
                    "complex",
                }:
                    inferred_lower = {"string": "str", "boolean": "bool"}.get(
                        inferred_lower, inferred_lower
                    )
                    primitive_marker = primitive_marker or f"PRIMITIVE:{inferred_lower}"
                    continue
            executable_templates.append(candidate)

        if not executable_templates:
            if primitive_marker:
                self.type_cache.set(cache_key, primitive_marker)
                return [primitive_marker]
            return None

        initial_templates = executable_templates
        add_to_runtime_variable(RuntimeVariable.LogosTemplatesGenerated, len(initial_templates))
        valid_templates: list[str] = []

        success_counters = {
            1: RuntimeVariable.LogosFirstTrySuccesses,
            2: RuntimeVariable.LogosRepairLoop1,
            3: RuntimeVariable.LogosRepairLoop2,
            4: RuntimeVariable.LogosRepairLoop3,
        }

        for candidate_index, initial_template in enumerate(initial_templates, start=1):
            is_valid, error_feedback = self._validate_template_candidate(initial_template)
            if is_valid:
                valid_templates.append(initial_template)
                add_to_runtime_variable(success_counters[1], 1)
                continue

            failed_template = initial_template
            resolved = False
            for attempt in range(2, 5):
                feedback = (
                    f"Template candidate {candidate_index} failed validation. "
                    f"Repair this candidate.\n\n"
                    f"Failed template:\n{failed_template}\n\n"
                    f"Validation error:\n{error_feedback}"
                )
                response = self.template_manager.get_or_generate_template(
                    module_code=module_code,
                    module_path=module_path,
                    target_method=target_callable.callable.__name__,
                    unknown_parameters=[param_name],
                    error_feedback=feedback,
                    n_templates=1,
                )
                if not response:
                    error_feedback = "The LLM returned no template."
                    continue

                split_response = self._split_stf_response(response, expected_param=param_name)
                repair_templates = split_response.get(param_name, split_response.get("UNKNOWN", []))
                if not repair_templates and split_response:
                    repair_templates = next(iter(split_response.values()))
                if not repair_templates:
                    error_feedback = "The LLM response contained no usable template."
                    continue

                valid_replacements = []
                replacement_errors = []
                for repair_template in repair_templates:
                    candidate_valid, candidate_error = self._validate_template_candidate(
                        repair_template
                    )
                    if candidate_valid:
                        valid_replacements.append(repair_template)
                    else:
                        replacement_errors.append(candidate_error)

                if valid_replacements:
                    valid_templates.extend(valid_replacements)
                    add_to_runtime_variable(success_counters[attempt], 1)
                    resolved = True
                    break

                failed_template = repair_templates[0]
                error_feedback = "\n".join(replacement_errors) or (
                    "All generated replacement templates failed validation."
                )

            if not resolved:
                add_to_runtime_variable(RuntimeVariable.LogosRepairLoopFailed, 1)

        if not valid_templates:
            return None

        formatted_templates = [
            f"--- TEMPLATE FOR TYPE: {effective_cache_key} ---\n{template}"
            for template in valid_templates
        ]
        self.type_cache.set(effective_cache_key, "\n\n".join(formatted_templates))
        if cache_key != effective_cache_key:
            self.type_cache.set(cache_key, "\n\n".join(formatted_templates))
        return valid_templates

    def _build_cache_key(self, method_name: str, param_name: str, type_str: str) -> str:
        """Builds a standardized cache key based on type presence."""
        # PLR6201: Using set literal for membership check
        if type_str in {"Any", "None", "Unknown", "Optional[Any]"}:
            return f"{method_name}.{param_name}"
        return type_str

    def _split_stf_response(
        self, stf_string: str, expected_param: str | None = None
    ) -> dict[str, list[str]]:
        """Splits a multi-parameter STF string into distinct blocks with enhanced robustness."""
        template_dict: dict[str, list[str]] = {}

        pattern = r"---\s*TEMPLATE FOR (?:TYPE|PARAMETER|VAR):\s*(.+?)\s*---"
        parts = re.split(pattern, stf_string, flags=re.IGNORECASE)

        for i in range(1, len(parts), 2):
            param_name = parts[i].strip()
            content = parts[i + 1].strip()

            content = re.sub(r"^```(?:python)?\s*\n?", "", content, flags=re.MULTILINE)
            content = re.sub(r"\n?```\s*$", "", content, flags=re.MULTILINE)
            content = content.strip()

            if "EXECUTION:" in content:
                if param_name not in template_dict:
                    template_dict[param_name] = []
                template_dict[param_name].append(content)

        if not template_dict and "EXECUTION:" in stf_string:
            cleaned_str = re.sub(r"^```(?:python)?\s*\n?", "", stf_string, flags=re.MULTILINE)
            cleaned_str = re.sub(r"\n?```\s*$", "", cleaned_str, flags=re.MULTILINE)
            target_key = expected_param or "UNKNOWN"
            return {target_key: [cleaned_str.strip()]}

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
            func_name = self._importable_function_name(target_callable)
            if func_name is None:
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
