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
from typing import TYPE_CHECKING, Any, cast

import libcst as cst
from libcst.metadata import GlobalScope, MetadataWrapper, ScopeProvider
from libcst.metadata.scope_provider import Assignment

import pynguin.configuration as config
from pynguin.analyses.constants import EmptyConstantProvider
from pynguin.analyses.typesystem import AnyType, Instance, NoneType, TupleType, is_primitive_type
from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache
from pynguin.large_language_model.parsing.template_parser import STFTemplateParser
from pynguin.large_language_model.parsing.template_validator import STFTemplateValidator
from pynguin.large_language_model.targets import PropertyTarget
from pynguin.testcase import literalgen
from pynguin.testcase.testcase import Statement, TestCase
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
    GenericConstructor,
    GenericField,
    GenericFunction,
    GenericMethod,
)
from pynguin.utils.naming import get_module_alias
from pynguin.utils.statistics.runtimevariable import RuntimeVariable
from pynguin.utils.statistics.stats import add_to_runtime_variable

if TYPE_CHECKING:
    from pynguin.analyses.constants import ConstantProvider
    from pynguin.analyses.module import TestCluster
    from pynguin.large_language_model.generation.template_generator import TemplateGenerator
    from pynguin.testcase.execution import AbstractTestCaseExecutor

_logger = logging.getLogger(__name__)

_PRIMITIVE_DEFAULTS: dict[type, cst.BaseExpression] = {
    int: cst.Integer("0"),
    float: cst.Float("0.0"),
    bool: cst.Name("True"),
    str: cst.SimpleString('""'),
    bytes: cst.SimpleString('b""'),
    complex: cst.Imaginary("0j"),
    type: cst.Name("int"),
    type(None): cst.Name("None"),
}
_PRIMITIVE_NAMES = {raw.__name__.lower(): raw for raw in _PRIMITIVE_DEFAULTS}
_PRIMITIVE_NAMES.update({"string": str, "boolean": bool, "none": type(None)})
# The placeholder types whose value LogosPlaceholderInit.RANDOM samples.
_RANDOM_PLACEHOLDER_TYPES = frozenset({int, float, str, bool})


class _SetupNameRenamer(cst.CSTTransformer):
    """Rename a LOGOS setup's outer bindings and their resolved references only."""

    def __init__(self, module: MetadataWrapper, destination: TestCase) -> None:
        """Allocate one stable name per outer binding, including helper definitions."""
        scope = module.resolve(ScopeProvider)[module.module]
        if not isinstance(scope, GlobalScope):
            raise ValueError("Expected an outer scope for the setup template.")
        self.rename: dict[str, str] = {}
        self._references: dict[cst.CSTNode, str] = {}
        self._imports: set[cst.CSTNode] = set()
        self._used_names = {
            name for statement in destination.statements() for name in statement.bound_names()
        }
        for assignment in scope.assignments:
            if not isinstance(assignment, Assignment):
                continue
            if assignment.name not in self.rename:
                self.rename[assignment.name] = self._fresh_name(destination)
            fresh = self.rename[assignment.name]
            self._record_binding(assignment.node, fresh)
            for reference in assignment.references:
                if isinstance(reference.node, cst.Name | cst.Attribute):
                    self._references[reference.node] = fresh

    def _fresh_name(self, destination: TestCase) -> str:
        """Avoid existing bindings even when statements were added manually."""
        fresh = destination.next_var_name()
        while fresh in self._used_names:
            fresh = destination.next_var_name()
        self._used_names.add(fresh)
        return fresh

    def _record_binding(self, node: cst.CSTNode, fresh: str) -> None:
        """Distinguish ordinary bindings from import syntax and member names."""
        if isinstance(node, cst.Name):
            self._references[node] = fresh
        elif isinstance(node, cst.FunctionDef | cst.ClassDef):
            self._references[node.name] = fresh
        elif isinstance(node, cst.Import | cst.ImportFrom):
            self._imports.add(node)

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:  # noqa: N802
        fresh = self._references.get(original_node)
        return updated_node.with_changes(value=fresh) if fresh is not None else updated_node

    def leave_Attribute(  # noqa: N802
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.BaseExpression:
        fresh = self._references.get(original_node)
        return cst.Name(fresh) if fresh is not None else updated_node

    def leave_Global(self, original_node: cst.Global, updated_node: cst.Global) -> cst.Global:  # noqa: N802
        return updated_node.with_changes(
            names=[
                item.with_changes(name=cst.Name(self.rename.get(item.name.value, item.name.value)))
                for item in updated_node.names
            ]
        )

    def leave_Import(self, original_node: cst.Import, updated_node: cst.Import) -> cst.Import:  # noqa: N802
        if original_node not in self._imports:
            return updated_node
        aliases = []
        for alias in original_node.names:
            name = cst.Module([]).code_for_node(alias.name)
            if alias.asname is not None:
                fresh = self.rename[cast("cst.Name", alias.asname.name).value]
                aliases.append(alias.with_changes(asname=cst.AsName(cst.Name(fresh))))
            else:
                # An unaliased dotted import binds its root as well as providing
                # access to submodules. Keep both resolutions with private aliases.
                parts = name.split(".")
                for length in range(1, len(parts) + 1):
                    prefix = ".".join(parts[:length])
                    if prefix in self.rename:
                        aliases.append(
                            cst.ImportAlias(
                                name=cast("cst.Name | cst.Attribute", cst.parse_expression(prefix)),
                                asname=cst.AsName(cst.Name(self.rename[prefix])),
                            )
                        )
        return updated_node.with_changes(names=aliases)

    def leave_ImportFrom(  # noqa: N802
        self, original_node: cst.ImportFrom, updated_node: cst.ImportFrom
    ) -> cst.ImportFrom:
        if original_node not in self._imports or isinstance(original_node.names, cst.ImportStar):
            return updated_node
        return updated_node.with_changes(
            names=[
                alias.with_changes(
                    asname=cst.AsName(
                        cst.Name(
                            self.rename[
                                cast("cst.Name", alias.asname.name).value
                                if alias.asname is not None
                                else cst.Module([]).code_for_node(alias.name)
                            ]
                        )
                    )
                )
                for alias in original_node.names
            ]
        )


class TestCaseAssembler:
    """Assembles Pynguin TestCases based on LLM generated templates."""

    def __init__(
        self,
        test_cluster: TestCluster,
        template_manager: TemplateGenerator,
        executor: AbstractTestCaseExecutor,
        placeholder_init: config.LogosPlaceholderInit = config.LogosPlaceholderInit.DEFAULT,
        constant_provider: ConstantProvider | None = None,
    ) -> None:
        """Initializes the assembler.

        Args:
            test_cluster: The test cluster representing the module under test.
            template_manager: The manager to fetch or generate LLM templates.
            executor: The test case executor for validation.
            placeholder_init: How primitive placeholders are initialised.
            constant_provider: The constant provider that RANDOM placeholder values
                may be drawn from; without one, values are purely random.
        """
        self.placeholder_init = placeholder_init
        self.constant_provider: ConstantProvider = (
            constant_provider if constant_provider is not None else EmptyConstantProvider()
        )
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

    @staticmethod
    def _qualified_target_name(target_callable: GenericCallableAccessibleObject) -> str:
        """Identify the actual owner, including when it inherits the callable."""
        function = target_callable.callable
        owner = target_callable.owner
        if isinstance(target_callable, (GenericMethod, GenericConstructor)) and owner is not None:
            method = (
                target_callable.method_name if isinstance(target_callable, GenericMethod) else None
            ) or function.__name__
            return f"{owner.full_name}.{method}"
        module = getattr(function, "__module__", None) or config.configuration.module_name
        name = getattr(function, "__qualname__", function.__name__)
        return f"{module}.{name}"

    @staticmethod
    def _requires_receiver(target_callable: GenericCallableAccessibleObject) -> bool:
        """Only instance methods require a generated instance."""
        return (
            isinstance(target_callable, GenericMethod)
            and not target_callable.is_static()
            and not target_callable.is_classmethod()
        )

    @staticmethod
    def _collect_mro_required_init_params(
        owner_type: type,
        existing_names: set[str],
    ) -> list[str]:
        """Collect required keyword-accepting ``__init__`` parameters along the MRO."""
        skipped_kinds = {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.POSITIONAL_ONLY,
        }
        collected: list[str] = []
        seen = set(existing_names)
        for base in owner_type.__mro__[1:]:
            if base is object:
                break
            base_init = getattr(base, "__init__", None)
            if not callable(base_init):
                continue
            try:
                base_sig = inspect.signature(base_init)
            except (ValueError, TypeError):
                continue
            for p_name, param in base_sig.parameters.items():
                if p_name == "self" or param.kind in skipped_kinds:
                    continue
                if param.default is inspect.Parameter.empty and p_name not in seen:
                    collected.append(p_name)
                    seen.add(p_name)
            if not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in base_sig.parameters.values()
            ):
                break
        return collected

    def _get_setup_parameters(self, target_callable: GenericCallableAccessibleObject) -> dict:
        """Add the receiver locally without changing Pynguin's inferred signature.

        Skips variadic parameters (``*args`` / ``**kwargs``) from literal parameter
        binding. For constructors accepting ``**kwargs``, walks the owner class MRO
        to collect any required parameters from parent ``__init__`` methods that are
        not already declared in the child signature.
        """
        variadic_kinds = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        sig_params = self._get_signature_parameters(target_callable)
        parameters = {
            k: v
            for k, v in target_callable.inferred_signature.original_parameters.items()
            if k not in sig_params or sig_params[k].kind not in variadic_kinds
        }
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        if isinstance(target_callable, GenericConstructor) and has_var_keyword:
            owner_type = (
                target_callable.owner.raw_type if target_callable.owner is not None else None
            )
            if isinstance(owner_type, type):
                for p_name in self._collect_mro_required_init_params(
                    owner_type, set(parameters) | set(sig_params)
                ):
                    parameters[p_name] = AnyType()
        if isinstance(target_callable, GenericMethod) and self._requires_receiver(target_callable):
            receiver_type = target_callable.instantiated_owner or Instance(target_callable.owner)
            parameters = {
                "self": receiver_type,
                **{k: v for k, v in parameters.items() if k != "self"},
            }
        return parameters

    def can_assemble(self, target_callable: GenericCallableAccessibleObject) -> bool:
        """Whether the assembled test cases can call the callable.

        A module-level function is called by its name, so the name must be a valid
        identifier.

        Args:
            target_callable: The callable.

        Returns:
            False for a function without an importable name, True otherwise.
        """
        return (
            not isinstance(target_callable, GenericFunction)
            or self._importable_function_name(target_callable) is not None
        )

    def needs_object_setup(self, target_callable: GenericCallableAccessibleObject) -> bool:
        """Whether calling the callable needs an object that LOGOS builds from a template.

        That is the case for an instance-method receiver and for every parameter that
        is not a primitive with a known initial value.

        Args:
            target_callable: The callable.

        Returns:
            True if at least one setup parameter needs a template.
        """
        return any(
            not self._is_injectable_primitive(param_type)
            for param_type in self._get_setup_parameters(target_callable).values()
        )

    def _receiver_context(
        self, param_name: str, target_callable: GenericCallableAccessibleObject
    ) -> dict[str, str] | None:
        """Explain the synthetic receiver parameter, including constructor dependencies."""
        if (
            param_name != "self"
            or not isinstance(target_callable, GenericMethod)
            or not self._requires_receiver(target_callable)
        ):
            return None
        owner = target_callable.owner
        context = (
            f"Required instance-method receiver of type {owner.full_name}. "
            "Construct an instance, including all required constructor dependencies. "
            "Import the class explicitly. Do not call the target method. "
            "The final assignment must bind the receiver instance itself."
        )
        owner_type = owner.raw_type
        if not isinstance(owner_type, type):
            return {"self": context}
        with contextlib.suppress(TypeError, ValueError):
            context += f"\nConstructor signature: {owner.full_name}{inspect.signature(owner_type)}"
        if getattr(owner_type, "__module__", None) != config.configuration.module_name:
            with contextlib.suppress(OSError, TypeError):
                context += "\nReceiver class context:\n" + inspect.getsource(owner_type)
        return {"self": context}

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
        if isinstance(target_callable, GenericFunction) and not self.can_assemble(target_callable):
            _logger.warning(
                "Skipping LOGOS template generation for non-importable function name %r.",
                target_callable.function_name,
            )
            return []

        method_name = self._qualified_target_name(target_callable)
        n_templates = getattr(config.configuration.large_language_model, "logos_n_templates", 2)
        parameters = self._get_setup_parameters(target_callable)
        signature_parameters = self._get_signature_parameters(target_callable)

        _logger.info(
            "LOGOS setup targets for %s: %s",
            method_name,
            {name: str(type_) for name, type_ in parameters.items()},
        )
        _logger.info("BUILDING TEST CASES FOR METHOD: %s", method_name)
        _logger.info("REQUIRED PARAMETERS: %s", list(parameters.keys()))

        missing_params = self._get_missing_cache_parameters(target_callable, parameters)
        batch_templates = self._generate_batch_templates(
            [p for p in missing_params if p != "self"],
            method_name,
            module_code,
            module_path,
            n_templates,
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
            if not options and not self._has_parameter_default(param_name, signature_parameters):
                _logger.info("ERROR: Could not extract statements. Aborting.")
                return []
            param_options.append(options)

        final_test_cases = self._build_cartesian_product(param_options, target_callable)

        _logger.info("Successfully created %d combination(s)!", len(final_test_cases))

        for i, tc in enumerate(final_test_cases):
            # LOGOS seeds stem from LLM templates; the lineage tracker assigns them
            # their lineage when they are injected.
            tc.mark_llm_derived()
            _logger.info("\n---> FINISHED TEST CASE %d <---", i + 1)
            for stmt in tc.statements():
                _logger.debug("    %s", stmt)

        return final_test_cases

    def _get_missing_cache_parameters(
        self, target_callable: GenericCallableAccessibleObject, parameters: dict
    ) -> list[str]:
        """Identifies which complex parameters are not yet cached."""
        missing_params = []
        for param_name, param_type in parameters.items():
            if self._is_injectable_primitive(param_type):
                continue
            cache_key = self._build_cache_key(target_callable, param_name, str(param_type))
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
        cache_key = self._build_cache_key(target_callable, param_name, type_str)

        _logger.info(
            "-> Examining parameter: '%s' (Type: %s) | Cache-Key: '%s'",
            param_name,
            type_str,
            cache_key,
        )

        if self._is_injectable_primitive(param_type):
            temp_tc = TestCase()
            var_name = self._inject_primitive(temp_tc, param_type)
            if var_name:
                current_param_options.append((temp_tc, param_name, var_name))
            _logger.info("   Is a primitive. Skipped.")
            return current_param_options

        valid_templates: list[str] | None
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
        parameters = self._get_setup_parameters(target_callable)

        sig_params = self._get_signature_parameters(target_callable)
        required_params, optional_params, param_options_map = self._prepare_param_options(
            parameters, param_options, sig_params
        )

        if required_params and any(not param_options_map[p] for p in required_params):
            return []

        req_combinations = self._get_required_combinations(required_params, param_options_map)

        for req_combo in req_combinations:
            req_dict = {required_params[i]: req_combo[i] for i in range(len(required_params))}
            # 1. Base combination: let Python apply optional argument defaults.
            base_tc = self._assemble_tc(req_dict, target_callable)
            if base_tc:
                self._validate_and_store_tc(base_tc, final_test_cases)

            # 2. Single delta combinations
            self._process_delta_combinations(
                optional_params,
                param_options_map,
                req_dict,
                target_callable=target_callable,
                final_test_cases=final_test_cases,
            )

            # 3. Pairwise interactions
            if len(optional_params) >= 2:
                self._process_pairwise_combinations(
                    optional_params,
                    param_options_map,
                    req_dict,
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
    def _get_signature_parameters(
        target_callable: GenericCallableAccessibleObject,
    ) -> dict[str, inspect.Parameter]:
        """Safely extracts signature parameters using contextlib.suppress."""
        sig_params: dict[str, inspect.Parameter] = {}
        if hasattr(target_callable, "callable") and callable(target_callable.callable):
            with contextlib.suppress(ValueError, TypeError):
                sig_params = dict(inspect.signature(target_callable.callable).parameters)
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

        for idx, param_name in enumerate(parameters):
            options = param_options[idx] if idx < len(param_options) else []
            is_optional = self._has_parameter_default(param_name, sig_params)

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

    @staticmethod
    def _has_parameter_default(param_name: str, sig_params: dict) -> bool:
        """Nullable types do not make an argument optional; a default does."""
        parameter = sig_params.get(param_name)
        return (
            param_name != "self"
            and parameter is not None
            and parameter.default is not inspect.Parameter.empty
        )

    @staticmethod
    def _append_setup(destination: TestCase, setup: TestCase, parameter_var: str) -> str:
        """Copy a complete LOGOS setup with scope-aware, stable variable names.

        This is intentionally separate from Pynguin's general crossover copier.
        The returned binding identifies the selected parameter object, rather than
        whichever assignment happens to be last after transformation.
        """
        statements = setup.statements()
        wrapper = MetadataWrapper(cst.Module([statement.node for statement in statements]))
        renamer = _SetupNameRenamer(wrapper, destination)
        if parameter_var not in renamer.rename:
            raise ValueError(f"No outer binding found for parameter variable {parameter_var!r}.")
        renamed_module = wrapper.module.visit(renamer)
        _logger.info(
            "LOGOS setup copy: parameter=%s -> %s; bindings=%s",
            parameter_var,
            renamer.rename[parameter_var],
            renamer.rename,
        )
        if _logger.isEnabledFor(logging.INFO):
            _logger.info("LOGOS setup BEFORE copy:\n%s", wrapper.module.code)
            _logger.info("LOGOS setup AFTER copy:\n%s", renamed_module.code)
        for statement, node in zip(statements, renamed_module.body, strict=True):
            destination.add_statement(
                Statement(
                    node=node,
                    bound_variable=(
                        renamer.rename[statement.bound_variable]
                        if statement.bound_variable is not None
                        else None
                    ),
                    bound_type=statement.bound_type,
                    assertions=list(statement.assertions),
                    accessible=statement.accessible,
                    ml_info=statement.ml_info,
                    mock_info=(
                        statement.mock_info.clone() if statement.mock_info is not None else None
                    ),
                )
            )
        destination.external_imports.update(setup.external_imports)
        return renamer.rename[parameter_var]

    def _assemble_tc(
        self,
        chosen_options_dict: dict[str, tuple[TestCase, str, str]],
        target_callable: GenericCallableAccessibleObject,
    ) -> TestCase | None:
        """Assembles a complete test case from the selected parameter options."""
        main_test_case = TestCase()
        param_vars = {}

        try:
            for p_name, (temp_tc, _, parameter_var) in chosen_options_dict.items():
                param_vars[p_name] = self._append_setup(main_test_case, temp_tc, parameter_var)
        except (ValueError, NotImplementedError) as error:
            _logger.info("Could not compose LOGOS parameter setups: %s", error)
            return None

        if self._requires_receiver(target_callable) and not param_vars.get("self"):
            _logger.info("No validated receiver setup available; skipping method candidate.")
            return None

        _logger.info("LOGOS assembled parameter bindings: %s", param_vars)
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
        _logger.info(
            "LOGOS assembled validation: valid=%s, error_position=%s, "
            "target_position=%s, ordinary_exception=%s, error=%s",
            val_res.is_valid,
            val_res.exception_position,
            tc.size() - 1,
            val_res.ordinary_runtime_exception,
            val_res.exception,
        )
        if _logger.isEnabledFor(logging.INFO):
            _logger.info("LOGOS assembled code:\n%s", tc.to_code())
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

    @staticmethod
    def _is_none_setup(option: tuple) -> bool:
        """Check whether the selected result variable is assigned literal None."""
        variable = option[2]
        for statement in reversed(option[0].statements()):
            if statement.bound_variable != variable:
                continue
            node = statement.node
            if isinstance(node, cst.SimpleStatementLine) and len(node.body) == 1:
                assignment = node.body[0]
                if isinstance(assignment, (cst.Assign, cst.AnnAssign)):
                    return (
                        isinstance(assignment.value, cst.Name) and assignment.value.value == "None"
                    )
            return False
        return False

    def _process_delta_combinations(
        self,
        optional_params: list[str],
        param_options_map: dict,
        req_dict: dict,
        *,
        target_callable: GenericCallableAccessibleObject,
        final_test_cases: list[TestCase],
    ) -> None:
        """Performs delta combinations for individual optional parameters."""
        for opt_p in optional_params:
            for opt_item in param_options_map[opt_p]:
                is_none_val = self._is_none_setup(opt_item)
                if is_none_val:
                    continue

                delta_dict = {**req_dict, opt_p: opt_item}

                delta_tc = self._assemble_tc(delta_dict, target_callable)
                if delta_tc:
                    self._validate_and_store_tc(delta_tc, final_test_cases)

    def _process_pairwise_combinations(
        self,
        optional_params: list[str],
        param_options_map: dict,
        req_dict: dict,
        *,
        target_callable: GenericCallableAccessibleObject,
        final_test_cases: list[TestCase],
    ) -> None:
        """Performs pairwise combinations for optional parameters."""
        for pair in itertools.combinations(optional_params, 2):
            for item1 in param_options_map[pair[0]]:
                if self._is_none_setup(item1):
                    continue
                for item2 in param_options_map[pair[1]]:
                    if self._is_none_setup(item2):
                        continue

                    pair_dict = {**req_dict, pair[0]: item1, pair[1]: item2}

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
                target_method=self._qualified_target_name(target_callable),
                unknown_parameters=[param_name],
                error_feedback="",
                n_templates=n_templates,
                parameter_context=self._receiver_context(param_name, target_callable),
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
                if inferred_lower in _PRIMITIVE_NAMES and inferred_lower not in {
                    "none",
                    "nonetype",
                }:
                    inferred_lower = _PRIMITIVE_NAMES[inferred_lower].__name__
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
                    target_method=self._qualified_target_name(target_callable),
                    unknown_parameters=[param_name],
                    error_feedback=feedback,
                    n_templates=1,
                    parameter_context=self._receiver_context(param_name, target_callable),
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

    def _build_cache_key(
        self,
        target_callable: GenericCallableAccessibleObject,
        param_name: str,
        type_str: str,
    ) -> str:
        """Share concrete types; scope unresolved parameters to their owning target."""
        if type_str not in {"Any", "None", "Unknown", "Optional[Any]"}:
            return type_str
        return f"target:{self._qualified_target_name(target_callable)}.{param_name}"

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

    def _is_injectable_primitive(self, param_type: Any) -> bool:
        """Only bypass template generation when a compatible initializer is available."""
        return (
            param_type.accept(is_primitive_type) and self._primitive_value(param_type) is not None
        )

    @staticmethod
    def _primitive_value(param_type: Any) -> tuple[cst.BaseExpression, type] | None:
        """Resolve exact built-in types or primitive markers to initial values."""
        raw_type: type | None
        if isinstance(param_type, Instance):
            raw_type = (
                param_type.type.raw_type if isinstance(param_type.type.raw_type, type) else None
            )
            if raw_type is type and param_type.args:
                argument = param_type.args[0]
                if not isinstance(argument, Instance):
                    return None
                class_type = argument.type.raw_type
                if not isinstance(class_type, type) or not all(
                    name.isidentifier() for name in class_type.__qualname__.split(".")
                ):
                    return None
                expression = (
                    "type(None)"
                    if class_type is type(None)
                    else class_type.__name__
                    if class_type.__module__ == "builtins"
                    else f"__import__({class_type.__module__!r}, fromlist=['*'])."
                    f"{class_type.__qualname__}"
                )
                return cst.parse_expression(expression), type
        elif isinstance(param_type, NoneType):
            raw_type = type(None)
        elif isinstance(param_type, str):
            name = param_type.strip().lower().removeprefix("builtins.")
            raw_type = _PRIMITIVE_NAMES.get(name)
        else:
            return None
        if not isinstance(raw_type, type) or raw_type not in _PRIMITIVE_DEFAULTS:
            return None
        return _PRIMITIVE_DEFAULTS[raw_type], raw_type

    def _inject_primitive(self, test_case: TestCase, param_type: Any) -> str | None:
        """Inject a supported primitive's initial value and native type metadata."""
        primitive = self._primitive_value(param_type)
        if primitive is None:
            return None
        cst_node, raw_type = primitive
        if (
            self.placeholder_init is config.LogosPlaceholderInit.RANDOM
            and raw_type in _RANDOM_PLACEHOLDER_TYPES
        ):
            cst_node = literalgen.generate_literal(raw_type, self.constant_provider)

        var_name = test_case.next_var_name()
        assign_node = cst.SimpleStatementLine(
            body=[cst.Assign(targets=[cst.AssignTarget(target=cst.Name(var_name))], value=cst_node)]
        )

        test_case.add_statement(
            Statement(node=assign_node, bound_variable=var_name, bound_type=raw_type)
        )
        return var_name

    @staticmethod
    def _class_target_expression(target_callable: GenericMethod) -> cst.BaseExpression | None:
        """Build a class/static method reference without constructing an instance."""
        method_name = target_callable.method_name
        if not method_name:
            return None
        owner = target_callable.owner
        owner_type = owner.raw_type
        if not isinstance(owner_type, type):
            return None
        expression = cst.parse_expression(f"__import__({owner_type.__module__!r}, fromlist=['*'])")
        for part in owner_type.__qualname__.split("."):
            if not part.isidentifier():
                return None
            expression = cst.Attribute(value=expression, attr=cst.Name(part))
        return cst.Attribute(value=expression, attr=cst.Name(method_name))

    def _method_target_expression(
        self, target_callable: GenericMethod, receiver_var: str | None
    ) -> cst.BaseExpression | None:
        """Select an instance or class target according to the method kind."""
        method_name = target_callable.method_name
        if not method_name:
            return None
        if isinstance(target_callable, GenericMethod) and self._requires_receiver(target_callable):
            if not receiver_var:
                return None
            return cst.Attribute(value=cst.Name(receiver_var), attr=cst.Name(method_name))
        return self._class_target_expression(target_callable)

    @staticmethod
    def _target_argument(
        name: str,
        variable: str,
        parameter: inspect.Parameter | None,
        *,
        has_varargs: bool,
    ) -> cst.Arg:
        """Preserve the declared passing convention of one argument."""
        value = cst.Name(variable)
        if parameter is None:
            return cst.Arg(keyword=cst.Name(name), value=value)
        if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
            return cst.Arg(value=value, star="*")
        if parameter.kind == inspect.Parameter.VAR_KEYWORD:
            return cst.Arg(value=value, star="**")
        if parameter.kind == inspect.Parameter.POSITIONAL_ONLY or (
            parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and has_varargs
        ):
            return cst.Arg(value=value)
        return cst.Arg(keyword=cst.Name(name), value=value)

    @staticmethod
    def _positional_default_values(
        signature: dict,
        param_vars: dict[str, str],
        function: cst.BaseExpression,
        *,
        has_varargs: bool,
    ) -> dict[str, cst.BaseExpression]:
        """Fill only unavoidable positional gaps with the actual default objects."""
        positional = [
            name
            for name, parameter in signature.items()
            if name != "self"
            and (
                parameter.kind == inspect.Parameter.POSITIONAL_ONLY
                or (parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and has_varargs)
            )
        ]
        last = (
            len(positional) - 1
            if has_varargs
            else max(
                (index for index, name in enumerate(positional) if name in param_vars), default=-1
            )
        )
        missing = [
            name
            for name in positional[: last + 1]
            if name not in param_vars and signature[name].default is not inspect.Parameter.empty
        ]
        function_code = cst.Module([]).code_for_node(function)
        return {
            name: cst.parse_expression(
                f"__import__('inspect').signature({function_code}).parameters[{name!r}].default"
            )
            for name in missing
        }

    def _build_target_arguments(
        self,
        target_callable: GenericCallableAccessibleObject,
        param_vars: dict[str, str],
        function: cst.BaseExpression,
    ) -> list[cst.Arg]:
        """Respect signature order, default omission and variadic argument binding."""
        signature = self._get_signature_parameters(target_callable)
        has_varargs = any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL and name in param_vars
            for name, parameter in signature.items()
        )
        defaults = self._positional_default_values(
            signature, param_vars, function, has_varargs=has_varargs
        )
        names = [name for name in signature if name in param_vars or name in defaults]
        names.extend(name for name in param_vars if name not in signature)
        return [
            cst.Arg(value=defaults[name])
            if name in defaults
            else self._target_argument(
                name, param_vars[name], signature.get(name), has_varargs=has_varargs
            )
            for name in names
            if name != "self"
        ]

    def _create_target_call_statement(
        self,
        target_callable: GenericCallableAccessibleObject,
        param_vars: dict[str, str],
        test_case: TestCase,
    ) -> Statement | None:
        """Creates the final method/function call statement."""
        if isinstance(target_callable, PropertyTarget):
            return self._create_property_access_statement(target_callable, param_vars, test_case)
        module_alias = get_module_alias(config.configuration.module_name)
        receiver_var = param_vars.get("self")

        func: cst.BaseExpression | None
        if isinstance(target_callable, GenericFunction):
            func_name = self._importable_function_name(target_callable)
            if func_name is None:
                return None
            func = cst.Attribute(value=cst.Name(module_alias), attr=cst.Name(func_name))

        elif isinstance(target_callable, GenericMethod):
            func = self._method_target_expression(target_callable, receiver_var)
            if func is None:
                return None

        elif isinstance(target_callable, GenericConstructor):
            class_name = target_callable.owner.name if target_callable.owner else "object"
            func = cst.Attribute(value=cst.Name(module_alias), attr=cst.Name(class_name))
        else:
            return None

        args = self._build_target_arguments(target_callable, param_vars, func)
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

    def _create_property_access_statement(
        self,
        target: PropertyTarget,
        param_vars: dict[str, str],
        test_case: TestCase,
    ) -> Statement | None:
        """Creates the final statement for a property: a read or an assignment.

        A property accessor is not called: ``x = obj.p`` runs the getter and
        ``obj.p = value`` the setter. The read is bound to the property as a field,
        so that mutation changes it like a field read instead of replacing it with
        a literal of the property's type; the assignment is bound to nothing.

        Args:
            target: The property target.
            param_vars: The variables of the receiver and, for a setter, the value.
            test_case: The test case the statement is appended to.

        Returns:
            The statement, or None if the receiver or the value is missing.
        """
        receiver_var = param_vars.get("self")
        if not receiver_var:
            return None
        attribute = cst.Attribute(value=cst.Name(receiver_var), attr=cst.Name(target.method_name))
        if target.accessor == "getter":
            result_var = test_case.next_var_name()
            return Statement(
                node=cst.SimpleStatementLine(
                    body=[
                        cst.Assign(
                            targets=[cst.AssignTarget(target=cst.Name(result_var))],
                            value=attribute,
                        )
                    ]
                ),
                bound_variable=result_var,
                bound_type=self._extract_raw_type(target.generated_type()),
                accessible=GenericField(target.owner, target.method_name, target.generated_type()),
            )
        value_var = next(
            (variable for name, variable in param_vars.items() if name != "self"), None
        )
        if value_var is None:
            return None
        return Statement(
            node=cst.SimpleStatementLine(
                body=[
                    cst.Assign(
                        targets=[cst.AssignTarget(target=attribute)],
                        value=cst.Name(value_var),
                    )
                ]
            )
        )

    def _extract_raw_type(self, proper_type: Any) -> type | None:
        """Extracts the underlying python native type from a ProperType."""
        if isinstance(proper_type, Instance):
            raw = proper_type.type.raw_type
            return raw if isinstance(raw, type) else None
        if isinstance(proper_type, TupleType):
            return tuple
        return None
