#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides class prompt for generating tests for a module."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.targets import TargetDiagnosis, describe
from pynguin.utils.generic.genericaccessibleobject import (
    GenericCallableAccessibleObject,
    GenericConstructor,
    GenericFunction,
    GenericMethod,
)

if TYPE_CHECKING:
    from pynguin.large_language_model.population_tests import PopulationTest
    from pynguin.large_language_model.request import RenderedRequest


class UncoveredTargetsPrompt(Prompt):
    """Implementation prompt for generating tests for a module."""

    _resource_name = "uncovered_targets"

    def __init__(
        self,
        callables: list[GenericCallableAccessibleObject],
        module_code: str,
        module_path: str,
        *,
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None = None,
        visibility_instructions: str = "",
        tests_per_query: int = 0,
        module_alias: str = "",
    ):
        """Initializes the prompt.

        Args:
            callables (list[GenericCallableAccessibleObject]): List of
                uncovered callables.
            module_path (str): Path to the module.
            module_code (str): Source code of the module.
            diagnostics (dict): Optional per-callable diagnosis: the uncovered lines
                and branch outcomes, and hints on why the callable is uncovered (e.g.
                never reached, one-sided branch).
            visibility_instructions: Optional prose describing which members of
                the module the generated tests may call (see
                ``llmagent.get_visibility_instructions``).
            tests_per_query: How many test functions to ask for; 0 asks for no
                particular number.
            module_alias: The name under which the population tests that the
                diagnostics carry refer to the module under test.
        """
        self.callables: list[GenericCallableAccessibleObject] = callables
        self.module_path = module_path
        self.module_code = module_code
        self.diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] = diagnostics or {}
        self.visibility_instructions = visibility_instructions
        self.tests_per_query = tests_per_query
        self.module_alias = module_alias
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "uncovered_targets",
            "module_code",
            "module_path",
            "visibility_instructions",
            "tests_per_query",
            "population_tests",
            "module_alias",
        ]

    @staticmethod
    def _describe_callable(gao: GenericCallableAccessibleObject) -> str | None:
        """Names a callable as the prompt lists it.

        Args:
            gao: The callable.

        Returns:
            For example ``the method m of class C``, or ``None`` for an unknown kind.
        """
        if gao.is_method() and isinstance(gao, GenericMethod):
            return f"the method {gao.method_name} of class {gao.owner.name}"
        if gao.is_function() and isinstance(gao, GenericFunction):
            return f"the function {gao.function_name}"
        if gao.is_constructor() and isinstance(gao, GenericConstructor):
            return f"the constructor of the class {gao.owner.name}"  # type: ignore[union-attr]
        return None

    @property
    def population_test_ids(self) -> list[str]:
        """The ids of the population tests the prompt shows, in prompt order.

        Returns:
            The ids, for the LLM call trace.
        """
        return [test.test_id for _, test in self._population_tests()]

    def _population_tests(
        self,
    ) -> list[tuple[GenericCallableAccessibleObject, PopulationTest]]:
        return [
            (gao, test)
            for gao in self.callables
            if self._describe_callable(gao) is not None and gao in self.diagnostics
            for test in self.diagnostics[gao].population_tests
        ]

    def build_population_tests_section(self) -> list[str]:
        """Renders the population tests as labelled pytest functions.

        Returns:
            One code snippet per test, its label as a leading comment.
        """
        snippets = []
        for index, (gao, test) in enumerate(self._population_tests(), start=1):
            name = cast("str", self._describe_callable(gao))
            body = "\n".join(f"    {line}" for line in test.code.splitlines()) or "    pass"
            snippets.append(f"# {test.label(name)}\ndef test_existing_{index}():\n{body}")
        return snippets

    def build_callables_prompt_section(self) -> list[str]:
        """Generates one entry per callable: its header and what is uncovered in it.

        Returns:
            list[str]: Per callable, its header with signature, followed by one
            indented line per uncovered-goal list and hint.
        """
        callables_list = []

        for gao in self.callables:
            description = self._describe_callable(gao)
            if description is None:
                continue  # Skip unknown callable types
            callable_list_item = (
                f"- {description[0].upper()}{description[1:]}{gao.inferred_signature}"
            )

            diagnosis = self.diagnostics.get(gao)
            if diagnosis:
                callable_list_item += "".join(f"\n  - {line}" for line in describe(diagnosis))

            callables_list.append(callable_list_item)

        return callables_list

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        callables_list = self.build_callables_prompt_section()
        return self.render(
            uncovered_targets=callables_list,
            module_code=self.module_code,
            module_path=self.module_path,
            visibility_instructions=self.visibility_instructions,
            tests_per_query=self.tests_per_query,
            population_tests=self.build_population_tests_section(),
            module_alias=self.module_alias,
        )
