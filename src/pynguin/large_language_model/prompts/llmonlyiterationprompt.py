#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the follow-up prompt of the iterative LLM-only baseline."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pynguin.configuration as config
from pynguin.large_language_model.prompts.prompt import Prompt
from pynguin.large_language_model.prompts.uncoveredtargetsprompt import UncoveredTargetsPrompt
from pynguin.utils.naming import get_module_alias

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynguin.large_language_model.request import RenderedRequest
    from pynguin.large_language_model.targets import TargetDiagnosis
    from pynguin.utils.generic.genericaccessibleobject import GenericCallableAccessibleObject


class LLMOnlyIterationPrompt(Prompt):
    """Asks for tests for the uncovered callables, with the feedback of the last rounds.

    Besides the uncovered callables with their uncovered goals and hints, listed as in
    the ``UncoveredTargetsPrompt``, the prompt shows the coverage reached so far, why
    the tests of the last round failed, and a few existing tests that already reach the
    callables.
    """

    _resource_name = "llm_only_iteration"

    def __init__(
        self,
        callables: list[GenericCallableAccessibleObject],
        module_code: str,
        module_path: str,
        *,
        coverage_summary: str,
        failures: str = "",
        existing_tests: Sequence[str] = (),
        diagnostics: dict[GenericCallableAccessibleObject, TargetDiagnosis] | None = None,
        visibility_instructions: str = "",
        tests_per_query: int = 0,
        fallback_targets: Sequence[str] = (),
    ):
        """Initializes the prompt.

        Args:
            callables: The uncovered callables.
            module_code: Source code of the module.
            module_path: Importable path of the module.
            coverage_summary: The coverage the tests reached so far.
            failures: Why the tests of the last round failed; empty if none failed.
            existing_tests: Source code of existing tests that reach the callables, as
                Pynguin renders them: they refer to the module under test by its alias.
            diagnostics: Optional per-callable diagnosis of what is uncovered and why.
            visibility_instructions: Optional prose describing which members of the
                module the generated tests may call.
            tests_per_query: How many test functions to ask for; 0 asks for no
                particular number.
            fallback_targets: Pre-formatted uncovered-target descriptions used when
                ``callables`` is empty (e.g. uncovered dunders, private helpers, or
                module-level code not in the test cluster).
        """
        self._targets = UncoveredTargetsPrompt(
            callables, module_code, module_path, diagnostics=diagnostics
        )
        self._fallback_targets = list(fallback_targets)
        self.module_code = module_code
        self.module_path = module_path
        self.visibility_instructions = visibility_instructions
        self.tests_per_query = tests_per_query
        self.coverage_summary = coverage_summary
        self.failures = failures
        self.existing_tests = list(existing_tests)
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "uncovered_targets",
            "module_code",
            "module_path",
            "visibility_instructions",
            "tests_per_query",
            "coverage_summary",
            "failures",
            "existing_tests",
            "module_name",
            "module_alias",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        uncovered_targets = self._targets.build_callables_prompt_section() or list(
            self._fallback_targets
        )
        return self.render(
            uncovered_targets=uncovered_targets,
            module_code=self.module_code,
            module_path=self.module_path,
            visibility_instructions=self.visibility_instructions,
            tests_per_query=self.tests_per_query,
            coverage_summary=self.coverage_summary,
            failures=self.failures,
            existing_tests=self.existing_tests,
            module_name=config.configuration.module_name,
            module_alias=get_module_alias(config.configuration.module_name),
        )
