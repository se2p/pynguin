#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides the prompt that asks the LLM for object construction sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pynguin.large_language_model.prompts.prompt import Prompt

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pynguin.large_language_model.request import RenderedRequest


class ObjectPoolPrompt(Prompt):
    """Prompt asking for short sequences that construct objects of given types."""

    _resource_name = "object_pool"

    def __init__(  # noqa: PLR0917
        self,
        module_code: str,
        module_path: str,
        type_names: Sequence[str],
        sequences_per_type: int,
        *,
        visibility_instructions: str = "",
        api_signatures: str = "",
    ) -> None:
        """Creates a new prompt.

        Args:
            module_code: The source code of the module under test.
            module_path: The module file path.
            type_names: Fully qualified names of the types to construct; the
                position of a name is the index used in the function names.
            sequences_per_type: The number of sequences requested per type.
            visibility_instructions: Optional prose describing which members of
                the module may be called.
            api_signatures: Optional call signatures of the module's public API.
        """
        self.module_code = module_code
        self.module_path = module_path
        self.type_names = list(type_names)
        self.sequences_per_type = sequences_per_type
        self.visibility_instructions = visibility_instructions
        self.api_signatures = api_signatures
        super().__init__()

    def _template_vars(self) -> list[str]:
        return [
            "module_code",
            "module_path",
            "type_names",
            "sequences_per_type",
            "visibility_instructions",
            "api_signatures",
        ]

    def render_request(self) -> RenderedRequest:
        """Builds the rendered request.

        Returns:
            The rendered request.
        """
        return self.render(
            module_code=self.module_code,
            module_path=self.module_path,
            type_names=self.type_names,
            sequences_per_type=self.sequences_per_type,
            visibility_instructions=self.visibility_instructions,
            api_signatures=self.api_signatures,
        )
