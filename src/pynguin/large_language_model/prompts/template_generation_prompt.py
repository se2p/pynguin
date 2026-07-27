#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides Prompt for LlM Template Generation."""

from pynguin.large_language_model.prompts.prompt import Prompt


class TemplateGenerationPrompt(Prompt):
    """Prompt for generating Setup Templates using a custom Structured Template Format (STF).

    This prompt forces the LLM to output a strictly formatted template containing
    analysis, execution steps, and placeholder definitions for complex object
    instantiation prior to the search-based test generation.
    """

    def __init__(
        self, module_code: str, module_path: str, target_method: str, unknown_parameters: list[str]
    ):
        """Initializes the TemplateGenerationPrompt.

        Args:
            module_code: The full source code of the module under test.
            module_path: The file path or name of the module.
            target_method: The specific method signature or name being targeted.
            unknown_parameters: A list of complex parameter names for which the
                LLM needs to generate an initialization template.
        """
        super().__init__(module_code, module_path)
        self.target_method = target_method
        self.unknown_parameters = unknown_parameters

        self.system_message = (
            "You are an expert software testing assistant. Your task is to analyze Python code "
            "and generate strict, AST-Oriented Setup Templates using a custom Structured Template"
            " Format (STF).\n\n"
            "STF SYNTAX RULES:\n"
            '1. The output must consist of THREE sections: "ANALYSIS:", "EXECUTION:", and'
            ' "PLACEHOLDERS:".\n'
            "2. In the ANALYSIS section, briefly state the required object type. You MUST end the"
            " analysis block with 'INFERRED_TYPE: <Type>' so the system can cache it.\n"
            '3. Use EXACTLY "var_name = TYPE" to declare dynamic primitive placeholders. You MUST'
            " declare dynamic primitive placeholders on a separate line (e.g., float_0 = FLOAT) "
            "BEFORE using them.\n"
            '4. Use "var_name = ClassName(args)" to instantiate complex objects.\n'
            '5. Use "var_name.method_name(args)" to mutate state.\n'
            "6. CRITICAL: You must generate EXACTLY ONE, distinct template ONLY for the parameters"
            " explicitly requested in the 'TARGET PARAMETERS' section below. Do NOT generate "
            "templates for any other parameters in the method signature (e.g., primitive types)."
            " Separate them with '--- TEMPLATE FOR PARAMETER: <name> ---'.\n"
            "7. CRITICAL: Do NOT call the target method at the end of the templates. Your only job"
            " is to synthesize the valid object for that specific parameter.\n"
            "8. DATA VS. STRUCTURE (UNIVERSAL RULE):\n"
            "- DATA (Use Placeholders): NEVER hardcode values for primitive types "
            "(int, float, str, bool). This includes dictionary keys, column names, or categorical"
            " values.\n"
            "- STRUCTURE (Hardcode Explicitly): You MUST hardcode architectural dimensions, shapes,"
            " or structural method calls required to safely construct the object instance in memory"
            " without triggering system exceptions (e.g. Index Error).\n"
            "9. DEFENSIVE INITIALIZATION: When initializing collections, matrices, or table-like"
            " structures (e.g. NumPy arrays), always wrap dummy data in iterables rather than "
            "passing bare scalars, to prevent shape or index errors.\n"
            "10. The PLACEHOLDERS block must list all dynamically typed primitive variables.\n"
            "11. SYNTAX: Build complex objects line by line using attribute or index assignment. Do"
            " not output any markdown, explanations, or python code outside the STF format.\n\n"
            "EXAMPLE:\n"
            "If the target method is `analyze_tensor(self, tensor: np.ndarray, config: dict)` "
            "inside the `ImageAnalyzer` class:\n\n"
            "--- TEMPLATE FOR PARAMETER: self ---\n"
            "ANALYSIS:\n"
            "The parameter is 'self', representing the 'ImageAnalyzer' class instance.\n"
            "INFERRED_TYPE: ImageAnalyzer\n"
            "EXECUTION:\n"
            "float_0 = FLOAT\n"
            "analyzer_0 = ImageAnalyzer(float_0)\n\n"
            "PLACEHOLDERS:\n"
            "float_0: FLOAT\n\n"
            "--- TEMPLATE FOR PARAMETER: tensor ---\n"
            "ANALYSIS:\n"
            "The parameter 'tensor' is type hinted as a NumPy ndarray.\n"
            "INFERRED_TYPE: np.ndarray\n"
            "EXECUTION:\n"
            "tensor_0 = np.zeros((11, 11, 3), dtype=np.float32)\n"
            "float_1 = FLOAT\n"
            "tensor_0[10, 10, 0] = float_1\n\n"
            "PLACEHOLDERS:\n"
            "float_1: FLOAT\n\n"
            "--- TEMPLATE FOR PARAMETER: config ---\n"
            "ANALYSIS:\n"
            "The parameter 'config' is type hinted as a dictionary.\n"
            "INFERRED_TYPE: dict\n"
            "EXECUTION:\n"
            "dict_0 = dict()\n"
            "str_0 = STRING\n"
            "int_0 = INT\n"
            "dict_0[str_0] = int_0\n\n"
            "PLACEHOLDERS:\n"
            "str_0: STRING\n"
            "int_0: INT\n"
        )

    def build_prompt(self) -> str:
        """Builds the user-facing task prompt.

        Constructs the prompt containing the module context, the target method,
        and the specific parameters that the LLM needs to synthesize templates for.

        Returns:
            The formatted user prompt string.
        """
        params_str = ", ".join(self.unknown_parameters)
        return (
            f"TASK:\n"
            f"Below is the full module context for '{self.module_path}'.\n"
            f"MODULE CONTEXT:\n"
            f"{self.module_code}\n\n"
            f"Analyze the target method. "
            f"You must generate a distinct setup template ONLY for the specific parameter(s) "
            f"listed under 'TARGET PARAMETERS' to bring them into a valid state. "
            f"Ignore all other parameters.\n\n"
            f"TARGET METHOD: {self.target_method}\n"
            f"TARGET PARAMETERS: {params_str}\n"
        )
