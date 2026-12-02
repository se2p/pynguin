#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Tests for the constant pool and object pool prompts."""

from __future__ import annotations

from pynguin.large_language_model.prompts.constantpoolprompt import ConstantPoolPrompt
from pynguin.large_language_model.prompts.objectpoolprompt import ObjectPoolPrompt


def _user_message(prompt) -> str:
    return prompt.render_request().messages[-1]["content"]


def test_constant_pool_prompt():
    message = _user_message(ConstantPoolPrompt("X = 1", "pkg/mod.py", 7))
    assert "at most 7 values per type" in message
    assert "`pkg/mod.py`" in message
    assert "X = 1" in message
    assert '"bytes"' in message


def test_object_pool_prompt():
    prompt = ObjectPoolPrompt(
        "X = 1",
        "pkg/mod.py",
        ["pkg.mod.A", "pkg.other.B"],
        2,
        visibility_instructions="Only call public members.",
        api_signatures="class A(x: int)",
    )
    message = _user_message(prompt)
    assert "0: pkg.mod.A\n1: pkg.other.B" in message
    assert "write\n2 short" in message or "write 2 short" in message
    assert "test_build_<index>_<k>" in message
    assert "Only call public members." in message
    assert "class A(x: int)" in message


def test_object_pool_prompt_without_optional_sections():
    message = _user_message(ObjectPoolPrompt("X = 1", "pkg/mod.py", ["pkg.mod.A"], 1))
    assert "API of the module under test" not in message
