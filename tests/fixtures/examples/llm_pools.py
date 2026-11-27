#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2026 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Fixture for the LLM constant and object pool seeding."""

from __future__ import annotations


class Config:
    """A configuration whose interesting values a random search rarely guesses."""

    def __init__(self, name: str, limit: int) -> None:
        """Create a configuration.

        Args:
            name: The name.
            limit: The limit.
        """
        self.name = name
        self.limit = limit


def is_magic(config: Config) -> bool:
    """Check for the magic configuration.

    Args:
        config: The configuration.

    Returns:
        Whether the configuration is the magic one.
    """
    return config.name == "open sesame" and config.limit == 4242


def is_password(word: str) -> bool:
    """Check for the password.

    Args:
        word: The word.

    Returns:
        Whether the word is the password.
    """
    return word == "swordfish"
