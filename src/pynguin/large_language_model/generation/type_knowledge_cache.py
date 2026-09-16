#  This file is part of Pynguin.
#
#  SPDX-FileCopyrightText: 2019–2024 Pynguin Contributors
#
#  SPDX-License-Identifier: MIT
#
"""Provides a persistent Type Knowledge Cache for LLM-generated STF templates."""

import json
import logging
import tempfile
from pathlib import Path

import pynguin.configuration as config

_logger = logging.getLogger(__name__)


class TypeKnowledgeCache:
    """A persistent cache for object setup templates based on type strings."""

    def __init__(self):
        """Initializes the cache and loads existing knowledge from disk."""
        if config.configuration and config.configuration.statistics_output.report_dir:
            output_dir = Path(config.configuration.statistics_output.report_dir).resolve()
        else:
            output_dir = Path(tempfile.gettempdir()) / "pynguin"

        output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = output_dir / "type_knowledge_cache.json"

        self._cache: dict[str, str] = self._load_cache()

    def _load_cache(self) -> dict[str, str]:
        """Loads the cache from the JSON file."""
        if not self.cache_file.exists():
            return {}

        try:
            with self.cache_file.open("r", encoding="utf-8") as file:
                return json.load(file)
        except (json.JSONDecodeError, OSError) as error:
            _logger.warning("Could not load Type Knowledge Cache: %s", error)
            return {}

    def _save_cache(self) -> None:
        """Persists the cache to the JSON file."""
        try:
            with self.cache_file.open("w", encoding="utf-8") as file:
                json.dump(self._cache, file, indent=4)
        except OSError as error:
            _logger.warning("Could not save Type Knowledge Cache: %s", error)

    def get(self, type_string: str) -> str | None:
        """Retrieves the STF template for a given type string.

        Args:
            type_string: The resolved type (e.g., 'pandas.DataFrame').

        Returns:
            The cached STF template if it exists, else None.
        """
        return self._cache.get(type_string)

    def set(self, type_string: str, stf_template: str) -> None:
        """Saves a validated STF template for a given type string.

        Args:
            type_string: The resolved type.
            stf_template: The validated STF template.
        """
        self._cache[type_string] = stf_template
        self._save_cache()

    def clear(self) -> None:
        """Clears all entries in the cache and deletes the file."""
        self._cache.clear()
        self.cache_file.unlink(missing_ok=True)
