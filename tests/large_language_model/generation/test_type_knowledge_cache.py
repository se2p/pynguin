# SPDX-FileCopyrightText: 2026 Pynguin Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for isolated, persistent type-template knowledge."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

import pynguin.configuration as config
from pynguin.large_language_model.generation.type_knowledge_cache import TypeKnowledgeCache


def test_round_trip_and_overwrite(tmp_path: Path) -> None:
    """Persist updates and reload them in an independent cache instance."""
    config.configuration.statistics_output.report_dir = str(tmp_path / "reports")
    cache = TypeKnowledgeCache()
    assert cache.get("list") is None
    cache.set("list", "old template")
    cache.set("list", "updated template")
    cache.set("dict", "dictionary template")
    assert TypeKnowledgeCache().get("list") == "updated template"
    assert json.loads(cache.cache_file.read_text()) == {
        "list": "updated template",
        "dict": "dictionary template",
    }


@pytest.mark.parametrize("failure", ["corrupt", "unreadable"])
def test_load_failure_starts_empty(tmp_path: Path, failure: str) -> None:
    """Recover from invalid JSON and filesystem errors without losing availability."""
    config.configuration.statistics_output.report_dir = str(tmp_path)
    (tmp_path / "type_knowledge_cache.json").write_text("{invalid json", encoding="utf-8")
    if failure == "unreadable":
        with patch.object(Path, "open", side_effect=OSError("permission denied")):
            cache = TypeKnowledgeCache()
    else:
        cache = TypeKnowledgeCache()
    assert cache.get("list") is None


def test_save_failure_retains_in_memory_entry(tmp_path: Path) -> None:
    """A failed disk write must retain the usable in-memory template."""
    config.configuration.statistics_output.report_dir = str(tmp_path)
    cache = TypeKnowledgeCache()
    with patch.object(Path, "open", side_effect=OSError("disk full")):
        cache.set("list", "template")
    assert cache.get("list") == "template"


def test_clear_is_idempotent(tmp_path: Path) -> None:
    """Clear both memory and disk, including an already absent cache file."""
    config.configuration.statistics_output.report_dir = str(tmp_path)
    cache = TypeKnowledgeCache()
    cache.set("list", "template")
    cache.clear()
    cache.clear()
    assert cache.get("list") is None
    assert not cache.cache_file.exists()
