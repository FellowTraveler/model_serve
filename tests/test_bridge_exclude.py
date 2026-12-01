"""Tests for bridge_exclude.py: reading the exclude list and quarantining models."""
from pathlib import Path

import pytest

import bridge_exclude
from bridge_exclude import BridgeExcludeList

EXAMPLE = """# Models the bridge must not link.

# Ollama-only formats
ollama_only:
  - gemma4:e4b
  - gemma4:latest

# gguf-radar did not scan these clean
quarantined: []
"""


def make_list(tmp_path: Path, text: str = EXAMPLE) -> BridgeExcludeList:
    path = tmp_path / "bridge_exclude.yaml"
    path.write_text(text)
    return BridgeExcludeList(path)


def test_names_cover_both_sections(tmp_path):
    exclude = make_list(tmp_path, EXAMPLE.replace("quarantined: []", "quarantined:\n  - evil:1b"))
    assert exclude.names() == ["gemma4:e4b", "gemma4:latest", "evil:1b"]


def test_quarantine_adds_entries_and_keeps_comments(tmp_path):
    exclude = make_list(tmp_path)
    exclude.quarantine("evil:1b")
    exclude.quarantine("worse:2b")
    exclude.quarantine("evil:1b")  # already there: no duplicate
    assert exclude.quarantined() == ["evil:1b", "worse:2b"]
    assert "# gguf-radar did not scan these clean" in exclude.path.read_text()
    assert exclude.names()[-2:] == ["evil:1b", "worse:2b"]


def test_quarantine_refuses_a_file_whose_last_section_isnt_quarantined(tmp_path):
    exclude = make_list(tmp_path, "quarantined:\n  - a:1b\nollama_only:\n  - b:1b\n")
    with pytest.raises(ValueError):
        exclude.quarantine("c:1b")


def test_missing_file_excludes_nothing(tmp_path):
    assert BridgeExcludeList(tmp_path / "absent.yaml").names() == []


def test_repo_list_parses_and_has_the_ollama_only_models():
    repo_list = BridgeExcludeList(Path(bridge_exclude.__file__).parent / "bridge_exclude.yaml")
    names = repo_list.names()
    assert "gemma4:26b-a4b-it-q4_K_M" in names
    assert all(isinstance(name, str) and name for name in repo_list.quarantined())


def test_unquarantine_removes_entries_and_restores_the_empty_list(tmp_path):
    exclude = make_list(tmp_path)
    exclude.quarantine("evil:1b")
    exclude.quarantine("worse:2b")
    exclude.unquarantine("evil:1b")
    assert exclude.quarantined() == ["worse:2b"]
    exclude.unquarantine("worse:2b")
    exclude.unquarantine("never-there:1b")  # no-op
    assert exclude.quarantined() == []
    assert exclude.path.read_text().rstrip().endswith("quarantined: []")
    assert exclude.names() == ["gemma4:e4b", "gemma4:latest"]
    assert "# gguf-radar did not scan these clean" in exclude.path.read_text()
