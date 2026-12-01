"""The models the bridge must not link (bridge_exclude.yaml): Ollama-only formats and
models quarantined because gguf-radar did not scan them clean."""
from __future__ import annotations

from pathlib import Path

SECTIONS = ("ollama_only", "quarantined")
QUARANTINED_EMPTY = "quarantined: []"


class BridgeExcludeList:
    """Reads bridge_exclude.yaml and adds quarantined models, keeping its comments."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def _sections(self) -> dict:
        # Imported here, not at the top: ./model imports this module before it restarts
        # itself under the project's Python, where PyYAML is installed.
        import yaml

        if not self.path.exists():
            return {}
        return yaml.safe_load(self.path.read_text()) or {}

    def names(self) -> list[str]:
        """Every excluded model name, for the bridge's --exclude."""
        sections = self._sections()
        return [name for section in SECTIONS for name in (sections.get(section) or [])]

    def quarantined(self) -> list[str]:
        return list(self._sections().get("quarantined") or [])

    def quarantine(self, model_name: str):
        """Add a model to the quarantined section (the file's last section)."""
        if model_name in self.quarantined():
            return
        text = self.path.read_text()
        if QUARANTINED_EMPTY in text:
            text = text.replace(QUARANTINED_EMPTY, f"quarantined:\n  - {model_name}")
        else:
            text = text.rstrip("\n") + f"\n  - {model_name}\n"
        self.path.write_text(text)
        if model_name not in self.quarantined():
            raise ValueError(f"could not add {model_name} to {self.path}: the quarantined section must come last")

    def unquarantine(self, model_name: str):
        """Remove a model from the quarantined section (the file's last section)."""
        if model_name not in self.quarantined():
            return
        head, marker, section = self.path.read_text().rpartition("quarantined:")
        section = "".join(line for line in section.splitlines(keepends=True) if line.strip() != f"- {model_name}")
        text = head + marker + section
        if not section.strip():
            text = text.rstrip("\n").removesuffix("quarantined:") + QUARANTINED_EMPTY + "\n"
        self.path.write_text(text)
        if model_name in self.quarantined():
            raise ValueError(f"could not remove {model_name} from {self.path}")
