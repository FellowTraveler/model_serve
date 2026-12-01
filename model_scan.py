"""Security scan of downloaded models with gguf-radar.

gguf-radar (https://github.com/Root0ne/gguf-radar) checks model files for hidden payloads
(data after the last tensor, non-zero padding, content hidden in unused weight blocks) and
for poisoned chat templates, without running the model or rendering the template.
`./model pull` scans a model before it is linked anywhere; `./model scan` scans everything.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

CLEAN = "CLEAN"
DEFAULT_REGISTRIES = ("ollama.com", "registry.ollama.ai")  # v2 and legacy names of Ollama's registry
LIBRARY_NAMESPACE = "library"
MODEL_LAYER_SUFFIX = "image.model"


class OllamaModelFiles:
    """Finds the weight files (blobs) of an Ollama model from its manifest."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.blobs_dir = self.models_dir / "blobs"

    @classmethod
    def from_env(cls) -> "OllamaModelFiles":
        return cls(Path(os.path.expanduser(os.environ.get("OLLAMA_MODELS") or "~/.ollama/models")))

    def manifest_path(self, model_name: str) -> Path | None:
        """The manifest for a name as `ollama list` shows it (manifests-v2 preferred, as Ollama does)."""
        name, _, tag = model_name.partition(":")
        parts = name.split("/")
        if len(parts) == 1:
            parts = [LIBRARY_NAMESPACE, *parts]
        candidates = []
        if len(parts) == 2:
            for base, registry in (("manifests-v2", DEFAULT_REGISTRIES[0]), ("manifests", DEFAULT_REGISTRIES[1])):
                candidates.append(self.models_dir / base / registry / parts[0] / parts[1] / (tag or "latest"))
        else:
            for base in ("manifests-v2", "manifests"):
                candidates.append(self.models_dir / base / Path(*parts) / (tag or "latest"))
        return next((path for path in candidates if path.exists()), None)

    def weight_files(self, model_name: str) -> list[Path]:
        """Every weight blob of the model, including each variant of a manifest list."""
        manifest = self.manifest_path(model_name)
        if manifest is None:
            return []
        return sorted(self.blobs_dir / digest for digest in self._weight_digests(json.loads(manifest.read_text())))

    def _weight_digests(self, manifest: dict) -> set[str]:
        digests = {
            layer["digest"].replace(":", "-")
            for layer in manifest.get("layers", [])
            if layer.get("mediaType", "").endswith(MODEL_LAYER_SUFFIX)
        }
        for variant in manifest.get("manifests", []):  # manifest list: per-runner variants
            variant_path = self.blobs_dir / variant["digest"].replace(":", "-")
            if variant_path.exists():
                digests |= self._weight_digests(json.loads(variant_path.read_text()))
        return digests


@dataclass
class ScanResult:
    target: str
    verdict: str  # CLEAN, SUSPICIOUS, MALICIOUS or ERROR


class ModelScanner:
    """Runs gguf-radar on local files and reads its verdicts. Never uses the network for local files."""

    def __init__(self, scanner_bin: str):
        self.scanner_bin = scanner_bin

    @classmethod
    def from_env(cls) -> "ModelScanner":
        return cls(os.environ.get("GGUF_RADAR_BIN") or "gguf-radar")

    def available(self) -> bool:
        return shutil.which(self.scanner_bin) is not None

    def scan(self, paths: list[Path]) -> list[ScanResult]:
        if not paths:
            return []
        with tempfile.TemporaryDirectory() as work_dir:
            report_path = Path(work_dir) / "report.json"
            # --no-token: never send a Hugging Face token; local scans make no requests anyway.
            subprocess.run(
                [self.scanner_bin, "scan", "--no-token", "--no-color", "--json", str(report_path), *map(str, paths)],
                capture_output=True, text=True, check=False,
            )
            if not report_path.exists():
                return [ScanResult(str(path), "ERROR") for path in paths]
            report = json.loads(report_path.read_text())
        # A folder target holds one entry per file found in it; report each file.
        return [
            ScanResult(entry["target"], entry["verdict"])
            for item in report.get("results", [])
            for entry in (item.get("files") or [item])
        ]


class ReviewedFindings:
    """Findings a person reviewed and accepted (scan_reviewed.yaml), keyed by the file's sha256.

    A file is skipped only while it keeps the recorded verdict: a changed file has another
    sha256, and a new verdict doesn't match, so either is flagged again.
    """

    def __init__(self, path: Path):
        self.path = Path(path)

    def accepted(self) -> dict[str, str]:
        """sha256 file name -> accepted verdict."""
        # Imported here: ./model imports this module before switching to the project's Python.
        import yaml

        if not self.path.exists():
            return {}
        entries = yaml.safe_load(self.path.read_text()) or {}
        return {name: entry["verdict"] for name, entry in entries.items()}


def problems(results: list[ScanResult], accepted: dict[str, str] | None = None) -> list[ScanResult]:
    """Results that need a person's attention: anything but CLEAN, unless reviewed and accepted."""
    accepted = accepted or {}
    return [
        result for result in results
        if result.verdict != CLEAN and accepted.get(Path(result.target).name) != result.verdict
    ]
