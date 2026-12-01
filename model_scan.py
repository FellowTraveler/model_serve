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
# GGUF layers an engine loads: weights, vision projectors (mmproj) and LoRA adapters
GGUF_LAYER_SUFFIXES = ("image.model", "image.projector", "image.adapter")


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
        """Every GGUF blob of the model (weights, projector, adapters), for each variant of a manifest list."""
        manifest = self.manifest_path(model_name)
        if manifest is None:
            return []
        return sorted(self.blobs_dir / digest for digest in self._weight_digests(json.loads(manifest.read_text())))

    def _weight_digests(self, manifest: dict) -> set[str]:
        digests = {
            layer["digest"].replace(":", "-")
            for layer in manifest.get("layers", [])
            if layer.get("mediaType", "").endswith(GGUF_LAYER_SUFFIXES)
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
        # macOS background priority (CPU and disk), so scans never slow foreground work
        self.priority = ["taskpolicy", "-b"] if shutil.which("taskpolicy") else []

    @classmethod
    def from_env(cls) -> "ModelScanner":
        return cls(os.environ.get("GGUF_RADAR_BIN") or "gguf-radar")

    def available(self) -> bool:
        return shutil.which(self.scanner_bin) is not None

    def version(self) -> str:
        """e.g. "gguf-radar 0.1.4"; a new version rescans everything (ScanCache)."""
        result = subprocess.run([self.scanner_bin, "--version"], capture_output=True, text=True, check=False)
        return result.stdout.strip()

    def scan(self, paths: list[Path]) -> list[ScanResult]:
        if not paths:
            return []
        with tempfile.TemporaryDirectory() as work_dir:
            report_path = Path(work_dir) / "report.json"
            # --no-token: never send a Hugging Face token; local scans make no requests anyway.
            subprocess.run(
                [*self.priority, self.scanner_bin, "scan", "--no-token", "--no-color", "--json", str(report_path),
                 *map(str, paths)],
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


class ScanCache:
    """Each scanned file's verdict, by sha256 file name (an Ollama blob's name), so each file is
    scanned once. Tied to the scanner's version: a new version starts empty and rescans all."""

    def __init__(self, path: Path, scanner_version: str):
        self.path = Path(path)
        self.scanner_version = scanner_version
        self.verdicts: dict[str, str] = {}
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            if saved.get("scanner") == scanner_version:
                self.verdicts = dict(saved.get("verdicts", {}))

    @classmethod
    def from_env(cls, scanner_version: str) -> "ScanCache":
        path = os.environ.get("MODEL_SCAN_CACHE") or "~/.cache/model_serve/scan_verdicts.json"
        return cls(Path(os.path.expanduser(path)), scanner_version)

    def verdict(self, file_name: str) -> str | None:
        return self.verdicts.get(file_name)

    def record(self, results: list[ScanResult]):
        self.verdicts.update((Path(result.target).name, result.verdict) for result in results)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"scanner": self.scanner_version, "verdicts": self.verdicts}, indent=1))


def scan_ollama_models(model_names: list[str], files: OllamaModelFiles, scanner: ModelScanner,
                       cache: ScanCache, accepted: dict[str, str]) -> dict[str, list[ScanResult]]:
    """Return model -> findings for these models, scanning only files without a cached verdict.

    Verdicts are cached per file (sha256) and scanner version, so the hourly sync rescans nothing
    it has seen. A file shared by several models flags each of them.
    """
    models_by_file: dict[Path, list[str]] = {}
    for name in model_names:
        for path in files.weight_files(name):
            models_by_file.setdefault(path, []).append(name)
    unscanned = [path for path in models_by_file if cache.verdict(path.name) is None]
    new_results = scanner.scan(unscanned)
    cache.record([result for result in new_results if result.verdict != "ERROR"])  # retry errors next time
    cache.save()
    scanned = {Path(result.target): result for result in new_results}
    results = [scanned.get(path) or ScanResult(str(path), cache.verdict(path.name) or "ERROR") for path in models_by_file]
    findings: dict[str, list[ScanResult]] = {}
    for result in problems(results, accepted):
        for name in models_by_file.get(Path(result.target), []):
            findings.setdefault(name, []).append(result)
    return findings


def problems(results: list[ScanResult], accepted: dict[str, str] | None = None) -> list[ScanResult]:
    """Results that need a person's attention: anything but CLEAN, unless reviewed and accepted."""
    accepted = accepted or {}
    return [
        result for result in results
        if result.verdict != CLEAN and accepted.get(Path(result.target).name) != result.verdict
    ]
