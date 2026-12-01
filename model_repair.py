"""Repair an Ollama model with gguf-radar's sanitize: rebuild each weight file without its hiding
places, verify the copy scans clean, and re-create the model from it.

gguf-radar sanitize drops data after the last tensor, zeroes padding and the unused bytes of
zero-scale blocks, and can replace or strip the chat template. The weights the model uses are
unchanged. Repair is started by a person: a finding is evidence about the publisher, and a
poisoned template needs a chosen replacement (see README, "Storing Each Model Once").
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

from model_scan import CLEAN, ModelScanner

FROM_LINE = re.compile(r"^FROM (\S+)$", re.MULTILINE)
HASH_CHUNK_BYTES = 64 << 20
SPACE_MARGIN = 1.1  # free space needed, as a multiple of the files being repaired


class RepairError(Exception):
    """Repair stopped; the model was left as it was."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRepairer:
    """Rebuilds an Ollama model from sanitized copies of its weight files."""

    def __init__(self, scanner: ModelScanner, blobs_dir: Path, run=subprocess.run):
        self.scanner = scanner
        self.blobs_dir = Path(blobs_dir)
        # Clean copies are written next to the blob store, so moving them in is a rename.
        self.work_dir = self.blobs_dir.parent / "model_serve-repair"
        self.run = run

    def repair(self, model_name: str, template: Path | None = None, strip_template: bool = False) -> list[Path]:
        """Replace the model's weight files with verified clean copies; return the new files."""
        modelfile = self._modelfile(model_name)
        sources = [Path(p) for p in FROM_LINE.findall(modelfile) if Path(p).parent == self.blobs_dir]
        if not sources:
            raise RepairError(f"{model_name} has no weight files in {self.blobs_dir}")
        self._check_space(sources)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        try:
            replacements = {src: self._clean_copy(src, template, strip_template) for src in sources}
            for src, blob in replacements.items():
                modelfile = modelfile.replace(f"FROM {src}\n", f"FROM {blob}\n")
            self._create(model_name, modelfile)
        finally:
            shutil.rmtree(self.work_dir, ignore_errors=True)
        return list(replacements.values())

    def _modelfile(self, model_name: str) -> str:
        result = self.run(["ollama", "show", "--modelfile", model_name], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RepairError(f"ollama show failed for {model_name}: {result.stderr.strip()}")
        return result.stdout if result.stdout.endswith("\n") else result.stdout + "\n"

    def _check_space(self, sources: list[Path]):
        needed = sum(src.stat().st_size for src in sources) * SPACE_MARGIN
        free = shutil.disk_usage(self.blobs_dir).free
        if free < needed:
            raise RepairError(f"needs {needed / 1e9:.0f} GB free next to the Ollama blobs, has {free / 1e9:.0f} GB")

    def _clean_copy(self, src: Path, template: Path | None, strip_template: bool) -> Path:
        """Sanitize src, verify the copy scans CLEAN, and move it into the blob store by its sha256."""
        clean = self.work_dir / f"{src.name}.clean.gguf"
        command = [*self.scanner.priority, self.scanner.scanner_bin, "sanitize", str(src), "-o", str(clean)]
        if template is not None:
            command += ["--replace-template", str(template)]
        elif strip_template:
            command += ["--strip-template"]
        result = self.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not clean.exists():
            raise RepairError(f"gguf-radar sanitize failed for {src.name}: {(result.stderr or result.stdout).strip()}")
        verdicts = self.scanner.scan([clean])
        if [v.verdict for v in verdicts] != [CLEAN]:
            found = ", ".join(v.verdict for v in verdicts) or "no result"
            raise RepairError(f"the clean copy of {src.name} still doesn't scan CLEAN ({found}); "
                              "a template finding needs --template or --strip-template")
        blob = self.blobs_dir / f"sha256-{sha256_of(clean)}"
        if blob.exists():
            clean.unlink()
        else:
            os.replace(clean, blob)  # same disk: a rename, not a copy
        return blob

    def _create(self, model_name: str, modelfile: str):
        path = self.work_dir / "Modelfile"
        path.write_text(modelfile)
        result = self.run(["ollama", "create", model_name, "-f", str(path)], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RepairError(f"ollama create failed for {model_name}: {(result.stderr or result.stdout).strip()}")
