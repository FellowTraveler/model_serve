"""Tests for model_repair.py with a stand-in gguf-radar and a fake `ollama`."""
import hashlib
import shutil
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import model_repair
from model_repair import ModelRepairer, RepairError
from model_scan import ModelScanner

FAKE_RADAR = """#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
if args[0] == "--version":
    print("gguf-radar 9.9"); sys.exit(0)
if args[0] == "sanitize":
    src, out = args[1], args[args.index("-o") + 1]
    data = open(src, "rb").read().replace(b"HIDDEN", b"")      # "removes hidden data"
    if "--strip-template" in args:
        data = data.replace(b"BAD", b"")
    open(out, "wb").write(data)
    open(out + ".args", "w").write(" ".join(args))
    sys.exit(0)
if args[0] == "scan":
    out = args[args.index("--json") + 1]
    paths = [a for a in args[1:] if not a.startswith("--") and a != out]
    results = [{"target": p, "verdict": "SUSPICIOUS" if b"BAD" in open(p, "rb").read() else "CLEAN"} for p in paths]
    json.dump({"results": results}, open(out, "w"))
"""


class FakeOllama:
    """Answers `ollama show --modelfile` and records `ollama create`; runs anything else."""

    def __init__(self, modelfile: str):
        self.modelfile = modelfile
        self.created = None

    def __call__(self, command, **kwargs):
        if command[:2] == ["ollama", "show"]:
            return SimpleNamespace(returncode=0, stdout=self.modelfile, stderr="")
        if command[:2] == ["ollama", "create"]:
            self.created = (command[2], Path(command[4]).read_text())
            return SimpleNamespace(returncode=0, stdout="success", stderr="")
        return subprocess.run(command, **kwargs)


def setup_store(tmp_path: Path, weights: bytes):
    blobs = tmp_path / "models" / "blobs"
    blobs.mkdir(parents=True)
    weight_blob = blobs / "sha256-old"
    weight_blob.write_bytes(weights)
    radar = tmp_path / "fake-gguf-radar"
    radar.write_text(FAKE_RADAR)
    radar.chmod(radar.stat().st_mode | stat.S_IEXEC)
    scanner = ModelScanner(str(radar))
    scanner.priority = []  # keep the test fast and portable
    modelfile = f"FROM {weight_blob}\nFROM /elsewhere/projector.gguf\nTEMPLATE \"\"\"{{{{ .Prompt }}}}\"\"\"\nPARAMETER stop <end>\n"
    return blobs, weight_blob, scanner, FakeOllama(modelfile)


def test_repair_rebuilds_the_model_from_a_verified_clean_copy(tmp_path):
    blobs, old, scanner, ollama = setup_store(tmp_path, b"weights HIDDEN payload")
    new_files = ModelRepairer(scanner, blobs, run=ollama).repair("m:1b")

    clean = b"weights  payload"
    expected = blobs / f"sha256-{hashlib.sha256(clean).hexdigest()}"
    assert new_files == [expected]
    assert expected.read_bytes() == clean
    name, modelfile = ollama.created
    assert name == "m:1b"
    assert f"FROM {expected}\n" in modelfile
    assert "FROM /elsewhere/projector.gguf\n" in modelfile          # not an Ollama blob: untouched
    assert 'TEMPLATE """{{ .Prompt }}"""' in modelfile and "PARAMETER stop <end>" in modelfile
    assert old.exists()                                              # Ollama prunes it, not us
    assert not (blobs.parent / "model_serve-repair").exists()        # work files removed


def test_template_options_reach_sanitize(tmp_path):
    blobs, _, scanner, ollama = setup_store(tmp_path, b"weights BAD template")
    calls = []

    def recording_run(command, **kwargs):
        calls.append(command)
        return ollama(command, **kwargs)

    ModelRepairer(scanner, blobs, run=recording_run).repair("m:1b", strip_template=True)
    sanitize = next(c for c in calls if "sanitize" in c)
    assert "--strip-template" in sanitize
    template = tmp_path / "original.jinja"
    template.write_text("{{ messages }}")
    calls.clear()
    with pytest.raises(RepairError):  # replacing the template doesn't remove BAD in this fake
        ModelRepairer(scanner, blobs, run=recording_run).repair("m:1b", template=template)
    assert ["--replace-template", str(template)] == next(c for c in calls if "sanitize" in c)[-2:]


def test_a_copy_that_still_isnt_clean_stops_the_repair(tmp_path):
    blobs, old, scanner, ollama = setup_store(tmp_path, b"weights BAD template")
    with pytest.raises(RepairError, match="still doesn't scan CLEAN"):
        ModelRepairer(scanner, blobs, run=ollama).repair("m:1b")
    assert ollama.created is None
    assert sorted(p.name for p in blobs.iterdir()) == ["sha256-old"]
    assert not (blobs.parent / "model_serve-repair").exists()


def test_a_model_without_weight_blobs_is_refused(tmp_path):
    blobs, _, scanner, _ = setup_store(tmp_path, b"weights")
    with pytest.raises(RepairError, match="no weight files"):
        ModelRepairer(scanner, blobs, run=FakeOllama("FROM /elsewhere/x.gguf\n")).repair("m:1b")


def test_not_enough_space_is_refused_before_writing(tmp_path, monkeypatch):
    blobs, _, scanner, ollama = setup_store(tmp_path, b"weights")
    monkeypatch.setattr(model_repair.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 10, 0))
    with pytest.raises(RepairError, match="free"):
        ModelRepairer(scanner, blobs, run=ollama).repair("m:1b")
    assert ollama.created is None
