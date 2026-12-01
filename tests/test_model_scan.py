"""Tests for model_scan.py: finding an Ollama model's weight files and reading gguf-radar verdicts."""
import json
import stat
from pathlib import Path

from model_scan import ModelScanner, OllamaModelFiles, problems


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def model_layer(digest: str) -> dict:
    return {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{digest}"}


def test_finds_weights_for_each_kind_of_name(tmp_path):
    files = OllamaModelFiles(tmp_path)
    template_layer = {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:tmpl"}
    write_json(tmp_path / "manifests-v2/ollama.com/library/gemma4/e4b", {"layers": [model_layer("aaa"), template_layer]})
    write_json(tmp_path / "manifests/registry.ollama.ai/srizon/pixie/latest", {"layers": [model_layer("bbb")]})
    write_json(tmp_path / "manifests-v2/hf.co/lordx64/Qwable-v1-GGUF/Q8_0", {"layers": [model_layer("ccc")]})

    assert files.weight_files("gemma4:e4b") == [tmp_path / "blobs/sha256-aaa"]  # template layer ignored
    assert files.weight_files("srizon/pixie") == [tmp_path / "blobs/sha256-bbb"]  # legacy store, :latest
    assert files.weight_files("hf.co/lordx64/Qwable-v1-GGUF:Q8_0") == [tmp_path / "blobs/sha256-ccc"]
    assert files.weight_files("not-pulled:1b") == []


def test_manifest_list_yields_every_variant(tmp_path):
    write_json(tmp_path / "blobs/sha256-ggml", {"layers": [model_layer("w1")]})
    write_json(tmp_path / "blobs/sha256-llamacpp", {"layers": [model_layer("w2")]})
    write_json(tmp_path / "manifests-v2/ollama.com/library/qwen3.5/9b-q8_0",
               {"manifests": [{"digest": "sha256:ggml"}, {"digest": "sha256:llamacpp"}]})
    assert OllamaModelFiles(tmp_path).weight_files("qwen3.5:9b-q8_0") == [
        tmp_path / "blobs/sha256-w1", tmp_path / "blobs/sha256-w2"]


def fake_gguf_radar(tmp_path: Path, report: dict) -> str:
    """An executable that writes `report` to the --json path, like gguf-radar does."""
    report_file = tmp_path / "canned.json"
    report_file.write_text(json.dumps(report))
    script = tmp_path / "fake-gguf-radar"
    script.write_text(
        "#!/bin/sh\n"
        "while [ $# -gt 0 ]; do if [ \"$1\" = --json ]; then cp " + str(report_file) + " \"$2\"; fi; shift; done\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


def test_scan_reports_each_file_and_flags_anything_not_clean(tmp_path):
    report = {"results": [
        {"target": "/m/a.gguf", "verdict": "CLEAN", "files": [{"target": "/m/a.gguf", "verdict": "CLEAN"}]},
        {"target": "/m/dir", "verdict": "MALICIOUS", "files": [
            {"target": "/m/dir/b.gguf", "verdict": "CLEAN"},
            {"target": "/m/dir/c.gguf", "verdict": "MALICIOUS"}]},
        {"target": "/m/d.gguf", "verdict": "SUSPICIOUS"},
    ]}
    scanner = ModelScanner(fake_gguf_radar(tmp_path, report))
    results = scanner.scan([Path("/m/a.gguf"), Path("/m/dir"), Path("/m/d.gguf")])
    assert [(r.target, r.verdict) for r in results] == [
        ("/m/a.gguf", "CLEAN"), ("/m/dir/b.gguf", "CLEAN"), ("/m/dir/c.gguf", "MALICIOUS"), ("/m/d.gguf", "SUSPICIOUS")]
    assert [r.target for r in problems(results)] == ["/m/dir/c.gguf", "/m/d.gguf"]


def test_no_report_means_error_for_every_file(tmp_path):
    script = tmp_path / "broken-scanner"
    script.write_text("#!/bin/sh\nexit 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    results = ModelScanner(str(script)).scan([Path("/m/a.gguf")])
    assert [(r.target, r.verdict) for r in results] == [("/m/a.gguf", "ERROR")]
    assert problems(results) == results


def test_missing_scanner_is_reported_unavailable():
    assert not ModelScanner("/nonexistent/gguf-radar").available()


def test_reviewed_findings_are_accepted_only_for_the_same_file_and_verdict(tmp_path):
    from model_scan import ReviewedFindings, ScanResult

    reviewed = tmp_path / "scan_reviewed.yaml"
    reviewed.write_text(
        "sha256-aaa:\n  model: m:1b\n  verdict: SUSPICIOUS\n  reviewed: 2026-12-01\n  reason: checked\n")
    accepted = ReviewedFindings(reviewed).accepted()
    assert accepted == {"sha256-aaa": "SUSPICIOUS"}
    results = [
        ScanResult("/blobs/sha256-aaa", "SUSPICIOUS"),  # reviewed: accepted
        ScanResult("/blobs/sha256-aaa", "MALICIOUS"),   # same file, worse verdict: flagged
        ScanResult("/blobs/sha256-bbb", "SUSPICIOUS"),  # another file: flagged
        ScanResult("/blobs/sha256-ccc", "CLEAN"),
    ]
    assert [(r.target, r.verdict) for r in problems(results, accepted)] == [
        ("/blobs/sha256-aaa", "MALICIOUS"), ("/blobs/sha256-bbb", "SUSPICIOUS")]


def test_repo_reviewed_file_parses():
    from model_scan import ReviewedFindings

    accepted = ReviewedFindings(Path(__file__).resolve().parent.parent / "scan_reviewed.yaml").accepted()
    assert all(verdict in ("SUSPICIOUS", "MALICIOUS") for verdict in accepted.values())
