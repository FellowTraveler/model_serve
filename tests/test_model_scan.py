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


def test_projectors_and_adapters_are_scanned_too(tmp_path):
    projector = {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:proj"}
    adapter = {"mediaType": "application/vnd.ollama.image.adapter", "digest": "sha256:lora"}
    params = {"mediaType": "application/vnd.ollama.image.params", "digest": "sha256:params"}
    write_json(tmp_path / "manifests-v2/hf.co/google/gemma-4/latest",
               {"layers": [model_layer("w"), projector, adapter, params]})
    assert OllamaModelFiles(tmp_path).weight_files("hf.co/google/gemma-4") == [
        tmp_path / "blobs/sha256-lora", tmp_path / "blobs/sha256-proj", tmp_path / "blobs/sha256-w"]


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


def logging_scanner(tmp_path: Path, bad_names: set[str]) -> tuple[str, Path]:
    """Stand-in gguf-radar: CLEAN unless the file name is in bad_names; logs each scanned path."""
    log = tmp_path / "scanned.log"
    script = tmp_path / "logging-gguf-radar"
    script.write_text(f"""#!/usr/bin/env python3
import json, sys
if sys.argv[1] == "--version":
    print("gguf-radar 9.9"); sys.exit(0)
args = sys.argv[2:]
out = args[args.index("--json") + 1]
paths = [a for a in args if not a.startswith("--") and a != out]
with open({str(log)!r}, "a") as f:
    f.writelines(p + "\\n" for p in paths)
bad = {sorted(bad_names)!r}
results = [{{"target": p, "verdict": "MALICIOUS" if p.rsplit("/", 1)[-1] in bad else "CLEAN"}} for p in paths]
json.dump({{"results": results}}, open(out, "w"))
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script), log


def two_models_sharing_a_file(tmp_path: Path) -> OllamaModelFiles:
    store = tmp_path / "ollama"
    write_json(store / "manifests-v2/ollama.com/library/good/1b", {"layers": [model_layer("good")]})
    write_json(store / "manifests-v2/ollama.com/library/bad/1b", {"layers": [model_layer("bad")]})
    write_json(store / "manifests-v2/ollama.com/library/badcopy/1b", {"layers": [model_layer("bad")]})
    return OllamaModelFiles(store)


def test_scan_cache_is_tied_to_the_scanner_version(tmp_path):
    from model_scan import ScanCache

    from model_scan import ScanResult

    path = tmp_path / "cache.json"
    cache = ScanCache(path, "gguf-radar 0.1.4")
    cache.record([ScanResult("/blobs/sha256-a", "CLEAN"), ScanResult("/blobs/sha256-b", "SUSPICIOUS")])
    cache.save()
    assert ScanCache(path, "gguf-radar 0.1.4").verdict("sha256-a") == "CLEAN"
    assert ScanCache(path, "gguf-radar 0.1.4").verdict("sha256-b") == "SUSPICIOUS"
    assert ScanCache(path, "gguf-radar 0.2.0").verdict("sha256-a") is None  # new version: rescan


def test_scan_ollama_models_scans_each_file_once_and_flags_every_model_using_a_bad_file(tmp_path):
    from model_scan import ScanCache, scan_ollama_models

    files = two_models_sharing_a_file(tmp_path)
    scanner_bin, log = logging_scanner(tmp_path, {"sha256-bad"})
    scanner = ModelScanner(scanner_bin)
    cache = ScanCache(tmp_path / "cache.json", scanner.version())
    names = ["good:1b", "bad:1b", "badcopy:1b"]

    findings = scan_ollama_models(names, files, scanner, cache, accepted={})
    assert sorted(findings) == ["bad:1b", "badcopy:1b"]
    assert [r.verdict for r in findings["bad:1b"]] == ["MALICIOUS"]
    assert sorted(Path(p).name for p in log.read_text().split()) == ["sha256-bad", "sha256-good"]

    # Second run (e.g. the hourly sync): nothing is rescanned; the bad file is flagged from the cache.
    log.write_text("")
    cache = ScanCache(tmp_path / "cache.json", scanner.version())
    findings = scan_ollama_models(names, files, scanner, cache, accepted={})
    assert sorted(findings) == ["bad:1b", "badcopy:1b"]
    assert log.read_text() == ""


def test_scan_errors_are_not_cached(tmp_path):
    from model_scan import ScanCache, scan_ollama_models

    files = two_models_sharing_a_file(tmp_path)
    script = tmp_path / "failing-scanner"
    script.write_text("#!/bin/sh\n[ \"$1\" = --version ] && echo 'gguf-radar 9.9'\nexit 1\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    scanner = ModelScanner(str(script))
    cache = ScanCache(tmp_path / "cache.json", scanner.version())
    findings = scan_ollama_models(["good:1b"], files, scanner, cache, accepted={})
    assert [r.verdict for r in findings["good:1b"]] == ["ERROR"]  # unscanned: not linked
    assert cache.verdict("sha256-good") is None                   # retried next sync


def test_scan_ollama_models_honours_reviewed_findings(tmp_path):
    from model_scan import ScanCache, scan_ollama_models

    files = two_models_sharing_a_file(tmp_path)
    scanner = ModelScanner(logging_scanner(tmp_path, {"sha256-bad"})[0])
    cache = ScanCache(tmp_path / "cache.json", scanner.version())
    findings = scan_ollama_models(["bad:1b"], files, scanner, cache, accepted={"sha256-bad": "MALICIOUS"})
    assert findings == {}
