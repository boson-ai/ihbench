"""Offline checks that CLI > YAML config > built-in default in the scripts."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_yaml(tmp_path, body):
    path = tmp_path / "cfg.yaml"
    path.write_text(body)
    return str(path)


def run_inference(monkeypatch, tmp_path, cli, yaml_body=None):
    """Run run_inference_api.main() with no I/O; return the values it used."""
    mod = load_script("run_inference_api")
    seen = {}

    class FakePool:
        def __init__(self, max_workers):
            seen["max_workers"] = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_config(temperature, max_new_tokens):
        seen["temperature"] = temperature
        seen["max_new_tokens"] = max_new_tokens

    monkeypatch.setattr(mod, "load_eval_samples_from_hf", lambda *a, **k: [])
    monkeypatch.setattr(mod, "make_client", lambda args: None)
    monkeypatch.setattr(mod, "GenerationConfig", fake_config)
    monkeypatch.setattr(mod, "ThreadPoolExecutor", FakePool)
    argv = ["run_inference_api.py", "--output", str(tmp_path / "out.jsonl")]
    if yaml_body is not None:
        argv += ["--config", write_yaml(tmp_path, yaml_body)]
    else:
        argv += ["--backend", "openai", "--model", "m"]
    monkeypatch.setattr(sys, "argv", argv + cli)
    mod.main()
    return seen


API_YAML = "backend: openai\nmodel: m\ntemperature: 0.3\nmax_new_tokens: 128\nmax_workers: 4\n"


def test_api_yaml_applies_when_cli_omitted(monkeypatch, tmp_path):
    seen = run_inference(monkeypatch, tmp_path, [], API_YAML)
    assert seen == {"temperature": 0.3, "max_new_tokens": 128, "max_workers": 4}


def test_api_yaml_zero_temperature_preserved(monkeypatch, tmp_path):
    seen = run_inference(monkeypatch, tmp_path, [], "backend: openai\nmodel: m\ntemperature: 0.0\n")
    assert seen["temperature"] == 0.0


def test_api_cli_overrides_yaml(monkeypatch, tmp_path):
    cli = ["--temperature", "0.0", "--max-new-tokens", "64", "--max-workers", "2"]
    seen = run_inference(monkeypatch, tmp_path, cli, API_YAML)
    assert seen == {"temperature": 0.0, "max_new_tokens": 64, "max_workers": 2}


def test_api_defaults_when_neither_sets_them(monkeypatch, tmp_path):
    seen = run_inference(monkeypatch, tmp_path, [], "backend: openai\nmodel: m\n")
    assert seen == {"temperature": 1.0, "max_new_tokens": 4096, "max_workers": 8}
    seen = run_inference(monkeypatch, tmp_path, [])
    assert seen == {"temperature": 1.0, "max_new_tokens": 4096, "max_workers": 8}


def run_evaluate(monkeypatch, tmp_path, cli, yaml_body=None):
    """Run run_evaluate.main() with no I/O; return the max_concurrent it used."""
    mod = load_script("run_evaluate")
    seen = {}

    async def fake_run_evaluation(client, model, pairs, path, temp, effort, max_concurrent):
        seen["max_concurrent"] = max_concurrent
        return []

    monkeypatch.setattr(mod, "load_eval_samples_from_hf", lambda *a, **k: [])
    monkeypatch.setattr(mod, "load_responses", lambda path: {})
    monkeypatch.setattr(mod, "load_baseline_from_hf", lambda *a, **k: {})
    monkeypatch.setattr(mod, "run_evaluation", fake_run_evaluation)
    monkeypatch.setattr(mod, "format_report", lambda *a, **k: "")
    argv = ["run_evaluate.py", "--responses", "r.jsonl", "--output", str(tmp_path / "o.jsonl")]
    if yaml_body is not None:
        argv += ["--judge-config", write_yaml(tmp_path, yaml_body)]
    monkeypatch.setattr(sys, "argv", argv + cli)
    mod.main()
    return seen["max_concurrent"]


def test_evaluate_yaml_applies_when_cli_omitted(monkeypatch, tmp_path):
    assert run_evaluate(monkeypatch, tmp_path, [], "model: j\nmax_concurrent: 20\n") == 20


def test_evaluate_cli_overrides_yaml(monkeypatch, tmp_path):
    cli = ["--max-concurrent", "7"]
    assert run_evaluate(monkeypatch, tmp_path, cli, "model: j\nmax_concurrent: 20\n") == 7


def test_evaluate_default_when_neither_sets_it(monkeypatch, tmp_path):
    assert run_evaluate(monkeypatch, tmp_path, [], "model: j\n") == 40
    assert run_evaluate(monkeypatch, tmp_path, []) == 40
