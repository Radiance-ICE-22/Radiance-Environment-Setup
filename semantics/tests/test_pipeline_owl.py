"""semantic_pipeline.py's owl step: where the owlv2 env is, the command it runs, and the error without the env."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "figs"))
import semantic_pipeline as SP  # noqa: E402


def test_owl_is_the_last_step_of_every_backend():
    assert all(steps[-1] == "owl" for steps in SP.BACKEND_STEPS.values())
    assert [n for n, *_ in SP.steps_for("lift")] == ["preflight", "cameras", "teachers", "lift", "export", "owl"]


def test_owl_python_default_and_override(tmp_path, monkeypatch):
    monkeypatch.delenv("RADIANCE_OWLV2_PYTHON", raising=False)
    assert SP.owl_python(tmp_path) == tmp_path / "miniconda3" / "envs" / "owlv2" / "bin" / "python"
    monkeypatch.setenv("RADIANCE_OWLV2_PYTHON", "/x/python")
    assert SP.owl_python(tmp_path) == Path("/x/python")


def test_owl_command_is_offline_and_drops_kitchen_paths(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/kitchen/site")
    monkeypatch.setenv("RADIANCE_HF_CACHE", "/hf/hub")
    argv, env = SP.owl_command("/env/python", REPO, "/ws", "backroom", limit=3)
    assert argv == ["/env/python", str(REPO / "semantics" / "baselines" / "owl_features.py"),
                    "--scene", "backroom", "--workspace", "/ws", "--limit", "3"]
    assert env["HF_HUB_CACHE"] == "/hf/hub" and env["HF_HUB_OFFLINE"] == "1" and "PYTHONPATH" not in env


def test_owl_step_without_the_env_fails_with_the_setup_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("RADIANCE_OWLV2_PYTHON", str(tmp_path / "missing" / "python"))
    c = SimpleNamespace(project_root=tmp_path, run=SimpleNamespace(semantics_dir=tmp_path / "sem"), a=SimpleNamespace())
    with pytest.raises(SP.StepFailed, match="setup_owlv2_env.sh"):
        SP.step_owl(c)
