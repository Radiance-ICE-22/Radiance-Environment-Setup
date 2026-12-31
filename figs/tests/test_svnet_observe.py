"""observe_dropout = false: observations made with dropout off, as in flight (figs/svnet_patches.py).
Needs the kitchen environment:  source ~/Radiance/figs/figs_env.sh && python -m pytest -q <repo>/figs/tests"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import svnet_patches as sp  # noqa: E402

PILOTS = Path(__file__).resolve().parents[1] / "sousvide_overlay" / "configs" / "pilots"


@pytest.fixture
def overlay(monkeypatch):
    monkeypatch.setattr(sp, "_pilot_cfg", lambda name: PILOTS / f"{name}.json")
    sp.observe_dropout.cache_clear()
    yield
    sp.observe_dropout.cache_clear()


def pilot(name):
    net = torch.nn.Sequential(torch.nn.Linear(8, 64), torch.nn.Dropout(0.5), torch.nn.Dropout(0.5))
    net.train()
    net[2].eval()                                  # a mixed mode must come back as it was
    return SimpleNamespace(name=name, policy=net)


def test_only_the_quiet_pilot_turns_dropout_off_and_its_mode_comes_back(overlay):
    x = torch.ones(1, 8)
    for name, same in (("Maverick_cn", False), ("Maverick_cnq", True), ("no_such_pilot", False)):
        p = pilot(name)
        with sp.observing(p):
            assert torch.equal(p.policy(x), p.policy(x)) is same
        assert [m.training for m in p.policy] == [True, True, False] and p.policy.training
    p = pilot("Maverick_cnq")
    with pytest.raises(RuntimeError), sp.observing(p):
        raise RuntimeError
    assert p.policy.training


def test_quiet_pilot_differs_from_the_default_student_only_in_this_key():
    a, b = (json.loads((PILOTS / f"{n}.json").read_text()) for n in ("Maverick_cn", "Maverick_cnq"))
    assert b.pop("observe_dropout") is False and a == b
