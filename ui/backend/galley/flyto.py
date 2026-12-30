"""Bridge to figs/fly_to.py (Phase 6 end to end): instruction → semantic goal → course → SV-Net student → flights.

The script is the source of truth: Galley builds its command line, queues it as a GPU job (kind "flyto"), and
reads <project root>/.fly_to/<name>/status.json plus the run's cohort state (svnet.py) for progress and scores.
"""
from __future__ import annotations

import importlib.util
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from . import svnet as sv
from .settings import Settings

NAME_RE = sv.NAME_RE
STAGES = ["parse", "query", "course", "train", "eval"]


class FlyToRun(BaseModel):
    instruction: str = Field(min_length=1, max_length=200)
    scene: str
    name: Optional[str] = None
    start: Optional[str] = None                 # auto | capture | far | x,y,z
    standoff: Optional[float] = Field(None, gt=0, le=5)
    stop_after: Optional[Literal["parse", "query", "course", "train", "eval"]] = None
    redo: Optional[Literal["query", "course"]] = None
    force: bool = False
    stop: Optional[str] = None                  # several goals: all | none | 1,3 (overrides the words)
    pause: Optional[float] = Field(None, ge=0, le=10)
    return_to_start: bool = False

    @field_validator("stop")
    @classmethod
    def _stop(cls, v):
        if v is None:
            return v
        v = v.replace(" ", "").lower()
        if v in ("all", "none") or re.fullmatch(r"\d{1,2}(,\d{1,2})*", v):
            return v
        raise ValueError("stop is all, none or goal numbers like 1,3")

    @field_validator("instruction")
    @classmethod
    def _text(cls, v):
        v = " ".join(v.split())
        if not v or any(ord(ch) < 32 for ch in v):
            raise ValueError("plain text only")
        return v

    @field_validator("scene", "name")
    @classmethod
    def _name(cls, v):
        if v is not None and not NAME_RE.match(v):
            raise ValueError("names use letters, digits, '_' and '-'")
        return v

    @field_validator("start")
    @classmethod
    def _start(cls, v):
        if v is None or v in ("auto", "capture", "far"):
            return v
        if not re.fullmatch(r"-?\d+(\.\d+)?,-?\d+(\.\d+)?,-?\d+(\.\d+)?", v.replace(" ", "")):
            raise ValueError("start is auto, capture, far or x,y,z")
        return v.replace(" ", "")


def script(s: Settings) -> Path:
    return s.pipeline.parent / "fly_to.py"


def runs_dir(s: Settings) -> Path:
    return s.project_root / ".fly_to"


@lru_cache(maxsize=4)
def _module(path: str, mtime: float):
    """fly_to.py's parse() and slug() (stdlib only at import), loaded from the script itself."""
    spec = importlib.util.spec_from_file_location("galley_fly_to", path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(Path(path).parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(Path(path).parent))
    return mod


def parse(s: Settings, instruction: str, return_to_start: bool = False) -> dict:
    """The script's own parser: the goals in order (each fly past / stop), whether the course returns to its start,
    the run name and a one-line phrase ("a → b → start")."""
    p = script(s)
    mod = _module(str(p), p.stat().st_mtime)
    if not hasattr(mod, "parse_plan"):           # an older fly_to.py: one goal
        phrase = mod.parse(instruction)
        return {"instruction": instruction, "phrase": phrase, "goals": [{"phrase": phrase, "stop": False}] if phrase
                else [], "return": False, "name": f"fly_{mod.slug(phrase)}" if phrase else None}
    plan = mod.parse_plan(instruction)
    goals, ret = plan["goals"], plan["return"] or return_to_start
    multi = len(goals) > 1 or ret
    phrase = (" → ".join(g["phrase"] for g in goals) + (" → start" if ret else "")) if multi else \
        (goals[0]["phrase"] if goals else "")
    out = {"instruction": instruction, "phrase": phrase, "goals": goals, "return": ret,
           "name": mod.run_name(goals, ret) if goals else None}
    problem = mod.parse_problem(instruction) if goals and hasattr(mod, "parse_problem") else None
    return {**out, "problem": problem} if problem else out


def build_argv(s: Settings, r: FlyToRun) -> list[str]:
    argv = [s.python, str(script(s)), "--project-root", str(s.project_root), "--scene", r.scene]
    for k, v in (("--name", r.name), ("--start", r.start), ("--standoff", r.standoff),
                 ("--stop-after", r.stop_after), ("--redo", r.redo), ("--stop", r.stop), ("--pause", r.pause)):
        if v is not None:
            argv += [k, str(v)]
    if r.force:
        argv.append("--force")
    if r.return_to_start:
        argv.append("--return")
    return argv + ["--", r.instruction]


def _json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _with_cohort(s: Settings, st: dict) -> dict:
    c = st.get("cohort")
    if c and NAME_RE.match(c):
        steps = sv._steps(sv.state_dir(s) / c)
        st["train_steps"] = [x["step"] for x in steps if x["done"]]
        legs = [g.get("name", "") for g in st.get("legs") or [] if isinstance(g, dict)]
        if legs:                                 # a run with stops: one student (cohort) per leg
            st["train_steps"] = [f"leg {i} {x['step']}" for i, n in enumerate(legs, 1) if NAME_RE.match(n)
                                 for x in sv._steps(sv.state_dir(s) / n) if x["done"]]
        data = sv.cohorts_dir(s) / c / "deployment_data"
        st["videos"] = sorted(p.name for p in data.glob("sim_*_rgb.mp4")) if data.is_dir() else []
    return st


def list_runs(s: Settings) -> list[dict]:
    d = runs_dir(s)
    out = []
    for p in sorted(d.glob("*/status.json")) if d.is_dir() else []:
        if NAME_RE.match(p.parent.name):
            out.append(_with_cohort(s, _json(p, {"name": p.parent.name})))
    out.sort(key=lambda x: x.get("updated") or "", reverse=True)
    return out


def get_run(s: Settings, name: str) -> dict | None:
    if not NAME_RE.match(name):
        raise ValueError("invalid name")
    p = runs_dir(s) / name / "status.json"
    return _with_cohort(s, _json(p, {})) if p.is_file() else None
