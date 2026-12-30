"""Galley API: configs, jobs, pipeline state. Run with `python -m galley`."""
from __future__ import annotations

import asyncio
import gzip
import hmac
import json
import re
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import flyto as ft
from . import pipeline as pl
from . import semantics as sem
from . import svnet as sv
from .configs import FAMILIES, ConfigError, ConfigStore
from .course import Busy, CourseTools, PreviewRequest, ToolError, fast_segments, int_cells
from .db import DB
from .jobs import JobRunner
from .semworker import SemWorker, WorkerError, WorkerRefused
from .settings import Settings, load
from .drive import Drive, DriveConfig, ImportReq, TokenReq
from .videos import MAX_CHUNK, Conflict, NoSpace, TooLarge, UploadStart, VideoError, Videos

SELFTEST = ("import sys, time\n"
            "n = int(sys.argv[1])\n"
            "for i in range(n):\n"
            "    print(f'selftest tick {i + 1}/{n}', flush=True)\n"
            "    print(f'progress {i + 1}/{n}', end='\\r', flush=True)\n"
            "    time.sleep(1)\n"
            "print('selftest done')\n")


class SelfTest(BaseModel):
    seconds: int = Field(10, ge=1, le=600)


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or load()
    db = DB(s.db_path)
    runner = JobRunner(s, db)
    store = ConfigStore(s.configs_dir, s.overlay)
    tools = CourseTools(s)
    vids = Videos(s)
    drive = Drive(s, vids)
    worker = SemWorker(s)
    rel_cache = sem.RelevancyCache()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runner.start()
        yield
        await runner.stop()
        await asyncio.to_thread(worker.stop)

    app = FastAPI(title="Galley", version="0.1.0", lifespan=lifespan)
    app.state.settings, app.state.db, app.state.runner, app.state.semworker = s, db, runner, worker

    def auth(request: Request):
        if s.token:
            # header for fetch(); ?token= for <video src> and WebSockets, which cannot set headers
            got = (request.headers.get("authorization", "").removeprefix("Bearer ").strip()
                   or request.query_params.get("token", ""))
            if not hmac.compare_digest(got, s.token):
                raise HTTPException(401, "missing or wrong token")

    api = Depends(auth)

    # ── machine ───────────────────────────────────────────────────────────────
    @app.get("/api/health")
    def health():
        return {"ok": True, "current_job": runner.current,
                "env_script": s.env_script.exists(), "pipeline": s.pipeline.exists()}

    @app.get("/api/machine", dependencies=[api])
    def machine():
        du = shutil.disk_usage(s.project_root) if s.project_root.exists() else None
        return {
            "gpu": {"name": s.gpu_name, "vram_mib": s.vram_mib, "live": _nvidia_smi()},
            "disk": {"free_gb": round(du.free / 1e9, 1), "total_gb": round(du.total / 1e9, 1)} if du else None,
            "paths": {"project_root": str(s.project_root), "pipeline": str(s.pipeline),
                      "overlay": str(s.overlay) if s.overlay else None, "video_dir": str(s.video_dir)},
            "defaults": s.defaults,
        }

    # ── configs ───────────────────────────────────────────────────────────────
    @app.get("/api/configs", dependencies=[api])
    def config_families():
        return {f: store.list(f) for f in FAMILIES}

    @app.get("/api/configs/{family}", dependencies=[api])
    def config_list(family: str):
        return _cfg(lambda: store.list(family))

    @app.get("/api/configs/{family}/{name}", dependencies=[api])
    def config_read(family: str, name: str):
        return _cfg(lambda: store.read(family, name))

    @app.put("/api/configs/{family}/{name}", dependencies=[api])
    def config_write(family: str, name: str, data: dict, overwrite: bool = True):
        return _cfg(lambda: store.write(family, name, data, overwrite))

    @app.post("/api/configs/{family}/validate", dependencies=[api])
    def config_validate(family: str, data: dict):
        if family not in FAMILIES:
            raise HTTPException(404, "unknown family")
        return _cfg(lambda: {"ok": True, "data": store.validate(family, data)})

    # ── pipeline state ────────────────────────────────────────────────────────
    @app.get("/api/scenes", dependencies=[api])
    def scenes():
        return pl.list_scenes(s)

    @app.get("/api/scenes/{scene}", dependencies=[api])
    def scene(scene: str):
        return _val(lambda: pl.scene_status(s, scene))

    @app.get("/api/scenes/{scene}/flight", dependencies=[api])
    def flight(scene: str):
        p = _val(lambda: pl.flight_video(s, scene))
        if not p:
            raise HTTPException(404, "no flight video for this scene")
        return FileResponse(p, media_type="video/mp4")

    def scene_busy(scene: str) -> bool:
        return any(j["scene"] == scene and j["status"] in ("queued", "running") for j in db.jobs(200, scene))

    @app.get("/api/scenes/{scene}/models", dependencies=[api])
    def models(scene: str):
        return _val(lambda: {"active": pl.trained_models(s, pl.check_scene(scene)),
                             "archived": pl.archived_models(s, scene)})

    @app.post("/api/scenes/{scene}/models/{run}/archive", dependencies=[api])
    def model_archive(scene: str, run: str):
        if scene_busy(scene):
            raise HTTPException(409, "a job for this scene is queued or running")
        return _val(lambda: pl.archive_model(s, scene, run))

    @app.post("/api/scenes/{scene}/models/{run}/promote", dependencies=[api])
    def model_promote(scene: str, run: str):
        if scene_busy(scene):
            raise HTTPException(409, "a job for this scene is queued or running")
        return _val(lambda: pl.promote_model(s, scene, run))

    @app.get("/api/scenes/{scene}/metrics", dependencies=[api])
    def metrics(scene: str, run: str | None = None):
        return _val(lambda: pl.training_metrics(s, scene, run))

    # ── course editor (Phase 3) ───────────────────────────────────────────────
    @app.get("/api/scenes/{scene}/geometry", dependencies=[api])
    def geometry(scene: str, request: Request, margin: float = Query(0.5, ge=0, le=5)):
        """Sparse point cloud, camera path and bounds boxes in the course frame."""
        out = _tool(lambda: tools.geometry(pl.check_scene(scene), margin))
        body = json.dumps(out, separators=(",", ":")).encode()
        if "gzip" in request.headers.get("accept-encoding", "") and len(body) > 4096:
            return Response(gzip.compress(body, 5), media_type="application/json",
                            headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return Response(body, media_type="application/json")

    @app.post("/api/scenes/{scene}/splat", dependencies=[api])
    def splat_export(scene: str, build: bool = True):
        """Gaussian splat for the browser (exported from the active checkpoint on first use)."""
        sc = pl.check_scene(scene)
        return _tool(lambda: tools.splat(sc, pl.trained_models(s, sc), build))

    @app.get("/api/scenes/{scene}/splat/{name}", dependencies=[api])
    def splat_file(scene: str, name: str):
        sc = pl.check_scene(scene)
        if not re.match(r"^[A-Za-z0-9_.-]+\.splat$", name):
            raise HTTPException(400, "invalid splat name")
        p = tools.splat_cache(sc) / name
        if not p.is_file():
            raise HTTPException(404, "not exported (POST /api/scenes/{scene}/splat first)")
        return FileResponse(p, media_type="application/octet-stream",
                            headers={"Cache-Control": "private, max-age=31536000, immutable"})

    @app.post("/api/courses/preview", dependencies=[api])
    def course_preview(req: PreviewRequest):
        """MinTimeSnap through the keyframes with the expert's settings; clearance; volume check."""
        course = _cfg(lambda: store.validate("courses", req.course))   # floats, as saved
        if req.scene:
            pl.check_scene(req.scene)
        return _tool(lambda: tools.preview(req, course))

    @app.get("/api/courses/{name}/lint", dependencies=[api])
    def course_lint(name: str):
        data = _cfg(lambda: store.read("courses", name))
        return {"int_cells": int_cells(data), "fast_segments": fast_segments(data)}

    # ── semantic features (docs/SEMANTICS.md) ──────────────────────────────────
    def gz(request: Request, body: bytes, media: str, cache: str = "no-cache") -> Response:
        if "gzip" in request.headers.get("accept-encoding", "") and len(body) > 4096:
            return Response(gzip.compress(body, 5), media_type=media,
                            headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding", "Cache-Control": cache})
        return Response(body, media_type=media, headers={"Cache-Control": cache})

    @app.get("/api/scenes/{scene}/semantics", dependencies=[api])
    def semantics_status(scene: str):
        out = _val(lambda: sem.status(s, _scene(scene)))
        out["busy"] = scene_busy(scene)
        out["script"] = sem.script(s).exists()
        return out

    @app.post("/api/scenes/{scene}/semantics/query", dependencies=[api])
    async def semantics_query(scene: str, req: sem.QueryReq):
        _scene(scene)
        r = await asyncio.to_thread(lambda: _sem(lambda: worker.request(
            "query", scene=scene, backend=req.backend, text=req.text, settings=req.settings(),
            relevancy=req.relevancy)))
        out = {"result": r["result"], "table": r["table"], "stale": r["stale"], "worker_ms": r.get("ms"),
               "relevancy_id": None}
        if r.get("relevancy_b64"):
            import base64
            out["relevancy_id"] = rel_cache.put(scene, base64.b64decode(r["relevancy_b64"]))
        return out

    @app.get("/api/scenes/{scene}/semantics/relevancy/{rid}", dependencies=[api])
    def semantics_relevancy(scene: str, rid: str, request: Request):
        """n bytes, one per .splat record: round(relevancy · 255)."""
        data = rel_cache.get(_scene(scene), rid)
        if data is None:
            raise HTTPException(404, "relevancy expired or unknown: run the query again")
        return gz(request, data, "application/octet-stream", "private, max-age=3600")

    @app.get("/api/scenes/{scene}/semantics/{backend}/pca", dependencies=[api])
    def semantics_pca(scene: str, backend: str, request: Request):
        """n × 3 bytes (RGB of the first 3 principal components), .splat order, active run."""
        run, key = sem.active_key(s, _scene(scene))
        if not run:
            raise HTTPException(404, f"{scene} has no single active model")
        d = _val(lambda: sem.table_dir(s, scene, run, backend))
        if not (d / "pca_rgb.u8").is_file():
            raise HTTPException(404, f"no {backend} table for the active run")
        ix = json.loads((d / "index.json").read_text())
        resp = gz(request, (d / "pca_rgb.u8").read_bytes(), "application/octet-stream")
        resp.headers["X-Table-Key"] = str(ix.get("key"))
        resp.headers["X-Table-Stale"] = "1" if ix.get("key") != key else "0"
        return resp

    @app.post("/api/scenes/{scene}/semantics/labels", dependencies=[api])
    async def semantics_labels(scene: str, req: sem.LabelsReq):
        """Which of these labels does Gaussian `index` (a .splat record) match best? (picking)"""
        _scene(scene)
        r = await asyncio.to_thread(lambda: _sem(lambda: worker.request(
            "labels", scene=scene, backend=req.backend, index=req.index, labels=req.labels)))
        return {k: r[k] for k in ("scores", "seen", "position_splat", "table", "stale")}

    @app.get("/api/scenes/{scene}/semantics/queries", dependencies=[api])
    def semantics_queries(scene: str):
        return _val(lambda: sem.load_queries(s, _scene(scene)))

    @app.put("/api/scenes/{scene}/semantics/queries", dependencies=[api])
    def semantics_queries_put(scene: str, data: sem.Annotations):
        return _val(lambda: sem.save_queries(s, _scene(scene), data))

    @app.get("/api/semantics/worker", dependencies=[api])
    def semantics_worker():
        return worker.status()

    @app.post("/api/semantics/worker/stop", dependencies=[api])
    async def semantics_worker_stop():
        return {"stopped": await asyncio.to_thread(worker.stop)}

    # ── SV-Net cohorts (Phase 4) ───────────────────────────────────────────────
    @app.get("/api/cohorts", dependencies=[api])
    def cohorts():
        return sv.list_cohorts(s)

    @app.get("/api/cohorts/{cohort}", dependencies=[api])
    def cohort(cohort: str):
        return _val(lambda: sv.cohort_status(s, cohort))

    @app.get("/api/cohorts/{cohort}/video/{name}", dependencies=[api])
    def cohort_video(cohort: str, name: str):
        p = _val(lambda: sv.deployment_video(s, cohort, name))
        if not p:
            raise HTTPException(404, "no such deployment video")
        return FileResponse(p, media_type="video/mp4")

    # ── Fly to (Phase 6 end to end, figs/fly_to.py) ───────────────────────────
    @app.get("/api/flyto", dependencies=[api])
    def flyto_runs():
        return ft.list_runs(s)

    @app.get("/api/flyto/parse", dependencies=[api])
    def flyto_parse(text: str = Query(..., min_length=1, max_length=200), return_to_start: bool = False):
        if not ft.script(s).exists():
            raise HTTPException(400, f"{ft.script(s)} not found (it ships next to figs_pipeline.py)")
        return ft.parse(s, text, return_to_start)

    @app.get("/api/flyto/{name}", dependencies=[api])
    def flyto_run(name: str):
        r = _val(lambda: ft.get_run(s, name))
        if r is None:
            raise HTTPException(404, "no such fly-to run")
        return r

    @app.get("/api/runs", dependencies=[api])
    def runs(scene: str | None = None):
        return pl.list_runs(s, scene)

    # ── videos: staging directory and resumable uploads (videos.py) ──────────
    def videos_in_use() -> set[str]:
        return {str(j["params"].get("video")) for j in db.jobs(500)
                if j["status"] in ("queued", "running") and j["params"].get("video")}

    @app.get("/api/videos", dependencies=[api])
    def videos():
        return vids.list()

    @app.get("/api/videos/{name}/probe", dependencies=[api])
    def video_probe(name: str):
        return _vid(lambda: vids.probe(name))

    @app.delete("/api/videos/{name}", dependencies=[api])
    def video_delete(name: str):
        _vid(lambda: vids.delete(name, videos_in_use()))
        return {"deleted": name}

    @app.get("/api/uploads", dependencies=[api])
    def uploads():
        return {"dir": str(s.video_dir), "free_bytes": vids.free_bytes(), "max_chunk": MAX_CHUNK,
                "uploads": vids.uploads()}

    @app.post("/api/uploads", dependencies=[api])
    def upload_start(req: UploadStart):
        return _vid(lambda: vids.start(req))

    @app.put("/api/uploads/{uid}", dependencies=[api])
    async def upload_chunk(uid: str, request: Request, offset: int = Query(..., ge=0)):
        """Raw bytes (application/octet-stream) for [offset, offset + len). Optional header
        X-Chunk-SHA256 (hex) is checked before the chunk is kept."""
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_CHUNK:
            raise HTTPException(413, f"chunk larger than {MAX_CHUNK // 2**20} MiB")
        pieces, n = [], 0
        async for piece in request.stream():      # the whole chunk arrives before anything is written
            n += len(piece)
            if n > MAX_CHUNK:
                raise HTTPException(413, f"chunk larger than {MAX_CHUNK // 2**20} MiB")
            pieces.append(piece)
        sha = request.headers.get("x-chunk-sha256") or None
        return await asyncio.to_thread(lambda: _vid(lambda: vids.write(uid, offset, pieces, sha)))

    @app.post("/api/uploads/{uid}/complete", dependencies=[api])
    def upload_complete(uid: str):
        return _vid(lambda: vids.complete(uid))

    @app.delete("/api/uploads/{uid}", dependencies=[api])
    def upload_abort(uid: str):
        _vid(lambda: vids.abort(uid))
        return {"aborted": uid}

    # ── Google Drive imports (drive.py): the host downloads what the browser picked ──
    @app.get("/api/drive/config", dependencies=[api])
    def drive_config():
        return drive.config()

    @app.put("/api/drive/config", dependencies=[api])
    def drive_config_set(c: DriveConfig):
        return drive.set_config(c)

    @app.get("/api/drive/imports", dependencies=[api])
    def drive_imports():
        return drive.list()

    @app.post("/api/drive/imports", dependencies=[api])
    def drive_import(req: ImportReq):
        return _vid(lambda: drive.start(req))

    @app.post("/api/drive/imports/{iid}/resume", dependencies=[api])
    def drive_resume(iid: str, req: TokenReq):
        return _vid(lambda: drive.resume(iid, req.token))

    @app.post("/api/drive/imports/{iid}/cancel", dependencies=[api])
    def drive_cancel(iid: str):
        return _vid(lambda: drive.cancel(iid))

    @app.delete("/api/drive/imports/{iid}", dependencies=[api])
    def drive_dismiss(iid: str):
        _vid(lambda: drive.dismiss(iid))
        return {"dismissed": iid}

    # ── jobs ──────────────────────────────────────────────────────────────────
    @app.post("/api/jobs/figs", dependencies=[api], status_code=201)
    def submit_figs(req: pl.FigsRun):
        argv = _val(lambda: pl.build_argv(s, req))
        steps = req.only or f"{req.from_step or 'start'}..{req.stop_after or 'end'}"
        label = f"figs {req.scene} [{steps}]"
        return {"id": runner.submit("figs", label, argv, req.model_dump(), req.scene)}

    @app.post("/api/jobs/svnet", dependencies=[api], status_code=201)
    def submit_svnet(req: sv.SvnetRun):
        if not sv.script(s).exists():
            raise HTTPException(400, f"{sv.script(s)} not found (it ships next to figs_pipeline.py)")
        argv = _val(lambda: sv.build_argv(s, req))
        saved = sv.cohort_status(s, req.cohort)["config"]
        scene = req.scene or saved.get("scene")
        if not scene or not (req.courses or saved.get("courses")):
            raise HTTPException(400, "a new cohort needs a scene and at least one course")
        steps = req.only or f"{req.from_step or 'start'}..{req.stop_after or 'end'}"
        # the scene column makes Archive/Promote refuse while the cohort flies in that splat
        return {"id": runner.submit("svnet", f"svnet {req.cohort} [{steps}]", argv, req.model_dump(), scene)}

    @app.post("/api/jobs/flyto", dependencies=[api], status_code=201)
    def submit_flyto(req: ft.FlyToRun):
        if not ft.script(s).exists():
            raise HTTPException(400, f"{ft.script(s)} not found (it ships next to figs_pipeline.py)")
        p = ft.parse(s, req.instruction, req.return_to_start)
        if not p["phrase"]:
            raise HTTPException(400, f"no object in {req.instruction!r}: say what to fly to")
        if p.get("problem"):
            raise HTTPException(400, f"cannot fly this as worded: {p['problem']}")
        name = req.name or p["name"]
        if not sv.NAME_RE.match(name or ""):
            raise HTTPException(400, f"invalid run name {name!r}: pass a name")
        if req.stop not in (None, "all", "none") and any(int(i) < 1 or int(i) > len(p["goals"])
                                                          for i in req.stop.split(",")):
            raise HTTPException(400, f"stop: goals are numbered 1..{len(p['goals'])}")
        argv = ft.build_argv(s, req)
        stage = req.stop_after or "eval"
        # the scene column makes Archive/Promote wait while the student flies in that splat
        return {"id": runner.submit("flyto", f"fly to \u201c{p['phrase']}\u201d [{stage}]", argv,
                                    {**req.model_dump(), "name": name}, req.scene), "name": name, "phrase": p["phrase"]}

    @app.post("/api/jobs/semantics", dependencies=[api], status_code=201)
    def submit_semantics(req: sem.SemanticRun):
        if not sem.script(s).exists():
            raise HTTPException(400, f"{sem.script(s)} not found (it ships next to figs_pipeline.py)")
        run, _ = sem.active_key(s, req.scene)
        if not run:
            raise HTTPException(400, f"{req.scene} needs exactly one trained model with a checkpoint")
        argv = sem.build_argv(s, req)
        steps = req.only or f"{req.from_step or 'start'}..{req.stop_after or 'end'}"
        # the scene column makes Archive/Promote wait, as for figs and SV-Net jobs
        return {"id": runner.submit("semantics", f"semantics {req.scene} {req.backend} [{steps}]", argv,
                                    req.model_dump(), req.scene)}

    @app.post("/api/jobs/selftest", dependencies=[api], status_code=201)
    def submit_selftest(req: SelfTest):
        """Harmless job for checking the queue, streaming and cancel end to end."""
        argv = [s.python, "-c", SELFTEST, str(req.seconds)]
        return {"id": runner.submit("selftest", f"selftest {req.seconds}s", argv, req.model_dump(), None)}

    @app.get("/api/jobs", dependencies=[api])
    def jobs(limit: int = Query(50, le=500), scene: str | None = None, cohort: str | None = None):
        if cohort:
            return [j for j in db.jobs(500) if j["kind"] == "svnet" and j["params"].get("cohort") == cohort][:limit]
        return db.jobs(limit, scene)

    @app.get("/api/jobs/{job_id}", dependencies=[api])
    def job(job_id: int):
        j = db.job(job_id)
        if not j:
            raise HTTPException(404, "no such job")
        return j

    @app.get("/api/jobs/{job_id}/log", dependencies=[api])
    def job_log(job_id: int, after: int = -1, limit: int = Query(5000, le=20000)):
        if not db.job(job_id):
            raise HTTPException(404, "no such job")
        return db.lines(job_id, after, limit)

    @app.post("/api/jobs/{job_id}/cancel", dependencies=[api])
    async def job_cancel(job_id: int):
        if not await runner.cancel(job_id):
            raise HTTPException(409, "job is not queued or running")
        return db.job(job_id)

    @app.websocket("/api/jobs/{job_id}/stream")
    async def job_stream(ws: WebSocket, job_id: int, after: int = -1, token: str | None = None):
        if s.token and not (token and hmac.compare_digest(token, s.token)):
            await ws.close(code=4401)
            return
        await ws.accept()
        j = db.job(job_id)
        if not j:
            await ws.close(code=4404)
            return
        q = runner.subscribe(job_id)       # subscribe first so nothing falls between backlog and live
        try:
            last = after
            for row in db.lines(job_id, after, 20000):
                await ws.send_json({"type": "line", "seq": row["seq"], "line": row["line"]})
                last = row["seq"]
            j = db.job(job_id)
            await ws.send_json({"type": "status", "status": j["status"], "returncode": j["returncode"]})
            if j["status"] not in ("queued", "running"):
                return
            while True:
                msg = await q.get()
                if msg["type"] == "line" and msg["seq"] <= last:
                    continue
                await ws.send_json(msg)
                if msg["type"] == "status" and msg["status"] not in ("queued", "running"):
                    return
        except WebSocketDisconnect:
            pass
        finally:
            runner.unsubscribe(job_id, q)
            try:
                await ws.close()
            except RuntimeError:
                pass

    # ── static frontend (Phase 2+) ────────────────────────────────────────────
    dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    if dist.is_dir():
        from fastapi.staticfiles import StaticFiles

        class Frontend(StaticFiles):
            """index.html must be revalidated on every load, or a browser keeps running the old
            build after a `git pull` (no Cache-Control lets it guess a freshness lifetime);
            the hashed files under assets/ never change, so those can be cached for good."""
            async def get_response(self, path, scope):
                r = await super().get_response(path, scope)
                if path.startswith("assets/") and r.status_code == 200:
                    r.headers["Cache-Control"] = "public, max-age=31536000, immutable"
                else:
                    r.headers["Cache-Control"] = "no-cache"
                return r

        app.mount("/", Frontend(directory=dist, html=True), name="frontend")

    return app


def _cfg(fn):
    try:
        return fn()
    except FileNotFoundError as e:
        raise HTTPException(404, f"not found: {e}")
    except ConfigError as e:
        raise HTTPException(400, str(e))
    except ValueError as e:  # pydantic ValidationError is a ValueError
        raise HTTPException(422, str(e))


def _tool(fn):
    try:
        return fn()
    except Busy as e:
        raise HTTPException(409, str(e))
    except ToolError as e:
        raise HTTPException(502, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


def _scene(scene: str) -> str:
    return _val(lambda: pl.check_scene(scene))


def _sem(fn):
    try:
        return fn()
    except WorkerRefused as e:
        raise HTTPException(404 if e.code in ("no_table", "no_scene") else 400, {"code": e.code, "message": str(e)})
    except WorkerError as e:
        raise HTTPException(503, str(e))


def _vid(fn):
    try:
        return fn()
    except FileNotFoundError as e:
        raise HTTPException(404, f"not found: {e}")
    except Conflict as e:
        raise HTTPException(409, {"message": str(e), **e.extra} if e.extra else str(e))
    except NoSpace as e:
        raise HTTPException(507, str(e))
    except TooLarge as e:
        raise HTTPException(413, str(e))
    except VideoError as e:
        raise HTTPException(400, str(e))


def _val(fn):
    try:
        return fn()
    except ValueError as e:
        raise HTTPException(400, str(e))


def _nvidia_smi() -> dict | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        used, total, util, temp = (float(x) for x in out.strip().splitlines()[0].split(","))
        return {"used_mib": used, "total_mib": total, "util_pct": util, "temp_c": temp}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None
