"""KCD2 best dice: web app.

Run:  .venv/bin/uvicorn app:app --port 8000
"""
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Literal, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kcd2dice.badges import BADGE_LIST, BADGES
from kcd2dice.dice import DICE, DICE_LIST, catalogue_meta
from kcd2dice.optimize import Jobs, JobsBusy, badge_effects, evaluate_one
from kcd2dice.savefile import SaveError, read_save

STATIC = Path(__file__).resolve().parent / "static"

# KCD2_NICE: run at lower CPU priority (1-19) so other services on the box come first.
# Linux sets niceness per thread and new threads inherit it, so this must run at import,
# on the main thread, before uvicorn's worker threads or numba's thread pool start.
NICE = int(os.environ.get("KCD2_NICE", "0") or 0)
if NICE > 0:
    os.nice(min(NICE, 19))

@asynccontextmanager
async def lifespan(_app):
    # Compile (or load the cached) numba kernels without blocking startup. The
    # solver serialises kernel calls, so a search started meanwhile just waits.
    threading.Thread(target=lambda: evaluate_one(["ordinary"] * 6, "avg", 4000), daemon=True).start()
    yield


app = FastAPI(title="KCD2 Best Dice", lifespan=lifespan)
MAX_SAVE_BYTES = 64 * 1024 * 1024
jobs = Jobs()


log = logging.getLogger("kcd2dice")


@app.middleware("http")
async def same_origin_only(request: Request, call_next):
    """Refuse API writes from other websites. A page on another origin can still send
    'simple' cross-site POSTs to this local server; browsers always attach Origin to them."""
    if request.method != "GET" and request.url.path.startswith("/api/"):
        origin = request.headers.get("origin")
        if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-site requests are not allowed."}, status_code=403)
    return await call_next(request)


class PostRateLimit:
    """At most `per_minute` API POSTs per client IP in any 60-second window (0 = no limit).
    Behind a reverse proxy, run uvicorn with --proxy-headers so the client IP is the visitor's."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: Dict[str, List[float]] = {}
        self.lock = threading.Lock()

    def allow(self, ip: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10000:  # drop idle visitors so the table can't grow forever
                self.hits = {k: v for k, v in self.hits.items() if v and now - v[-1] < 60}
            recent = [t for t in self.hits.get(ip, []) if now - t < 60]
            if len(recent) >= self.per_minute:
                self.hits[ip] = recent
                return False
            recent.append(now)
            self.hits[ip] = recent
            return True


post_limit = PostRateLimit(int(os.environ.get("KCD2_POSTS_PER_MINUTE", "0")))


@app.middleware("http")
async def rate_limit_posts(request: Request, call_next):
    if request.method == "POST" and request.url.path.startswith("/api/"):
        ip = request.client.host if request.client else "?"
        if not post_limit.allow(ip):
            return JSONResponse({"detail": "Too many requests. Wait a minute and try again."}, status_code=429)
    return await call_next(request)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Something went wrong on the server."}, status_code=500)


@app.exception_handler(JobsBusy)
async def jobs_busy(request: Request, exc: JobsBusy):
    return JSONResponse({"detail": str(exc)}, status_code=429)


def _clean_target(target: int) -> int:
    """Validate first (any size of int is accepted by the model), then snap to the 50 grid."""
    if not 100 <= target <= 20000:
        raise HTTPException(400, "Target must be between 100 and 20,000 points.")
    return (target + 25) // 50 * 50


class OptimizeRequest(BaseModel):
    inventory: Dict[str, int]
    goal: Literal["avg", "reach"] = "avg"
    target: int = 4000
    top_n: int = Field(20, ge=1, le=100)
    badge: Optional[str] = None


class EvaluateRequest(BaseModel):
    dice: List[str]
    goal: Literal["avg", "reach"] = "avg"
    target: int = 4000


class BadgeEffectsRequest(BaseModel):
    dice: List[str]
    goal: Literal["avg", "reach"] = "avg"
    target: int = 4000
    badges: List[str] = Field(..., min_length=1, max_length=len(BADGES))


def _check_badge(badge_id: Optional[str]) -> None:
    if badge_id is not None and badge_id not in BADGES:
        raise HTTPException(400, f"Unknown badge: {badge_id}")



@app.get("/api/dice")
def get_dice():
    return {**catalogue_meta(), "dice": [d.to_json() for d in DICE_LIST]}


@app.get("/api/badges")
def get_badges():
    return {"badges": [b.to_json() for b in BADGE_LIST]}


@app.post("/api/optimize")
def post_optimize(req: OptimizeRequest):
    unknown = [d for d in req.inventory if d not in DICE]
    if unknown:
        raise HTTPException(400, f"Unknown dice: {', '.join(unknown)}")
    inv = {d: q for d, q in req.inventory.items() if q > 0}
    if sum(min(q, 6) for q in inv.values()) < 6:
        raise HTTPException(400, "Select at least 6 dice in total.")
    _check_badge(req.badge)
    jid = jobs.submit(inv, req.goal, _clean_target(req.target), req.top_n, req.badge or None)
    return {"job_id": jid}


@app.post("/api/badge-effects")
def post_badge_effects(req: BadgeEffectsRequest):
    """Background job: how each listed badge changes one set."""
    for b in req.badges:
        _check_badge(b)
    if len(req.dice) != 6 or any(d not in DICE for d in req.dice):
        raise HTTPException(400, "A set needs exactly 6 known dice.")
    target = _clean_target(req.target)
    jid = jobs.submit_fn(lambda prog: badge_effects(req.dice, req.goal, target, req.badges, prog))
    return {"job_id": jid}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job.")
    return job


@app.post("/api/evaluate")
def post_evaluate(req: EvaluateRequest):
    try:
        return evaluate_one(req.dice, req.goal, _clean_target(req.target))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/import-save")
async def post_import_save(request: Request):
    """Body: the raw bytes of a KCD2 .whs save. Returns the dice and badges in Henry's inventory."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype != "application/octet-stream":  # not a CORS-safelisted type: no blind cross-site uploads
        raise HTTPException(415, "Send the save as application/octet-stream.")
    raw = bytearray()
    async for chunk in request.stream():
        raw += chunk
        if len(raw) > MAX_SAVE_BYTES:
            raise HTTPException(413, "That file is too big to be a KCD2 save.")
    try:
        res = await run_in_threadpool(read_save, bytes(raw))
    except SaveError as e:
        raise HTTPException(400, str(e))
    res["dice"] = [{"id": d, "name": DICE[d].name, "count": n} for d, n in res["dice"].items()]
    res["badges"] = [{"id": b, "name": BADGES[b].name, "count": n} for b, n in res["badges"].items()]
    return res


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
