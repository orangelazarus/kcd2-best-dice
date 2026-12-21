"""KCD2 best dice: web app.

Run:  .venv/bin/uvicorn app:app --port 8000
"""
import threading
from pathlib import Path
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from kcd2dice.badges import BADGE_LIST, BADGES
from kcd2dice.dice import DICE, DICE_LIST, catalogue_meta
from kcd2dice.optimize import Jobs, badge_effects, evaluate_one
from kcd2dice.savefile import SaveError, read_save

STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(title="KCD2 Best Dice")
MAX_SAVE_BYTES = 64 * 1024 * 1024
jobs = Jobs()


def _clean_target(target: int) -> int:
    target = int(round(target / 50.0)) * 50
    if not 100 <= target <= 20000:
        raise HTTPException(400, "Target must be between 100 and 20,000 points.")
    return target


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


@app.on_event("startup")
def _warm_up() -> None:
    # Compile (or load the cached) numba kernels without blocking startup.
    threading.Thread(target=lambda: evaluate_one(["ordinary"] * 6, "avg", 4000), daemon=True).start()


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
