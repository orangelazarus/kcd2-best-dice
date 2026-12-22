"""Web API: input limits, same-origin checks, error bodies, job limits."""
import threading
import time

import pytest
from fastapi.testclient import TestClient

import app as webapp
from kcd2dice.optimize import Jobs, JobsBusy

client = TestClient(webapp.app)
HOST = {"host": "testserver"}


def _wait(job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.1)
    raise TimeoutError(job_id)


def test_cross_site_posts_are_refused():
    body = {"inventory": {"ordinary": 6}, "target": 1000}
    r = client.post("/api/optimize", json=body, headers={"origin": "http://evil.example"})
    assert r.status_code == 403
    r = client.post("/api/import-save", content=b"x", headers={"origin": "http://evil.example",
                                                                 "content-type": "application/octet-stream"})
    assert r.status_code == 403
    r = client.post("/api/optimize", json=body, headers={"origin": "http://testserver"})
    assert r.status_code == 200
    _wait(r.json()["job_id"])


def test_import_needs_octet_stream():
    # text/plain is a CORS "simple" type a foreign page could send without a preflight
    assert client.post("/api/import-save", content=b"x", headers={"content-type": "text/plain"}).status_code == 415
    r = client.post("/api/import-save", content=b"not a save" * 10,
                    headers={"content-type": "application/octet-stream"})
    assert r.status_code == 400 and "KCD2 save" in r.json()["detail"]


@pytest.mark.parametrize("target", [10 ** 400, -5, 99, 20001])
def test_bad_targets_are_400(target):
    r = client.post("/api/evaluate", json={"dice": ["ordinary"] * 6, "target": target})
    assert r.status_code == 400


def test_target_snaps_to_50():
    r = client.post("/api/optimize", json={"inventory": {"ordinary": 6}, "target": 1020})
    job = _wait(r.json()["job_id"])
    assert job["status"] == "done" and job["result"]["target"] == 1000
    r = client.post("/api/evaluate", json={"dice": ["ordinary"] * 6, "target": 1030})
    assert r.status_code == 200


def test_validation_errors_are_json():
    r = client.post("/api/optimize", json={"inventory": {"ordinary": 6}, "top_n": 0})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)
    assert client.post("/api/badge-effects", json={"dice": ["ordinary"] * 6, "badges": ["nope"]}).status_code == 400


def test_jobs_are_capped():
    jobs = Jobs(max_pending=2)
    gate = threading.Event()
    ids = [jobs.submit_fn(lambda prog: gate.wait(10) and {}) for _ in range(2)]
    with pytest.raises(JobsBusy):
        jobs.submit_fn(lambda prog: {})
    gate.set()
    for _ in range(100):
        if all(jobs.get(i)["status"] == "done" for i in ids):
            break
        time.sleep(0.05)
    jobs.submit_fn(lambda prog: {})  # room again once they finish


def test_unexpected_job_errors_are_hidden():
    jobs = Jobs()

    def boom(prog):
        raise KeyError("internal detail")

    jid = jobs.submit_fn(boom)
    for _ in range(100):
        if jobs.get(jid)["status"] == "error":
            break
        time.sleep(0.05)
    assert jobs.get(jid)["error"] == "The solver failed unexpectedly."


def test_post_rate_limit():
    limit = webapp.PostRateLimit(2)
    assert limit.allow("1.2.3.4") and limit.allow("1.2.3.4")
    assert not limit.allow("1.2.3.4")
    assert limit.allow("5.6.7.8")  # counted per visitor
    assert webapp.PostRateLimit(0).allow("1.2.3.4")  # 0 = off (the local default)


def test_rate_limited_posts_are_429(monkeypatch):
    monkeypatch.setattr(webapp, "post_limit", webapp.PostRateLimit(1))
    body = {"dice": ["ordinary"] * 6, "target": 1000}
    assert client.post("/api/evaluate", json=body).status_code == 200
    r = client.post("/api/evaluate", json=body)
    assert r.status_code == 429 and "detail" in r.json()
    assert client.get("/api/dice").status_code == 200  # reads are never limited


def test_nice_setting_lowers_priority():
    import os
    import subprocess
    import sys
    code = ("import os, threading; base = os.nice(0); import app; seen = []; "
            "t = threading.Thread(target=lambda: seen.append(os.nice(0))); t.start(); t.join(); "
            "print(os.nice(0) - base, seen[0] - base)")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "KCD2_NICE": "7"}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["7", "7"]  # main thread and threads started later
