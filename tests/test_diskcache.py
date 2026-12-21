"""SQLite result cache: round trip, versioning, wiring into the search, failure fallback."""
import sqlite3

import pytest

from kcd2dice import diskcache, optimize
from kcd2dice.diskcache import DiskCache
from kcd2dice.scoring import BASE_RULES

LO = tuple(sorted(["ordinary"] * 6))
RES = {"goal_value": 1234.5678901234, "avg_points": 987.25, "p_reach": 0.123456789, "p_bust_first": 0.0277}


@pytest.fixture
def disk(tmp_path, monkeypatch):
    d = DiskCache(tmp_path / "c.sqlite", version="v1")
    monkeypatch.setattr(diskcache, "_disk", d)
    monkeypatch.setattr(diskcache, "_disk_failed", False)
    monkeypatch.setattr(optimize, "CACHE", optimize._Cache())  # empty memory cache
    yield d
    try:
        d.close()
    except sqlite3.ProgrammingError:
        pass


def test_round_trip_is_exact(tmp_path):
    d = DiskCache(tmp_path / "c.sqlite", version="v1")
    key = (LO, "avg", 4000, "base")
    d.put_many([(key, RES)])
    assert d.get_many([key, (LO, "avg", 4050, "base")]) == {key: RES}
    d.close()
    d = DiskCache(tmp_path / "c.sqlite", version="v1")  # survives reopening (a restart)
    assert d.get_many([key]) == {key: RES}
    d.close()


def test_version_change_clears_rows(tmp_path):
    d = DiskCache(tmp_path / "c.sqlite", version="v1")
    d.put_many([((LO, "avg", 4000, "base"), RES)])
    d.close()
    d = DiskCache(tmp_path / "c.sqlite", version="v2")
    assert d.count() == 0
    d.close()


def test_many_keys_are_chunked(tmp_path):
    d = DiskCache(tmp_path / "c.sqlite", version="v1")
    items = [((LO, "avg", t, "base"), RES) for t in range(100, 100 + 50 * 2000, 50)]
    d.put_many(items)
    assert len(d.get_many([k for k, _ in items])) == 2000
    d.close()


def test_fingerprint_is_stable():
    assert diskcache.fingerprint() == diskcache.fingerprint()


def test_search_fills_and_reads_disk(disk, monkeypatch):
    sets = [LO, tuple(sorted(["ordinary"] * 5 + ["aranka"]))]
    first = optimize.evaluate_cached(sets, "avg", 4000)
    assert disk.count() == len(set(sets))
    # New process: empty memory cache, and the solver must not be needed.
    monkeypatch.setattr(optimize, "CACHE", optimize._Cache())
    monkeypatch.setattr(optimize, "evaluate", lambda *a, **k: pytest.fail("solved instead of using the disk cache"))
    assert optimize.evaluate_cached(sets, "avg", 4000) == first


def test_rules_are_part_of_the_key(disk):
    optimize.evaluate_cached([LO], "avg", 4000)
    rows = disk.get_many([(LO, "avg", 4000, BASE_RULES.key), (LO, "avg", 4000, "F135=500")])
    assert list(rows) == [(LO, "avg", 4000, BASE_RULES.key)]


def test_database_errors_fall_back_to_solving(disk):
    disk.db.close()  # every query now raises
    r = optimize.evaluate_cached([LO], "avg", 4000)
    assert r[LO]["goal_value"] > 0
    assert diskcache.get() is None  # turned off, not retried on every call


def test_off_setting_disables(monkeypatch):
    monkeypatch.setattr(diskcache, "_disk", None)
    monkeypatch.setattr(diskcache, "_disk_failed", False)
    monkeypatch.setenv("KCD2_CACHE_DB", "off")
    assert diskcache.get() is None


def test_env_path_is_used(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "results.sqlite"
    monkeypatch.setattr(diskcache, "_disk", None)
    monkeypatch.setattr(diskcache, "_disk_failed", False)
    monkeypatch.setenv("KCD2_CACHE_DB", str(path))
    d = diskcache.get()
    assert d is not None and path.exists()
    d.close()


def test_cap_evicts_least_recently_used(tmp_path):
    d = DiskCache(tmp_path / "c.sqlite", version="v1", max_rows=10)
    keys = [(LO, "avg", 100 + 50 * i, "base") for i in range(10)]
    for k in keys:
        d.put_many([(k, RES)])
    d.get_many([keys[0]])  # touch the oldest: it must survive
    d.put_many([((LO, "avg", 9000, "base"), RES)])  # 11 rows > 10: prune to 9
    assert d.count() == 9
    left = d.get_many(keys + [(LO, "avg", 9000, "base")])
    assert keys[0] in left and (LO, "avg", 9000, "base") in left
    assert keys[1] not in left and keys[2] not in left  # the two least recently used went
    d.close()


def test_old_layout_is_rebuilt(tmp_path):
    path = tmp_path / "c.sqlite"
    db = sqlite3.connect(str(path))
    db.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
    db.execute("INSERT INTO meta VALUES ('version', 'schema1:v1')")
    db.execute("CREATE TABLE results (key TEXT PRIMARY KEY, goal_value REAL) WITHOUT ROWID")
    db.commit()
    db.close()
    d = DiskCache(path, version="v1")
    key = (LO, "avg", 4000, "base")
    d.put_many([(key, RES)])
    assert d.get_many([key]) == {key: RES}
    d.close()
