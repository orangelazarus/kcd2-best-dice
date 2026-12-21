"""Results of solved 6-die sets, kept in SQLite so they survive restarts.

Sits behind the in-memory LRU in optimize.py: memory, then disk, then the solver.
Every result is recomputable, so any database error turns the disk cache off for
the rest of the process and searches just solve instead.

Each row is keyed by (loadout, goal, target, rules). The file also records a
fingerprint of the dice data, badge data and scoring/solver code; when that
changes (a game patch, a scoring fix), the old rows are deleted on open.

Location: KCD2_CACHE_DB (a file path; "off" or empty disables it), else
.cache/results.sqlite in the project. Size: KCD2_CACHE_MAX_ROWS rows (default
1,000,000, about 150 MB); past that the least recently used results are dropped.
"""
import hashlib
import logging
import os
import sqlite3
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

log = logging.getLogger("kcd2dice")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / ".cache" / "results.sqlite"
# Anything that can change a solved value: data tables and the scoring/solver code.
FINGERPRINT_FILES = ("data/dice.json", "data/badges.json",
                     "kcd2dice/dice.py", "kcd2dice/scoring.py", "kcd2dice/solver.py")
FIELDS = ("goal_value", "avg_points", "p_reach", "p_bust_first")
SCHEMA = 2  # bump when the table layout changes
DEFAULT_MAX_ROWS = 1_000_000  # about 150 MB
CHUNK = 500  # keys per SELECT (SQLite's variable limit is 999 on old builds)

Key = Tuple[Tuple[str, ...], str, int, str]  # (sorted loadout, goal, target, rules key)


def fingerprint() -> str:
    h = hashlib.sha256()
    for rel in FINGERPRINT_FILES:
        h.update(rel.encode() + b"\0" + (ROOT / rel).read_bytes() + b"\0")
    return h.hexdigest()


def _key_text(key: Key) -> str:
    lo, goal, target, rules = key
    return f"{goal}|{target}|{rules}|{','.join(lo)}"


class DiskCache:
    """max_rows caps the file (about 150 bytes per row, index included). Past it, the
    least recently used rows are deleted down to 90% of the cap; SQLite reuses their
    space, so the file stops growing."""

    def __init__(self, path: Path, version: Optional[str] = None, max_rows: int = DEFAULT_MAX_ROWS):
        self.path = Path(path)
        self.max_rows = max_rows
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")  # a crash may drop the last writes: fine for a cache
        self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        version = f"schema{SCHEMA}:{version or fingerprint()}"
        row = self.db.execute("SELECT v FROM meta WHERE k = 'version'").fetchone()
        if row is None or row[0] != version:
            with self.db:
                self.db.execute("DROP TABLE IF EXISTS results")
                self.db.execute("INSERT OR REPLACE INTO meta VALUES ('version', ?)", (version,))
            if row is not None:
                log.info("Dice data, scoring or cache layout changed: cleared the result cache")
                self.db.execute("VACUUM")
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS results (key TEXT PRIMARY KEY, "
                            + ", ".join(f"{f} REAL NOT NULL" for f in FIELDS)
                            + ", used INTEGER NOT NULL) WITHOUT ROWID")
            self.db.execute("CREATE INDEX IF NOT EXISTS results_used ON results (used)")
        self.rows = self.db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        self.clock = self.db.execute("SELECT COALESCE(MAX(used), 0) FROM results").fetchone()[0]

    def _tick(self) -> int:
        self.clock += 1
        return self.clock

    def get_many(self, keys: Sequence[Key]) -> Dict[Key, dict]:
        by_text = {_key_text(k): k for k in keys}
        texts = list(by_text)
        out: Dict[Key, dict] = {}
        with self.lock:
            hits: List[str] = []
            for i in range(0, len(texts), CHUNK):
                part = texts[i:i + CHUNK]
                q = f"SELECT key, {', '.join(FIELDS)} FROM results WHERE key IN ({','.join('?' * len(part))})"
                for row in self.db.execute(q, part):
                    out[by_text[row[0]]] = dict(zip(FIELDS, row[1:]))
                    hits.append(row[0])
            if hits:  # mark them recently used
                now = self._tick()
                with self.db:
                    for i in range(0, len(hits), CHUNK):
                        part = hits[i:i + CHUNK]
                        self.db.execute(f"UPDATE results SET used = ? WHERE key IN ({','.join('?' * len(part))})",
                                        [now] + part)
        return out

    def put_many(self, items: Iterable[Tuple[Key, dict]]) -> None:
        items = list(items)
        if not items:
            return
        with self.lock:
            now = self._tick()
            rows = [(_key_text(k),) + tuple(float(r[f]) for f in FIELDS) + (now,) for k, r in items]
            with self.db:
                self.db.executemany(f"INSERT OR REPLACE INTO results VALUES (?{', ?' * (len(FIELDS) + 1)})", rows)
            self.rows += len(rows)  # over-counts replaced rows; recounted before pruning
            if self.rows > self.max_rows:
                self._prune()

    def _prune(self) -> None:
        self.rows = self.db.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        excess = self.rows - int(self.max_rows * 0.9)
        if self.rows > self.max_rows and excess > 0:
            with self.db:
                self.db.execute("DELETE FROM results WHERE key IN "
                                "(SELECT key FROM results ORDER BY used LIMIT ?)", (excess,))
            self.rows -= excess
            log.info("Result cache full: dropped the %d least recently used results", excess)

    def count(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM results").fetchone()[0]

    def close(self) -> None:
        with self.lock:
            self.db.close()


_disk: Optional[DiskCache] = None
_disk_failed = False
_init_lock = threading.Lock()


def get() -> Optional[DiskCache]:
    """The process-wide disk cache, opened on first use; None if off or broken."""
    global _disk, _disk_failed
    if _disk is not None or _disk_failed:
        return _disk
    with _init_lock:
        if _disk is None and not _disk_failed:
            setting = os.environ.get("KCD2_CACHE_DB")
            if setting is not None and setting.strip().lower() in ("", "off"):
                _disk_failed = True
                return None
            path = Path(setting) if setting else DEFAULT_PATH
            try:
                max_rows = int(os.environ.get("KCD2_CACHE_MAX_ROWS", DEFAULT_MAX_ROWS))
                _disk = DiskCache(path, max_rows=max_rows)
                log.info("Result cache: %s (%d results)", path, _disk.count())
            except Exception:
                log.exception("Could not open the result cache at %s; continuing without it", path)
                _disk_failed = True
    return _disk


def disable(exc: BaseException) -> None:
    """Called after a database error: stop using the disk cache for this process."""
    global _disk, _disk_failed
    log.error("Result cache error, turning it off: %s", exc)
    _disk_failed = True
    d, _disk = _disk, None
    if d is not None:
        try:
            d.close()
        except Exception:
            pass
