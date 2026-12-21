"""Find the best 6-dice sets for a given inventory.

Small inventories are searched exhaustively. Large ones use:
  1. a screen of every die type (alone with five ordinary dice, and as many copies
     as owned),
  2. an exhaustive search over the most promising types,
  3. a local search (swap one die at a time) over the whole inventory.

Badges: a passive badge changes the scoring rules used throughout the search
(exact). A limited-use badge is solved for the best sets of the plain search
(RERANK_MIN or top_n, whichever is larger) and they are reranked by its estimate.
A Headstart badge lowers the target of the "reach" search to what is still needed;
for "avg" it doesn't change the ranking and is reported as a game estimate.
"""
import logging
import threading
import time

import numpy as np
import uuid
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import diskcache
from .badges import BADGES, Badge, charge_values, game_estimate, headstart_points, remaining_target
from .dice import DICE
from .scoring import BASE_RULES, Rules
from .solver import N_SLOTS, evaluate

log = logging.getLogger("kcd2dice")

EXHAUSTIVE_LIMIT = 8000
BATCH = 480
LOCAL_SEARCH_SEEDS = 12
LOCAL_SEARCH_ROUNDS = 8
RERANK_MIN = 20
CHARGE_EXACT_LIMIT = 240   # solve every set with a limited-use badge when there are at most this many
CHARGE_SWAP_ROUNDS = 2     # then one-die swaps, scored with the badge
CHARGE_SWAP_BATCH = 48

Loadout = Tuple[str, ...]
ProgressFn = Callable[[float, str], None]


# ---------------------------------------------------------------- caching
class _Cache:
    def __init__(self, cap: int = 150_000):  # ~0.5 KB per entry
        self.cap = cap
        self.data: "OrderedDict[tuple, dict]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            v = self.data.get(key)
            if v is not None:
                self.data.move_to_end(key)
            return v

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.cap:
                self.data.popitem(last=False)


CACHE = _Cache()


def evaluate_cached(loadouts: Iterable[Loadout], goal: str, target: int,
                    progress: Optional[Callable[[int], None]] = None,
                    rules: Rules = BASE_RULES) -> Dict[Loadout, dict]:
    loadouts = list(dict.fromkeys(tuple(sorted(lo)) for lo in loadouts))
    out: Dict[Loadout, dict] = {}
    todo: List[Loadout] = []
    for lo in loadouts:
        hit = CACHE.get((lo, goal, target, rules))
        if hit is None:
            todo.append(lo)
        else:
            out[lo] = hit
    disk = diskcache.get() if todo else None
    if disk is not None:
        try:
            found = disk.get_many([(lo, goal, target, rules.key) for lo in todo])
        except Exception as e:
            diskcache.disable(e)
            disk, found = None, {}
        for (lo, _, _, _), r in found.items():
            CACHE.put((lo, goal, target, rules), r)
            out[lo] = r
        todo = [lo for lo in todo if lo not in out]
    done = len(out)
    if progress:
        progress(done)
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        solved = list(zip(chunk, evaluate(chunk, goal, target, rules)))
        for lo, r in solved:
            CACHE.put((lo, goal, target, rules), r)
            out[lo] = r
        if disk is not None:
            try:
                disk.put_many(((lo, goal, target, rules.key), r) for lo, r in solved)
            except Exception as e:
                diskcache.disable(e)
                disk = None
        done += len(chunk)
        if progress:
            progress(done)
    return out


# ---------------------------------------------------------------- enumeration
def count_sets(inv: Dict[str, int], k: int = N_SLOTS) -> int:
    """Number of distinct k-dice multisets that respect the owned quantities."""
    ways = [1] + [0] * k
    for q in inv.values():
        nxt = [0] * (k + 1)
        for have in range(k + 1):
            if ways[have]:
                for take in range(0, min(q, k - have) + 1):
                    nxt[have + take] += ways[have]
        ways = nxt
    return ways[k]


def enumerate_sets(inv: Dict[str, int], k: int = N_SLOTS) -> List[Loadout]:
    ids = sorted(inv)
    out: List[Loadout] = []

    def rec(i: int, left: int, cur: List[str]):
        if left == 0:
            out.append(tuple(cur))
            return
        if i == len(ids):
            return
        die = ids[i]
        for take in range(min(inv[die], left), -1, -1):
            rec(i + 1, left - take, cur + [die] * take)

    rec(0, k, [])
    return out


def _neighbours(lo: Loadout, inv: Dict[str, int]) -> List[Loadout]:
    """Every set reachable by swapping one die for another owned type."""
    out = []
    counts: Dict[str, int] = {}
    for d in lo:
        counts[d] = counts.get(d, 0) + 1
    for drop in counts:
        base = list(lo)
        base.remove(drop)
        for add, q in inv.items():
            if add == drop or counts.get(add, 0) >= q:
                continue
            out.append(tuple(sorted(base + [add])))
    return out


def _rank_key(r: dict) -> Tuple[float, float]:
    return (r["goal_value"], r["avg_points"])


# ---------------------------------------------------------------- search
def _merge_equivalent(inv: Dict[str, int]) -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    """Dice with the same face odds (and joker) are interchangeable for the solver.
    Returns (inventory over one representative per class, rep -> members by preference)."""
    classes: Dict[tuple, List[str]] = {}
    for d in inv:
        sig = tuple(np.round(DICE[d].probs, 12))
        classes.setdefault(sig, []).append(d)
    merged: Dict[str, int] = {}
    members: Dict[str, List[str]] = {}
    for group in classes.values():
        group.sort(key=lambda d: (-inv[d], d != "ordinary", DICE[d].name.lower()))
        rep = group[0]
        merged[rep] = min(N_SLOTS, sum(inv[d] for d in group))
        members[rep] = group
    return merged, members


def _expand(row: dict, inv: Dict[str, int], members: Dict[str, List[str]]) -> dict:
    """Replace each representative die in a result row by dice you own, and list the
    interchangeable alternatives (same odds)."""
    dice = []
    for entry in row["dice"]:
        group = members.get(entry["id"], [entry["id"]])
        left = entry["count"]
        used = []
        for d in group:
            if left == 0:
                break
            take = min(left, inv[d])
            used.append((d, take))
            left -= take
        for d, take in used:
            alts = [DICE[x].name for x in group if x != d]
            dice.append({"id": d, "name": DICE[d].name, "count": take, **({"same_odds": alts} if alts else {})})
    dice.sort(key=lambda x: (-x["count"], x["name"]))
    return {**row, "dice": dice}


def optimize(inv: Dict[str, int], goal: str = "avg", target: int = 4000, top_n: int = 20,
             progress: ProgressFn = lambda f, msg: None, badge_id: Optional[str] = None) -> dict:
    inv = {d: max(0, min(int(q), N_SLOTS)) for d, q in inv.items() if d in DICE}
    inv = {d: q for d, q in inv.items() if q > 0}
    if sum(inv.values()) < N_SLOTS:
        raise ValueError("You need at least 6 dice in total.")
    owned = inv
    inv, members = _merge_equivalent(owned)
    badge = _badge(badge_id)
    rules = badge.rules if badge else BASE_RULES
    charge = badge is not None and badge.type == "charge"
    head = badge is not None and badge.type == "headstart"
    full_target = target
    if head and goal == "reach":
        target = remaining_target(full_target, badge.model["fraction"])
    search_share = 0.75 if charge else 1.0  # progress fraction for the search itself
    _progress = progress
    progress = lambda f, msg: _progress(f * search_share, msg)  # noqa: E731
    t0 = time.time()
    total = count_sets(inv)
    evaluated: Dict[Loadout, dict] = {}

    if total <= EXHAUSTIVE_LIMIT:
        sets = enumerate_sets(inv)
        evaluated.update(evaluate_cached(
            sets, goal, target,
            lambda n: progress(n / max(1, len(sets)), f"Solving {n:,} / {len(sets):,} sets"), rules))
        exact = True
    else:
        exact = False
        # 1. screen every die type
        progress(0.0, "Screening each die type")
        types = sorted(inv)
        screen_sets: List[Loadout] = []
        for d in types:
            screen_sets.append(tuple(sorted([d] + ["ordinary"] * 5)))
            n = min(inv[d], N_SLOTS)
            screen_sets.append(tuple(sorted([d] * n + ["ordinary"] * (N_SLOTS - n))))
        screen = evaluate_cached(screen_sets, goal, target, rules=rules)
        single = {d: screen[tuple(sorted([d] + ["ordinary"] * 5))]["goal_value"] for d in types}
        many = {d: screen[tuple(sorted([d] * min(inv[d], N_SLOTS) +
                                       ["ordinary"] * (N_SLOTS - min(inv[d], N_SLOTS))))]["goal_value"]
                for d in types}
        by_single = sorted(types, key=lambda d: -single[d])
        by_many = sorted(types, key=lambda d: -many[d])

        # 2. exhaustive over the most promising types, as many as the budget allows
        order = list(dict.fromkeys(d for pair in zip(by_single, by_many) for d in pair))
        shortlist: List[str] = []
        for d in order:
            trial = shortlist + [d]
            if count_sets({x: inv[x] for x in trial}) <= EXHAUSTIVE_LIMIT:
                shortlist = trial
        sub_inv = {d: inv[d] for d in shortlist}
        sets = enumerate_sets(sub_inv)
        evaluated.update(evaluate_cached(
            sets, goal, target,
            lambda n: progress(0.05 + 0.65 * n / max(1, len(sets)),
                               f"Solving {n:,} / {len(sets):,} sets from your {len(shortlist)} most promising dice"),
            rules))

        # 3. local search over the full inventory
        seen = set(evaluated)
        frontier = sorted(evaluated, key=lambda lo: _rank_key(evaluated[lo]), reverse=True)[:LOCAL_SEARCH_SEEDS]
        for rnd in range(LOCAL_SEARCH_ROUNDS):
            cand = []
            for lo in frontier:
                for nb in _neighbours(lo, inv):
                    if nb not in seen:
                        seen.add(nb)
                        cand.append(nb)
            if not cand:
                break
            progress(0.7 + 0.3 * rnd / LOCAL_SEARCH_ROUNDS,
                     f"Refining: trying {len(cand):,} one-die swaps (round {rnd + 1})")
            res = evaluate_cached(cand, goal, target, rules=rules)
            evaluated.update(res)
            cutoff = sorted((_rank_key(r) for r in evaluated.values()), reverse=True)[
                min(top_n, len(evaluated)) - 1]
            frontier = [lo for lo, r in res.items() if _rank_key(r) >= cutoff]
            frontier = sorted(frontier, key=lambda lo: _rank_key(evaluated[lo]), reverse=True)[:LOCAL_SEARCH_SEEDS]
            if not frontier:
                break

    ranked = sorted(evaluated.items(), key=lambda kv: _rank_key(kv[1]), reverse=True)
    if badge is None:
        rows = [_format(lo, r) for lo, r in ranked[:top_n]]
    elif badge.type == "passive":
        top = [lo for lo, _ in ranked[:top_n]]
        plain = evaluate_cached(top, goal, target)
        rows = [_format(lo, evaluated[lo], _passive_info(badge, plain[lo], evaluated[lo], goal, target))
                for lo in top]
    elif head:
        top = [lo for lo, _ in ranked[:top_n]]
        if goal == "reach":  # searched against the remaining target; show the full-target stats too
            plain = evaluate_cached(top, goal, full_target)
            rows = [_format(lo, plain[lo], _headstart_info(badge, plain[lo], evaluated[lo], goal, full_target))
                    for lo in top]
        else:
            rows = [_format(lo, evaluated[lo], _headstart_info(badge, evaluated[lo], None, goal, full_target))
                    for lo in top]
        target = full_target
    elif charge:
        info, charge_exact = _charge_search(badge, inv, ranked, evaluated, exact, total, goal, target,
                                            top_n, lambda f, msg: _progress(search_share + (1 - search_share) * f, msg))
        exact = exact and charge_exact
        order = sorted(info, key=lambda lo: (info[lo]["rank_value"], evaluated[lo]["avg_points"]), reverse=True)
        rows = [_format(lo, evaluated[lo], info[lo]) for lo in order[:top_n]]
    else:
        rows = [_format(lo, r) for lo, r in ranked[:top_n]]
    _progress(1.0, "Done")
    return {
        "exact": exact,
        "total_sets": total,
        "evaluated": len(evaluated),
        "seconds": round(time.time() - t0, 2),
        "goal": goal,
        "target": target,
        "badge": badge.to_json() if badge else None,
        "results": [_expand(r, owned, members) for r in rows],
    }


def _charge_search(badge: Badge, inv: Dict[str, int], ranked, evaluated: Dict[Loadout, dict], exact: bool,
                   total: int, goal: str, target: int, top_n: int, progress: ProgressFn):
    """Solve a limited-use badge for the sets most likely to be best with it.
    Every set when there are few (exact); otherwise the best plain sets, for
    Balatro's badge also the best sets with a joker die, then one-die swaps
    scored with the badge. Returns (info per solved set, exact)."""
    if exact and total <= CHARGE_EXACT_LIMIT:
        progress(0.0, f"Solving the {badge.name} for all {total} sets")
        return _charge_info(badge, [(lo, evaluated[lo]) for lo, _ in ranked], goal, target), True
    pool = [lo for lo, _ in ranked[:max(top_n, RERANK_MIN)]]
    if badge.model["action"] == "to_joker":
        jokers = [lo for lo, _ in ranked if any(DICE[d].joker for d in lo)]
        pool += [lo for lo in jokers[:RERANK_MIN] if lo not in pool]
    progress(0.0, f"Solving the {badge.name} for the {len(pool)} most promising sets")
    info = _charge_info(badge, [(lo, evaluated[lo]) for lo in pool], goal, target)
    best_key = lambda lo: (info[lo]["rank_value"], evaluated[lo]["avg_points"])  # noqa: E731
    for rnd in range(CHARGE_SWAP_ROUNDS):
        seeds = sorted(info, key=best_key, reverse=True)[:2]
        cand = list(dict.fromkeys(nb for lo in seeds for nb in _neighbours(lo, inv) if nb not in info))
        if not cand:
            break
        evaluated.update(evaluate_cached(cand, goal, target))
        cand.sort(key=lambda lo: _rank_key(evaluated[lo]), reverse=True)
        batch = cand[:CHARGE_SWAP_BATCH]
        if badge.model["action"] == "to_joker":
            batch += [lo for lo in cand[CHARGE_SWAP_BATCH:] if any(DICE[d].joker for d in lo)][:CHARGE_SWAP_BATCH // 2]
        progress(0.5 + 0.5 * rnd / CHARGE_SWAP_ROUNDS,
                 f"Trying {len(batch)} one-die swaps with the {badge.name} (round {rnd + 1})")
        before = best_key(seeds[0])
        info.update(_charge_info(badge, [(lo, evaluated[lo]) for lo in batch], goal, target))
        if best_key(max(info, key=best_key)) <= before:
            break
    return info, False


def _badge(badge_id: Optional[str]) -> Optional[Badge]:
    if not badge_id:
        return None
    badge = BADGES.get(badge_id)
    if badge is None:
        raise ValueError(f"Unknown badge: {badge_id}")
    return badge


def _passive_info(badge: Badge, plain: dict, with_badge: dict, goal: str, target: int) -> dict:
    """A passive badge is exact: the set's stats already include it."""
    out = {"id": badge.id, "type": "passive",
           "without": plain["goal_value"], "with": with_badge["goal_value"],
           "gain_per_turn": with_badge["goal_value"] - plain["goal_value"]}
    if goal == "avg":
        turns = target / with_badge["avg_points"] if with_badge["avg_points"] > 0 else None
        out["effective_avg"] = with_badge["avg_points"]
        out["turns"] = turns
        out["game_gain"] = (out["gain_per_turn"] * turns) if turns else None
    out["rank_value"] = with_badge["goal_value"]
    return out


def _headstart_info(badge: Badge, plain: dict, reduced: Optional[dict], goal: str, target: int) -> dict:
    """plain: stats for the full target. reduced: for 'reach', stats for the remaining target."""
    frac = badge.model["fraction"]
    pts = headstart_points(target, frac)
    out = {"id": badge.id, "type": "headstart", "points": pts,
           "remaining": remaining_target(target, frac), "without": plain["goal_value"]}
    if goal == "avg":
        est = game_estimate(plain["avg_points"], float(pts), 1, target)
        out.update(est)
        out["with"] = est["effective_avg"]
        out["rank_value"] = est["effective_avg"]
    else:
        out["with"] = reduced["goal_value"]
        out["rank_value"] = reduced["goal_value"]
    return out


def _charge_info(badge: Badge, sets: List[Tuple[Loadout, dict]], goal: str, target: int) -> Dict[Loadout, dict]:
    vals = charge_values([(lo, badge) for lo, _ in sets], goal, target)
    out: Dict[Loadout, dict] = {}
    for (lo, r), (v0, v1, q) in zip(sets, vals):
        info = {"id": badge.id, "type": "charge", "uses": badge.uses,
                "without": v0, "with": v1, "per_use": v1 - v0, "spend_chance": q}
        if goal == "avg":
            est = game_estimate(r["avg_points"], v1 - v0, badge.uses, target, q)
            info.update(est)
            info["rank_value"] = est["effective_avg"]
        else:
            info["rank_value"] = v1
        out[lo] = info
    return out


def badge_effects(loadout: Sequence[str], goal: str, target: int, badge_ids: Sequence[str],
                  progress: ProgressFn = lambda f, msg: None) -> dict:
    """How each badge changes one set, best first."""
    lo = tuple(sorted(loadout))
    if len(lo) != N_SLOTS or any(d not in DICE for d in lo):
        raise ValueError("A set needs exactly 6 known dice.")
    badges = [_badge(b) for b in dict.fromkeys(badge_ids)]
    plain = evaluate_cached([lo], goal, target)[lo]
    rows = []
    charges = [b for b in badges if b.type == "charge"]
    progress(0.05, "Solving passive badges")
    for b in badges:
        if b.type == "passive":
            wb = evaluate_cached([lo], goal, target, rules=b.rules)[lo]
            rows.append({"badge": b.to_json(), **_passive_info(b, plain, wb, goal, target)})
    if charges:
        progress(0.2, f"Solving {len(charges)} limited-use badge{'s' if len(charges) > 1 else ''}")
        vals = charge_values([(lo, b) for b in charges], goal, target)
        for b, (v0, v1, q) in zip(charges, vals):
            row = {"badge": b.to_json(), "id": b.id, "type": "charge", "uses": b.uses,
                   "without": v0, "with": v1, "per_use": v1 - v0, "spend_chance": q}
            if goal == "avg":
                est = game_estimate(plain["avg_points"], v1 - v0, b.uses, target, q)
                row.update(est)
                row["rank_value"] = est["effective_avg"]
            else:
                row["rank_value"] = v1
            rows.append(row)
    for b in badges:
        if b.type == "headstart":
            reduced = None
            if goal == "reach":
                rt = remaining_target(target, b.model["fraction"])
                reduced = evaluate_cached([lo], goal, rt)[lo]
            rows.append({"badge": b.to_json(), **_headstart_info(b, plain, reduced, goal, target)})
    for b in badges:
        if b.type == "none":
            rows.append({"badge": b.to_json(), "id": b.id, "type": "none", "rank_value": None})
    rows.sort(key=lambda r: (r["rank_value"] is None, -(r["rank_value"] or 0.0)))
    progress(1.0, "Done")
    return {"set": _format(lo, plain), "goal": goal, "target": target, "rows": _round(rows)}


def _round(x):
    if isinstance(x, float):
        return round(x, 6)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def _format(lo: Loadout, r: dict, badge_info: Optional[dict] = None) -> dict:
    counts: Dict[str, int] = {}
    for d in lo:
        counts[d] = counts.get(d, 0) + 1
    dice = sorted(({"id": d, "name": DICE[d].name, "count": c} for d, c in counts.items()),
                  key=lambda x: (-x["count"], x["name"]))
    out = {"dice": dice, **{k: round(v, 6) for k, v in r.items()}}
    if badge_info is not None:
        out["badge"] = _round(badge_info)
    return out


def evaluate_one(loadout: Sequence[str], goal: str, target: int) -> dict:
    lo = tuple(sorted(loadout))
    if len(lo) != N_SLOTS or any(d not in DICE for d in lo):
        raise ValueError("A set needs exactly 6 known dice.")
    return _format(lo, evaluate_cached([lo], goal, target)[lo])


# ---------------------------------------------------------------- jobs
class JobsBusy(RuntimeError):
    """Too many jobs are already queued."""


class Jobs:
    """Background optimisation jobs, run one at a time (the solver uses every core).
    At most max_pending jobs may be queued or running; more are refused."""

    def __init__(self, keep: int = 50, max_pending: int = 3):
        self.jobs: "OrderedDict[str, dict]" = OrderedDict()
        self.keep = keep
        self.max_pending = max_pending
        self.pending = 0
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()

    def submit(self, inv: Dict[str, int], goal: str, target: int, top_n: int,
               badge_id: Optional[str] = None) -> str:
        return self.submit_fn(lambda prog: optimize(inv, goal, target, top_n, prog, badge_id))

    def submit_fn(self, fn: Callable[[ProgressFn], dict]) -> str:
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "status": "queued", "progress": 0.0, "message": "Waiting for the solver",
               "result": None, "error": None}
        with self.lock:
            if self.pending >= self.max_pending:
                raise JobsBusy("The solver is busy with other searches. Try again when they finish.")
            self.pending += 1
            self.jobs[jid] = job
            while len(self.jobs) > self.keep:
                self.jobs.popitem(last=False)

        def run():
            with self.run_lock:
                job["status"] = "running"

                def prog(f: float, msg: str):
                    job["progress"] = round(min(max(f, 0.0), 1.0), 4)
                    job["message"] = msg

                try:
                    job["result"] = fn(prog)
                    job["status"] = "done"
                except ValueError as e:  # bad input: surfaced to the UI as is
                    job["status"] = "error"
                    job["error"] = str(e)
                except Exception:
                    log.exception("Job %s failed", jid)
                    job["status"] = "error"
                    job["error"] = "The solver failed unexpectedly."
                finally:
                    with self.lock:
                        self.pending -= 1

        threading.Thread(target=run, daemon=True).start()
        return jid

    def get(self, jid: str) -> Optional[dict]:
        with self.lock:
            return self.jobs.get(jid)
