"""Check the optimised numba solver against a plain reference implementation."""
from functools import lru_cache
from itertools import product

import pytest

from kcd2dice.dice import DICE
from kcd2dice.optimize import count_sets, enumerate_sets, optimize
from kcd2dice.scoring import N_FACES, score_keep
from kcd2dice.solver import evaluate

FULL = 63


@lru_cache(maxsize=None)
def _score(sorted_faces):
    return score_keep(sorted_faces)


def reference_solve(loadout, target, goal_reach):
    """Straightforward DP over (mask, points); no symmetry or merging tricks."""
    T = target // 50
    slot_faces = []
    for die_id in loadout:
        p = DICE[die_id].probs
        slot_faces.append([(f + 1, p[f]) for f in range(N_FACES) if p[f] > 0])

    options = {}
    bust_first = 0.0
    for m in range(1, 64):
        slots = [s for s in range(6) if (m >> s) & 1]
        rows = []
        for combo in product(*(slot_faces[s] for s in slots)):
            prob = 1.0
            for _, q in combo:
                prob *= q
            opts = []
            for sub in range(1, 1 << len(slots)):
                kept = tuple(sorted(combo[i][0] for i in range(len(slots)) if (sub >> i) & 1))
                sc = _score(kept)
                if sc:
                    keep = sum(1 << slots[i] for i in range(len(slots)) if (sub >> i) & 1)
                    nm = m & ~keep or FULL
                    opts.append((nm, sc // 50))
            rows.append((prob, opts))
            if m == FULL and not opts:
                bust_first += prob
        options[m] = rows

    top = 1.0 if goal_reach else float(T)
    V = {}

    def val(m, t):
        return top if t >= T else V[(m, t)]

    for t in range(T - 1, -1, -1):
        for m in range(1, 64):
            cont = sum(p * max(val(nm, t + s) for nm, s in opts) for p, opts in options[m] if opts)
            bank = 0.0 if goal_reach else float(t)
            V[(m, t)] = bank if (t > 0 and bank >= cont) else cont
    g = V[(FULL, 0)]
    return (g * 50 if not goal_reach else g), bust_first


LOADOUTS = [
    ["ordinary"] * 6,
    ["weighted", "devils_head", "balatro", "pie", "favourable", "ordinary"],
    ["tengri", "tengri", "pie", "pie", "odd", "odd"],
]


@pytest.mark.parametrize("loadout", LOADOUTS)
@pytest.mark.parametrize("goal_reach,target", [(False, 250), (True, 300)])
def test_matches_reference(loadout, goal_reach, target):
    ref_value, ref_bust = reference_solve(loadout, target, goal_reach)
    got = evaluate([loadout], "reach" if goal_reach else "avg", target)[0]
    assert got["goal_value"] == pytest.approx(ref_value, rel=1e-9, abs=1e-9)
    assert got["p_bust_first"] == pytest.approx(ref_bust, rel=1e-9, abs=1e-12)


def test_known_values():
    r = evaluate([["ordinary"] * 6], "avg", 4000)[0]
    # 6d6: P(no 1, no 5, no triple, no straight) = 1440 / 46656 = 3.09% (kcd2db: 3.1%)
    assert r["p_bust_first"] == pytest.approx(1440 / 46656)
    # optimal play must beat kcd2db's simple stop-at-350 policy (~440 per turn)
    assert r["avg_points"] > 440
    # goal value and the matching statistic agree
    assert r["goal_value"] == pytest.approx(r["avg_points"])
    q = evaluate([["ordinary"] * 6], "reach", 2000)[0]
    assert q["goal_value"] == pytest.approx(q["p_reach"])


def test_order_does_not_matter():
    a = evaluate([["pie", "weighted", "ordinary", "pie", "balatro", "odd"]], "avg", 3000)[0]
    b = evaluate([["odd", "balatro", "pie", "ordinary", "weighted", "pie"]], "avg", 3000)[0]
    assert a == b


def test_enumeration_respects_quantities():
    inv = {"weighted": 1, "pie": 2, "ordinary": 6}
    sets = enumerate_sets(inv)
    assert len(sets) == count_sets(inv) == len(set(sets))
    for s in sets:
        assert len(s) == 6 and s.count("weighted") <= 1 and s.count("pie") <= 2


def test_optimize_small_inventory_is_exact_and_respects_quantities():
    inv = {"weighted": 1, "pie": 2, "odd": 6, "devils_head": 1}
    res = optimize(inv, "avg", 3000, top_n=5)
    assert res["exact"]
    best = res["results"][0]
    for d in best["dice"]:
        assert d["count"] <= inv[d["id"]]
    values = [r["goal_value"] for r in res["results"]]
    assert values == sorted(values, reverse=True)
