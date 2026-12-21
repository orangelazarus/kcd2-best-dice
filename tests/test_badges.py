"""Badge rules and the one-use turn DP, checked against an independent reference.

The reference works on six identical dice as multisets (state = dice left to throw,
points so far) instead of the solver's per-slot masks, and implements each badge
action directly on the thrown multiset.
"""
import json
import uuid
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import factorial

import numpy as np
import pytest

from kcd2dice.badges import (BADGE_LIST, BADGES, charge_values, game_estimate, headstart_points,
                              remaining_target)
from kcd2dice.dice import DICE
from kcd2dice.optimize import badge_effects, enumerate_sets, optimize
from kcd2dice.scoring import BASE_RULES, Rules, score_keep
from kcd2dice.solver import evaluate

CUT = BADGES["formation-tin"].rules
GALLOWS = BADGES["formation-silver"].rules
EYE = BADGES["formation-gold"].rules
EMPEROR = BADGES["emperor-gold"].rules
TYCHE = BADGES["tyche-gold"].rules


# ---------------------------------------------------------------- catalogue
def test_catalogue_complete():
    assert len(BADGE_LIST) == 35
    assert len({b.item_id for b in BADGE_LIST}) == 35
    for b in BADGE_LIST:
        uuid.UUID(b.item_id)
        assert b.type in ("passive", "charge", "headstart", "none")
        if b.type == "charge":
            assert b.uses in (1, 2, 3)
        b.to_json()


def test_formation_points_from_game():
    assert [b.model["formation"]["points"] for b in
            (BADGES["formation-tin"], BADGES["formation-silver"], BADGES["formation-gold"])] == [200, 400, 500]


def test_headstart_from_game():
    fr = [BADGES[f"headstart-{t}"].model["fraction"] for t in ("tin", "silver", "gold")]
    assert fr == [0.05, 0.1, 0.2]
    assert [headstart_points(4000, f) for f in fr] == [200, 400, 800]
    assert [headstart_points(t, 0.1) for t in (1500, 2000, 3000, 5000, 8000)] == [150, 200, 300, 500, 800]
    assert headstart_points(1500, 0.05) == 75
    assert remaining_target(1500, 0.05) == 1450  # 1425 left; scores move in 50s
    assert remaining_target(4000, 0.2) == 3200


# ---------------------------------------------------------------- passive scoring
D = 7  # joker


@pytest.mark.parametrize("faces,rules,expected", [
    ((3, 5), CUT, 200),
    ((3, 5, 5), CUT, 250),
    ((3, 3, 5, 5), CUT, 400),          # the Cut twice
    ((3, D), CUT, 200),                # joker stands in for the 5
    ((3, 5, D), CUT, 250),             # joker as 3, real 5 single
    ((3, 3), CUT, None),
    ((3, 5), BASE_RULES, None),
    ((4, 5, 6), GALLOWS, 400),
    ((4, 5, 6, 1), GALLOWS, 500),
    ((2, 3, 4, 5, 6), GALLOWS, 750),   # straight still better
    ((1, 3, 5), EYE, 500),
    ((1, 1, 3, 5), EYE, 600),
    ((1, 2, 3, 4, 5), EYE, 500),       # straight 500 = Eye 500 + invalid 2,4
    ((1, 1, 1), EMPEROR, 3000),
    ((1, 1, D), EMPEROR, 3000),
    ((1, 1, 1, 1), EMPEROR, 3100),     # tripled 1+1+1 plus a single 1
    ((1, 1, 1, 1, 1), EMPEROR, 4000),  # five 1s (4000) beat 3000 + 200
    ((1, 1, 1, 1, 1, 1), EMPEROR, 8000),
    ((2, 2, 2), EMPEROR, 200),
    ((6, 6, 6), TYCHE, 1200),
    ((6, 6, 6, 6), TYCHE, 1200),
    ((6, 6, 6, 6, 6, 6), TYCHE, 4800),
    ((5, 5, 5), TYCHE, 500),
])
def test_passive_scoring(faces, rules, expected):
    assert score_keep(faces, rules) == expected


def test_passive_rules_never_lower_a_score():
    for n in range(1, 7):
        for combo in combinations_with_replacement(range(1, 8), n):
            base = score_keep(combo)
            for r in (CUT, GALLOWS, EYE, EMPEROR, TYCHE):
                s = score_keep(combo, r)
                if base is not None:
                    assert s is not None and s >= base, (combo, r)


def test_passive_badge_raises_solver_value():
    lo = ["ordinary"] * 6
    base = evaluate([lo], "avg", 4000)[0]["goal_value"]
    for r in (CUT, GALLOWS, EYE, EMPEROR, TYCHE):
        assert evaluate([lo], "avg", 4000, r)[0]["goal_value"] > base


# ---------------------------------------------------------------- reference DP
def _ref_solve(die_id, target, goal, action=0, pi=0, pf=1.0):
    """Six identical dice. Returns (v0, v1) in the same units as charge_values."""
    p = DICE[die_id].probs
    faces = [f + 1 for f in range(7) if p[f] > 0]
    T = target // 50
    top = 1.0 if goal == "reach" else float(T)
    joker_die = DICE[die_id].joker > 0

    @lru_cache(maxsize=None)
    def outcomes(n):
        out = {}
        for combo in combinations_with_replacement(faces, n):
            w = factorial(n)
            pr = 1.0
            for f in set(combo):
                c = combo.count(f)
                w //= factorial(c)
                pr *= p[f - 1] ** c
            out[combo] = w * pr
        return out

    @lru_cache(maxsize=None)
    def keeps(combo):
        res = set()
        for mask in range(1, 1 << len(combo)):
            sub = tuple(sorted(combo[i] for i in range(len(combo)) if mask >> i & 1))
            sc = score_keep(sub)
            if sc:
                res.add((sc // 50, len(sub)))
        return tuple(res)

    def best(combo, n, t, V, mult=1):
        b = None
        for sc, size in keeps(tuple(sorted(combo))):
            left = n - size or 6
            v = V(left, t + mult * sc)
            if b is None or v > b:
                b = v
        return b

    def bank(t, multiplied):
        x = t * pf if multiplied else t
        if goal == "reach":
            return 1.0 if x >= T else 0.0
        return min(float(x), float(T))

    @lru_cache(maxsize=None)
    def C0(n, t):
        return sum(pr * max(best(o, n, t, V0) or 0.0, 0.0) for o, pr in outcomes(n).items())

    @lru_cache(maxsize=None)
    def V0(n, t):
        if t >= T:
            return top
        c = C0(n, t)
        b = bank(t, False)
        return b if t > 0 and b >= c else c

    def after_reroll(rest, k, n, t):
        """Expected best keep (use spent) after rerolling k dice next to `rest`."""
        return sum(pr * max(best(rest + o, n, t, V0) or 0.0, 0.0) for o, pr in outcomes(k).items())

    @lru_cache(maxsize=None)
    def V1(n, t):
        if t >= T:
            return top
        cont = 0.0
        for o, pr in outcomes(n).items():
            b = best(o, n, t, V1)
            b = -1.0 if b is None else b
            if action == 1 and b < 0:
                b = C0(n, t)
            elif action == 2:
                b2 = best(o, n, t, V0, 2)
                if b2 is not None:
                    b = max(b, b2)
            elif action in (4, 5):
                seen = set()
                for mask in range(1, 1 << n):
                    idx = [i for i in range(n) if mask >> i & 1]
                    if action == 4 and len(idx) > pi:
                        continue
                    if action == 5 and (len(idx) != 2 or o[idx[0]] != o[idx[1]]):
                        continue
                    rest = tuple(o[i] for i in range(n) if not mask >> i & 1)
                    key = (tuple(sorted(rest)), len(idx))
                    if key in seen:
                        continue
                    seen.add(key)
                    b = max(b, after_reroll(rest, len(idx), n, t))
            elif action in (6, 7):
                for i in range(n):
                    if action == 6 and o[i] == pi:
                        continue
                    if action == 7 and (not joker_die or o[i] == 7):
                        continue
                    o2 = list(o)
                    o2[i] = pi if action == 6 else 7
                    b2 = best(o2, n, t, V0)
                    if b2 is not None:
                        b = max(b, b2)
            cont += pr * max(b, 0.0)
        bk = bank(t, action == 3)
        return bk if t > 0 and bk >= cont else cont

    scale = 50.0 if goal == "avg" else 1.0
    return V0(6, 0) * scale, V1(6, 0) * scale


CASES = [
    ("resurrection-tin", 1, 0, 1.0),
    ("doppelganger-silver", 2, 0, 1.0),
    ("warlord-tin", 3, 0, 1.25),
    ("warlord-gold", 3, 0, 2.0),
    ("fortune-silver", 4, 2, 1.0),
    ("fortune-gold", 4, 3, 1.0),
    ("swapout-gold", 5, 0, 1.0),
    ("transmutation-tin", 6, 3, 1.0),
    ("transmutation-gold", 6, 1, 1.0),
    ("balatro-tin", 7, 0, 1.0),
]


@pytest.mark.parametrize("badge_id,action,pi,pf", CASES)
@pytest.mark.parametrize("die_id", ["ordinary", "devils_head"])
@pytest.mark.parametrize("goal,target", [("avg", 300), ("reach", 400)])
def test_charge_matches_reference(badge_id, action, pi, pf, die_id, goal, target):
    got = charge_values([([die_id] * 6, BADGES[badge_id])], goal, target)[0][:2]
    want = _ref_solve(die_id, target, goal, action, pi, pf)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_charge_baseline_equals_solver():
    lo = ["odd", "odd", "pie", "devils_head", "weighted", "ordinary"]
    for goal, target in (("avg", 4000), ("reach", 1500)):
        base = evaluate([lo], goal, target)[0]["goal_value"]
        v0, v1, _ = charge_values([(lo, BADGES["resurrection-tin"])], goal, target)[0]
        assert v0 == pytest.approx(base, rel=1e-9)
        assert v1 >= v0


def test_known_values():
    bust = 1440 / 46656  # six ordinary dice score nothing
    lo = ["ordinary"] * 6
    # reach 50: one resurrection means busting twice in a row
    v0, v1, q = charge_values([(lo, BADGES["resurrection-tin"])], "reach", 50)[0]
    assert v0 == pytest.approx(1 - bust) and v1 == pytest.approx(1 - bust ** 2)
    assert q == pytest.approx(bust)  # spent only when the first throw busts
    # reach 100: doubling (Doppelganger or gold Warlord) makes any first score enough
    for b in ("doppelganger-silver", "warlord-gold"):
        assert charge_values([(lo, BADGES[b])], "reach", 100)[0][1] == pytest.approx(1 - bust)
    # reach 50: setting a die to 1 always scores
    assert charge_values([(lo, BADGES["transmutation-gold"])], "reach", 50)[0][1] == pytest.approx(1.0)
    # Balatro needs a joker die
    v0, v1, q = charge_values([(lo, BADGES["balatro-gold"])], "avg", 4000)[0]
    assert v1 == pytest.approx(v0) and q == 0.0
    # Doppelganger at reach 100: spent only when the first throw scores exactly 50
    # (a single 5); otherwise 100 is reached anyway and the use is kept
    from itertools import product as _p
    only_50 = sum(1 for o in _p(range(1, 7), repeat=6)
                  if max((score_keep(tuple(sorted(o[i] for i in range(6) if m >> i & 1))) or 0)
                         for m in range(1, 64)) == 50) / 6 ** 6
    assert charge_values([(lo, BADGES["doppelganger-silver"])], "reach", 100)[0][2] == pytest.approx(only_50)


def test_more_rerolls_never_hurt():
    lo = ["odd", "odd", "odd", "pie", "favourable", "ordinary"]
    vals = charge_values([(lo, BADGES[b]) for b in ("fortune-tin", "fortune-silver", "fortune-gold")], "avg", 2000)
    assert vals[0][1] <= vals[1][1] <= vals[2][1]
    assert charge_values([(lo, BADGES["wedding"])], "avg", 2000)[0] == pytest.approx(vals[2])


def test_game_estimate():
    est = game_estimate(1000.0, 500.0, 2, 4000)  # always spent: one use per turn
    assert est["turns"] == 4 and est["game_gain"] == 1000 and est["effective_avg"] == 1250
    assert game_estimate(4000.0, 500.0, 3, 4000)["game_gain"] == 500  # one turn only
    # spent half the time: 2 uses over 4 turns cover 1 + 1 + 0.75 + 0.5 turns
    assert game_estimate(1000.0, 100.0, 2, 4000, q=0.5)["turns_with_use"] == pytest.approx(3.25)
    # rarely spent (Resurrection-like): one use lasts most of the game
    assert game_estimate(400.0, 10.0, 1, 4000, q=0.1)["turns_with_use"] == pytest.approx(sum(0.9 ** k for k in range(10)))


# ---------------------------------------------------------------- search integration
def test_optimize_with_badges():
    inv = {"ordinary": 6, "odd": 2, "devils_head": 2}
    plain = optimize(inv, "avg", 2000, 5)
    emp = optimize(inv, "avg", 2000, 5, badge_id="emperor-gold")
    assert emp["exact"] and emp["badge"]["id"] == "emperor-gold"
    assert emp["results"][0]["goal_value"] > plain["results"][0]["goal_value"]
    assert emp["results"][0]["badge"]["gain_per_turn"] > 0
    bal = optimize(inv, "avg", 2000, 5, badge_id="balatro-gold")
    r = bal["results"][0]
    assert any(d["id"] == "devils_head" for d in r["dice"])  # the badge needs a joker die
    assert r["badge"]["effective_avg"] >= r["avg_points"]
    keys = [x["badge"]["rank_value"] for x in bal["results"]]
    assert keys == sorted(keys, reverse=True)
    with pytest.raises(ValueError):
        optimize(inv, "avg", 2000, 5, badge_id="nope")


def test_badge_effects_rows():
    res = badge_effects(["ordinary"] * 6, "avg", 2000,
                        ["emperor-gold", "fortune-tin", "headstart-gold", "defence-gold"])
    kinds = [r["type"] for r in res["rows"]]
    assert sorted(kinds) == ["charge", "headstart", "none", "passive"] and kinds[-1] == "none"
    hs = next(r for r in res["rows"] if r["type"] == "headstart")
    assert hs["points"] == 400 and hs["effective_avg"] > res["set"]["avg_points"]


def test_headstart_reach_uses_remaining_target():
    inv = {"ordinary": 6, "odd": 3}
    res = optimize(inv, "reach", 2000, 3, badge_id="headstart-gold")
    r = res["results"][0]
    assert res["target"] == 2000 and r["badge"]["remaining"] == 1600
    lo = [d["id"] for d in r["dice"] for _ in range(d["count"])]
    assert r["badge"]["with"] == pytest.approx(evaluate([lo], "reach", 1600)[0]["goal_value"], rel=1e-6)
    assert r["p_reach"] == pytest.approx(evaluate([lo], "reach", 2000)[0]["p_reach"], rel=1e-6)
    assert r["badge"]["with"] > r["badge"]["without"]
    avg = optimize(inv, "avg", 2000, 3, badge_id="headstart-tin")
    plain = optimize(inv, "avg", 2000, 3)
    assert [x["dice"] for x in avg["results"]] == [x["dice"] for x in plain["results"]]


# ---------------------------------------------------------------- mixed dice reference
def _ref_mixed(lo, target, goal, kind, k=0, face=0):
    """Per-slot reference for a set of different dice (numpy over every ordered throw).
    kind: 'reroll' (up to k dice), 'to_joker' (only dice with a joker face) or 'set_face'."""
    lo = sorted(lo)
    T = target // 50
    reach = goal == "reach"
    top = 1.0 if reach else float(T)
    fl = [[(f + 1, p) for f, p in enumerate(DICE[d].probs) if p > 0] for d in lo]
    jok = [DICE[d].joker > 0 for d in lo]
    V = {0: {}, 1: {}}

    def val(ph, t, m):
        return top if t >= T else V[ph][(t, m)]

    @lru_cache(maxsize=None)
    def sc(kept):
        return score_keep(kept) or 0

    def bestkeep(faces, slots, m, t, ph):
        best = -1.0
        for sub in range(1, 1 << len(slots)):
            s = sc(tuple(sorted(faces[i] for i in range(len(slots)) if sub >> i & 1)))
            if s:
                keep = sum(1 << slots[i] for i in range(len(slots)) if sub >> i & 1)
                best = max(best, val(ph, t + s // 50, (m & ~keep) or 63))
        return best

    for ph in (0, 1):
        for t in range(T - 1, -1, -1):
            for m in range(1, 64):
                slots = [s for s in range(6) if m >> s & 1]
                shape = [len(fl[s]) for s in slots]
                prob = np.ones(shape)
                for ax, s in enumerate(slots):
                    sh = [1] * len(slots)
                    sh[ax] = -1
                    prob = prob * np.array([p for _, p in fl[s]]).reshape(sh)
                outs = list(product(*[range(n) for n in shape]))
                faces_of = lambda o: [fl[slots[i]][o[i]][0] for i in range(len(slots))]  # noqa: E731
                opt = None
                if ph == 1 and kind == "reroll":
                    B = np.zeros(shape)
                    for o in outs:
                        B[o] = max(bestkeep(faces_of(o), slots, m, t, 0), 0.0)
                    opt = np.full(shape, -1.0)
                    for r in range(1, k + 1):
                        for S in combinations_with_replacement(range(len(slots)), r):
                            if len(set(S)) != r:
                                continue
                            A = B
                            for ax in S:
                                sh = [1] * len(slots)
                                sh[ax] = -1
                                A = (A * np.array([p for _, p in fl[slots[ax]]]).reshape(sh)).sum(axis=ax, keepdims=True)
                            opt = np.maximum(opt, np.broadcast_to(A, shape))
                cont = 0.0
                for o in outs:
                    f = faces_of(o)
                    b = bestkeep(f, slots, m, t, ph)
                    if ph == 1:
                        if kind == "reroll":
                            b = max(b, opt[o])
                        else:
                            for i in range(len(slots)):
                                if kind == "to_joker" and (not jok[slots[i]] or f[i] == 7):
                                    continue
                                if kind == "set_face" and f[i] == face:
                                    continue
                                f2 = list(f)
                                f2[i] = 7 if kind == "to_joker" else face
                                b = max(b, bestkeep(f2, slots, m, t, 0))
                    if b > 0:
                        cont += prob[o] * b
                bank = 0.0 if reach else float(t)
                V[ph][(t, m)] = bank if (t > 0 and bank >= cont) else cont
    scale = 1.0 if reach else 50.0
    return V[0][(0, 63)] * scale, V[1][(0, 63)] * scale


MIXED = ["pie", "pie", "favourable", "favourable", "balatro", "devils_head"]


@pytest.mark.parametrize("badge_id,kind,k,face,goal,target", [
    ("fortune-silver", "reroll", 2, 0, "avg", 100),
    ("balatro-tin", "to_joker", 0, 0, "reach", 150),
    ("transmutation-tin", "set_face", 0, 3, "avg", 100),
])
def test_charge_matches_reference_mixed_dice(badge_id, kind, k, face, goal, target):
    """Different dice per slot: per-die face counts, strides and the joker gate."""
    lo = MIXED if kind != "to_joker" else ["pie", "favourable", "balatro", "devils_head", "odd", "pie"]
    got = charge_values([(lo, BADGES[badge_id])], goal, target)[0][:2]
    assert got == pytest.approx(_ref_mixed(lo, target, goal, kind, k, face), rel=1e-9, abs=1e-12)


def test_identical_dice_are_merged():
    # ordinary, hugo and molar have the same odds: one class, no duplicate results
    inv = {"ordinary": 2, "hugo": 2, "molar": 2, "odd": 1}
    res = optimize(inv, "avg", 2000, 10)
    sigs = []
    for r in res["results"]:
        counts = {}
        for d in r["dice"]:
            assert d["count"] <= inv[d["id"]]
            key = "plain" if d["id"] != "odd" else "odd"
            counts[key] = counts.get(key, 0) + d["count"]
        assert sum(counts.values()) == 6
        sigs.append(tuple(sorted(counts.items())))
    assert len(sigs) == len(set(sigs)) == 2  # 6 plain, or 5 plain + odd
    assert any("same_odds" in d for r in res["results"] for d in r["dice"])


def test_charge_badge_exact_on_small_inventories():
    inv = {"ordinary": 3, "devils_head": 3, "odd": 3}
    res = optimize(inv, "reach", 1000, 5, badge_id="balatro-tin")
    assert res["exact"] and res["total_sets"] <= 240
    sets = enumerate_sets(inv)
    vals = charge_values([(lo, BADGES["balatro-tin"]) for lo in sets], "reach", 1000)
    assert res["results"][0]["badge"]["with"] == pytest.approx(max(v[1] for v in vals), rel=1e-6)


def test_charge_badge_finds_joker_sets_outside_plain_top():
    # Balatro's badge needs joker dice, which rank low without it
    inv = {"weighted": 2, "favourable": 2, "aranka": 2, "odd": 2, "painted": 2,
           "sad_greaser": 2, "tengri": 2, "devils_head": 2, "balatro": 2}
    res = optimize(inv, "reach", 2000, 3, badge_id="balatro-tin")
    assert not res["exact"]
    best = res["results"][0]
    assert any(DICE[d["id"]].joker for d in best["dice"])
    assert best["badge"]["with"] == pytest.approx(0.9591, abs=5e-5)  # true best, from solving all 889 sets
