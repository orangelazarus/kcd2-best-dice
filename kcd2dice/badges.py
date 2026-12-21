"""Dice badges (KCD2 1.5.6) and their effect on a turn.

You play a game with one badge. Three groups:

* passive: change scoring for every throw (formations, Emperor, Tyche). They are
  exact inside the normal solver: see scoring.Rules.
* charge: limited uses per game (Resurrection, Doppelganger, Warlord, Fortune,
  Wedding, Swap-out, Transmutation, Balatro). The turn is solved exactly with one
  use available ("V1") and without ("V0"); a use is worth V1 - V0 in an average
  turn. The game estimate multiplies that by the number of uses, at most one per
  expected turn, since the one-turn model spends at most one use per turn.
* headstart: start the game with a share of the target (tin 5%, silver 10%,
  gold 20%; WHGame.dll). For "reach" the turn must make the rest of the target;
  for "avg" it is a flat bonus over the game.
* none: Might (rules for the 7th die are not stated), Defence (only cancels the
  opponent's badge).

Interpretation of the badge texts, where they leave room:
* Resurrection: after a throw that scores nothing, throw the same dice again,
  keeping the points of the turn so far.
* Doppelganger: after keeping dice, their points count twice.
* Warlord: the points banked at the end of the turn are multiplied.
* Fortune / Wedding / silver Swap-out: after a throw, reroll up to N chosen dice
  once, then keep from the new throw. Gold Swap-out: reroll two dice that show the
  same value.
* Transmutation: after a throw, set one die to the badge's value.
* Balatro: after a throw, turn one die that has a joker face into the joker (the
  item text limits it to dice with a joker or devil's head).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import math

import numpy as np
from numba import njit, prange

from .dice import DICE
from .scoring import BASE_RULES, DEVIL, N_FACES, Rules
from .solver import FACE_PW, FULL, MAX_KEEP_UNITS, N_SLOTS, NM, SOLVER_LOCK, UNIT, _slot_arrays, score_table

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "badges.json"

ACTIONS = {"resurrect": 1, "double_throw": 2, "multiply_turn": 3, "reroll": 4,
           "reroll_pair": 5, "set_face": 6, "to_joker": 7}


@dataclass(frozen=True)
class Badge:
    id: str
    name: str
    tier: str
    kind: str
    text: str
    item_id: str
    model: dict = field(hash=False, compare=False)

    @property
    def type(self) -> str:
        return self.model["type"]

    @property
    def uses(self) -> Optional[int]:
        return self.model.get("uses")

    @property
    def rules(self) -> Rules:
        if self.type != "passive":
            return BASE_RULES
        f = self.model.get("formation")
        if f:
            return Rules(formations=((tuple(f["faces"]), int(f["points"])),))
        k = self.model["kind_mult"]
        return Rules(kind_mult=((int(k["face"]), int(k["mult"])),))

    def effect(self) -> str:
        m = self.model
        if self.type == "passive":
            if "formation" in m:
                f = m["formation"]
                return f"{'+'.join(map(str, f['faces']))} scores {f['points']} ({f['name']})"
            k = m["kind_mult"]
            face = k["face"]
            return f"{face}+{face}+{face} scores ×{k['mult']} ({k['mult'] * (1000 if face == 1 else face * 100):,})"
        if self.type == "none":
            return m["why"]
        if self.type == "headstart":
            return f"Start the game with {m['fraction'] * 100:g}% of the target (200 / 400 / 800 in a 4,000 game)".replace(
                "(200 / 400 / 800 in a 4,000 game)", f"({headstart_points(4000, m['fraction']):,} in a 4,000 game)")
        a = m["action"]
        uses = m["uses"]
        per = f"{uses} use{'s' if uses > 1 else ''} per game"
        if a == "resurrect":
            what = "Throw again after a bust"
        elif a == "double_throw":
            what = "Count the points of one keep twice"
        elif a == "multiply_turn":
            what = f"Bank ×{m['mult']:g}"
        elif a == "reroll":
            what = ("Reroll a die of your choice" if m["max_dice"] == 1
                    else f"Reroll up to {m['max_dice']} dice")
        elif a == "reroll_pair":
            what = "Reroll two dice showing the same value"
        elif a == "set_face":
            what = f"Set one die to {m['face']}"
        else:
            what = "Turn a joker-capable die into the joker"
        return f"{what} · {per}"

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "tier": self.tier, "kind": self.kind,
                "text": self.text, "type": self.type, "uses": self.uses, "effect": self.effect(),
                "source": self.model.get("source")}


def load_badges(path: Path = DATA_PATH) -> Dict[str, Badge]:
    raw = json.loads(path.read_text())
    return {b["id"]: Badge(id=b["id"], name=b["name"], tier=b["tier"], kind=b["kind"], text=b["text"],
                           item_id=b["item_id"], model=b["model"]) for b in raw["badges"]}


BADGES: Dict[str, Badge] = load_badges()
BADGE_LIST: List[Badge] = list(BADGES.values())  # file order: by kind, then tier


# ---------------------------------------------------------------- one-use turn DP
@njit(cache=True)
def _best_keep(fc, slots, k, m, t, table, score_tab, pw, mult, idx, kmask, bi):
    """Best table value over the valid keeps of one throw (face codes fc[0..k-1] on
    the given slots of mask m), with keep points multiplied by mult. -1 if it busts.
    idx and kmask are scratch arrays of length >= 64 with idx[0] = kmask[0] = 0.
    bi[0] receives the table index of the best keep."""
    best = -1.0
    for sub in range(1, 1 << k):
        i = 0
        while not (sub >> i) & 1:
            i += 1
        rest = sub & (sub - 1)
        idx[sub] = idx[rest] + pw[fc[i] - 1]
        kmask[sub] = kmask[rest] | (1 << slots[i])
        sc = score_tab[idx[sub]]
        if sc > 0:
            nm = m & ~kmask[sub]
            if nm == 0:
                nm = FULL
            i2 = (t + mult * sc) * NM + nm
            v = table[i2]
            if v > best:
                best = v
                bi[0] = i2
    return best


@njit(cache=True)
def _avg_axis(src, dst, n, stride, nf, pr):
    """dst = src averaged over one die (digit with the given stride and radix nf)."""
    for o in range(n):
        d = (o // stride) % nf
        base = o - d * stride
        acc = 0.0
        for f in range(nf):
            acc += pr[f] * src[base + f * stride]
        dst[o] = acc


@njit(cache=True)
def _charge_solve(faces, probs, nfaces, joker_ok, score_tab, pw, T, goal_reach,
                  action, param_i, param_f):
    """Value of a turn from six fresh dice, without (v0) and with (v1) one badge use
    available, and the probability (q) that the turn actually spends it.
    Values are in units of 50 for the 'avg' goal, probabilities for 'reach'."""
    W = T + 2 * MAX_KEEP_UNITS
    top = 1.0 if goal_reach else float(T)
    V0 = np.empty((W + 1) * NM)
    V1 = np.empty((W + 1) * NM)
    C0 = np.zeros(T * NM)  # value of throwing (no banking) from (t, m)
    U1 = np.zeros((W + 1) * NM)  # chance the use gets spent from (t, m), following V1's choices
    for i in range(T * NM, (W + 1) * NM):
        V0[i] = top
        V1[i] = top
    nmax = 1
    for s in range(N_SLOTS):
        nmax *= nfaces[s]
    B = np.empty(nmax)
    M1 = np.empty(nmax)
    M2 = np.empty(nmax)
    M3 = np.empty(nmax)
    OPT = np.empty(nmax)
    slots = np.empty(N_SLOTS, dtype=np.int64)
    ctr = np.empty(N_SLOTS, dtype=np.int64)
    fc = np.empty(N_SLOTS, dtype=np.int64)
    fc2 = np.empty(N_SLOTS, dtype=np.int64)
    stride = np.empty(N_SLOTS, dtype=np.int64)
    idx = np.zeros(NM, dtype=np.int64)
    kmask = np.zeros(NM, dtype=np.int64)
    bi = np.zeros(1, dtype=np.int64)

    for phase in range(2):
        for t in range(T - 1, -1, -1):
            for m in range(1, NM):
                k = 0
                n = 1
                for s in range(N_SLOTS):
                    if (m >> s) & 1:
                        slots[k] = s
                        stride[k] = n
                        n *= nfaces[s]
                        k += 1
                reroll = phase == 1 and (action == 4 or action == 5)
                if reroll:
                    # B[o]: best value after a throw once the use is spent
                    for i in range(k):
                        ctr[i] = 0
                    for o in range(n):
                        for i in range(k):
                            fc[i] = faces[slots[i], ctr[i]]
                        b = _best_keep(fc, slots, k, m, t, V0, score_tab, pw, 1, idx, kmask, bi)
                        B[o] = b if b > 0.0 else 0.0
                        j = 0
                        while j < k:
                            ctr[j] += 1
                            if ctr[j] < nfaces[slots[j]]:
                                break
                            ctr[j] = 0
                            j += 1
                    for o in range(n):
                        OPT[o] = -1.0
                    if action == 4:  # reroll any 1..param_i dice
                        for a in range(k):
                            _avg_axis(B, M1, n, stride[a], nfaces[slots[a]], probs[slots[a]])
                            for o in range(n):
                                if M1[o] > OPT[o]:
                                    OPT[o] = M1[o]
                            if param_i < 2:
                                continue
                            for b2 in range(a + 1, k):
                                _avg_axis(M1, M2, n, stride[b2], nfaces[slots[b2]], probs[slots[b2]])
                                for o in range(n):
                                    if M2[o] > OPT[o]:
                                        OPT[o] = M2[o]
                                if param_i < 3:
                                    continue
                                for c in range(b2 + 1, k):
                                    _avg_axis(M2, M3, n, stride[c], nfaces[slots[c]], probs[slots[c]])
                                    for o in range(n):
                                        if M3[o] > OPT[o]:
                                            OPT[o] = M3[o]
                    else:  # reroll two dice that show the same value
                        for a in range(k):
                            _avg_axis(B, M1, n, stride[a], nfaces[slots[a]], probs[slots[a]])
                            for b2 in range(a + 1, k):
                                _avg_axis(M1, M2, n, stride[b2], nfaces[slots[b2]], probs[slots[b2]])
                                sa = slots[a]
                                sb = slots[b2]
                                for o in range(n):
                                    da = (o // stride[a]) % nfaces[sa]
                                    db = (o // stride[b2]) % nfaces[sb]
                                    if faces[sa, da] == faces[sb, db] and M2[o] > OPT[o]:
                                        OPT[o] = M2[o]

                cont = 0.0
                cont_u = 0.0
                for i in range(k):
                    ctr[i] = 0
                for o in range(n):
                    p = 1.0
                    for i in range(k):
                        fc[i] = faces[slots[i], ctr[i]]
                        p *= probs[slots[i], ctr[i]]
                    if phase == 0:
                        b = _best_keep(fc, slots, k, m, t, V0, score_tab, pw, 1, idx, kmask, bi)
                        if b > 0.0:
                            cont += p * b
                    else:
                        b = _best_keep(fc, slots, k, m, t, V1, score_tab, pw, 1, idx, kmask, bi)  # keep the use
                        u = U1[bi[0]] if b >= 0.0 else 0.0
                        if action == 1:
                            if b < 0.0:
                                b = C0[t * NM + m]
                                u = 1.0
                        elif action == 2:
                            b2 = _best_keep(fc, slots, k, m, t, V0, score_tab, pw, 2, idx, kmask, bi)
                            if b2 > b:
                                b = b2
                                u = 1.0
                        elif reroll:
                            if OPT[o] > b:
                                b = OPT[o]
                                u = 1.0
                        elif action == 6 or action == 7:
                            for i in range(k):
                                if action == 6 and fc[i] == param_i:
                                    continue
                                if action == 7 and (not joker_ok[slots[i]] or fc[i] == 7):
                                    continue
                                for q in range(k):
                                    fc2[q] = fc[q]
                                fc2[i] = param_i if action == 6 else 7
                                b2 = _best_keep(fc2, slots, k, m, t, V0, score_tab, pw, 1, idx, kmask, bi)
                                if b2 > b:
                                    b = b2
                                    u = 1.0
                        if b > 0.0:
                            cont += p * b
                        cont_u += p * u
                    j = 0
                    while j < k:
                        ctr[j] += 1
                        if ctr[j] < nfaces[slots[j]]:
                            break
                        ctr[j] = 0
                        j += 1
                if goal_reach:
                    bank = 0.0
                    if phase == 1 and action == 3 and t * param_f >= T:
                        bank = 1.0
                else:
                    bank = float(t)
                    if phase == 1 and action == 3:
                        bank = min(t * param_f, float(T))
                if phase == 0:
                    C0[t * NM + m] = cont
                    V0[t * NM + m] = bank if (t > 0 and bank >= cont) else cont
                else:
                    if t > 0 and bank >= cont:
                        V1[t * NM + m] = bank
                        U1[t * NM + m] = 1.0 if action == 3 else 0.0  # Warlord is spent on banking
                    else:
                        V1[t * NM + m] = cont
                        U1[t * NM + m] = cont_u
    return V0[FULL], V1[FULL], U1[FULL]


@njit(parallel=True, cache=True, nogil=True)
def _charge_batch(faces, probs, nfaces, joker_ok, score_tab, pw, T, goal_reach,
                  action, param_i, param_f, out):
    for b in prange(faces.shape[0]):
        v0, v1, q = _charge_solve(faces[b], probs[b], nfaces[b], joker_ok[b], score_tab, pw, T,
                                  goal_reach, action[b], param_i[b], param_f[b])
        out[b, 0] = v0
        out[b, 1] = v1
        out[b, 2] = q


def charge_values(jobs: Sequence[tuple], goal: str, target: int) -> List[tuple]:
    """jobs: (loadout, badge) pairs with charge badges. Returns (v0, v1, q) per job:
    the turn's value without and with one use available (per-turn points for
    'avg', probabilities for 'reach'), and the chance q that the turn spends it."""
    if not jobs:
        return []
    T = max(1, int(target) // UNIT)
    nb = len(jobs)
    faces = np.zeros((nb, N_SLOTS, N_FACES), dtype=np.int64)
    probs = np.zeros((nb, N_SLOTS, N_FACES))
    nfaces = np.zeros((nb, N_SLOTS), dtype=np.int64)
    joker_ok = np.zeros((nb, N_SLOTS), dtype=np.bool_)
    action = np.zeros(nb, dtype=np.int64)
    param_i = np.zeros(nb, dtype=np.int64)
    param_f = np.ones(nb)
    for j, (lo, badge) in enumerate(jobs):
        if badge.type != "charge":
            raise ValueError(f"{badge.name} has no limited-use effect to solve")
        lo = sorted(lo)
        faces[j], probs[j], nfaces[j], _ = _slot_arrays(lo)
        joker_ok[j] = [DICE[d].joker > 0 for d in lo]
        m = badge.model
        action[j] = ACTIONS[m["action"]]
        param_i[j] = m.get("max_dice") or m.get("face") or 0
        param_f[j] = m.get("mult", 1.0)
    out = np.zeros((nb, 3))
    table = score_table(BASE_RULES)
    with SOLVER_LOCK:
        _charge_batch(faces, probs, nfaces, joker_ok, table, FACE_PW, T,
                      goal == "reach", action, param_i, param_f, out)
    scale = UNIT if goal == "avg" else 1.0
    return [(float(a) * scale, float(b) * scale, float(q)) for a, b, q in out]


def headstart_points(target: int, fraction: float) -> int:
    """Points the game adds at the start: (int)(float(target) * fraction), in float32 like the game."""
    return int(np.float32(target) * np.float32(fraction))


def remaining_target(target: int, fraction: float) -> int:
    """Points still needed after the head start, rounded up to the 50-point grid
    (scores only move in steps of 50, so this is exact)."""
    rest = target - headstart_points(target, fraction)
    return max(UNIT, int(math.ceil(rest / UNIT)) * UNIT)


def turns_with_use(turns: float, uses: int, q: float) -> float:
    """Expected number of turns, out of `turns` (may be fractional), that start with
    at least one of `uses` left, if each such turn spends one with probability q."""
    if turns <= 0:
        return 0.0
    q = min(max(q, 0.0), 1.0)
    full = int(math.floor(turns))
    total = 0.0
    dist = [1.0] + [0.0] * uses  # dist[j] = P(j uses spent so far), j == uses absorbs
    for k in range(full + 1):
        avail = sum(dist[:uses])
        total += avail * (1.0 if k < full else turns - full)
        nxt = [0.0] * (uses + 1)
        for j in range(uses):
            nxt[j] += dist[j] * (1 - q)
            nxt[j + 1] += dist[j] * q
        nxt[uses] += dist[uses]
        dist = nxt
    return total


def game_estimate(avg_turn: float, per_turn: float, uses: int, target: int, q: float = 1.0) -> dict:
    """Points a badge adds over a game to `target` (avg goal only).

    per_turn: what having a use available is worth in one turn (V1 - V0).
    q: chance a turn spends the use; an unspent use carries over to the next turn.
    turns: target / average per turn, an approximation of the game's length.
    The turn model spends a use whenever that helps the current turn; it doesn't
    weigh saving it for a later turn."""
    turns = target / avg_turn if avg_turn > 0 else float("inf")
    if turns == float("inf"):
        return {"turns": turns, "turns_with_use": 0.0, "game_gain": 0.0, "effective_avg": avg_turn}
    covered = turns_with_use(turns, uses, q)
    gain = covered * per_turn
    return {"turns": turns, "turns_with_use": covered, "game_gain": gain,
            "effective_avg": avg_turn + gain / turns}
