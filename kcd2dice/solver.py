"""Exact optimal-play solver for one KCD2 dice turn.

State: (which of the 6 dice are still to throw, points this turn in units of 50).
    V(m, t) = max(bank(t), E_roll[ max_keep V(m', t + s) ])   (bust -> 0)
If every die has scored (m' empty) you throw all six again (hot dice).
Every keep scores >= 50, so t only grows: solve t from the target downwards.

Identical dice are interchangeable, so a mask is reduced to a canonical form
(per die type: how many remain), and outcomes whose keep options are identical
are merged before the DP.

Goals:
    "avg"   maximise expected points per turn, counting points only up to the target
    "reach" maximise the chance of reaching the target in a single turn
"""
import threading
from itertools import combinations_with_replacement
from typing import Dict, List, Sequence, Tuple

import numpy as np
from numba import njit, prange

from .dice import DICE
from .scoring import BASE_RULES, N_FACES, Rules, all_keep_scores

UNIT = 50
MAX_KEEP_UNITS = 8000 // UNIT  # six 1s
N_SLOTS = 6
NM = 1 << N_SLOTS  # 64 masks
FULL = NM - 1


FACE_PW = np.array([7 ** f for f in range(N_FACES)], dtype=np.int64)  # face code f -> FACE_PW[f-1]
_TABLES: Dict[Rules, np.ndarray] = {}
_TABLES_LOCK = threading.Lock()
# The parallel kernels must not run on two threads at once: numba's fallback
# "workqueue" threading layer (no OpenMP/TBB) aborts the process if they do.
SOLVER_LOCK = threading.Lock()


def score_table(rules: Rules = BASE_RULES) -> np.ndarray:
    """Points (in units of 50, -1 = not a valid keep) for every multiset of kept dice,
    indexed by sum of FACE_PW[face - 1]."""
    with _TABLES_LOCK:
        table = _TABLES.get(rules)
        if table is None:
            table = np.full(7 ** N_FACES, -1, dtype=np.int16)
            for combo, pts in all_keep_scores(N_SLOTS, rules).items():
                assert pts % UNIT == 0 and pts <= MAX_KEEP_UNITS * UNIT
                table[sum(int(FACE_PW[f - 1]) for f in combo)] = pts // UNIT
            _TABLES[rules] = table
        return table


SCORE_TABLE = score_table()


@njit(cache=True)
def _canon_masks(grp):
    """canon[m]: per die type keep the count of remaining dice, using the lowest slots."""
    canon = np.empty(NM, dtype=np.int64)
    for m in range(NM):
        c = 0
        used = np.zeros(N_SLOTS, dtype=np.int64)  # dice of each group present in m
        for s in range(N_SLOTS):
            if (m >> s) & 1:
                used[grp[s]] += 1
        for s in range(N_SLOTS):
            g = grp[s]
            if used[g] > 0:
                c |= 1 << s
                used[g] -= 1
        canon[m] = c
    return canon


@njit(cache=True)
def _enumerate(faces, probs, nfaces, grp, canon, score_table, pw, fill,
               o_prob, o_start, e_key):
    """Walk every (canonical mask, outcome, keep).

    faces[s, i] / probs[s, i]: the i-th possible face code (1..8) of slot s.
    Outcomes of identical dice are enumerated as multisets (faces non-decreasing
    within a group) and weighted by their number of orderings.
    Entry key = score_units * 64 + canonical next mask (hot dice -> FULL), unique
    and sorted per outcome. With fill=False only an upper bound on entries is counted.
    Returns (n_outcomes, n_entries, mask_first_outcome[NM + 1]).
    """
    n_out = 0
    n_ent = 0
    mask_first = np.zeros(NM + 1, dtype=np.int64)
    slots = np.empty(N_SLOTS, dtype=np.int64)
    ctr = np.empty(N_SLOTS, dtype=np.int64)
    buf = np.empty(NM, dtype=np.int32)
    sidx = np.zeros(NM, dtype=np.int64)
    skeep = np.zeros(NM, dtype=np.int64)
    pwf = np.empty(N_SLOTS, dtype=np.int64)
    fact = np.array([1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0])
    lowbit = np.zeros(NM, dtype=np.int64)
    for sub in range(1, NM):
        i = 0
        while not (sub >> i) & 1:
            i += 1
        lowbit[sub] = i
    for m in range(1, NM):
        mask_first[m] = n_out
        if canon[m] != m:
            continue
        k = 0
        for s in range(N_SLOTS):
            if (m >> s) & 1:
                slots[k] = s
                k += 1
        for i in range(k):
            ctr[i] = 0
        while True:
            for i in range(k):
                pwf[i] = pw[faces[slots[i], ctr[i]] - 1]
            nb = 0
            for sub in range(1, 1 << k):
                i = lowbit[sub]
                rest = sub & (sub - 1)
                idx = sidx[rest] + pwf[i]
                keep = skeep[rest] | (1 << slots[i])
                sidx[sub] = idx
                skeep[sub] = keep
                sc = score_table[idx]
                if sc > 0:
                    nm = m & ~keep
                    nm = FULL if nm == 0 else canon[nm]
                    buf[nb] = sc * NM + nm
                    nb += 1
            if fill:
                # probability x orderings: per group, size! / prod(run of equal faces)!
                p = 1.0
                gsize = 0
                run = 0
                for i in range(k):
                    p *= probs[slots[i], ctr[i]]
                    if i > 0 and grp[slots[i]] == grp[slots[i - 1]]:
                        gsize += 1
                        if ctr[i] == ctr[i - 1]:
                            run += 1
                        else:
                            p /= fact[run]
                            run = 1
                    else:
                        if i > 0:
                            p = p * fact[gsize] / fact[run]
                        gsize = 1
                        run = 1
                p = p * fact[gsize] / fact[run]
                o_prob[n_out] = p
                o_start[n_out] = n_ent
                # insertion sort + unique
                for a in range(1, nb):
                    x = buf[a]
                    b = a - 1
                    while b >= 0 and buf[b] > x:
                        buf[b + 1] = buf[b]
                        b -= 1
                    buf[b + 1] = x
                last = -1
                for a in range(nb):
                    if buf[a] != last:
                        e_key[n_ent] = buf[a]
                        n_ent += 1
                        last = buf[a]
            else:
                n_ent += nb
            n_out += 1
            # next outcome: odometer, faces non-decreasing within a group of identical dice
            j = 0
            while j < k:
                if j + 1 < k and grp[slots[j + 1]] == grp[slots[j]]:
                    limit = ctr[j + 1]
                else:
                    limit = nfaces[slots[j]] - 1
                if ctr[j] < limit:
                    ctr[j] += 1
                    break
                ctr[j] = 0
                j += 1
            if j == k:
                break
    mask_first[NM] = n_out
    if fill:
        o_start[n_out] = n_ent
    return n_out, n_ent, mask_first


@njit(cache=True)
def _same_keys(o1, o2, o_start, e_key):
    n = o_start[o1 + 1] - o_start[o1]
    if n != o_start[o2 + 1] - o_start[o2]:
        return False
    for k in range(n):
        if e_key[o_start[o1] + k] != e_key[o_start[o2] + k]:
            return False
    return True


@njit(cache=True)
def _dedupe(o_prob, o_start, e_key, mask_first):
    """Merge outcomes of the same mask whose keep options are identical
    (e.g. they differ only in dice that cannot score); their probabilities add up.
    Outcomes are grouped by a hash, then compared entry by entry, so a hash
    collision can never merge different outcomes."""
    n_out = o_prob.shape[0]
    h = np.empty(n_out, dtype=np.uint64)
    for o in range(n_out):
        x = np.uint64(1469598103934665603)
        for e in range(o_start[o], o_start[o + 1]):
            x = (x ^ np.uint64(e_key[e] + 1)) * np.uint64(1099511628211)
        x = (x ^ np.uint64(o_start[o + 1] - o_start[o])) * np.uint64(1099511628211)
        h[o] = x
    u_prob = np.empty(n_out)
    u_start = np.empty(n_out + 1, dtype=np.int64)
    u_key = np.empty(o_start[n_out], dtype=np.int32)
    u_first = np.zeros(NM + 1, dtype=np.int64)
    nu = 0
    ne = 0
    for m in range(1, NM):
        u_first[m] = nu
        a = mask_first[m]
        b = mask_first[m + 1]
        if b == a:
            continue
        order = np.argsort(h[a:b]) + a
        n = b - a
        used = np.zeros(n, dtype=np.bool_)
        i = 0
        while i < n:
            j = i + 1
            while j < n and h[order[j]] == h[order[i]]:
                j += 1
            # order[i:j] share a hash; merge only those whose keep lists are really equal
            for x in range(i, j):
                if used[x]:
                    continue
                o = order[x]
                p = o_prob[o]
                for y in range(x + 1, j):
                    if not used[y] and _same_keys(o, order[y], o_start, e_key):
                        p += o_prob[order[y]]
                        used[y] = True
                u_prob[nu] = p
                u_start[nu] = ne
                for e in range(o_start[o], o_start[o + 1]):
                    u_key[ne] = e_key[e]
                    ne += 1
                nu += 1
            i = j
    u_first[NM] = nu
    u_start[nu] = ne
    return u_prob[:nu], u_start[:nu + 1], u_key[:ne], u_first


@njit(cache=True)
def _solve(faces, probs, nfaces, grp, score_table, pw, target_units, goal_reach):
    canon = _canon_masks(grp)
    n_out, n_ent, _ = _enumerate(faces, probs, nfaces, grp, canon, score_table, pw, False,
                                 np.empty(1), np.empty(1, np.int64), np.empty(1, np.int32))
    o_prob = np.empty(n_out)
    o_start = np.empty(n_out + 1, dtype=np.int64)
    e_key = np.empty(n_ent, dtype=np.int32)
    _, _, mask_first = _enumerate(faces, probs, nfaces, grp, canon, score_table, pw, True,
                                  o_prob, o_start, e_key)
    o_prob, o_start, e_key, mask_first = _dedupe(o_prob, o_start, e_key, mask_first)

    T = target_units
    W = T + MAX_KEEP_UNITS
    # flat [t * NM + m] tables
    V = np.empty((W + 1) * NM)  # goal value
    A = np.empty((W + 1) * NM)  # expected banked points (units, capped at T)
    R = np.empty((W + 1) * NM)  # probability of banking >= T
    top = 1.0 if goal_reach else float(T)
    for i in range(T * NM, (W + 1) * NM):
        V[i] = top
        A[i] = T
        R[i] = 1.0

    for t in range(T - 1, -1, -1):
        base = t * NM
        for m in range(1, NM):
            if mask_first[m + 1] == mask_first[m]:
                continue  # not a canonical mask
            cv = 0.0
            ca = 0.0
            cr = 0.0
            for o in range(mask_first[m], mask_first[m + 1]):
                best = -1.0
                bi = 0
                for e in range(o_start[o], o_start[o + 1]):
                    i = base + e_key[e]
                    v = V[i]
                    if v > best:
                        best = v
                        bi = i
                if best >= 0.0:
                    p = o_prob[o]
                    cv += p * best
                    ca += p * A[bi]
                    cr += p * R[bi]
            bank = 0.0 if goal_reach else float(t)
            if t > 0 and bank >= cv:
                V[base + m] = bank
                A[base + m] = t
                R[base + m] = 0.0
            else:
                V[base + m] = cv
                A[base + m] = ca
                R[base + m] = cr

    bust = 0.0
    for o in range(mask_first[FULL], mask_first[FULL + 1]):
        if o_start[o + 1] == o_start[o]:
            bust += o_prob[o]
    return V[FULL], A[FULL] * UNIT, R[FULL], bust


@njit(parallel=True, cache=True, nogil=True)
def _solve_batch(faces, probs, nfaces, grp, score_table, pw, target_units, goal_reach, out):
    for b in prange(faces.shape[0]):
        g, a, r, bust = _solve(faces[b], probs[b], nfaces[b], grp[b], score_table, pw,
                               target_units, goal_reach)
        out[b, 0] = g
        out[b, 1] = a
        out[b, 2] = r
        out[b, 3] = bust


def _slot_arrays(loadout: Sequence[str]):
    """Per-slot face lists for a loadout; identical dice get the same group id."""
    loadout = sorted(loadout)
    faces = np.zeros((N_SLOTS, N_FACES), dtype=np.int64)
    probs = np.zeros((N_SLOTS, N_FACES))
    nfaces = np.zeros(N_SLOTS, dtype=np.int64)
    grp = np.zeros(N_SLOTS, dtype=np.int64)
    for s, die_id in enumerate(loadout):
        p = DICE[die_id].probs
        k = 0
        for f in range(N_FACES):
            if p[f] > 0:
                faces[s, k] = f + 1
                probs[s, k] = p[f]
                k += 1
        nfaces[s] = k
        grp[s] = grp[s - 1] + (die_id != loadout[s - 1]) if s else 0
    return faces, probs, nfaces, grp


def evaluate(loadouts: List[Sequence[str]], goal: str = "avg", target: int = 4000,
             rules: Rules = BASE_RULES) -> List[Dict]:
    """Solve each 6-die loadout (list of die ids). Returns stats per loadout."""
    if goal not in ("avg", "reach"):
        raise ValueError("goal must be 'avg' or 'reach'")
    if not loadouts:
        return []
    target_units = max(1, int(target) // UNIT)
    B = len(loadouts)
    faces = np.zeros((B, N_SLOTS, N_FACES), dtype=np.int64)
    probs = np.zeros((B, N_SLOTS, N_FACES))
    nfaces = np.zeros((B, N_SLOTS), dtype=np.int64)
    grp = np.zeros((B, N_SLOTS), dtype=np.int64)
    for b, lo in enumerate(loadouts):
        if len(lo) != N_SLOTS:
            raise ValueError("a loadout needs exactly 6 dice")
        faces[b], probs[b], nfaces[b], grp[b] = _slot_arrays(lo)
    out = np.zeros((B, 4))
    table = score_table(rules)
    with SOLVER_LOCK:
        _solve_batch(faces, probs, nfaces, grp, table, FACE_PW, target_units, goal == "reach", out)
    res = []
    for b in range(B):
        g, a, r, bust = out[b]
        res.append({
            "goal_value": float(g * UNIT) if goal == "avg" else float(g),
            "avg_points": float(a),
            "p_reach": float(r),
            "p_bust_first": float(bust),
        })
    return res


def all_multisets(ids: Sequence[str], k: int = N_SLOTS):
    return combinations_with_replacement(sorted(ids), k)
