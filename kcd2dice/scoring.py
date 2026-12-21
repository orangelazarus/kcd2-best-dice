"""KCD2 dice scoring rules.

Faces are encoded as ints:
    1..6  ordinary pips
    7     joker: the devil's head (Devil's head die, Tengri's die) or Jimbo's face
          (Balatro's die). The game files define all three the same way (side value 6).
          It joins any combination (N-of-a-kind or straight) but scores nothing alone.

Rules (game help screen, KCD2 1.5.6):
    single 1 = 100, single 5 = 50
    1-2-3-4-5 = 500, 2-3-4-5-6 = 750, 1-2-3-4-5-6 = 1500
    three of a kind = face * 100 (three 1s = 1000); each extra die doubles it
    every kept die must be part of a scoring combination; pairs score nothing

Badges that change scoring for the whole game (see Rules):
    formations   Cut 3+5 = 200, Gallows 4+5+6 = 400, Eye 1+3+5 = 500 (repeatable)
    kind_mult    Emperor: three 1s x3; Tyche: three 6s x2
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from typing import Dict, Iterable, List, Optional, Tuple

DEVIL = 7
N_FACES = 7  # face codes 1..7

STRAIGHTS: List[Tuple[Tuple[int, ...], int]] = [
    ((), 0),  # no straight
    ((1, 2, 3, 4, 5, 6), 1500),
    ((2, 3, 4, 5, 6), 750),
    ((1, 2, 3, 4, 5), 500),
]


@dataclass(frozen=True)
class Rules:
    """Scoring changes from a passive badge.

    formations: ((faces, points), ...): each formation uses one die of each face;
        a keep may contain it more than once, and a joker can stand in for a face
        (the game: "the joker can substitute any value in any dice combination").
    kind_mult: ((face, mult), ...): three of a kind of that face scores mult x.
        Four or more of the face score the larger of the plain N-of-a-kind and the
        multiplied triple plus the rest (single 1s, or a second multiplied triple).
    """
    formations: Tuple[Tuple[Tuple[int, ...], int], ...] = ()
    kind_mult: Tuple[Tuple[int, int], ...] = ()

    @property
    def key(self) -> str:
        parts = ["F" + "".join(map(str, f)) + f"={p}" for f, p in self.formations]
        parts += [f"K{f}x{m}" for f, m in self.kind_mult]
        return ",".join(parts) or "base"


BASE_RULES = Rules()


def _kind_score(value: int, n: int) -> int:
    base = 1000 if value == 1 else value * 100
    return base * (1 << (n - 3))


def _single(v: int, n: int) -> Optional[int]:
    if n == 0:
        return 0
    if v == 1:
        return 100 * n
    if v == 5:
        return 50 * n
    return None


def _plain_score(counts: List[int], kind_mult: Dict[int, int]) -> Optional[int]:
    """Score pip counts (index 1..6) as N-of-a-kind plus single 1s and 5s."""
    total = 0
    for v in range(1, 7):
        n = counts[v]
        if n == 0:
            continue
        if n >= 3:
            best = _kind_score(v, n)
            mult = kind_mult.get(v)
            if mult:
                triple = _kind_score(v, 3) * mult
                rest = triple if n == 6 else _single(v, n - 3)
                if rest is not None:
                    best = max(best, triple + rest)
            total += best
        else:
            s = _single(v, n)
            if s is None:
                return None
            total += s
    return total


def _takes(rem: List[int], d: int, faces: Tuple[int, ...]):
    """Every way to use one die of each face: jokers stand in for some faces (any,
    not just missing ones), real dice for the rest, at least one real die.
    Yields (remaining counts, jokers left)."""
    n = len(faces)
    for sub in range(1 << n):
        jok = bin(sub).count("1")
        if jok > d or jok == n:
            continue
        r = list(rem)
        ok = True
        for i, v in enumerate(faces):
            if not (sub >> i) & 1:
                if r[v] == 0:
                    ok = False
                    break
                r[v] -= 1
        if ok:
            yield r, d - jok


def _assign_devils(rem: List[int], d: int, kind_mult: Dict[int, int]) -> Optional[int]:
    """Best plain score after each leftover joker joins an N-of-a-kind (3+) of real dice."""
    best: Optional[int] = None
    for assign in combinations_with_replacement(range(1, 7), d):
        c = list(rem)
        boosted = set()
        ok = True
        for v in assign:
            if rem[v] == 0:  # needs a real die of that value to join
                ok = False
                break
            c[v] += 1
            boosted.add(v)
        if not ok or any(c[v] < 3 for v in boosted):
            continue
        s = _plain_score(c, kind_mult)
        if s is not None and (best is None or s > best):
            best = s
    return best


def _best_with_devils(counts: Tuple[int, ...], devils: int, rules: Rules = BASE_RULES) -> Optional[int]:
    """Best score using every die; devils must each join a combination
    (straight, formation or N-of-a-kind of 3+) that contains at least one non-devil die."""
    kind_mult = dict(rules.kind_mult)
    forms = rules.formations
    best: Optional[int] = None

    def rec(i: int, rem: List[int], d: int, acc: int):
        nonlocal best
        if i < len(forms):
            rec(i + 1, rem, d, acc)  # no (more) of this formation
            faces, pts = forms[i]
            for r, d2 in _takes(rem, d, faces):
                rec(i, r, d2, acc + pts)  # one more of the same formation
            return
        s = _assign_devils(rem, d, kind_mult)
        if s is not None and (best is None or acc + s > best):
            best = acc + s

    for straight, s_score in STRAIGHTS:
        if not straight:
            rec(0, list(counts), devils, 0)
            continue
        for rem, d in _takes(list(counts), devils, straight):
            rec(0, rem, d, s_score)
    return best


@lru_cache(maxsize=None)
def _score_counts(counts: Tuple[int, ...], devils: int, rules: Rules = BASE_RULES) -> Optional[int]:
    return _best_with_devils(counts, devils, rules)


def score_keep(faces: Iterable[int], rules: Rules = BASE_RULES) -> Optional[int]:
    """Points for setting aside exactly these dice, or None if not every die scores."""
    counts = [0] * 7
    devils = n = 0
    for f in faces:
        n += 1
        if 1 <= f <= 6:
            counts[f] += 1
        elif f == DEVIL:
            devils += 1
        else:
            raise ValueError(f"bad face {f}")
    if n == 0:
        return None
    return _score_counts(tuple(counts), devils, rules)


def all_keep_scores(max_dice: int = 6, rules: Rules = BASE_RULES) -> Dict[Tuple[int, ...], int]:
    """Every valid multiset of up to max_dice faces (sorted tuple) -> points."""
    out: Dict[Tuple[int, ...], int] = {}
    for n in range(1, max_dice + 1):
        for combo in combinations_with_replacement(range(1, N_FACES + 1), n):
            s = score_keep(combo, rules)
            if s is not None:
                out[combo] = s
    return out
