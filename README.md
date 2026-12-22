# KCD2 Best Dice

Finds the best six-dice set for the Kingdom Come: Deliverance II dice game, built from the dice you own and scored with exact optimal play.

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --port 8000
# open http://localhost:8000
```

The first start compiles the solver, which takes about 10 s. The compiled code is cached afterwards.

Tests: `.venv/bin/python -m pytest -q`

## How it works

- **Data:** `data/dice.json` holds face weights for all 43 dice, read from the KCD2 **1.5.6** game files (the version that added Balatro's die), as published at [kcd2db.com/dice](https://kcd2db.com/dice/).
- **Solver** (`kcd2dice/solver.py`, numba): an exact dynamic program over (dice still to throw, points this turn). It covers every possible throw, every way to keep scoring dice, and the bank-or-throw decision, including hot dice (throw all six again after all six scored). Identical dice are merged, and throws that leave the same choices are combined. One set takes about 1–30 ms.
- **Goals:**
  - *Highest average per turn:* expected points banked, counting points only up to the target.
  - *Best chance to reach the target:* probability of banking the target in one turn.
- **Search** (`kcd2dice/optimize.py`): dice with identical odds (e.g. Ordinary, Hugo's and the tooth dice) are treated as one type, and results list the interchangeable ones. If your dice allow at most 8,000 different sets, every one is solved (exact ranking). Otherwise:
  - each die type is screened,
  - every set built from the most promising types is solved,
  - a local search tries one-die swaps across your whole inventory (labelled "best found").

  With all 43 dice at 6 copies each (12.3M sets), this takes about 5–15 s.

## Importing your dice and badges from a save

**Import my dice & badges from a save…** reads a PC `.whs` save, found in `%USERPROFILE%\Saved Games\kingdomcome2\saves\playline0`. It ticks the dice Henry carries, sets the quantities, and lists his badges first in the badge picker. The file is only read, never changed (`kcd2dice/savefile.py`).

- **Unpacking:** a save is length-prefixed zlib chunks between an XML manifest and a `0XBP` trailer.
- **Finding Henry:** the decompressed data is CryEngine binary XML. Henry is the entity named `Dude`, with size-prefixed bounds, so other people's inventories aren't counted.
- **Finding dice and badges:** each die or badge in his inventory is a 26-byte item record that starts with its item ID, stored as a little-endian GUID. The IDs are in `data/dice.json` and `data/badges.json`.
- **Not read:** the stash and the horse's saddlebags.

The format was worked out from [Mizkii's KCD2 save editor](https://github.com/Mizkii/KCD_2_SaveGAme_Editor) and checked against real 1.5.6 saves. A game patch could change it.

## Rules modelled

- Single 1 = 100, single 5 = 50.
- 1–5 = 500, 2–6 = 750, 1–6 = 1500.
- Three of a kind = face × 100 (three 1s = 1000), doubled for every extra die.
- Every kept die must score. An empty throw loses the turn.
- **Jokers:** the devil's head on the Devil's head and Tengri's dice, and Jimbo's face on Balatro's die. The game's item table (`Libs/Tables/item/item.xml`) defines all three the same way, as side value 6. A joker joins any combination or straight that has at least one real die, and scores nothing alone.

## Badges

Pick the badge you'll play with (one per game, as in the game). Each result row can also compare every badge you own, or every badge if you haven't imported a save, for that set. The data is in `data/badges.json`, taken from the 1.5.6 item tables and English text. The code is in `kcd2dice/badges.py`.

- **Always-on (exact):** these change scoring for the whole search.
  - Formations: the Cut 3+5 = 200, the Gallows 4+5+6 = 400, the Eye 1+3+5 = 500.
  - Emperor: three 1s ×3. Tyche: three 6s ×2.
  - The formation points aren't in any data or text file. They come from the compiled defaults of the game settings `wh_pl_DicePlumbFormationsScore` (200), `wh_pl_DiceSilverFormationsScore` (400) and `wh_pl_DiceGoldFormationsScore` (500) in `WHGame.dll`. No config file in the game overrides them.
- **Limited-use (estimate):** Resurrection, Doppelganger, Warlord, Fortune, Wedding, Swap-out, Transmutation and Balatro's.
  - The turn is solved exactly with one use available and without it. The difference is what *having a use available* is worth in a turn. The same solution gives the chance that the turn actually spends the use.
  - The game estimate multiplies that by the expected number of turns that still have a use, out of target ÷ average per turn. An unspent use carries over, so a rarely spent badge like Resurrection covers many turns.
  - It is an estimate, not exact: the game length is approximated, and within a turn a use is spent whenever that helps the turn, without weighing saving it for a later one.
  - Search: with at most 240 sets, every set is solved with the badge (exact). Otherwise the search runs without the badge, then the best sets (plus, for Balatro's badge, the best sets with a joker die) and two rounds of one-die swaps are solved with it. That result is labelled "best found".
- **Headstart (exact amount):** you start with 5% (tin), 10% (silver) or 20% (gold) of the target. In a 4,000 game that's 200, 400 or 800.
  - These values come from `WHGame.dll`. A per-subtype badge value table (built at `0x2E88590` in 1.5.6) stores {0.05, 0.1, 0.2} under subtype 0 (Headstart).
  - At the start of the game the code adds `(int)(target × fraction)` to your score.
  - The same table holds values that are already known from the game's text: Warlord {1.25, 1.5, 2}, Emperor ×3, Tyche ×2, the uses per tier {1, 2, 3}, and the Transmutation faces 3/5/1. That confirms it's the right table.
  - For the reach goal, the turn only has to make the rest of the target. For the average goal, the head start is added over a game; it doesn't change which dice are best.
- **Not modelled:**
  - Might and Bird King's: the texts don't say which die is added or whether it stays for the turn.
  - Defence: it only cancels the opponent's badge.
- **Readings of the badge texts:**
  - A joker can stand in for any value of a formation ("the joker can substitute any value in any dice combination").
  - A formation can appear more than once in one keep.
  - Four or more 1s (Emperor) or 6s (Tyche) score the better of the plain N-of-a-kind and the multiplied triple plus the rest.
  - Resurrection rethrows the same dice and keeps the turn's points.
  - Doppelganger counts one keep twice.
  - Warlord multiplies the banked points.
  - Rerolls happen once after a throw, then you keep from the new throw. Gold Swap-out rerolls two dice that show the same value.
  - Balatro's badge only works on dice with a joker face, as its item text says.
- **Checks:** `tests/test_badges.py` compares every limited-use action with an independent multiset reference solver, exactly.

## Security

The app is meant to run locally. API writes from other websites are refused (the `Origin` header must match), save uploads must be `application/octet-stream`, save decompression never inflates past the size the file declares, and at most 3 searches can be queued at once.

To host it publicly, set `KCD2_POSTS_PER_MINUTE` (for example 30) to cap API POSTs per visitor, and run uvicorn with `--proxy-headers` behind the reverse proxy so the limit counts real visitors. The page uses relative URLs, so it can be served under a path such as `/dice/` by a proxy that strips the prefix.

Solved sets are cached in memory and in SQLite (`kcd2dice/diskcache.py`), so results survive restarts and repeat searches are near-instant. The file is `.cache/results.sqlite` unless `KCD2_CACHE_DB` names another path (`off` disables it). It holds up to `KCD2_CACHE_MAX_ROWS` results (default 1,000,000, about 150 MB) and drops the least recently used past that. It is cleared automatically when the dice data, badge data or scoring code changes.

On a shared server, set `KCD2_NICE` (1-19, for example 10) to run searches at low CPU priority, so other services on the machine are served first and searches still use idle CPU at full speed.

## Known limits

- Dice have no properties beyond their face weights. The item tables, quest scripts and UI text in the 1.5.6 game files show nothing else. Descriptions like the Lu/Ci/Fer "sisters", St. Stephen's "blessing", the tooth dice and Painter's dice (quest items) are flavour text.
- Whether a lone joker scores isn't stated in the game files. It's modelled as scoring nothing.
- It optimises one turn and doesn't consider the opponent's score. Limited-use badges are a per-game estimate built from the one-turn solution (see Badges).
