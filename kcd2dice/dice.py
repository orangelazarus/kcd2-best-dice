"""Dice catalogue (face weights from the KCD2 1.5.6 game files)."""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .scoring import DEVIL, N_FACES

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "dice.json"


@dataclass(frozen=True)
class Die:
    id: str
    name: str
    weights: tuple  # pips 1..6
    joker: int
    joker_kind: Optional[str]
    note: Optional[str]
    item_id: Optional[str] = None  # game item GUID, used to read saves

    @property
    def probs(self) -> np.ndarray:
        """Probability per face code 1..7 (7 = joker), as an array indexed 0..6."""
        w = np.zeros(N_FACES)
        w[:6] = self.weights
        if self.joker:
            w[DEVIL - 1] = self.joker  # every joker die follows the same rule
        return w / w.sum()

    def to_json(self) -> dict:
        p = self.probs
        return {
            "id": self.id,
            "name": self.name,
            "weights": list(self.weights),
            "joker": self.joker,
            "joker_kind": self.joker_kind,
            "probs": [round(float(x), 4) for x in p[:6]],
            "joker_prob": round(float(p[DEVIL - 1]), 4),
            "note": self.note,
        }


def load_dice(path: Path = DATA_PATH) -> Dict[str, Die]:
    raw = json.loads(path.read_text())
    out: Dict[str, Die] = {}
    for d in raw["dice"]:
        out[d["id"]] = Die(
            id=d["id"],
            name=d["name"],
            weights=tuple(d["weights"]),
            joker=d.get("joker", 0),
            joker_kind=d.get("joker_kind"),
            note=d.get("note"),
            item_id=d.get("item_id"),
        )
    return out


def catalogue_meta(path: Path = DATA_PATH) -> dict:
    raw = json.loads(path.read_text())
    return {"game_version": raw["game_version"], "source": raw["source"]}


DICE: Dict[str, Die] = load_dice()
DICE_LIST: List[Die] = sorted(DICE.values(), key=lambda d: d.name.lower())
