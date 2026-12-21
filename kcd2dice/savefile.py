"""Read the dice and dice badges Henry carries from a KCD2 save file (.whs). Read-only.

Container (PC; also documented by github.com/Mizkii/KCD_2_SaveGAme_Editor):
    u32 0xFFFFFFFF | u32 xml_len | xml manifest | chunks... | 64-byte trailer ("0XBP")
    chunk = u32 compressed_size | u32 uncompressed_size | zlib stream
The decompressed payload is CryEngine binary XML. Entities start with the tag
5e 11 <u32 size>; the player entity is named "Dude". Inventory items inside it
are 26-byte records: <16-byte item class GUID, little-endian> <u8 flags 0..3>
00 04 00 00 00 <u32 value>. Each die (or badge) is its own record (value is not a count).
"""
import re
import struct
import uuid
import zlib
from typing import Dict, List, Optional, Tuple

from .badges import BADGES
from .dice import DICE

HEADER_MAGIC = 0xFFFFFFFF
TRAILER_MAGIC = b"0XBP"
MAX_PAYLOAD = 512 * 1024 * 1024  # guard against bogus sizes
ENTITY_TAG = b"\x5e\x11"
RECORD_MARK = b"\x00\x04\x00\x00\x00"


class SaveError(ValueError):
    """The file isn't a readable KCD2 save."""


def decompress(raw: bytes) -> Tuple[str, bytes]:
    """Return (manifest_xml, payload)."""
    if len(raw) < 8 + 48 or struct.unpack_from("<I", raw, 0)[0] != HEADER_MAGIC:
        raise SaveError("This isn't a KCD2 save file (.whs).")
    xml_len = struct.unpack_from("<I", raw, 4)[0]
    if 8 + xml_len > len(raw):
        raise SaveError("The save file header is damaged.")
    manifest = raw[8:8 + xml_len].decode("utf-8", "replace").rstrip("\0\r\n ")

    end = len(raw)
    for size in (64, 48):  # PC trailer has an MD5, PS5 trailer doesn't
        if raw[len(raw) - size:len(raw) - size + 4] == TRAILER_MAGIC:
            end = len(raw) - size
            break
    else:
        raise SaveError("The save file is incomplete (no trailer).")

    out = bytearray()
    pos = 8 + xml_len
    while pos < end:
        if pos + 8 > end:
            raise SaveError("The save file is damaged (truncated chunk).")
        comp, uncomp = struct.unpack_from("<II", raw, pos)
        if pos + 8 + comp > end or len(out) + uncomp > MAX_PAYLOAD:
            raise SaveError("The save file is damaged (bad chunk size).")
        # Never inflate more than the declared size (+1 to detect a lie): a tiny
        # compressed chunk can otherwise expand to gigabytes.
        try:
            d = zlib.decompressobj()
            chunk = d.decompress(raw[pos + 8:pos + 8 + comp], uncomp + 1)
        except zlib.error as e:
            raise SaveError(f"The save file is damaged ({e}).")
        if len(chunk) != uncomp or d.unconsumed_tail or not d.eof:
            raise SaveError("The save file is damaged (chunk size mismatch).")
        out += chunk
        pos += 8 + comp
    return manifest, bytes(out)


def _entity_span(payload: bytes, name_pos: int) -> Optional[Tuple[int, int]]:
    """Span of the entity whose name starts at name_pos: the closest preceding
    entity tag whose size reaches past the name."""
    lo = max(0, name_pos - 512)
    i = payload.rfind(ENTITY_TAG, lo, name_pos)
    while i >= lo and i != -1:
        size = struct.unpack_from("<I", payload, i + 2)[0]
        start, stop = i + 6, i + 6 + size
        if stop > name_pos and stop <= len(payload) and size < 8 * 1024 * 1024:
            return start, stop
        i = payload.rfind(ENTITY_TAG, lo, i)
    return None


def find_players(payload: bytes) -> List[Tuple[int, int]]:
    """Spans of every entity named "Dude" (saves can hold more than one; only
    one of them carries Henry's inventory)."""
    spans = []
    for m in re.finditer(rb"\x00Dude\x00", payload):
        span = _entity_span(payload, m.start() + 1)
        if span:
            spans.append(span)
    if not spans:
        raise SaveError("Couldn't find Henry in this save.")
    return spans


def _guids(items) -> Dict[bytes, str]:
    return {uuid.UUID(x.item_id).bytes_le: x.id for x in items if x.item_id}


DICE_GUIDS = _guids(DICE.values())
BADGE_GUIDS = _guids(BADGES.values())


def dice_in(payload: bytes, start: int, stop: int) -> Dict[str, int]:
    return items_in(payload, start, stop, DICE_GUIDS)


def items_in(payload: bytes, start: int, stop: int, by_guid: Dict[bytes, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for guid, item_id in by_guid.items():
        p = payload.find(guid, start, stop)
        while p != -1:
            if p + 22 <= stop and payload[p + 16] <= 3 and payload[p + 17:p + 22] == RECORD_MARK:
                counts[item_id] = counts.get(item_id, 0) + 1
            p = payload.find(guid, p + 16, stop)
    return counts


def _manifest_info(manifest: str) -> dict:
    def attr(name: str) -> Optional[str]:
        m = re.search(rf'\b{name}="([^"]*)"', manifest)
        return m.group(1) if m else None

    desc = (attr("UIDescription") or "").split("|")
    build = attr("BuildInfo") or ""
    return {
        "save_type": attr("SaveType"),
        "save_id": attr("SaveId"),
        "saved_at": desc[6] if len(desc) > 6 else None,
        "location": (desc[4].replace("location_", "") if len(desc) > 4 else None) or attr("LevelName"),
        "game_version": build.split("-")[0] or None,
    }


def read_save(raw: bytes) -> dict:
    """Dice and badges in Henry's inventory:
    {"dice": {die_id: count}, "total": n, "badges": {badge_id: count}, "info": {...}}."""
    manifest, payload = decompress(raw)
    # Henry's inventory lives in the "Dude" entity that holds items; take the one with most of them.
    found = [(dice_in(payload, a, b), items_in(payload, a, b, BADGE_GUIDS)) for a, b in find_players(payload)]
    counts, badges = max(found, key=lambda cb: (sum(cb[0].values()) + sum(cb[1].values())))
    return {
        "dice": dict(sorted(counts.items())),
        "total": sum(counts.values()),
        "badges": dict(sorted(badges.items())),
        "info": _manifest_info(manifest),
    }

