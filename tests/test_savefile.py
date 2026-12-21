"""Save import: synthetic .whs files built to the documented layout.

Set KCD2_SAVE=/path/to/save.whs to also smoke-test a real save.
"""
import os
import struct
import uuid
import zlib

import pytest

from kcd2dice.badges import BADGES
from kcd2dice.dice import DICE
from kcd2dice.savefile import SaveError, read_save


def _record(die_id: str, flags: int = 2, value: int = 512) -> bytes:
    item = DICE.get(die_id) or BADGES[die_id]
    guid = uuid.UUID(item.item_id).bytes_le
    # instance header + instance guid + u32, then the 26-byte item record
    return b"\x01\x00\x2e\x00\x00\x00" + os.urandom(16) + b"\x03\x00\x00\x00" + \
        guid + bytes([flags]) + b"\x00\x04\x00\x00\x00" + struct.pack("<I", value)


def _entity(name: bytes, body: bytes) -> bytes:
    inner = os.urandom(20) + b"\xf9\x12\x11\x00\x00\x00" + name + b"\x00" + b"\x00" * 12 + body
    return b"\x5e\x11" + struct.pack("<I", len(inner)) + inner


def _whs(payload: bytes, chunk: int = 32 * 1024) -> bytes:
    xml = b'<C_SaveGameDescription SaveType="ManualSave" SaveId="7" LevelName="kutnohorsko" ' \
          b'UIDescription="2|7|q||location_kutnaHora|1|20/12/2026 10:00|1|" BuildInfo="1.5.6-1-release" />\n\0'
    out = struct.pack("<II", 0xFFFFFFFF, len(xml)) + xml
    for i in range(0, len(payload), chunk):
        part = payload[i:i + chunk]
        comp = zlib.compress(part)
        out += struct.pack("<II", len(comp), len(part)) + comp
    return out + b"0XBP" + b"\x00" * 60


def _payload() -> bytes:
    henry_items = b"".join([_record("odd"), _record("odd"), _record("odd"), _record("balatro"),
                            _record("weighted"), b"\x00" * 50, _record("devils_head"),
                            _record("emperor-gold"), _record("defence-tin"), _record("defence-tin")])
    npc_items = _record("weighted") + _record("pie") + _record("fortune-gold")  # someone else's
    empty_dude = _entity(b"Dude", b"\x00" * 200)              # a second, inventory-less Dude
    return (os.urandom(5000) + empty_dude + os.urandom(3000) +
            _entity(b"Dude", henry_items + os.urandom(2000)) +
            _entity(b"kkut_man_205", npc_items) + os.urandom(70000))


def test_reads_only_henrys_dice():
    res = read_save(_whs(_payload()))
    assert res["dice"] == {"balatro": 1, "devils_head": 1, "odd": 3, "weighted": 1}
    assert res["total"] == 6
    assert res["badges"] == {"defence-tin": 2, "emperor-gold": 1}
    assert res["info"]["saved_at"] == "20/12/2026 10:00"
    assert res["info"]["location"] == "kutnaHora"
    assert res["info"]["game_version"] == "1.5.6"


def test_ignores_guid_without_record_marker():
    stray = uuid.UUID(DICE["pie"].item_id).bytes_le + b"\x09" * 10  # not an item record
    p = _entity(b"Dude", _record("odd") + stray) + os.urandom(100)
    assert read_save(_whs(p))["dice"] == {"odd": 1}


@pytest.mark.parametrize("raw,msg", [
    (b"hello world" * 20, "isn't a KCD2 save"),
    (struct.pack("<II", 0xFFFFFFFF, 4) + b"<x/>" + b"\x00" * 100, "incomplete"),
])
def test_rejects_non_saves(raw, msg):
    with pytest.raises(SaveError, match=msg):
        read_save(raw)


def test_rejects_corrupt_chunk():
    good = _whs(_payload())
    xml_len = struct.unpack_from("<I", good, 4)[0]
    pos = 8 + xml_len + 8 + 10
    bad = good[:pos] + bytes(b ^ 0xFF for b in good[pos:pos + 20]) + good[pos + 20:]
    with pytest.raises(SaveError):
        read_save(bad)


def test_no_henry():
    with pytest.raises(SaveError, match="Henry"):
        read_save(_whs(_entity(b"kkut_man_1", _record("odd")) + os.urandom(100)))


@pytest.mark.skipif(not os.environ.get("KCD2_SAVE"), reason="set KCD2_SAVE to test a real save")
def test_real_save_smoke():
    with open(os.environ["KCD2_SAVE"], "rb") as f:
        res = read_save(f.read())
    assert res["info"]["game_version"]
    assert all(d in DICE for d in res["dice"])


def test_zip_bomb_is_rejected_without_inflating():
    import resource
    bomb = zlib.compress(b"\0" * (64 * 1024 * 1024), 9)  # ~64 KB that inflates to 64 MB
    raw = struct.pack("<II", 0xFFFFFFFF, 4) + b"<x/>" + struct.pack("<II", len(bomb), 1) + bomb + b"0XBP" + b"\0" * 60
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(SaveError, match="chunk size"):
        read_save(raw)
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 32 * 1024  # KB


def test_item_guid_at_end_of_data():
    guid = uuid.UUID(DICE["odd"].item_id).bytes_le
    p = _entity(b"Dude", _record("odd") + guid)  # a bare GUID right at the end of Henry
    assert read_save(_whs(p))["dice"] == {"odd": 1}
