import pytest

from kcd2dice.scoring import DEVIL as D, score_keep


@pytest.mark.parametrize("faces,expected", [
    ((1,), 100),
    ((5,), 50),
    ((1, 1), 200),
    ((1, 5), 150),
    ((2,), None),
    ((2, 2), None),
    ((1, 2), None),
    ((1, 1, 1), 1000),
    ((2, 2, 2), 200),
    ((6, 6, 6), 600),
    ((4, 4, 4, 4), 800),
    ((4, 4, 4, 4, 4), 1600),
    ((5, 5, 5, 5, 5, 5), 4000),
    ((1, 1, 1, 1, 1, 1), 8000),
    ((1, 2, 3, 4, 5), 500),
    ((2, 3, 4, 5, 6), 750),
    ((1, 2, 3, 4, 5, 6), 1500),
    ((1, 2, 3, 4, 5, 5), 550),
    ((1, 1, 2, 3, 4, 5), 600),
    ((2, 2, 2, 3, 3, 3), 500),
    ((1, 1, 1, 5), 1050),
    ((2, 3, 4, 5), None),
    # devil's head: joins combinations, never scores alone
    ((D,), None),
    ((D, D), None),
    ((D, D, D), None),
    ((3, 3, D), 300),
    ((2, 2, D, D), 400),
    ((1, D), None),          # a devil can't pair up into a single
    ((1, 1, D), 1000),
    ((2, 3, 4, 5, D), 750),  # fills the best straight
    ((1, 2, 3, 4, D), 500),
    ((1, 2, 3, 4, 5, D), 1500),
    ((5, D), None),
    ((6, 6, D), 600),
    ((1, 5, D), None),       # singles plus a joker: the joker has nowhere to go
])
def test_score_keep(faces, expected):
    assert score_keep(faces) == expected
