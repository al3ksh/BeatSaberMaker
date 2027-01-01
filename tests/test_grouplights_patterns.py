"""The figures the light of a group runs through."""
import pytest

from bsmaker.grouplights import GROUP_ENVIRONMENTS
from bsmaker.grouplights_lamps import LAMPS
from bsmaker.grouplights_music import HATS, KICK, MELODY, SNARE, Pulse
from bsmaker.grouplights_patterns import (
    BLOCKS, MARCH, OPEN, SPARKLE, SWAP, SWEEP, TURNS, WHOLE, _figure, figure, play)

NAMES = (WHOLE, SWEEP, SWAP, TURNS, MARCH, BLOCKS, OPEN, SPARKLE)


def hit(count, colour=0):
    return Pulse(4.0, colour, 1.0, 0.2, 1.0, 0.0, KICK, count)


def picked(f, lamps):
    if f["f"] == 1:
        size = -(-lamps // f["p"])
        return list(range(lamps))[f["t"] * size:(f["t"] + 1) * size]
    return list(range(lamps))[f["p"]::f["t"]]


@pytest.mark.parametrize("name", NAMES)
def test_the_classes_share_out_every_lamp_once(name):
    for lamps in range(1, 100):
        one = _figure(name, lamps)
        classes = [picked(one.filter(i), lamps) for i in range(one.classes)]
        assert all(classes) and sorted(x for c in classes for x in c) == list(range(lamps)), (name, lamps)


@pytest.mark.parametrize("name", NAMES)
def test_every_hit_is_seen_and_every_lamp_gets_its_turn(name):
    for lamps in (1, 2, 3, 4, 5, 8, 18, 75):
        one = _figure(name, lamps)
        plays = [{i for i in range(one.classes) if play(one, hit(k), i)} for k in range(8)]
        assert all(plays) and set().union(*plays) == set(range(one.classes)), (name, lamps)


def test_the_picture_changes_from_hit_to_hit():
    for name in (SWAP, TURNS, MARCH, BLOCKS, OPEN, SPARKLE):
        one = _figure(name, 16)
        looks = [[play(one, hit(k), i) for i in range(one.classes)] for k in range(2)]
        assert [(p.colour, p.top) if p else None for p in looks[0]] != [(p.colour, p.top) if p else None for p in looks[1]]


def test_what_no_instrument_plays_reaches_every_lamp():
    dark = Pulse(4.0, 0, 0.0, 0.0, 0.0, 0.0)
    assert all(play(_figure(name, 16), dark, i) is dark for name in NAMES for i in range(_figure(name, 16).classes))


def test_the_other_figure_plays_after_a_while():
    for voice in (KICK, SNARE, HATS, MELODY):
        assert figure(voice, 1.0, 16, "a", 0) != figure(voice, 1.0, 16, "a", 1)
        assert figure(voice, 1.0, 16, "a", 0) == figure(voice, 1.0, 16, "a", 0)


def test_the_lamps_of_every_stage_are_known():
    assert set(GROUP_ENVIRONMENTS) <= set(LAMPS)
