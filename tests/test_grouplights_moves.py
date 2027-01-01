from dataclasses import dataclass

import pytest

from bsmaker.grouplights import GroupLights, _choruses, retime
from bsmaker.grouplights_acts import SHOWS
from bsmaker.grouplights_motion import STANDS
from bsmaker.grouplights_moves import standing
from bsmaker.grouplights_music import Pulse, _spaced
from bsmaker.wallart import Section


@dataclass
class FakeScore:
    sections: list[Section]
    stage: dict[int, float]


def _sec(start: float, end: float, kind: int, energy: float, mood: str = "mid",
         build: bool = False, drop: bool = False, run: int = 0) -> Section:
    return Section(start, end, kind, energy, mood, build, drop, run)


def test_a_chorus_is_where_the_song_breaks_into_its_loudest_part():
    score = FakeScore([_sec(0.0, 16.0, 0, 0.2), _sec(32.0, 48.0, 1, 0.9), _sec(48.0, 64.0, 0, 0.2),
                       _sec(64.0, 80.0, 1, 0.9)], {0: 0.2, 1: 0.9})
    assert _choruses(score) == [1, 3]


def test_what_stands_outside_the_pictures_has_one_box_for_each_axis():
    groups = standing("rotation", [("rotation", 2, 2), ("rotation", 2, 0), ("translation", 5, 1)])
    assert [(g["b"], g["g"], [box["a"] for box in g["e"]]) for g in groups] == [(0.0, 2, [0, 2])]
    assert all([(e["b"], e["r"]) for e in box["l"]] == [(0, 0.0)] for g in groups for box in g["e"])
    assert [g["g"] for g in standing("translation", [("translation", 5, 1)])] == [5]


def test_what_stands_is_outside_the_pictures():
    for env, axes in STANDS.items():
        assert axes and not {g for _, g, _ in axes} & set(SHOWS[env].lamps), env


def test_retime_preserves_non_overlapping_colour_waves():
    lights = GroupLights(
        color=[
            {"b": 0.0, "g": 1, "e": [{"w": 7.9, "d": 1, "e": [{"b": 0.0}, {"b": 7.5}]}]},
            {"b": 8.0, "g": 1, "e": [{"w": 0.0, "d": 1, "e": [{"b": 0.0}]}]},
        ],
        rotation=[],
        translation=[],
        boost=[],
    )
    warp = lambda b: 2.0 * b if b <= 4.0 else 8.0 + 0.5 * (b - 4.0)
    moved = retime(lights, warp)
    first, second = moved.color
    assert first["e"][0]["e"][-1]["b"] < first["e"][0]["w"] < second["b"] - first["b"]


def test_a_lamp_that_goes_dark_does_not_ring_out_into_the_next_part():
    hit, off = Pulse(7.8, 0, 1.0, 0.4, 2.0, 0.0), Pulse(8.0, 0, 0.0, 0.0, 0.0, 0.0)
    assert _spaced([hit, off], 0.5) == [hit, off]
    # a strong first beat of the next part takes the place of the hit just before it
    strong, weak = Pulse(8.0, 1, 1.0, 0.0, 1.0, 0.0), Pulse(7.8, 0, 0.3, 0.4, 2.0, 0.0)
    assert _spaced([weak, off, strong], 0.5) == [strong]
