"""Lightning: lamps that are no part of a picture. They strike, a few flashes in half a second, and are gone.

A strike lands between the bars, where no flame burns, on a hit of the song if one is near. Each time other bolts
strike, on both sides of the track alike, and the louder the part the more often they do.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence

from bsmaker.grouplights_music import KICK, SNARE, Score

# environment -> sets of groups that strike together
BOLTS: Mapping[str, tuple[tuple[int, ...], ...]] = {"MetallicaEnvironment": ((20,), (16, 18), (12, 13))}
# group of the upper ends -> the group of the lower ends; where neither is put, they strike the player
_ENDS: Mapping[str, Mapping[int, int]] = {"MetallicaEnvironment": {20: 21}}
_UNIT, _GROUND = 40.0, -10.0  # metres of one unit of theirs, and the height they are counted from
# the bolts of the left side, the right one mirrors them: upper and lower end, x, y and z in metres
_WAYS = (
    (((-34, 70, 75), (-22, -6, 62)), ((-54, 62, 95), (-40, -6, 84))),
    (((-62, 66, 110), (-20, 2, 100)), ((-32, 74, 62), (-27, -6, 52))),
    (((-18, 68, 92), (-44, -4, 82)), ((-50, 74, 120), (-24, 0, 110))),
    (((-76, 58, 130), (-16, 74, 120)), ((-40, 72, 80), (-30, -6, 72))),
)
_BEFORE_S = 0.15  # so long before the first flash they are in their places

_EVERY_S = (0.0, 8.0, 4.0)  # quiet, between, loud: at least so long from one strike to the next; 0 for none
_AFTER = 2.0  # beats after the bar at which a strike falls due: the flames have the bars
_NEAR = 0.8  # beats to a hit of the song that it may wait for, or come early for
# seconds after the first flash, and how bright: the last one dies away
_FLASHES = (((0.0, 1.3), (0.13, 0.8), (0.3, 1.1)), ((0.0, 1.0), (0.16, 1.3)), ((0.0, 0.8), (0.1, 1.0), (0.22, 0.7), (0.38, 1.3)))
_WEAK = 0.65  # how bright they are where the song is not loud
_SHORT_S, _DIES_S = 0.07, 0.35
_CALMEST = 0.45  # stage of the quietest part with any lightning


def strikes(score: Score, levels: Sequence[int], seed: str) -> list[tuple[float, int]]:
    """When the lightning strikes, in seconds, and how loud the part is."""
    beat = score.beat_s
    heard = sorted({t for kind in (KICK, SNARE) for t, _ in score.hits.get(kind, ())})
    out: list[tuple[float, int]] = []
    for s, level in zip(score.sections, levels):
        every = 4 * math.ceil(_EVERY_S[level] / (4 * beat) - 1e-6)
        if not every or s.kind < 0 or s.build or score.stage.get(s.kind, 0.0) < _CALMEST:
            continue
        # counted from the start of the song's bars, so it is never where a flame is
        k = int((s.start_s - score.offset_s) / (every * beat)) - 1
        while (due := score.offset_s + (k * every + _AFTER) * beat) < s.end_s - beat:
            k += 1
            if due < s.start_s + 1.5 * beat:
                continue
            near = [t for t in heard if abs(t - due) <= _NEAR * beat]
            t = min(near, key=lambda t: abs(t - due)) if near else due
            if not out or t - out[-1][0] >= 0.6 * every * beat:
                out.append((t, level))
    return out


def bolt_lights(environment: str, score: Score, levels: Sequence[int], beat: Callable[[float], float], end: float,
                lamps: Mapping[int, int], seed: str) -> tuple[list[dict], list[dict]]:
    """The colour boxes of all the lightning of a song, and the translation boxes that put its bolts somewhere else
    each time."""
    sets = BOLTS.get(environment, ())
    rng = random.Random(f"{seed}:bolts")
    out = [{"b": 0.0, "g": g, "e": [_box(1, 0, [_event(0.0, 0.0, 0)])]} for one in sets for g in one]
    places: list[dict] = []
    ends, ways = _ENDS.get(environment, {}), []
    order: list[tuple[int, ...]] = []
    for t, level in strikes(score, levels, seed):
        if not order:
            order = rng.sample(sets, len(sets))
        groups = order.pop()
        flashes = rng.choice(_FLASHES)
        power = 1.0 if level == 2 else _WEAK
        if beat(t + flashes[-1][0] + _DIES_S) > end - 0.1:
            continue
        for g in groups:
            if g in ends:
                if not ways:
                    ways = rng.sample(_WAYS, len(_WAYS))
                places += _placed(g, ends[g], ways.pop(), beat(t - _BEFORE_S))
            count = lamps.get(g, 1)
            # every flash by half of the bolts in turn, the last one by all of them
            first = rng.randrange(2) if len(groups) == 1 else 0
            boxes = []
            for half in range(2 if count > 1 else 1):
                mine = [f for n, f in enumerate(flashes) if count == 1 or n == len(flashes) - 1 or (n + half + first) % 2 == 0]
                events = [_event(0.0, 0.0, 0)] if mine[0][0] else []
                for n, (at, bright) in enumerate(mine):
                    last = n == len(mine) - 1
                    length = _DIES_S if last else min(_SHORT_S, 0.8 * (mine[n + 1][0] - at))
                    a = beat(at)
                    events += [_event(a, bright * power, 0), _event(a + beat(length), 0.0, 1)]
                boxes.append(_box(2 if count > 1 else 1, half, events))
            out.append({"b": round(beat(t), 4), "g": g, "e": boxes})
    return out, places


def _placed(upper: int, lower: int, way: Sequence[Sequence[Sequence[float]]], b: float) -> list[dict]:
    """Two bolts of each side between these points, at once."""
    out = []
    for end, g in enumerate((upper, lower)):
        points = [(side * bolt[end][0], *bolt[end][1:]) for side in (1, -1) for bolt in way]
        out.append({"b": round(b, 4), "g": g, "e": [
            {"f": {"f": 1, "p": 4, "t": i, "r": 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}, "w": 0, "d": 1, "s": 0, "t": 1, "b": 1,
             "a": axis, "r": 0, "i": 0,
             "l": [{"b": 0.0, "p": 0, "e": -1, "t": round((point[axis] - (_GROUND if axis == 1 else 0.0)) / _UNIT, 4)}]}
            for axis in range(3) for i, point in enumerate(points)]})
    return out


def _event(b: float, s: float, transition: int) -> dict:
    return {"b": round(b, 4), "c": 2, "s": round(s, 3), "i": transition, "f": 0, "sb": 0, "sf": 0}


def _box(parts: int, i: int, events: list[dict]) -> dict:
    """The events of every second lamp from number `i` on, or of all of them."""
    where = {"f": 2, "p": i, "t": 2} if parts == 2 else {"f": 1, "p": 1, "t": 0}
    return {"f": {**where, "r": 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}, "w": 0.0, "d": 1, "r": 0.0, "t": 1, "b": 0,
            "i": 0, "e": events}
