"""Dodges: a short left-right phrase of walls that moves the whole body, coming back in the song.

In human maps half of the hard levels have such phrases: walls that take the left and the right half
in turn (LR, RLR, LRLR), a new side about every second, while the notes keep coming on the free side.
A song gets one phrase, used in one to three places depending on its length, so the player learns it.
One more may stand in a break and end in a single duck. There are never several ducks in a row.

The notes are already there, so a place counts only if no note has to be cut or read through a wall:
the blocked columns are empty for a while before each wall and for longer after it.
"""
from __future__ import annotations

import random
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.model import Arc, Bomb, Chain, Note, Obstacle
from bsmaker.playability.layers import NoteIndex, arc_cells, wall_cells
from bsmaker.shows import BOMB_AFTER_S, WALL_BEFORE_S, Show, Sound

START_MARGIN_S = 10.0
END_MARGIN_S = 5.0
SPACING_S = 20.0  # at least, between two places
MARGIN_S = 0.12  # to an arc or a chain; 0.1 s is the hard rule
HIDDEN_COST = 0.8  # for notes in the outer column, seen through a wall in the next one
CLEAR_S = 0.5  # no other walls or bombs this close to a phrase
WIDE_MAX_NPS = 3.5  # denser maps only block the column next to the middle
DUCK_AFTER_S = 0.8  # time to come back to the middle before a duck
DUCK_S = 0.4
BREAK_CHANCE = 0.6

# gaps between the walls, in steps
_PHRASES = {"calm": ((1,), (1, 1)), "full": ((1, 1), (1, 1, 1), (2, 1, 1), (1, 1, 2, 1))}


@dataclass(frozen=True)
class _Pace:
    side_s: float  # least time from one side to the other
    wall_s: float
    before_s: float  # the blocked columns stay empty this long before a wall ...
    after_s: float  # ... and after it, where the wall hides them


def _pace(nps: float) -> _Pace:
    if nps < 2.5:
        return _Pace(1.2, 0.2, 0.25, 0.5)
    return _Pace(0.9, 0.16, 0.2, 0.38) if nps <= 5.0 else _Pace(0.7, 0.12, 0.15, 0.28)


@dataclass(frozen=True)
class DodgeResult:
    obstacles: list[Obstacle]
    bombs: list[Bomb]
    shows: tuple[Show, ...] = ()


def _places(duration_s: float) -> int:
    return 1 if duration_s < 90 else 2 if duration_s < 210 else 3


def add_dodges(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
               level: int, seed: int, reaction_s: float, nps: float, *,
               arcs: Sequence[Arc] = (), chains: Sequence[Chain] = (),
               obstacles: Sequence[Obstacle] = (), bombs: Sequence[Bomb] = ()) -> DodgeResult:
    """The walls and bombs with the song's dodge phrase added. Level 0 changes nothing.

    Where phrases are placed they replace the single walls in the middle columns; one duck may stay."""
    obstacles, bombs = list(obstacles), list(bombs)
    if level <= 0 or bpm <= 0 or len(notes) < 2:
        return DodgeResult(obstacles, bombs)
    idx = NoteIndex(notes)
    times = idx.times
    pace = _pace(nps)
    beat_s = felt_beat_s(bpm)
    step_s = beat_s
    while step_s < 0.98 * pace.side_s:
        step_s *= 2
    columns = ((0, 1), (2, 3)) if nps < WIDE_MAX_NPS else ((1,), (2,))
    taken = [[n.time_s for n in idx.notes if n.x in cols] for cols in columns]
    outer = [[n.time_s for n in idx.notes if n.x == x] for x in (0, 3)]
    sound = Sound(mel, times[0], times[-1])
    lo, hi = max(START_MARGIN_S, times[0]), min(duration_s - END_MARGIN_S, times[-1])

    def wall(t: float, side: int) -> Obstacle:
        cols = columns[side]
        return Obstacle(t, t * bpm / 60.0, pace.wall_s, pace.wall_s * bpm / 60.0, cols[0], 0, len(cols), 5)

    free: dict[tuple[int, int], bool] = {}

    def fits(k: int, side: int) -> bool:
        """A wall on this side at beat k hides no note, arc or chain."""
        if (k, side) not in free:
            t, end = offset_s + k * beat_s, offset_s + k * beat_s + pace.wall_s
            a = bisect_right(taken[side], t - pace.before_s)
            free[k, side] = (
                a == bisect_left(taken[side], end + pace.after_s)
                and not any({x for x, _ in arc_cells(arcs, s)} & set(columns[side])
                            for s in np.linspace(t - MARGIN_S, end + MARGIN_S, 4))
                and not any(c.time_s <= end + MARGIN_S and c.tail_time_s >= t - MARGIN_S
                            and {c.x, c.tx} & set(columns[side]) for c in chains))
        return free[k, side]

    def behind(k: int, side: int) -> bool:
        t = offset_s + k * beat_s
        a = bisect_left(outer[side], t)
        return a < len(outer[side]) and outer[side][a] < t + pace.wall_s + pace.after_s

    rng = random.Random(f"dodges/{seed}/{duration_s:.2f}/{bpm:.2f}")
    phrases = list(_PHRASES["calm" if nps < 2.5 or level == 1 else "full"])
    rng.shuffle(phrases)
    in_break = rng.random() < BREAK_CHANCE
    unit = round(step_s / beat_s)
    first, last = int(np.ceil((lo - offset_s) / beat_s)), int((hi - offset_s) / beat_s)

    def beats(phrase: tuple[int, ...], k: int) -> list[int]:
        out = [k]
        for gap in phrase:
            out.append(out[-1] + gap * unit)
        return out

    def candidates(phrase: tuple[int, ...]) -> list[tuple[float, int, int]]:
        """(score, beat, first side) of every place with notes around and between the walls."""
        found = []
        for k in range(first, last - sum(phrase) * unit + 1):
            slots = beats(phrase, k)
            t0, t1 = offset_s + k * beat_s, offset_s + slots[-1] * beat_s + pace.wall_s
            for side in (0, 1):
                if not all(fits(s, (side + i) % 2) for i, s in enumerate(slots)):
                    continue
                inside = times[bisect_left(times, t0):bisect_right(times, t1)]
                if len(inside) < len(slots):
                    continue  # a break
                silent, loudness, _ = sound.describe(t0, t1)
                hidden = sum(behind(s, (side + i) % 2) for i, s in enumerate(slots)) / len(slots)
                if not silent:
                    found.append((loudness + (0.5 if k % 4 == 0 else 0.0) + 0.3 * rng.random()
                                  - HIDDEN_COST * hidden, k, side))
        return sorted(found, reverse=True)

    wanted = _places(duration_s)
    apart = max(SPACING_S, 0.5 * duration_s / (wanted + 1))
    best: list[tuple[int, int]] = []
    phrase = phrases[0]
    for option in phrases:
        chosen: list[tuple[int, int]] = []
        for _, k, side in candidates(option):
            if all(abs(k - q) * beat_s >= apart for q, _ in chosen):
                chosen.append((k, side))
                if len(chosen) == wanted:
                    break
        if len(chosen) > len(best):
            best, phrase = chosen, option
        if len(best) == wanted:
            break

    made: list[Obstacle] = []
    shows: list[Show] = []
    for k, side in sorted(best):
        slots = beats(phrase, k)
        made += [wall(offset_s + s * beat_s, (side + i) % 2) for i, s in enumerate(slots)]
        shows.append(Show("dodge", "notes", offset_s + k * beat_s, offset_s + slots[-1] * beat_s + pace.wall_s))

    if in_break:
        for a, b in sorted(zip(times, times[1:]), key=lambda g: g[0] - g[1]):
            k = int(np.ceil((a + BOMB_AFTER_S - offset_s) / beat_s - 1e-6))
            slots = beats(phrase, k)
            end = offset_s + slots[-1] * beat_s + pace.wall_s
            limit = b - max(WALL_BEFORE_S, reaction_s)
            if b - a < sum(phrase) * step_s:
                break  # the longest breaks come first
            if (end > limit or a < lo or b > hi or sound.describe(a, b)[0]
                    or any(a < s.end_s + SPACING_S and b > s.start_s - SPACING_S for s in shows)
                    or not all(fits(s, i % 2) for i, s in enumerate(slots))):
                continue
            made += [wall(offset_s + s * beat_s, i % 2) for i, s in enumerate(slots)]
            t = offset_s + (slots[-1] + unit) * beat_s
            if t - end >= DUCK_AFTER_S and t + DUCK_S <= limit:
                made.append(Obstacle(t, t * bpm / 60.0, DUCK_S, DUCK_S * bpm / 60.0, 0, 2, 4, 3))
                end = t + DUCK_S
            shows.append(Show("dodge", "break", offset_s + k * beat_s, end))
            break

    if not made:
        return DodgeResult(obstacles, bombs)

    def clear(t0: float, t1: float) -> bool:
        return not any(t0 < s.end_s + CLEAR_S and t1 > s.start_s - CLEAR_S for s in shows)

    ducks = [o for o in obstacles if o.w > 2 and clear(o.time_s - 1.0, o.time_s + o.duration_s + 1.0)]
    kept = [] if any(o.w > 2 for o in made) else ducks[:1]
    kept += [o for o in obstacles if not {x for x, _ in wall_cells(o)} & {1, 2}
             and clear(o.time_s, o.time_s + o.duration_s)]
    bombs = [q for q in bombs if clear(q.time_s, q.time_s)]
    return DodgeResult(sorted([*kept, *made], key=lambda o: (o.time_s, o.x, o.y)), bombs,
                       tuple(sorted(shows, key=lambda s: s.start_s)))
