"""Shows: long arcs, wall patterns and bomb tunnels in the places where a map has no notes.

A break is a stretch of at least 2 s between two notes. A show fits the music of its break (calm,
building up, loud), keeps clear of the swing before it and of the notes that appear after it, and
leaves the two middle columns free, so it is only something to look at. Learned decoration inside a
used break makes room for the show. Everything is deterministic for a seed.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.data.align import onset_envelope
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Arc, Bomb, Chain, Note, Obstacle
from bsmaker.playability.layers import (
    NoteIndex, arc_ok, bomb_mask_ok, bomb_on_arc, ornament_points, wall_cells, wall_ok, wall_on_ornament)

MIN_BREAK_S = 2.0
MIN_WALL_BREAK_S = 2.5
MIN_BOMB_BREAK_S = 3.5
MAX_SHOW_S = 8.0  # a longer break gets its show at the end, leading into the next notes
SHOW_SPACING_S = 12.0  # between two shows
SHOWS_PER_MINUTE = {1: 0.7, 2: 1.4, 3: 2.0}

# Room for the follow-through of the last swing, and for reading the notes that come next.
WALL_AFTER_S = 0.45
BOMB_AFTER_S = 0.6  # also walls in the note columns
WALL_BEFORE_S = 0.75
BOMB_BEFORE_S = 0.85

ARC_MIN_S = 1.8
ARC_MAX_S = 5.0
ARC_HAND_LAG_S = 0.5  # the arc's own hand stops and starts this close to the break
ARC_MAX_SHIFT = 2  # columns between head and tail
_FAR_COLUMN = (3, 0)  # per hand: no holding the arm across the body

MIN_STEP_S = 0.22
MIN_SLOTS = 3
WALL_SHARE = 0.6  # length of a wall, in steps
SILENT_DROP = 4.0  # natural-log power below the song's median: nothing is playing
CALM_RANK = 0.4  # share of the song that is quieter
LOUD_RANK = 0.5
RISE = 0.5  # last third of the break louder than the first by this much (natural-log power)

Shape = tuple[int, int, int, int]  # x, y, w, h
Cell = tuple[int, int]

_STAIRS = (1, 2, 3, 4, 5, 4, 3, 2)
_RIBBONS: tuple[tuple[Shape, ...], ...] = (
    ((-1, 0, 1, 2),), ((4, 1, 1, 2),), ((-1, 2, 1, 3),), ((4, 1, 1, 2),),
    ((4, 0, 1, 2),), ((-1, 1, 1, 2),), ((4, 2, 1, 3),), ((-1, 1, 1, 2),))
_LOW_WAVE: tuple[tuple[Shape, ...], ...] = (
    ((-1, 0, 1, 1), (4, 0, 1, 3)), ((-1, 0, 1, 2), (4, 0, 1, 2)),
    ((-1, 0, 1, 3), (4, 0, 1, 1)), ((-1, 0, 1, 2), (4, 0, 1, 2)))
_LOW_STEPS: tuple[tuple[Shape, ...], ...] = (
    ((0, 0, 1, 1), (3, 0, 1, 1)), ((-1, 0, 1, 2), (4, 0, 1, 2)))
_CORRIDOR: tuple[tuple[Shape, ...], ...] = (
    ((-1, 0, 1, 5), (4, 0, 1, 5)), ((0, 2, 1, 3), (3, 2, 1, 3)))
_CANOPY: tuple[tuple[Shape, ...], ...] = (
    ((-1, 2, 2, 1), (3, 2, 2, 1)), (), ((-1, 2, 1, 2), (4, 2, 1, 2)), ())
_TUNNELS: dict[str, tuple[tuple[Cell, ...], ...]] = {
    "tunnel": (((0, 0), (3, 0), (0, 2), (3, 2)), ((0, 1), (3, 1))),
    "tunnel_wave": (((0, 0), (3, 0)), ((0, 1), (3, 1)), ((0, 2), (3, 2)), ((0, 1), (3, 1))),
    "tunnel_zigzag": (((0, 0), (3, 2)), ((0, 1), (3, 1)), ((0, 2), (3, 0)), ((0, 1), (3, 1))),
}


@dataclass(frozen=True)
class Show:
    kind: str  # "arcs", "walls" or "bombs"
    name: str
    start_s: float  # the break it fills: last note before, first note after
    end_s: float


@dataclass(frozen=True)
class ShowResult:
    arcs: list[Arc]
    obstacles: list[Obstacle]
    bombs: list[Bomb]
    shows: tuple[Show, ...] = ()


class _Sound:
    """How loud the song is, and where its hits are."""

    def __init__(self, mel: np.ndarray, first_s: float, last_s: float) -> None:
        mel = np.asarray(mel, dtype=np.float32)
        self.level = mel.mean(axis=1) if mel.size else np.zeros(0, np.float32)
        self.env = onset_envelope(mel) if mel.size else np.zeros(0, np.float32)
        self.played = np.sort(self._cut(self.level, first_s, last_s))
        env = self._cut(self.env, first_s, last_s)
        inner = env[1:-1]
        peaks = inner[(inner > env[:-2]) & (inner >= env[2:]) & (inner > 0)] if env.size > 2 else env[:0]
        self.hit, self.big_hit = np.percentile(peaks, (50, 80)) if peaks.size else (np.inf, np.inf)

    @staticmethod
    def _cut(values: np.ndarray, t0: float, t1: float) -> np.ndarray:
        return values[max(int(t0 * FRAMES_PER_SECOND), 0):max(int(t1 * FRAMES_PER_SECOND) + 1, 0)]

    def describe(self, t0: float, t1: float) -> tuple[bool, float, bool]:
        """(silent, share of the song that is quieter, building up)"""
        part = self._cut(self.level, t0, t1)
        if part.size < 3 or not self.played.size:
            return True, 0.0, False
        mean = float(part.mean())
        third = part.size // 3
        silent = mean < float(np.median(self.played)) - SILENT_DROP
        rank = float(np.searchsorted(self.played, mean)) / self.played.size
        return silent, rank, float(part[-third:].mean() - part[:third].mean()) > RISE

    def strength(self, t: float) -> int:
        """0: no hit at this time, 1: a hit, 2: a big one."""
        part = self._cut(self.env, t - 0.03, t + 0.03)
        top = float(part.max()) if part.size else 0.0
        return 2 if top >= self.big_hit else 1 if top >= self.hit else 0


def _breaks(times: Sequence[float], duration_s: float, level: int) -> list[tuple[float, float]]:
    """The breaks to fill: the longest first, some seconds apart, a limited number per minute."""
    gaps = [(a, b) for a, b in zip(times, times[1:]) if b - a >= MIN_BREAK_S]
    limit = max(1, round(SHOWS_PER_MINUTE[min(level, 3)] * duration_s / 60.0))
    chosen: list[tuple[float, float]] = []
    for a, b in sorted(gaps, key=lambda g: (g[0] - g[1], g[0])):
        if len(chosen) >= limit:
            break
        if all(a >= d + SHOW_SPACING_S or b + SHOW_SPACING_S <= c for c, d in chosen):
            chosen.append((a, b))
    return sorted(chosen)


def _slots(t0: float, t1: float, step_s: float, offset_s: float) -> list[float]:
    """Beat-grid times in [t0, t1]."""
    k = int(np.ceil((t0 - offset_s) / step_s - 1e-6))
    out = []
    while offset_s + k * step_s <= t1 + 1e-6:
        out.append(offset_s + k * step_s)
        k += 1
    return out


def _long_arcs(ordered: Sequence[Note], a: float, b: float, arcs: Sequence[Arc],
               chains: Sequence[Chain], idx: NoteIndex) -> list[Arc]:
    """An arc for each hand from its last note before the break to its first note after it."""
    found: list[Arc] = []
    for hand in (0, 1):
        before = [n for n in ordered if n.color == hand and n.time_s <= a + 1e-6]
        after = [n for n in ordered if n.color == hand and n.time_s >= b - 1e-6]
        if not before or not after:
            continue
        head, tail = before[-1], after[0]
        length = tail.time_s - head.time_s
        if (head.time_s < a - ARC_HAND_LAG_S or tail.time_s > b + ARC_HAND_LAG_S
                or not ARC_MIN_S <= length <= ARC_MAX_S
                or head.direction == 8 or abs(tail.x - head.x) > ARC_MAX_SHIFT
                or _FAR_COLUMN[hand] in (head.x, tail.x)):
            continue
        if any(c.color == hand and abs(c.time_s - head.time_s) < 1e-6 for c in chains):
            continue
        # an arc of this hand that is already under way, unless it is a short one from this very note
        if any(r.color == hand and r.tail_time_s > head.time_s + 1e-6 and r.time_s < tail.time_s - 1e-6
               and (abs(r.time_s - head.time_s) > 1e-6 or r.tail_time_s >= tail.time_s - 1e-6)
               for r in arcs):
            continue
        arc = Arc(head.time_s, head.beat, hand, head.x, head.y, head.direction,
                  tail.time_s, tail.beat, tail.x, tail.y, tail.direction)
        if arc_ok(arc, idx):
            found.append(arc)
    if len(found) == 2 and (found[0].x >= found[1].x or found[0].tx >= found[1].tx):
        found = found[:1] if found[0].tx <= 3 - found[1].tx else found[1:]  # they would cross
    return found


def _wall_steps(name: str, slots: Sequence[float], sound: _Sound, first_side: int
                ) -> list[tuple[float, Shape]]:
    out: list[tuple[float, Shape]] = []
    side = first_side
    for k, t in enumerate(slots):
        if name == "stairs":
            # one climb when the break is short, waves of stairs when it is long
            h = 1 + k * 5 // len(slots) if len(slots) <= 10 else _STAIRS[k % 8]
            shapes: tuple[Shape, ...] = ((-1, 0, 1, h), (4, 0, 1, h))
        elif name == "pulses":
            strength = sound.strength(t)
            if strength == 0:
                continue
            if strength == 2:
                shapes = ((0, 0, 1, 5), (3, 0, 1, 5))
            else:
                shapes = (((0, 2, 1, 3), (3, 2, 1, 3))[side],)
                side = 1 - side
        else:
            cycle = {"ribbons": _RIBBONS, "low_wave": _LOW_WAVE, "low_steps": _LOW_STEPS,
                     "corridor": _CORRIDOR, "canopy": _CANOPY}[name]
            shapes = cycle[k % len(cycle)]
        out.extend((t, s) for s in shapes)
    return out


def _wall_names(rank: float, rising: bool) -> tuple[str, ...]:
    if rising:
        return ("stairs", "corridor")
    if rank < CALM_RANK:
        return ("canopy", "low_wave", "low_steps")
    return ("pulses", "ribbons", "low_wave", "low_steps", "corridor")


def _overlaps(t0: float, t1: float, a: float, b: float) -> bool:
    return t0 < b and t1 > a


def add_shows(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
              level: int, seed: int, reaction_s: float, *, arcs: Sequence[Arc] = (),
              chains: Sequence[Chain] = (), obstacles: Sequence[Obstacle] = (),
              bombs: Sequence[Bomb] = ()) -> ShowResult:
    """The given layers with shows added in the breaks. Level 0 returns them unchanged."""
    arcs, obstacles, bombs = list(arcs), list(obstacles), list(bombs)
    if level <= 0 or bpm <= 0 or len(notes) < 2:
        return ShowResult(arcs, obstacles, bombs)
    idx = NoteIndex(notes)
    sound = _Sound(mel, idx.times[0], idx.times[-1])
    beat_s = felt_beat_s(bpm)
    step_s = beat_s / 2 if beat_s / 2 >= MIN_STEP_S else beat_s
    rng = random.Random(seed)
    shows: list[Show] = []
    last_kind = last_name = ""

    def wall(t: float, shape: Shape, length_s: float) -> Obstacle:
        x, y, w, h = shape
        return Obstacle(t, t * bpm / 60.0, length_s, length_s * bpm / 60.0, x, y, w, h)

    for a, b in _breaks(idx.times, duration_s, level):
        silent, rank, rising = sound.describe(a, b)
        if silent:
            continue
        # duck walls are gameplay: they stay, and nothing else joins them
        ducked = any(o.w > 2 and _overlaps(o.time_s, o.time_s + o.duration_s, a, b) for o in obstacles)
        under_arc = any(_overlaps(r.time_s, r.tail_time_s, a + 0.2, b - 0.2) for r in arcs)

        options: list[tuple[str, str, float, list]] = []  # kind, name, weight, objects
        long_arcs = [] if ducked else _long_arcs(idx.notes, a, b, arcs, chains, idx)
        if long_arcs:
            options.append(("arcs", "arcs", 3.0 if rank < CALM_RANK else 1.5, long_arcs))
        start = max(a, b - MAX_SHOW_S)
        if not ducked and b - a >= MIN_WALL_BREAK_S:
            slots = _slots(start + WALL_AFTER_S, b - max(WALL_BEFORE_S, 0.9 * reaction_s)
                           - WALL_SHARE * step_s, step_s, offset_s)
            names = [n for n in _wall_names(rank, rising) if n != last_name]
            name = rng.choice(names)
            points = ornament_points(bombs=(), arcs=arcs, chains=chains)
            made = [wall(t, s, WALL_SHARE * step_s)
                    for t, s in _wall_steps(name, slots, sound, rng.randrange(2))]
            made = [w for w in made
                    if wall_ok(w, idx) and not wall_on_ornament(w, points)
                    and not (wall_cells(w) and (under_arc or w.time_s < start + BOMB_AFTER_S))]
            if len({w.time_s for w in made}) >= MIN_SLOTS:
                options.append(("walls", name, 2.0, made))
        if not ducked and not under_arc and b - a >= MIN_BOMB_BREAK_S and rank >= LOUD_RANK:
            slots = _slots(start + BOMB_AFTER_S, b - max(BOMB_BEFORE_S, reaction_s), step_s, offset_s)
            name = rng.choice([n for n in sorted(_TUNNELS) if n != last_name])
            rings = _TUNNELS[name]
            tunnel = [Bomb(t, t * bpm / 60.0, x, y) for k, t in enumerate(slots)
                      for x, y in rings[k % len(rings)] if bomb_mask_ok(1 << (y * 4 + x), idx, t)]
            if len({q.time_s for q in tunnel}) > MIN_SLOTS:
                options.append(("bombs", name, 2.0, tunnel))
        if not options:
            continue
        weights = [w * (0.3 if kind == last_kind else 1.0) for kind, _, w, _ in options]
        kind, name, _, objects = rng.choices(options, weights)[0]

        # learned decoration makes room
        bombs = [q for q in bombs if not a < q.time_s < b]
        if kind == "arcs":
            replaced = {(r.color, r.time_s) for r in objects}
            arcs = [r for r in arcs if (r.color, r.time_s) not in replaced] + objects
            # the sabers follow the arcs: no bomb near them, no wall in the note columns
            bombs = [q for q in bombs if not bomb_on_arc(q, objects)]
            obstacles = [o for o in obstacles if not (
                wall_cells(o) and _overlaps(o.time_s, o.time_s + o.duration_s, a, b))]
        else:
            obstacles = [o for o in obstacles if not _overlaps(o.time_s, o.time_s + o.duration_s, a, b)]
            if kind == "walls":
                obstacles += objects
            else:
                bombs += objects
        shows.append(Show(kind, name, a, b))
        last_kind, last_name = kind, name

    arcs.sort(key=lambda r: (r.time_s, r.color))
    obstacles.sort(key=lambda o: (o.time_s, o.x, o.y))
    bombs.sort(key=lambda q: (q.time_s, q.x, q.y))
    return ShowResult(arcs, obstacles, bombs, tuple(shows))
