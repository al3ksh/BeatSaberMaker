"""Shows: long arcs, wall patterns and bomb tunnels in the places where a map has no notes.

A break is a stretch of at least 2 s between two notes. A show keeps clear of the swing before it and
of the notes that appear after it, and leaves the two middle columns free, so it is only something to
look at. Learned decoration inside a used break makes room for the show.

What is shown depends on the map and on the music. The energy of a break mixes the map's density, its
style and the loudness of the break; it sets the odds of arcs, walls and bombs (as measured in 1995
breaks of human maps: easy maps have long arcs and long walls, dense ones quick walls and bombs), the
patterns that fit and how fast they go. Every song also has its own favourite patterns, so two songs
do not get the same shows, while one song keeps a look. Everything is deterministic for a seed.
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

MIN_BOMB_STEP_S = 0.22
MIN_WALL_STEP_S = 0.165  # 0.14 s even where a tempo change squeezes it by 1.15
MAX_STEP_S = 0.8  # slower than this no longer looks like a rhythm
MIN_SLOTS = 3
MIN_LONG_S = 1.0  # a single long wall has to last this long
WALL_SHARE = 0.6  # length of a wall, in steps
LONG_SHARE = 0.92
COUNTDOWN_MAX_S = 0.35
SILENT_DROP = 4.0  # natural-log power below the song's median: nothing is playing
MIN_BOMB_LOUDNESS = 0.15  # 0 is nearly silent, 1 as loud as the song's median
RISE = 0.5  # last third of the break louder than the first by this much (natural-log power)

MIN_BOMB_ENERGY = 0.2  # of the map, not of the break: easy maps get no bomb tunnels

Shape = tuple[int, int, int, int]  # x, y, w, h
Cell = tuple[int, int]

_STAIRS = (1, 2, 3, 4, 5, 4, 3, 2)
_CYCLES: dict[str, tuple[tuple[Shape, ...], ...]] = {
    "ribbons": (((-1, 0, 1, 2),), ((4, 1, 1, 2),), ((-1, 2, 1, 3),), ((4, 1, 1, 2),),
                ((4, 0, 1, 2),), ((-1, 1, 1, 2),), ((4, 2, 1, 3),), ((-1, 1, 1, 2),)),
    "low_wave": (((-1, 0, 1, 1), (4, 0, 1, 3)), ((-1, 0, 1, 2), (4, 0, 1, 2)),
                 ((-1, 0, 1, 3), (4, 0, 1, 1)), ((-1, 0, 1, 2), (4, 0, 1, 2))),
    "low_steps": (((0, 0, 1, 1), (3, 0, 1, 1)), ((-1, 0, 1, 2), (4, 0, 1, 2))),
    "corridor": (((-1, 0, 1, 5), (4, 0, 1, 5)), ((0, 2, 1, 3), (3, 2, 1, 3))),
    "canopy": (((-1, 2, 2, 1), (3, 2, 2, 1)), (), ((-1, 2, 1, 2), (4, 2, 1, 2)), ()),
    "gates": (((0, 0, 1, 5), (3, 0, 1, 5)), ()),
    "zipper": (((0, 2, 1, 3),), ((3, 2, 1, 3),)),
    "handover": (((-1, 0, 1, 5),), ((4, 0, 1, 5),)),
    "wings": (((-1, 0, 1, 2), (4, 0, 1, 2)), ((-2, 0, 1, 3), (5, 0, 1, 3)),
              ((-3, 0, 1, 5), (6, 0, 1, 5)), ((-2, 0, 1, 3), (5, 0, 1, 3))),
    "hourglass": (((-1, 0, 1, 5), (4, 0, 1, 5)), ((-1, 1, 1, 3), (4, 1, 1, 3)),
                  ((-1, 2, 1, 1), (4, 2, 1, 1)), ((-1, 1, 1, 3), (4, 1, 1, 3))),
    "helix": (((-1, 0, 1, 1), (4, 2, 1, 1)), ((-2, 0, 1, 1), (5, 2, 1, 1)), ((-3, 1, 1, 1), (6, 1, 1, 1)),
              ((-2, 2, 1, 1), (5, 0, 1, 1)), ((-1, 2, 1, 1), (4, 0, 1, 1)), ((-1, 1, 1, 1), (4, 1, 1, 1))),
    "portals": (((-2, 0, 1, 5), (-1, 2, 1, 3), (0, 2, 1, 3), (3, 2, 1, 3), (4, 2, 1, 3), (5, 0, 1, 5)), ()),
}


@dataclass(frozen=True)
class _Pattern:
    energy: tuple[float, float]  # where it fits
    rising: bool = False  # only for music that builds up


_PATTERNS = {
    "rails": _Pattern((0.0, 0.75)),
    "handover": _Pattern((0.0, 0.7)),
    "canopy": _Pattern((0.0, 0.5)),
    "low_wave": _Pattern((0.0, 0.65)),
    "low_steps": _Pattern((0.0, 0.65)),
    "ribbons": _Pattern((0.25, 0.8)),
    "gates": _Pattern((0.35, 1.0)),
    "corridor": _Pattern((0.35, 1.0)),
    "pulses": _Pattern((0.4, 1.0)),
    "zipper": _Pattern((0.5, 1.0)),
    "helix": _Pattern((0.0, 0.7)),
    "wings": _Pattern((0.2, 1.0)),
    "hourglass": _Pattern((0.1, 0.9)),
    "portals": _Pattern((0.35, 1.0)),
    "stairs": _Pattern((0.0, 1.0), rising=True),
    "countdown": _Pattern((0.3, 1.0), rising=True),
}
_OUTSIDE = ("rails", "handover", "low_wave", "ribbons", "stairs", "countdown", "helix", "wings", "hourglass")  # beside the note columns
_RAIL_HEIGHTS = (1, 2, 5)
_COUNTDOWN = (1, 1, 1, 1, 2, 2, 4, 4, 4, 4)  # gaps from the last wall back, in the shortest step
_STYLE_ENERGY = {"speed": 0.15, "challenge": 0.15, "tech": 0.05, "dance": -0.05, "accuracy": -0.1}
_STYLE_LIKES = {"tech": ("zipper", "corridor", "countdown"), "dance": ("ribbons", "low_wave", "handover", "wings"),
                "speed": ("pulses", "gates", "zipper"), "accuracy": ("rails", "canopy", "stairs")}
_TUNNELS: dict[str, tuple[tuple[Cell, ...], ...]] = {
    "tunnel": (((0, 0), (3, 0), (0, 2), (3, 2)), ((0, 1), (3, 1))),
    "tunnel_wave": (((0, 0), (3, 0)), ((0, 1), (3, 1)), ((0, 2), (3, 2)), ((0, 1), (3, 1))),
    "tunnel_floor": (((0, 0), (3, 0)),),
    "tunnel_sides": (((0, 0), (0, 1), (0, 2)), ((3, 0), (3, 1), (3, 2))),
    "tunnel_zigzag": (((0, 0), (3, 2)), ((0, 1), (3, 1)), ((0, 2), (3, 0)), ((0, 1), (3, 1))),
}


@dataclass(frozen=True)
class Show:
    kind: str  # "arcs", "walls" or "bombs"
    name: str  # pattern; "arcs" alone or with the walls around them ("arcs+rails")
    start_s: float  # the break it fills: last note before, first note after
    end_s: float


@dataclass(frozen=True)
class ShowResult:
    arcs: list[Arc]
    obstacles: list[Obstacle]
    bombs: list[Bomb]
    shows: tuple[Show, ...] = ()


class Sound:
    """How loud the song is, and where its hits are."""

    def __init__(self, mel: np.ndarray, first_s: float, last_s: float) -> None:
        mel = np.asarray(mel, dtype=np.float32)
        self.level = mel.mean(axis=1) if mel.size else np.zeros(0, np.float32)
        self.env = onset_envelope(mel) if mel.size else np.zeros(0, np.float32)
        self.played = self._cut(self.level, first_s, last_s)
        env = self._cut(self.env, first_s, last_s)
        inner = env[1:-1]
        peaks = inner[(inner > env[:-2]) & (inner >= env[2:]) & (inner > 0)] if env.size > 2 else env[:0]
        self.hit, self.big_hit = np.percentile(peaks, (50, 80)) if peaks.size else (np.inf, np.inf)

    @staticmethod
    def _cut(values: np.ndarray, t0: float, t1: float) -> np.ndarray:
        return values[max(int(t0 * FRAMES_PER_SECOND), 0):max(int(t1 * FRAMES_PER_SECOND) + 1, 0)]

    def describe(self, t0: float, t1: float) -> tuple[bool, float, bool]:
        """(silent, loudness from 0 to 1, building up)

        The loudness is measured from the song's median: breaks are quieter than nearly all the rest
        of a song, so a rank among its frames would call every break quiet."""
        part = self._cut(self.level, t0, t1)
        if part.size < 3 or not self.played.size:
            return True, 0.0, False
        mean = float(part.mean())
        third = part.size // 3
        drop = float(np.median(self.played)) - mean
        loudness = min(max(1.0 - drop / SILENT_DROP, 0.0), 1.0)
        return drop > SILENT_DROP, loudness, float(part[-third:].mean() - part[:third].mean()) > RISE

    def strength(self, t: float) -> int:
        """0: no hit at this time, 1: a hit, 2: a big one."""
        part = self._cut(self.env, t - 0.03, t + 0.03)
        top = float(part.max()) if part.size else 0.0
        return 2 if top >= self.big_hit else 1 if top >= self.hit else 0


def _breaks(times: Sequence[float], duration_s: float, level: int, sound: Sound
            ) -> list[tuple[float, float]]:
    """The breaks to fill: the longest first, some seconds apart, a limited number per minute."""
    gaps = [(a, b) for a, b in zip(times, times[1:])
            if b - a >= MIN_BREAK_S and not sound.describe(a, b)[0]]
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


def map_energy(nps: float, styles: Sequence[str] = ()) -> float:
    """0 for the easiest maps to 1 for dense ones, moved a little by the style."""
    shift = sum(_STYLE_ENERGY.get(s, 0.0) for s in styles) / max(len(styles), 1)
    return min(max((nps - 1.5) / 4.5 + shift, 0.0), 1.0)


def _step(energy: float, beat_s: float, least_s: float, rng: random.Random) -> float:
    """Seconds between two parts of a pattern: whole beats when calm, halves or quarters (where
    `least_s` allows them) when wild."""
    beats = rng.choice((1.0, 0.5) if energy < 0.3 else (0.5, 0.5, 1.0) if energy < 0.6
                       else (0.25, 0.5))
    step_s = beats * beat_s
    while step_s > MAX_STEP_S:
        step_s /= 2
    while step_s < least_s:
        step_s *= 2
    return step_s


def _pattern_walls(name: str, t0: float, t1: float, step_s: float, beat_s: float, offset_s: float,
                   sound: Sound, rng: random.Random) -> list[tuple[float, Shape, float]]:
    """(time, shape, length) of every wall of a pattern between two times."""
    out: list[tuple[float, Shape, float]] = []
    if name == "rails":
        slots = _slots(t0, t1, beat_s / 2, offset_s)
        if slots and t1 - slots[0] >= MIN_LONG_S:
            h = rng.choice(_RAIL_HEIGHTS)
            out = [(slots[0], (x, 0, 1, h), t1 - slots[0]) for x in (-1, 4)]
        return out
    if name == "handover":
        while step_s < 0.7:
            step_s *= 2
        if 2 * step_s > t1 - t0:  # one lonely wall is no handover
            step_s /= 2
        share = LONG_SHARE
    else:
        share = WALL_SHARE
        if () in _CYCLES.get(name, ()) and 2 * step_s > MAX_STEP_S:
            step_s /= 2  # every other step is empty
    slots = _slots(t0, t1 - share * step_s, step_s, offset_s)
    if name == "countdown":
        # walls that come quicker and grow towards the next note
        least = beat_s
        while least / 2 >= MIN_WALL_STEP_S:
            least /= 2
        grid = _slots(t0, t1 - share * least, beat_s / 2, offset_s)
        if not grid:
            return out
        walls = [(grid[-1], share * least)]
        for steps in _COUNTDOWN:
            gap_s = steps * least
            if walls[-1][0] - gap_s < t0:
                break
            walls.append((walls[-1][0] - gap_s, min(share * gap_s, COUNTDOWN_MAX_S)))
        walls.reverse()
        for k, (t, length) in enumerate(walls):
            h = 1 + k * 4 // max(len(walls) - 1, 1)
            out.extend((t, (x, 0, 1, h), length) for x in (-1, 4))
        return out
    side = 0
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
            cycle = _CYCLES[name]
            shapes = cycle[k % len(cycle)]
        out.extend((t, s, share * step_s) for s in shapes)
    return out


def _favourites(rng: random.Random, styles: Sequence[str]) -> dict[str, float]:
    """This song's taste: how much it likes each pattern."""
    liked = {name for s in styles for name in _STYLE_LIKES.get(s, ())}
    return {name: rng.choice((0.2, 1.0, 3.0)) * (2.0 if name in liked else 1.0)
            for name in (*_PATTERNS, *_TUNNELS)}


def _overlaps(t0: float, t1: float, a: float, b: float) -> bool:
    return t0 < b and t1 > a


def add_shows(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
              level: int, seed: int, reaction_s: float, nps: float, styles: Sequence[str] = (), *,
              arcs: Sequence[Arc] = (), chains: Sequence[Chain] = (),
              obstacles: Sequence[Obstacle] = (), bombs: Sequence[Bomb] = (),
              keep_clear: Sequence[Show] = ()) -> ShowResult:
    """The given layers with shows added in the breaks. Level 0 returns them unchanged.

    Breaks that touch a `keep_clear` show (a dodge phrase) stay as they are."""
    arcs, obstacles, bombs = list(arcs), list(obstacles), list(bombs)
    if level <= 0 or bpm <= 0 or len(notes) < 2:
        return ShowResult(arcs, obstacles, bombs)
    idx = NoteIndex(notes)
    sound = Sound(mel, idx.times[0], idx.times[-1])
    beat_s = felt_beat_s(bpm)
    song = f"{seed}/{duration_s:.2f}/{bpm:.2f}"  # the seed alone would repeat itself in every song
    taste = _favourites(random.Random(song), styles)
    rng = random.Random(f"{song}/{nps:.2f}")
    base_energy = map_energy(nps, styles)
    shows: list[Show] = []
    last_kind = last_name = ""

    def pick(names: Sequence[str]) -> str:
        fresh = [n for n in names if n != last_name] or list(names)
        return rng.choices(fresh, [taste[n] for n in fresh])[0]

    for a, b in _breaks(idx.times, duration_s, level, sound):
        _, loudness, rising = sound.describe(a, b)
        # walls in the middle are gameplay: they stay, and nothing else joins them
        if any({x for x, _ in wall_cells(o)} & {1, 2} and _overlaps(o.time_s, o.time_s + o.duration_s, a, b) for o in obstacles):
            continue
        if any(_overlaps(s.start_s - ARC_HAND_LAG_S, s.end_s + ARC_HAND_LAG_S, a, b) for s in keep_clear):
            continue
        energy = 0.75 * base_energy + 0.25 * loudness
        under_arc = any(_overlaps(r.time_s, r.tail_time_s, a + 0.2, b - 0.2) for r in arcs)
        start = max(a, b - MAX_SHOW_S)

        def walls(frame: bool = False) -> tuple[str, list[Obstacle]]:
            beside = frame or under_arc
            allowed = [n for n, p in _PATTERNS.items()
                       if p.rising <= rising and (n in _OUTSIDE or not beside)]
            names = [n for n in allowed
                     if _PATTERNS[n].energy[0] <= energy <= _PATTERNS[n].energy[1]] or allowed
            points = ornament_points(arcs=arcs, chains=chains)
            while names:  # a pattern that does not fit this break leaves it to another one
                # music that builds up asks for a pattern that does
                name = pick([n for n in names if _PATTERNS[n].rising] or names)
                names.remove(name)
                made = _pattern_walls(
                    name, start + WALL_AFTER_S, b - max(WALL_BEFORE_S, 0.9 * reaction_s),
                    _step(energy, beat_s, MIN_WALL_STEP_S, rng), beat_s, offset_s, sound, rng)
                if rng.randrange(2):
                    made = [(t, (4 - x - w, y, w, h), d) for t, (x, y, w, h), d in made]
                out = [Obstacle(t, t * bpm / 60.0, d, d * bpm / 60.0, *shape) for t, shape, d in made]
                out = [w for w in out
                       if wall_ok(w, idx) and not wall_on_ornament(w, points)
                       and not (wall_cells(w) and (under_arc or w.time_s < start + BOMB_AFTER_S))]
                if len({w.time_s for w in out}) >= {"rails": 1, "handover": 2}.get(name, MIN_SLOTS):
                    return name, out
            return "", []

        options: list[tuple[str, str, float, list]] = []  # kind, name, weight, objects
        long_arcs = _long_arcs(idx.notes, a, b, arcs, chains, idx)
        if long_arcs:
            options.append(("arcs", "arcs", 3.0 - 2.0 * energy, long_arcs))
        if b - a >= MIN_WALL_BREAK_S:
            name, made = walls()
            if made:
                options.append(("walls", name, 1.0 + 2.0 * energy, made))
        if (not under_arc and b - a >= MIN_BOMB_BREAK_S and loudness >= MIN_BOMB_LOUDNESS
                and base_energy > MIN_BOMB_ENERGY):
            step_s = _step(energy, beat_s, MIN_BOMB_STEP_S, rng)
            slots = _slots(start + BOMB_AFTER_S, b - max(BOMB_BEFORE_S, reaction_s), step_s, offset_s)
            name = pick(tuple(_TUNNELS))
            rings = _TUNNELS[name]
            tunnel = [Bomb(t, t * bpm / 60.0, x, y) for k, t in enumerate(slots)
                      for x, y in rings[k % len(rings)] if bomb_mask_ok(1 << (y * 4 + x), idx, t)]
            if len({q.time_s for q in tunnel}) > MIN_SLOTS:
                options.append(("bombs", name, (2.4 * base_energy - 0.4) * (0.4 + 0.6 * loudness), tunnel))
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
            frame: list[Obstacle] = []
            if b - a >= MIN_WALL_BREAK_S and rng.random() < 0.25 + 0.5 * energy:
                frame_name, frame = walls(frame=True)
                if frame:
                    name = f"arcs+{frame_name}"
            obstacles = [o for o in obstacles if not (
                (frame or wall_cells(o)) and _overlaps(o.time_s, o.time_s + o.duration_s, a, b))] + frame
        else:
            obstacles = [o for o in obstacles if not _overlaps(o.time_s, o.time_s + o.duration_s, a, b)]
            if kind == "walls":
                obstacles += objects
            else:
                bombs += objects
        shows.append(Show(kind, name, a, b))
        last_kind, last_name = kind, name.removeprefix("arcs+")

    arcs.sort(key=lambda r: (r.time_s, r.color))
    obstacles.sort(key=lambda o: (o.time_s, o.x, o.y))
    bombs.sort(key=lambda q: (q.time_s, q.x, q.y))
    return ShowResult(arcs, obstacles, bombs, tuple(shows))
