"""Motifs: short wall figures beside the track while the map is being played.

The newest official maps (OST 9) keep walls going along with the notes at every level, about 40-50 a
minute: a side wall that climbs in steps, small walls that run up one side and down the other, quick
low ticks, full walls on the accents. Dense maps that players love have few of them (about 15 a
minute), so the share of phrases with a motif falls as the map gets denser.

Motifs stand outside the note columns. In calm maps they move into the outer columns where these are
empty for the whole motif. The two middle columns always stay free: this is only something to look at.
"""
from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.model import Arc, Bomb, Chain, Note, Obstacle
from bsmaker.playability.layers import NoteIndex, ornament_points, wall_cells, wall_ok, wall_on_ornament
from bsmaker.shows import MIN_WALL_STEP_S, Show, Sound, map_energy

PHRASE_BEATS = 8
BLOCK_PHRASES = 4  # this many phrases in a row share a motif
CALM_SHARE = 0.45  # of the phrases have a motif in the easiest maps
DENSE_SHARE = 0.18
LEVEL_FACTOR = {1: 0.5, 2: 0.8, 3: 1.0}
INNER_MAX_ENERGY = 0.6  # denser maps keep the note columns clear
INNER_CLEAR_S = 0.3  # an outer column has to be empty this long around the wall
MAX_WALL_S = 1.0

# (beat, side, y, h, length in beats); side 0 is the motif's own side, 1 the other one
Step = tuple[float, int, int, int, float]


def _climb() -> list[Step]:
    return [(k / 2, 0, 0, k + 1, 0.3) for k in range(4)] + [(2.0, 0, 0, 5, 1.5)]


def _arch() -> list[Step]:
    return ([(k / 2, 0, k, 1, 0.3) for k in range(3)] + [(1.5, side, 2, 3, 0.3) for side in (0, 1)]
            + [(2 + k / 2, 1, 2 - k, 1, 0.3) for k in range(3)])


_MOTIFS: dict[str, tuple[tuple[float, float], list[Step]]] = {  # energy range, steps
    "climb": ((0.0, 1.0), _climb()),
    "arch": ((0.0, 0.7), _arch()),
    "pairs": ((0.0, 0.7), [(k, side, y, h, 0.4) for k, (y, h) in enumerate(((0, 1), (1, 1), (2, 1), (2, 3)))
                           for side in (0, 1)]),
    "ticks": ((0.0, 0.8), [(k / 2, 0, 0, 1, 0.25) for k in range(4)] + [(2 + k / 2, 1, 0, 1, 0.25) for k in range(4)]),
    "swap": ((0.2, 1.0), [(k, k % 2, 2, 3, 0.6) for k in range(4)]),
    "accents": ((0.3, 1.0), [(k, k % 2, 0, 5, 0.35) for k in range(4)]),
}


def _spread(steps: Sequence[Step], beat_s: float) -> float:
    """Factor that keeps the closest two walls of a motif readable at a fast tempo."""
    beats = sorted({s[0] for s in steps})
    least = min(b - a for a, b in zip(beats, beats[1:]))
    factor = 1.0
    while least * factor * beat_s < MIN_WALL_STEP_S:
        factor *= 2
    return factor


def add_motifs(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
               level: int, seed: int, nps: float, styles: Sequence[str] = (), *,
               arcs: Sequence[Arc] = (), chains: Sequence[Chain] = (),
               obstacles: Sequence[Obstacle] = (), bombs: Sequence[Bomb] = (),
               shows: Sequence[Show] = ()) -> tuple[list[Obstacle], int]:
    """(obstacles with motifs added, number of motifs). Level 0 changes nothing.

    A motif takes the place of learned side walls, but never of a duck or side-step wall or a show."""
    obstacles = list(obstacles)
    if level <= 0 or bpm <= 0 or len(notes) < 2:
        return obstacles, 0
    idx = NoteIndex(notes)
    beat_s = felt_beat_s(bpm)
    energy = map_energy(nps, styles)
    sound = Sound(mel, idx.times[0], idx.times[-1])
    points = ornament_points(bombs, arcs, chains)
    song = f"motifs/{seed}/{duration_s:.2f}/{bpm:.2f}"
    names = [n for n, ((lo, hi), _) in _MOTIFS.items() if lo <= energy <= hi]
    song_rng = random.Random(song)
    taste = {n: song_rng.choice((0.2, 1.0, 3.0)) for n in _MOTIFS}
    rng = random.Random(f"{song}/{nps:.2f}")

    phrase_s = PHRASE_BEATS * beat_s
    first = int(np.ceil((idx.times[0] - offset_s) / phrase_s - 1e-6))
    last = int((min(idx.times[-1], duration_s) - offset_s) / phrase_s)
    phrases = []
    for k in range(first, last):
        t0 = offset_s + k * phrase_s
        silent, loudness, _ = sound.describe(t0, t0 + phrase_s)
        if not silent:
            phrases.append((loudness + 0.6 * rng.random(), k))
    share = LEVEL_FACTOR[min(level, 3)] * (CALM_SHARE + (DENSE_SHARE - CALM_SHARE) * energy)
    wanted = round(share * len(phrases))
    chosen = {k for _, k in sorted(phrases, reverse=True)[:wanted]}

    count = 0
    block, name = None, ""
    for k in sorted(chosen):
        if k // BLOCK_PHRASES != block:
            block = k // BLOCK_PHRASES
            fresh = [n for n in names if n != name] or names
            name = rng.choices(fresh, [taste[n] for n in fresh])[0]
        steps = _MOTIFS[name][1]
        unit = _spread(steps, beat_s) * beat_s
        length = max(s[0] + s[4] for s in steps) * unit
        start = offset_s + (k + 0.5) * phrase_s if length <= phrase_s / 2 + 1e-6 else offset_s + k * phrase_s
        end = start + length
        if end > idx.times[-1] or any(start < s.end_s and end > s.start_s for s in shows):
            continue
        near = [o for o in obstacles if o.time_s < end + 0.1 and o.time_s + o.duration_s > start - 0.1]
        if any({x for x, _ in wall_cells(o)} & {1, 2} for o in near):
            continue
        flip = count % 2
        places = [(start + b * unit, side ^ flip, y, h, min(size * unit, MAX_WALL_S))
                  for b, side, y, h, size in steps]
        made = [_wall(t, (0, 3)[side], y, h, d, bpm) for t, side, y, h, d in places]
        if energy > INNER_MAX_ENERGY or not all(
                wall_ok(o, idx) and not wall_on_ornament(o, points) and _column_empty(o, notes) for o in made):
            made = [_wall(t, (-1, 4)[side], y, h, d, bpm) for t, side, y, h, d in places]
        obstacles = [o for o in obstacles if o not in near] + made
        count += 1
    obstacles.sort(key=lambda o: (o.time_s, o.x, o.y))
    return obstacles, count


def _wall(t: float, x: int, y: int, h: int, length: float, bpm: float) -> Obstacle:
    return Obstacle(t, t * bpm / 60.0, length, length * bpm / 60.0, x, y, 1, h)


def _column_empty(wall: Obstacle, notes: Sequence[Note]) -> bool:
    return not any(n.x == wall.x and wall.time_s - INNER_CLEAR_S < n.time_s
                   < wall.time_s + wall.duration_s + INNER_CLEAR_S for n in notes)
