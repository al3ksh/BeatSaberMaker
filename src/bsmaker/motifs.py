"""Motifs: short wall figures beside the track while the map is being played.

The newest official maps (OST 9) keep walls going along with the notes at every level, about 40-50 a
minute: a side wall that climbs in steps, small walls that run up one side and down the other, quick
low ticks, full walls on the accents. Dense maps that players love have fewer of them, so motifs fill
up the learned walls to a number per minute that falls with the density. They go where the song has
been without walls for longest, so no stretch of the map is left bare.

Motifs stand outside the note columns. In calm maps low ones move into the outer columns where these
are empty for the whole motif. The two middle columns always stay free: this is only something to look at.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.model import Arc, Bomb, Chain, Note, Obstacle
from bsmaker.playability.layers import NoteIndex, ornament_points, wall_cells, wall_ok, wall_on_ornament
from bsmaker.shows import MAX_STEP_S, MIN_WALL_STEP_S, WALL_BEFORE_S, Show, Sound, map_energy

PHRASE_BEATS = 8
BLOCK_PHRASES = 4  # this many phrases in a row share a motif
CALM_WALLS = 52.0  # per minute, learned walls included, in the easiest maps ...
DENSE_WALLS = 36.0  # ... and in the densest
MIN_MOTIF_SHARE = 0.65  # of those walls come from motifs, however many learned ones there are
BARE_S = 20.0  # without walls for this long: as urgent as it gets
LEVEL_FACTOR = {1: 0.8, 2: 1.0, 3: 1.2}
INNER_MAX_ENERGY = 0.6  # denser maps keep the note columns clear
INNER_MAX_HEIGHT = 2  # higher walls hide what comes behind them
INNER_BEFORE_S = 0.6  # the outer columns have to be empty this long before the motif
JOIN_S = 0.2  # learned walls this close would run into the motif
SHOW_CLEAR_S = 0.5  # to a show or a dodge phrase
MAX_WALL_S = 1.5

# (beat, side, y, h, length in beats); side 0 is the motif's own side, 1 the other one
Step = tuple[float, int, int, int, float]
_BOTH = (0, 1)

_MOTIFS: dict[str, tuple[tuple[float, float], list[Step]]] = {  # energy range, steps
    "climb": ((0.0, 1.0), [(k / 2, 0, 0, k + 1, 0.3) for k in range(4)] + [(2.0, 0, 0, 5, 1.5)]),
    "arch": ((0.0, 0.7), [((k + 1) / 2, 0, k, 1, 0.3) for k in range(3)] + [(2.0, s, 2, 3, 0.3) for s in _BOTH]
             + [((k + 5) / 2, 1, 2 - k, 1, 0.3) for k in range(3)]),
    "pairs": ((0.0, 0.7), [(k, s, y, h, 0.4) for k, (y, h) in enumerate(((0, 1), (1, 1), (2, 3))) for s in _BOTH]),
    "ticks": ((0.0, 0.8), [(k / 2, k // 4, 0, 1, 0.25) for k in range(8)]),
    "wave": ((0.0, 1.0), [(1 + k / 2, s, 0, h, 0.3) for k, h in enumerate((1, 2, 4, 2, 1)) for s in _BOTH]),
    "low_rails": ((0.0, 0.8), [(2 * k, k, 0, 1, 1.75) for k in _BOTH]),
    "swap": ((0.2, 1.0), [(k, k % 2, 2, 3, 0.6) for k in range(4)]),
    "accents": ((0.3, 1.0), [(k, k % 2, 0, 5, 0.35) for k in range(4)]),
    "towers": ((0.3, 1.0), [(k, s, 0, 5, 0.3) for k in range(4) for s in _BOTH]),
    "helix": ((0.15, 1.0), [(k / 2, k % 2, min(k, 7 - k) * 2 // 3, 2, 0.4) for k in range(8)]),
    "build": ((0.0, 1.0), [(k, s, 0, h, 0.8) for k, h in enumerate((1, 2, 3, 5)) for s in _BOTH]),
    "teeth": ((0.3, 1.0), [(k / 2, s, 0, (5, 3, 1)[k % 3], 0.25) for k in range(6) for s in _BOTH]),
}


def _spread(steps: Sequence[Step], beat_s: float) -> float:
    """Factor that keeps the closest two walls of a motif readable, and in one rhythm."""
    beats = sorted({s[0] for s in steps})
    least = min(b - a for a, b in zip(beats, beats[1:])) * beat_s
    factor = 1.0
    while least * factor < MIN_WALL_STEP_S:
        factor *= 2
    while least * factor > MAX_STEP_S and least * factor / 2 >= MIN_WALL_STEP_S and len(beats) > 2:
        factor /= 2
    return factor


def add_motifs(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
               level: int, seed: int, reaction_s: float, nps: float, styles: Sequence[str] = (), *,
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
    motif_of: dict[int, str] = {}
    name = ""
    for k in range(first, last):
        if k // BLOCK_PHRASES not in motif_of:
            fresh = [n for n in names if n != name]
            name = motif_of[k // BLOCK_PHRASES] = rng.choices(fresh, [taste[n] for n in fresh])[0]
        t0 = offset_s + k * phrase_s
        silent, loudness, _ = sound.describe(t0, t0 + phrase_s)
        if not silent:
            phrases.append((loudness + 0.6 * rng.random(), k))

    minutes = (idx.times[-1] - idx.times[0]) / 60.0
    target = minutes * LEVEL_FACTOR[min(level, 3)] * (CALM_WALLS + (DENSE_WALLS - CALM_WALLS) * energy)
    placed: list[tuple[float, float]] = []
    motif_walls: list[Obstacle] = []
    busy = [(s.start_s, s.end_s) for s in shows]

    def urgency(phrase: tuple[float, int]) -> float:
        mid = offset_s + (phrase[1] + 0.5) * phrase_s
        gap = min((max(a - mid, mid - b, 0.0) for a, b in (*busy, *placed)), default=BARE_S)
        return phrase[0] + 3.0 * min(gap / BARE_S, 1.0)

    while phrases:
        if len(obstacles) >= target and len(motif_walls) >= MIN_MOTIF_SHARE * target:
            break
        phrases.remove(best := max(phrases, key=urgency))
        k = best[1]
        steps = _MOTIFS[motif_of[k // BLOCK_PHRASES]][1]
        unit = _spread(steps, beat_s) * beat_s
        length = max(s[0] + s[4] for s in steps) * unit
        start = offset_s + (k + 0.5) * phrase_s if length <= phrase_s / 2 + 1e-6 else offset_s + k * phrase_s
        end = start + length
        if (end > idx.times[-1] or any(start - SHOW_CLEAR_S < s.end_s and end + SHOW_CLEAR_S > s.start_s for s in shows)
                or any(start - JOIN_S < b and end + JOIN_S > a for a, b in placed)):
            continue
        near = [o for o in obstacles if o.time_s < end + JOIN_S and o.time_s + o.duration_s > start - JOIN_S]
        if any({x for x, _ in wall_cells(o)} & {1, 2} for o in near):
            continue
        columns = (-1, 4)
        if (energy <= INNER_MAX_ENERGY and max(s[2] + s[3] for s in steps) <= INNER_MAX_HEIGHT
                and not any(r.time_s < end and r.tail_time_s > start for r in arcs)
                and not any(n.x in (0, 3) and start - INNER_BEFORE_S < n.time_s
                            < end + max(WALL_BEFORE_S, 0.9 * reaction_s) for n in notes)):
            columns = (0, 3)
        made = []
        for beat, side, y, h, size in steps:
            t, d = start + beat * unit, min(size * unit, MAX_WALL_S)
            made.append(Obstacle(t, t * bpm / 60.0, d, d * bpm / 60.0, columns[(side + k) % 2], y, 1, h))
        if any(not wall_ok(o, idx) or wall_on_ornament(o, points) for o in made):
            made = [replace(o, x=-1 if o.x == 0 else 4) if o.x in (0, 3) else o for o in made]
        obstacles = [o for o in obstacles if o not in near] + made
        placed.append((start, end))
        motif_walls += made
    # too many learned walls: some of them go, in shows and in the middle columns they stay
    spare = [o for o in obstacles if o not in motif_walls and not {x for x, _ in wall_cells(o)} & {1, 2}
             and not any(s.start_s <= o.time_s <= s.end_s for s in shows)]
    if motif_walls and len(obstacles) > target:
        gone = set(rng.sample(spare, min(len(spare), round(len(obstacles) - target))))
        obstacles = [o for o in obstacles if o not in gone]
    obstacles.sort(key=lambda o: (o.time_s, o.x, o.y))
    return obstacles, len(placed)
