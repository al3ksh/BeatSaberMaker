"""Shows for the stages with the old lights: whole passages of four bars, put together by rule for each stage.

A song keeps to a few of them that go together. A part gets those of its own strength whose flashes fall where it has
its hits, two in turn while it goes on, and the same ones again when it returns.
"""
from __future__ import annotations

import pkgutil
import random
from collections.abc import Sequence
from importlib import import_module

import numpy as np

from bsmaker import loops
from bsmaker.formats.model import LightEvent, Note
from bsmaker.grouplights_music import Score
from bsmaker.grouplights_moves import _LOUD, _QUIET
from bsmaker.wallart import BLOCK_BEATS, Section

LIGHTS = frozenset({0, 1, 2, 3, 4, 6, 7, 10, 11})  # what shines; the other types turn, lift and set speeds
_PASSAGES = 2  # a part that goes on for longer starts again with its first
_OFTEN = 4  # sections as loud as each other that want two passages
_FIRST, _KIN = 6, 3  # a song begins with one of that many that fit it best, and goes on with one of these
_SLOTS = 4  # to a beat
_STROBE_S = 0.12  # one light flashes no faster than this
_SILENCE_S = 1.0  # from here on a pause is dark
_WHITE = 9  # values from here up have no side

Passage = dict[int, tuple[tuple, ...]]  # type -> (beat, value) or (beat, value, brightness)

_NAMES = {info.name for info in pkgutil.iter_modules(loops.__path__)}


def _name(environment: str) -> str:
    return environment.removesuffix("Environment").lower()


def build_basic_show(notes: Sequence[Note], mel: np.ndarray, environment: str, *, bpm: float, offset_s: float,
                     duration_s: float, level: int, seed: int) -> list[LightEvent] | None:
    """The light events of the song by (time, type), or None where the stage has no passages. Level 1 stays off the
    strongest ones."""
    if _name(environment) not in _NAMES or level <= 0 or bpm <= 0 or len(notes) < 2 or not np.size(mel):
        return None
    pools: tuple[list[Passage], ...] = ([], [], [])
    for mood, passage in import_module(f"{loops.__name__}.{_name(environment)}").LOOPS:
        pools[mood].append(passage)
    score = Score(mel, notes, bpm, offset_s, duration_s, level)
    rng = random.Random(f"{seed}:{environment}:passages")
    swap = rng.random() < 0.5

    step = 60.0 / bpm  # a beat of the passages, which are written for songs of 80 to 160 beats a minute
    while step > 0.75:
        step /= 2
    while step <= 0.375:
        step *= 2
    still: list[tuple[float, float]] = []
    for a, b in score.music.silent:  # pieces that follow each other are one pause
        still = [*still[:-1], (still[-1][0], b)] if still and a - still[-1][1] < 0.01 else [*still, (a, b)]
    still = [(a, b) for a, b in still if b - a >= _SILENCE_S]
    found: dict[tuple[float, int], LightEvent] = {}
    wanted: dict[int, list[tuple[float, int, float]]] = {}  # of each light, with what falls into a pause

    def put(t: float, kind: int, value: int, bright: float = 1.0) -> None:
        if kind in LIGHTS:
            wanted.setdefault(kind, []).append((t, value, bright))
        if 0 <= t < duration_s and (value == 0 or not any(a < t < b for a, b in still)):
            found[round(t, 4), kind] = LightEvent(t, t * bpm / 60.0, kind, value, bright)

    dark = sorted(LIGHTS & {kind for pool in pools for passage in pool for kind in passage})
    known: dict[tuple[int, int], list[Passage]] = {}
    moods = [None if s.kind < 0 else _mood(pools, score, s, level) for s in score.sections]
    patterns = [_pattern(score, s.start_s, s.end_s, step) for s in score.sections]
    starts = ",".join(f"{s.start_s:.2f}" for s in score.sections)  # two songs on one stage differ
    pools = _theme(pools, moods, patterns, random.Random(f"{seed}:{environment}:{starts}"))
    last: Passage | None = None
    before, stayed = None, 0
    for s, mood, pattern in zip(score.sections, moods, patterns):
        if s.kind < 0:
            for kind in dark:
                put(s.start_s, kind, 0)
            before = None
            continue
        stayed = stayed + 1 if (s.kind, mood) == before else 0
        before = s.kind, mood
        mine = known.setdefault(before, [])
        at = stayed % _PASSAGES
        if at == len(mine):
            mine.append(max(pools[mood], key=lambda p: (p not in mine, p is not last, _fits(p, pattern))))
        elif s.drop and mine[at] is last:  # something has to change there
            at = max(range(len(mine)), key=lambda n: mine[n] is not last)
        last = mine[at]
        for kind in dark:  # what the passage does not know
            if kind not in mine[at]:
                put(s.start_s, kind, 0)
        for start in np.arange(s.start_s, s.end_s - step, BLOCK_BEATS * step):
            for kind, row in mine[at].items():
                for beat, value, *bright in row:
                    t = float(start) + beat * step
                    if t < s.end_s - 1e-6:
                        put(t, kind, _swapped(value) if swap and kind in LIGHTS else value, *bright)
    for _, b in still:  # what shone on through the pause comes back after it
        for kind, row in wanted.items():
            _, value, bright = next((w for w in reversed(row) if w[0] <= b + 1e-6), (0.0, 0, 1.0))
            if value and value % 4 != 3 and not any(b < w[0] < b + _STROBE_S for w in row):
                put(b, kind, (value - 1) // 4 * 4 + 1, bright)
    ends = [min(score.sections[-1].end_s, duration_s) - 0.05] if score.sections else []
    for t in (*(a for a, _ in still), *ends):
        for kind in dark:
            put(t, kind, 0)
    return _calmed(sorted(found.values(), key=lambda e: (e.time_s, e.type)))


def _mood(pools: Sequence[Sequence[Passage]], score: Score, s: Section, level: int) -> int:
    stage = score.stage.get(s.kind, 0.0)
    mood = 2 if stage >= _LOUD or s.build else 0 if stage < _QUIET else 1
    return _filled(pools, min(mood, 1) if level == 1 else mood)


def _theme(pools: Sequence[Sequence[Passage]], moods: Sequence[int | None], patterns: Sequence[np.ndarray],
           rng: random.Random) -> tuple[list[Passage], ...]:
    """The few passages a song keeps to, of each strength: two of what there is much of, one of the rest. All use the
    lights of the first, as far as there are such."""
    out: tuple[list[Passage], ...] = ([], [], [])
    many = [moods.count(mood) for mood in range(3)]
    chosen: list[Passage] = []
    for mood in sorted(range(3), key=lambda mood: (-many[mood], -mood)):
        mine = [pattern for m, pattern in zip(moods, patterns) if m == mood]
        for _ in range(0 if not many[mood] else 2 if not chosen or many[mood] >= _OFTEN or mood == 2 else 1):
            left = [p for p in pools[mood] if p not in out[mood]]
            if not left:
                break
            fits = {id(p): float(np.mean([_fits(p, pattern) for pattern in mine])) for p in left}
            kin = {id(p): len(chosen[0].keys() & p.keys()) / len(chosen[0].keys() | p.keys()) if chosen else 0.0
                   for p in left}
            left.sort(key=lambda p: -fits[id(p)] - kin[id(p)])
            new = rng.choice(left[:_KIN if chosen else _FIRST])
            chosen.append(new)
            out[mood].append(new)
    return out


def _calmed(events: Sequence[LightEvent]) -> list[LightEvent]:
    """Without the flashes of a light that come too soon after its last one."""
    out, last = [], {}
    for e in events:
        if e.type in LIGHTS and e.value:
            if e.time_s - last.get(e.type, -1.0) < _STROBE_S - 1e-6:
                continue
            last[e.type] = e.time_s
        out.append(e)
    return out


def _filled(pools: Sequence[Sequence[Passage]], mood: int) -> int:
    return min((n for n in range(3) if pools[n]), key=lambda n: abs(n - mood))


def _swapped(value: int) -> int:
    """Blue for red and red for blue; off and white stay."""
    return value if not 0 < value < _WHITE else (value + 3) % 8 + 1


def _pattern(score: Score, start: float, end: float, step: float) -> np.ndarray:
    """How strongly the song hits in each quarter of a beat of the passage."""
    out = np.zeros(BLOCK_BEATS * _SLOTS)
    for hits in score.hits.values():
        for t, strength in hits:
            if start - 0.05 <= t < end:
                out[round((t - start) / step * _SLOTS) % len(out)] += strength
    return out


def _fits(passage: Passage, song: np.ndarray) -> float:
    """From -1 to 1: how well what the lights do goes with where the song hits."""
    mine = np.zeros(len(song))
    for kind, row in passage.items():
        if kind in LIGHTS:
            for beat, value, *_ in row:
                if value % 4:  # 4, 8 and 12 only pass on to what comes next
                    mine[round(beat * _SLOTS) % len(mine)] += 1.0
    mine, song = mine - mine.mean(), song - song.mean()
    size = float(np.linalg.norm(mine) * np.linalg.norm(song))
    return float(mine @ song) / size if size > 1e-9 else 0.0
