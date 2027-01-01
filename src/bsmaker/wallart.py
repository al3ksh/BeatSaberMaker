"""Wall art: two layers of walls that run through the whole song and follow the music.

The song is cut into sections of four bars. Sections that sound alike are one type: they draw the same
figure, with a small change each time they come back. Quiet sections get few walls or none, the loud
ones open up, rising ones build towards what follows.

Outer walls are plain walls far beside the track and need no mod. Art walls need Noodle Extensions:
thin bars of any angle, placed around a window that always stays clear for the player. Both are only
something to look at and are deterministic for a seed; every song has its own favourites.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import ArtWall, Note, Obstacle
from bsmaker.lights_rules import _strong_onsets
from bsmaker.looks import RGB, Palette
from bsmaker.playability.layers import wall_cells
from bsmaker.shows import RISE, Show, Sound, map_energy

BLOCK_BEATS = 16  # a section: four bars
BAR_BEATS = 4
TAIL_S = 2.0  # walls may run this long past the last note
SHOW_CLEAR_S = 0.3
LOW_BANDS = 12  # mel bands of the bass
HIGH_BANDS = 30  # from here up: snare, voice, cymbals

LEVEL_FACTOR = {1: 0.6, 2: 1.0, 3: 1.3}
OUTER_RATE = 150.0  # walls a minute in the loudest sections
OUTER_ALIVE = 24  # walls of a layer within any one second
OUTER_STEP_S = 0.12  # between two walls of the same column
OUTER_COLUMNS = 7  # per side, 0 the nearest
_LEFT_X, _RIGHT_X = -3, 6  # column 0

RAIN_BPM = 160.0  # from here up the drops get a rain of small walls ...
RAIN_HITS = 3.0  # ... if the music really hits that often a second
RAIN_STEP_S = 0.07
RAIN_ALIVE = 44
RAIN_EVERY_S = 60.0  # one rain a minute at most
RAIN_REST_S = 40.0  # from the start of one to the start of the next

ART_ALIVE = 60
ART_MAX = 1500
CLEAR_X = 3.4  # lane units: nothing may come nearer to the middle ...
CLEAR_Y = 4.6  # ... below this height

_WHITE: RGB = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Section:
    start_s: float
    end_s: float
    kind: int  # sections that sound alike share it; -1 silent
    energy: float  # 0 the quietest parts of the song, 1 the loudest
    mood: str  # "silent", "quiet", "calm", "mid" or "high"
    build: bool  # rising towards a louder part
    drop: bool  # the loud part a build-up or a jump leads into
    run: int  # how many times this type has come back before


class _Music:
    """What both layers listen to."""

    def __init__(self, notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float,
                 duration_s: float) -> None:
        times = [n.time_s for n in notes]
        first, last = min(times), max(times)
        self.mel = np.asarray(mel, dtype=np.float32)
        self.beat_s = felt_beat_s(bpm)
        self.offset_s = offset_s
        self.duration_s = duration_s
        self.limit = min(duration_s, last + TAIL_S)
        self.sound = Sound(self.mel, first, last)
        self.level = self.sound.level
        frames = self.mel.shape[0]
        played = self.mel[int(first * FRAMES_PER_SECOND):int(last * FRAMES_PER_SECOND) + 1]
        played = played if played.size else self.mel
        self.band_low = np.percentile(played, 20, axis=0) if frames else np.zeros(80)
        self.band_high = np.percentile(played, 97, axis=0) if frames else np.ones(80)
        loud = self.sound.played if self.sound.played.size else np.zeros(1)
        self.quiet_level, self.loud_level = (float(v) for v in np.percentile(loud, (10, 95)))
        step = max(self.beat_s, 0.5)
        self.silent = [(t, t + step) for t in np.arange(0.0, duration_s, step).tolist()
                       if self.sound.describe(t, t + step)[0]]

    def frames(self, t0: float, t1: float) -> slice:
        a = min(max(int(t0 * FRAMES_PER_SECOND), 0), max(self.mel.shape[0] - 1, 0))
        return slice(a, max(int(t1 * FRAMES_PER_SECOND), a + 1))

    def loudness(self, t: float, width_s: float = 0.2) -> float:
        """0 to 1 within the range the song moves in."""
        part = self.level[self.frames(t - width_s / 2, t + width_s / 2)]
        if not part.size:
            return 0.0
        span = max(self.loud_level - self.quiet_level, 1.0)
        return min(max(1.0 - (self.loud_level - float(part.mean())) / span, 0.0), 1.0)

    def bands(self, t: float, count: int) -> list[float]:
        """Energy of `count` mel band groups, low first, each 0 to 1 within its own range."""
        part = self.mel[self.frames(t - 0.05, t + 0.1)]
        if not part.size:
            return [0.0] * count
        spectrum = part.max(axis=0)
        share = (spectrum - self.band_low) / np.maximum(self.band_high - self.band_low, 0.5)
        return [float(min(max(g.mean(), 0.0), 1.0)) for g in np.array_split(share, count)]

    def hits(self, lo_band: int, hi_band: int, level: int) -> list[tuple[float, float]]:
        """(time, strength) of the strong onsets in a range of bands."""
        part = self.mel[:, lo_band:hi_band]
        if part.shape[0] < 3:
            return []
        flux = np.concatenate(([0.0], np.maximum(np.diff(part, axis=0), 0.0).sum(axis=1)))
        return [(t, float(flux[min(round(t * FRAMES_PER_SECOND), flux.size - 1)]))
                for t in _strong_onsets(part, level, self.duration_s)]

    def grid(self, t0: float, t1: float, step_s: float) -> list[float]:
        """Times on the beat grid in [t0, t1)."""
        k = math.ceil((t0 - self.offset_s) / step_s - 1e-6)
        out = []
        while self.offset_s + k * step_s < t1 - 1e-6:
            out.append(self.offset_s + k * step_s)
            k += 1
        return out


def _sections(music: _Music) -> list[Section]:
    block_s = BLOCK_BEATS * music.beat_s
    k = math.floor((0.0 - music.offset_s) / block_s + 1e-6)
    spans: list[tuple[float, float]] = []
    while music.offset_s + k * block_s < music.limit - 1e-6:
        a, b = max(music.offset_s + k * block_s, 0.0), min(music.offset_s + (k + 1) * block_s, music.limit)
        if b - a >= BAR_BEATS * music.beat_s - 1e-6:
            spans.append((a, b))
        elif spans:
            spans[-1] = (spans[-1][0], b)
        k += 1
    env = music.sound.env
    blocks = []  # (silent, level, spectrum, onsets, rising)
    for a, b in spans:
        part = music.mel[music.frames(a, b)]
        silent, _, rising = music.sound.describe(a, b)
        silent = silent or not part.size
        profile = part.mean(axis=0) if part.size else np.zeros(80, np.float32)
        busy = float(env[music.frames(a, b)].mean()) if env.size else 0.0
        blocks.append((silent, float(profile.mean()), profile, busy, rising))
    heard = [b for b in blocks if not b[0]]
    if not heard:
        return [Section(a, b, -1, 0.0, "silent", False, False, 0) for a, b in spans]
    top, bottom = max(b[1] for b in heard), min(b[1] for b in heard)
    contrast = min((top - bottom) / 1.5, 1.0)
    span = min(max(top - bottom, 2.0), 4.0)
    energies = [0.0 if silent else
                contrast * min(max(1.0 - (top - level) / span, 0.0), 1.0) + (1.0 - contrast) * 0.6
                for silent, level, *_ in blocks]
    builds = [not silent and rising and i + 1 < len(blocks) and not blocks[i + 1][0]
              and energies[i + 1] >= energies[i] + 0.05
              for i, (silent, *_, rising) in enumerate(blocks)]

    typical = float(np.mean([b[3] for b in heard])) + 1e-6

    def distance(a: tuple, b: tuple) -> float:
        return float(np.sqrt(np.mean((a[2] - b[2]) ** 2))) + 0.3 * abs(a[3] - b[3]) / typical

    pairs = [distance(a, b) for i, a in enumerate(heard) for b in heard[i + 1:]]
    threshold = min(max(0.6 * float(np.median(pairs)), 0.3), 0.8) if pairs else 0.5
    types: list[int] = []  # the block each type was first seen in
    runs: dict[int, int] = {}
    out: list[Section] = []
    for i, ((a, b), block) in enumerate(zip(spans, blocks)):
        if block[0]:
            out.append(Section(a, b, -1, 0.0, "silent", False, False, 0))
            continue
        energy = energies[i]
        alike = [(distance(block, blocks[j]), kind) for kind, j in enumerate(types)
                 if builds[j] == builds[i] and abs(energies[j] - energy) < 0.2]
        if alike and min(alike)[0] <= threshold:
            kind = min(alike)[1]
        else:
            kind = len(types)
            types.append(i)
        if not out or out[-1].kind != kind:
            runs[kind] = runs.get(kind, -1) + 1
        mood = "quiet" if energy < 0.2 else "calm" if energy < 0.5 else "mid" if energy < 0.8 else "high"
        before = out[-1] if out else None
        drop = (not builds[i] and mood == "high" and before is not None
                and (before.build or energy - before.energy >= 0.25))
        out.append(Section(a, b, kind, energy, mood, builds[i], drop, runs[kind]))
    return out


def _figures_by_type(sections: Sequence[Section], pools: dict[str, tuple[str, ...]], build: str,
                     taste: dict[str, float], rng: random.Random) -> dict[int, str]:
    """One figure for every section type, a different one per type while there are enough."""
    chosen: dict[int, str] = {}
    for s in sections:
        if s.kind < 0 or s.kind in chosen:
            continue
        if s.build:
            chosen[s.kind] = build
            continue
        pool = pools[s.mood]
        fresh = [n for n in pool if n not in chosen.values()] or list(pool)
        chosen[s.kind] = rng.choices(fresh, [taste[n] for n in fresh])[0]
    return chosen


def _rains(sections: Sequence[Section], music: _Music, bpm: float) -> set[int]:
    """The sections (their numbers) of a fast song that get a rain of small walls: the drops first, then its
    loudest parts, each with what follows if that is as hard, with a rest in between so it stays special."""
    if bpm < RAIN_BPM:
        return set()
    hits = [t for t, _ in music.hits(0, music.mel.shape[1], 3)]

    def hard(n: int) -> bool:
        s = sections[n]
        return (s.kind >= 0 and s.mood == "high" and not s.build
                and sum(s.start_s <= t < s.end_s for t in hits) >= RAIN_HITS * (s.end_s - s.start_s))

    most = max(1, round(music.limit / RAIN_EVERY_S))
    starts: list[int] = []
    for n in sorted(filter(hard, range(len(sections))), key=lambda n: (not sections[n].drop, -sections[n].energy, n)):
        if len(starts) < most and all(abs(sections[n].start_s - sections[k].start_s) >= RAIN_REST_S for k in starts):
            starts.append(n)
    return {k for n in starts for k in (n, n + 1) if k < len(sections) and hard(k)}


def _rain_steps(s: Section, music: _Music) -> list[float]:
    step = music.beat_s
    while step / 2 >= RAIN_STEP_S:
        step /= 2
    return music.grid(s.start_s, s.end_s, step)


def _free(t0: float, t1: float, ranges: Sequence[tuple[float, float]]) -> bool:
    return not any(t0 < b and t1 > a for a, b in ranges)


# ---------------------------------------------------------------------------------------------------
# outer walls

_Mark = tuple[float, int, int, int, int, float]  # time, side (0 left), column, y, h, duration

_OUTER_POOLS = {
    "quiet": ("markers", "lanterns"),
    "calm": ("markers", "rails", "canyon", "ladder", "snake", "lanterns", "helix",
             "drop_hold", "ribbon", "strobe"),
    "mid": ("skyline", "wave", "answers", "zigzag", "canyon", "pillars",
            "snake", "helix", "ladder", "doorways", "diamonds", "checker",
            "strobe", "side_bursts", "side_rail", "punches", "drop_hold", "ribbon"),
    "high": ("equaliser", "double_rows", "pillars", "wave", "zigzag", "answers",
             "diamonds", "pyramids", "arrows", "cascade", "doorways", "checker", "helix",
             "strobe", "gates", "side_bursts", "side_rail", "punches", "louvers"),
}
_BUILDS = ("stairs", "funnel")  # one of them for all the rising parts of a song
# what one figure looks like from the track, (y, h) of the columns from the nearest one out
_DIAMOND = ((2, 1), (1, 3), (0, 5), (1, 3), (2, 1))
_PYRAMID = ((0, 1), (0, 3), (0, 5), (0, 3), (0, 1))
_DOORWAY = ((0, 5), (2, 3), (0, 5))
_CIRCLE = ((0, 1), (1, 0), (2, 0), (3, 1), (2, 2), (1, 2))  # (column, y) once round
OUTER_FIGURES = ("equaliser", "pillars", "skyline", "wave", "rails", "stairs", "answers",
                 "double_rows", "canyon", "markers", "zigzag", "burst", "diamonds", "pyramids", "doorways",
                 "ladder", "snake", "helix", "arrows", "checker", "cascade", "lanterns", "rain",
                 "strobe", "gates", "side_bursts", "side_rail", "punches", "drop_hold", "louvers", "ribbon", "funnel")


def _every(walls: int, rate: float, beat_s: float) -> float:
    """Seconds between steps of `walls` walls: the shortest part of the beat that stays near `rate`
    walls a minute or below it."""
    wanted = walls * 60.0 / rate / 1.3
    steps = [b * beat_s for b in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if b * beat_s >= 0.2]
    return next((s for s in steps if s >= wanted), steps[-1])


def _strongest(hits: Sequence[tuple[float, float]], t0: float, t1: float, gap_s: float) -> list[float]:
    """The strongest hits of a time range, at least `gap_s` apart, in time order."""
    kept: list[float] = []
    for t, _ in sorted((h for h in hits if t0 <= h[0] < t1), key=lambda h: (-h[1], h[0])):
        if all(abs(t - k) >= gap_s for k in kept):
            kept.append(t)
    return sorted(kept)


def _both(t: float, column: int, y: int, h: int, d: float) -> list[_Mark]:
    return [(t, side, column, y, h, d) for side in (0, 1)]


def _outer_figure(name: str, s: Section, rate: float, music: _Music, low: list, high: list) -> list[_Mark]:
    beat = music.beat_s
    t0, t1 = s.start_s, s.end_s
    out: list[_Mark] = []
    if name == "equaliser":
        n = min(max(round(rate * beat / 120.0), 1), 5)
        for t in music.grid(t0, t1, _every(2 * n, rate, beat)):
            for column, share in enumerate(music.bands(t, n)):
                out += _both(t, column, 0, 1 + round(4 * share), 0.4 * beat)
    elif name == "pillars":
        for t in _strongest(low, t0, t1, 4 * 60.0 / rate):
            out += _both(t, 0, 0, 5, 0.2) + _both(t, 2, 0, 4, 0.2)
    elif name == "skyline":
        step = _every(2, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            column = (1, 3, 2, 5, 4)[k % 5]
            h = min(max(round(1 + 4 * music.loudness(t, step) - (k % 2)), 1), 5)
            out += _both(t, column, 0, h, min(0.9 * step, 0.7))
    elif name == "wave":
        step = _every(4, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            for column in (k % 6, (k + 3) % 6):
                out += _both(t, column, 0, (1, 2, 3, 5, 3, 2)[column], min(0.6 * step, 0.4))
    elif name == "rails":
        bars = 2 if rate > 60 else 4
        length = bars * BAR_BEATS * beat
        for k, t in enumerate(music.grid(t0, t1, length)):
            y, columns = ((0, (0, 3)), (2, (1, 4)))[k % 2]
            for column in columns:
                out += _both(t, column, y, 1, min(0.85 * length, 3.5))
    elif name == "stairs":
        step = _every(2, rate, beat)
        slots = music.grid(t0, t1 - 0.25 * beat, step)
        for k, t in enumerate(slots):
            climb = k / max(len(slots) - 1, 1)
            out += _both(t, 4 - round(4 * climb), 0, 1 + round(4 * climb), min(0.6 * step, 0.4))
    elif name == "answers":
        for k, t in enumerate(_strongest(high, t0, t1, max(2 * 60.0 / rate, 0.25))):
            out += [(t, k % 2, column, 1, 2 if column == 1 else 3, 0.25) for column in (1, 2)]
    elif name == "double_rows":
        step = _every(4, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            near, far = ((2, 4), (4, 2))[k % 2]
            out += _both(t, 0, 0, near, min(0.5 * step, 0.4)) + _both(t, 3, 0, far, min(0.5 * step, 0.4))
    elif name == "canyon":
        step = _every(8, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            for column, h in enumerate((1, 2, 3, 5)):
                out += _both(t, column, 0, max(h - (k % 2) * (column > 0), 1), min(0.6 * step, 0.8))
    elif name == "markers":
        bar = BAR_BEATS * beat
        step = bar if rate >= 30 else 2 * bar
        out = [(t, k % 2, 1, 0, 2, 0.3) for k, t in enumerate(music.grid(t0, t1, step))]
    elif name == "zigzag":
        step = _every(2, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            column = (0, 2, 4, 2)[k % 4]
            out += _both(t, column, (0, 1, 2, 1)[k % 4], 3, min(0.6 * step, 0.4))
    elif name in ("diamonds", "pyramids", "doorways"):
        looks = {"diamonds": _DIAMOND, "pyramids": _PYRAMID, "doorways": _DOORWAY}[name]
        step = _every(2 * len(looks), rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            away = k % 2 if name != "doorways" else 2 * (k % 2)  # every other one stands further out
            for column, (y, h) in enumerate(looks):
                out += _both(t, column + away, y, h, min(0.4 * step, 0.3))
    elif name == "ladder":
        step = max(_every(6, rate, beat), beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            side = k // 4 % 2  # one side for a while, then the other
            y = 1 + k // 4 % 2
            out += [(t, side, column, y, 1, 0.97 * step) for column in (0, 3)]
            out += [(t + r * step / 2, side, column, y, 1, 0.12) for r in (0, 1) for column in (1, 2)]
    elif name == "snake":
        step = max(_every(2, rate, beat), beat / 2)
        for k, t in enumerate(music.grid(t0, t1, step)):
            column, y = ((0, 0), (1, 0), (2, 1), (3, 2), (4, 2), (3, 1), (2, 1), (1, 0))[k % 8]
            out += _both(t, column, y, 1, min(1.05 * step, 1.2))  # no gaps: one long body
    elif name == "helix":
        step = _every(2, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            for side in (0, 1):  # the two sides half a turn apart
                column, y = _CIRCLE[(k + 3 * side) % 6]
                out.append((t, side, column, y, 1, min(0.8 * step, 0.5)))
    elif name == "arrows":
        step = max(_every(8, rate, beat), beat)
        for t in music.grid(t0, t1, step):
            for column in range(4):  # the nearest first: they point at the player
                out += _both(t + column * beat / 8, column, 1, 1 + column % 2, 0.15)
    elif name == "checker":
        step = _every(4, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            for column in range(k % 2, 4, 2):
                out += _both(t, column, 2 * (column // 2 % 2), 2, min(0.95 * step, 0.6))
    elif name == "cascade":
        for t in _strongest(low, t0, t1, max(10 * 60.0 / rate, beat)):
            for column in range(5):  # a hit that falls away to the sides
                out += _both(t + column * beat / 8, column, 0, 5 - column, 0.18)
    elif name == "lanterns":
        bar = BAR_BEATS * beat
        step = bar if rate >= 30 else 2 * bar
        out = [(t, k % 2, 1 + k // 2 % 3, 1 + k % 2, 1, 0.12) for k, t in enumerate(music.grid(t0, t1, step))]
    # from here on figures at the edges of the track
    elif name == "strobe":  # left, right, left, right
        step = _every(1, rate, beat)
        out = [(t, k % 2, 0, 0, 5, min(0.4 * step, 0.3)) for k, t in enumerate(music.grid(t0, t1, step))]
    elif name == "gates":  # one gate after another to fly through
        step = _every(2, rate, beat)
        for t in music.grid(t0, t1, step):
            out += _both(t, 0, 0, 5, min(0.45 * step, 0.25))
    elif name == "side_bursts":  # a high one and three full ones, then the same on the other side
        step = _every(1, rate, beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            y, h = (2, 3) if k % 4 == 0 else (0, 5)
            out.append((t, k // 4 % 2, 0, y, h, min(0.45 * step, 0.3)))
    elif name == "side_rail":  # a fence on one side for a bar
        step = _every(1, rate, beat)
        for t in music.grid(t0, t1, step):
            out.append((t, int((t - t0) / (BAR_BEATS * beat) + 1e-6) % 2, 0, 0, 5, min(0.5 * step, 0.3)))
    elif name == "punches":  # a hit, and its cap hangs in the air until the next
        step = max(_every(4, rate, beat), beat)
        for t in music.grid(t0, t1, step):
            out += _both(t, 0, 0, 5, min(0.25 * step, 0.2)) + _both(t + step / 4, 1, 4, 1, 0.7 * step)
    elif name == "drop_hold":  # three steps down to a long one
        beats = 8 if rate > 40 else 16
        part = beats * beat / 8
        for k, t in enumerate(music.grid(t0, t1, beats * beat)):
            out += [(t + n * part, k % 2, 1, 4 - 2 * n, 1, 0.45 * part) for n in range(3)]
            out.append((t + 3 * part, k % 2, 0, 0, 5, 4 * part))
    elif name == "louvers":  # slats one above the other
        step = _every(6, rate, beat)
        for t in music.grid(t0, t1, step):
            for column in range(3):
                out += _both(t, column, 2 * column, 1, min(0.3 * step, 0.2))
    elif name == "ribbon":  # long bands that come in one after another
        step = max(_every(8, rate, beat), BAR_BEATS * beat)
        for k, t in enumerate(music.grid(t0, t1, step)):
            for n in range(4):
                out += _both(t + n * step / 8, n if k % 2 == 0 else 3 - n, 3, 1, 0.6 * step)
    elif name == "funnel":  # closer and faster until the drop
        gates = ((0, 3, 1.5), (2, 2, 1.0), (3.5, 1, 0.75), (4.5, 1, 0.5), (5.5, 0, 0.4), (6, 0, 0.3),
                 (6.5, 0, 0.3), (7, 0, 0.3))
        beats = next((b for b in (8, 16) if 2 * len(gates) * 60.0 / rate <= 1.3 * b * beat), 16)
        if 2 * len(gates) * 60.0 / rate > 1.3 * beats * beat:
            gates = (gates[0], gates[2], gates[4], gates[7])
        for t in music.grid(t0, t1, beats * beat):
            for at, column, d in ((at * beats / 8, column, d) for at, column, d in gates):
                out += _both(t + at * beat, column, 0, 5, d * beat)
    return out


def _outer_rain(s: Section, music: _Music) -> list[_Mark]:
    """Small walls flying past like bullets, one or two on each side at a time, more on the big hits."""
    rng = random.Random(f"rain/{s.kind}")
    busy = [[0.0] * OUTER_COLUMNS for _ in (0, 1)]  # until when each column is taken
    out: list[_Mark] = []
    for t in _rain_steps(s, music):
        for side in (0, 1):
            free = [c for c in range(OUTER_COLUMNS) if busy[side][c] <= t]
            for column in rng.sample(free, min(2 if music.sound.strength(t) == 2 else 1, len(free))):
                d = rng.uniform(0.14, 0.3)
                busy[side][column] = t + max(d, OUTER_STEP_S)
                out.append((t, side, column, rng.randrange(3), 1, d))
    return out


def _bursts(s: Section, music: _Music, hits: list) -> list[_Mark]:
    """Three columns out at once: on the start of a drop, else on the strongest hit of a loud part."""
    if s.drop:
        times = music.grid(s.start_s, s.end_s, BAR_BEATS * music.beat_s)[:1]
    elif s.mood == "high":
        times = _strongest(hits, s.start_s, s.end_s, s.end_s - s.start_s)[:1]
    else:
        times = []
    return [mark for t in times for column, h in enumerate((5, 4, 2))
            for mark in _both(t, column, 0, h, 0.25)]


def add_outer_walls(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
                    level: int, seed: int, nps: float, styles: Sequence[str] = (), *,
                    obstacles: Sequence[Obstacle] = (), shows: Sequence[Show] = ()
                    ) -> tuple[list[Obstacle], dict]:
    """(new walls far beside the track, walls per figure). Level 0 adds none.

    They keep out of the shows, and of the gameplay walls so that those stay easy to read."""
    if level <= 0 or bpm <= 0 or len(notes) < 2 or not np.size(mel):
        return [], {}
    music = _Music(notes, mel, bpm, offset_s, duration_s)
    sections = _sections(music)
    song = f"outer/{seed}/{duration_s:.2f}/{bpm:.2f}"
    song_rng = random.Random(song)
    taste = {n: song_rng.choice((0.2, 1.0, 3.0)) for n in OUTER_FIGURES}
    figures = _figures_by_type(sections, _OUTER_POOLS, random.Random(f"{song}/build").choice(_BUILDS), taste,
                               random.Random(f"{song}/{nps:.2f}"))
    low = music.hits(0, LOW_BANDS, 2)
    high = music.hits(HIGH_BANDS, music.mel.shape[1], 2)
    full = music.hits(0, music.mel.shape[1], 1)
    rains = _rains(sections, music, bpm) if level > 1 else set()
    factor = LEVEL_FACTOR[min(level, 3)] * (0.9 + 0.2 * map_energy(nps, styles))

    marks: list[tuple[_Mark, str]] = []
    for n, s in enumerate(sections):
        if s.kind < 0 or (s.mood == "quiet" and level < 2):
            continue
        rate = 8.0 if s.mood == "quiet" else 40.0 + 120.0 * (s.energy - 0.2)
        rate *= factor * (1.0 + 0.15 * min(s.run, 2))  # a little denser every time it comes back
        accents = _bursts(s, music, full)
        # the burst is part of the budget
        rate = max(min(rate, OUTER_RATE) - len(accents) * 60.0 / (s.end_s - s.start_s), 8.0)
        name = figures[s.kind]
        made = _outer_figure(name, s, rate, music, low, high)
        if n in rains:
            name, made = "rain", _outer_rain(s, music)
        if len(made) < 2 and s.mood != "quiet":  # no hits to follow here
            name = "skyline"
            made = _outer_figure(name, s, rate, music, low, high)
        mirror = s.run % 2
        marks += [((t, side ^ mirror, c, y, h, d), name) for t, side, c, y, h, d in made]
        if accents:
            starts = sorted({m[0] for m in accents})
            marks = [(m, n) for m, n in marks if all(abs(m[0] - t) >= 0.3 for t in starts)]
            marks += [(m, "burst") for m in accents]

    hidden = [(s.start_s - SHOW_CLEAR_S, s.end_s + SHOW_CLEAR_S) for s in shows]
    hidden += [(o.time_s - SHOW_CLEAR_S, o.time_s + o.duration_s + SHOW_CLEAR_S) for o in obstacles
               if {x for x, _ in wall_cells(o)} & {1, 2}]
    last: dict[tuple[int, int], tuple[float, float]] = {}  # (side, column): start and end
    ends: list[float] = []
    walls: list[Obstacle] = []
    report: dict[str, int] = {}
    for (t, side, column, y, h, d), name in sorted(marks):
        d = min(d, music.limit - t)
        if t < 0 or d < 0.05 or not _free(t, t + d, hidden) or not _free(t, t + d, music.silent):
            continue
        start, end = last.get((side, column), (-math.inf, -math.inf))
        if t - start < OUTER_STEP_S - 1e-9 or t < end - 1e-9:
            continue
        ends = [e for e in ends if e > t - 1.0]
        if len(ends) >= (RAIN_ALIVE if name == "rain" else OUTER_ALIVE):
            continue
        ends.append(t + d)
        last[side, column] = (t, t + d)
        x = _LEFT_X - column if side == 0 else _RIGHT_X + column
        walls.append(Obstacle(t, t * bpm / 60.0, d, d * bpm / 60.0, x, y, 1, h))
        report[name] = report.get(name, 0) + 1
    walls.sort(key=lambda o: (o.time_s, o.x, o.y))
    return walls, report


# ---------------------------------------------------------------------------------------------------
# wall art

_ART_POOLS = {
    "quiet": ("shards",),
    "calm": ("shards", "gates"),
    "mid": ("gates", "ribbons", "posts"),
    "high": ("polygons", "posts", "ribbons"),
}
ART_FIGURES = ("polygons", "gates", "posts", "ribbons", "spiral", "chevrons", "shards", "rain")


@dataclass(frozen=True)
class _Piece:
    """One bar of a structure before it gets a time."""
    shape: tuple[float, float, float, float, float]  # x, y, w, h, angle
    color: str  # field of the palette, or "white"
    length: float = 0.3
    duration_s: float = 0.15
    appear: str = "fade"


def bar(x0: float, y0: float, x1: float, y1: float, thickness: float) -> tuple[float, float, float, float, float]:
    """(x, y, w, h, angle) of the wall that draws the segment: it turns around the middle of its
    bottom edge, which sits on (x0, y0)."""
    dx, dy = x1 - x0, y1 - y0
    return x0 - thickness / 2, y0, thickness, math.hypot(dx, dy), math.degrees(math.atan2(-dx, dy))


def corners(x: float, y: float, w: float, h: float, angle: float) -> list[tuple[float, float]]:
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    cx = x + w / 2
    return [(cx + u * cos - v * sin, y + u * sin + v * cos)
            for u, v in ((-w / 2, 0.0), (w / 2, 0.0), (w / 2, h), (-w / 2, h))]


def is_clear(x: float, y: float, w: float, h: float, angle: float = 0.0) -> bool:
    """True if no part of the wall enters the window in front of the player."""
    part = corners(x, y, w, h, angle)
    for axis, sign, bound in ((0, 1, CLEAR_X), (0, -1, CLEAR_X), (1, 1, CLEAR_Y)):
        kept = []  # what of the wall is inside: sign * value < bound
        for p, q in zip(part, part[1:] + part[:1]):
            a, b = bound - 1e-3 - sign * p[axis], bound - 1e-3 - sign * q[axis]
            if a > 0:
                kept.append(p)
            if (a > 0) != (b > 0):
                f = a / (a - b)
                kept.append((p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])))
        part = kept
        if not part:
            return True
    return False


def _ring(sides: int, radius: float, turn: float, cy: float, thickness: float, color: str,
          **kw) -> list[_Piece]:
    points = [(radius * math.cos(math.radians(turn + 360 * k / sides)),
               cy + radius * math.sin(math.radians(turn + 360 * k / sides))) for k in range(sides + 1)]
    return [_Piece(bar(*a, *b, thickness), color, **kw) for a, b in zip(points, points[1:])]


def _art_figure(name: str, s: Section, run: int, music: _Music, rng: random.Random
                ) -> list[tuple[float, list[_Piece]]]:
    """(time, pieces) of every step of a structure in a section."""
    beat = music.beat_s
    t0, t1 = s.start_s, s.end_s
    out: list[tuple[float, list[_Piece]]] = []
    spin = -1 if run % 2 else 1
    if name == "polygons":
        sides = 3 + (s.kind + run) % 4
        radius = max(7.0 + rng.choice((0.0, 1.0, 2.0)), 4.8 / math.cos(math.pi / sides))
        turn = rng.choice((7.5, 10.0, 15.0))
        for k, t in enumerate(music.grid(t0, t1, beat if s.mood == "high" else 2 * beat)):
            out.append((t, _ring(sides, radius, 90 + spin * turn * k, 2.0, 0.2,
                                 ("env_left", "env_right")[k // 4 % 2])))
    elif name == "gates":
        lean = rng.choice((1.0, 1.6))
        for k, t in enumerate(music.grid(t0, t1, 2 * beat)):
            x = 4.8 + 0.6 * (run % 3)
            tilt = lean * (1 if (k + run) % 2 else -1)
            color = ("wall", "env_left")[k % 2]
            out.append((t, [_Piece(bar(side * x, 0.0, side * (x + tilt), 7.0, 0.3), color) for side in (-1, 1)]
                        + [_Piece(bar(-x - tilt, 7.2, x + tilt, 7.2 + 0.4 * tilt, 0.2), color)]))
    elif name == "posts":
        count = 3 + run % 2
        for k, t in enumerate(music.grid(t0, t1, beat if s.mood == "high" else 2 * beat)):
            pieces = []
            for i, share in enumerate(music.bands(t, count)):
                for side, color in ((-1, "env_left"), (1, "env_right")):
                    x = side * (4.0 + 0.9 * i)
                    pieces.append(_Piece(bar(x, 0.0, x, 0.6 + 5.4 * share, 0.3), color,
                                         duration_s=min(0.3 * beat, 0.2), appear="pop"))
            out.append((t, pieces))
    elif name == "ribbons":
        step = beat / 2 if s.mood == "high" else beat
        wide = 7.0 + run % 2

        def point(t: float, k: int) -> tuple[float, float]:
            return spin * wide * math.cos(math.pi * k / 8), 5.2 + 3.5 * music.loudness(t, beat)

        for k, t in enumerate(music.grid(t0, t1, step)):
            (x0, y0), (x1, y1) = point(t, k), point(t + step, k + 1)
            out.append((t, [_Piece(bar(x0, y0, x1, y1, 0.18), "env_left", length=1.0),
                            _Piece(bar(-x0, y0, -x1, y1, 0.18), "env_right", length=1.0)]))
    elif name == "spiral":
        slots = music.grid(t0, t1 - 0.25 * beat, beat / 2)
        for k, t in enumerate(slots):
            climb = k / max(len(slots) - 1, 1)
            radius = 11.0 - 4.5 * climb
            pieces = []
            for start, color in ((0.0, "env_left"), (180.0, "env_right")):
                a = math.radians(start + spin * 25.0 * k)
                x, y = radius * math.cos(a), 3.0 + radius * math.sin(a)
                half = 0.6 + climb
                pieces.append(_Piece(bar(x + half * math.sin(a), y - half * math.cos(a),
                                         x - half * math.sin(a), y + half * math.cos(a), 0.35), color,
                                     length=0.6))
            out.append((t, pieces))
    elif name == "chevrons":
        for k, t in enumerate(music.grid(t0, t1, beat)[:8]):
            apex = 8.0 + 0.5 * (k % 4)
            color = ("boost_left", "boost_right")[k % 2]
            out.append((t, [_Piece(bar(side * 7.5, apex - 3.0, 0.0, apex, 0.35), color, appear="pop")
                            for side in (-1, 1)]))
            if k % 4 == 0:
                out.append((t + beat / 2, _ring(8, 9.5 + run % 2, 22.5, 2.0, 0.12, "white")))
    elif name == "shards":
        step = (4 if s.mood == "quiet" else 2) * beat
        x, y, angle = rng.uniform(6.0, 9.0), rng.uniform(2.0, 7.0), rng.uniform(-60.0, 60.0)
        for k, t in enumerate(music.grid(t0, t1, step)):
            side = -1 if (k + run) % 2 else 1
            px, py = side * (x + 0.3 * k % 3), y + 0.25 * k
            a = math.radians(angle + 8.0 * k)
            out.append((t, [_Piece(bar(px, py, px - 1.8 * math.sin(a), py + 1.8 * math.cos(a), 0.14), "wall",
                                   duration_s=min(step, 0.8), length=0.2)]))
    elif name == "rain":  # thin bullets all around the window
        for k, t in enumerate(_rain_steps(s, music)):
            pieces = []
            for side in (-1, 1):
                for _ in range(2 if music.sound.strength(t) == 2 else 1):
                    x, y = rng.uniform(3.6, 8.5), rng.uniform(0.2, 6.5)
                    if rng.random() < 0.25:
                        x, y = rng.uniform(0.2, 3.4), rng.uniform(4.8, 7.5)  # over the head
                    pieces.append(_Piece((side * x - 0.06, y, 0.12, 0.12, 0.0),
                                         "white" if k % 8 == 0 else ("env_left", "env_right")[side > 0],
                                         length=rng.uniform(2.0, 4.0)))
            out.append((t, pieces))
    return out


def add_wall_art(notes: Sequence[Note], mel: np.ndarray, bpm: float, offset_s: float, duration_s: float,
                 seed: int, nps: float, palette: Palette | None, styles: Sequence[str] = (), *,
                 shows: Sequence[Show] = ()) -> tuple[list[ArtWall], dict]:
    """(Noodle Extensions walls around the track, walls per structure).

    Colours come from the palette, brighter where the music is louder; None keeps the game's own."""
    if bpm <= 0 or len(notes) < 2 or not np.size(mel):
        return [], {}
    music = _Music(notes, mel, bpm, offset_s, duration_s)
    sections = _sections(music)
    song = f"art/{seed}/{duration_s:.2f}/{bpm:.2f}"
    song_rng = random.Random(song)
    taste = {n: song_rng.choice((0.2, 1.0, 3.0)) for n in ART_FIGURES}
    figures = _figures_by_type(sections, _ART_POOLS, "spiral", taste,
                               random.Random(f"{song}/{nps:.2f}/{','.join(styles)}"))
    rains = _rains(sections, music, bpm)
    hidden = [(s.start_s - SHOW_CLEAR_S, s.end_s + SHOW_CLEAR_S) for s in shows]

    steps: list[tuple[float, str, list[_Piece]]] = []
    for n, s in enumerate(sections):
        if s.kind < 0:
            continue
        # the same type draws from the same stream, so it looks alike when it comes back
        rng = random.Random(f"{song}/{s.kind}")
        name = "rain" if n in rains else figures[s.kind]
        made = [(t, name, p) for t, p in _art_figure(name, s, s.run, music, rng)]
        if s.drop:
            accents = _art_figure("chevrons", s, s.run, music, rng)
            until = max((t for t, _ in accents), default=s.start_s) + 0.5 * music.beat_s
            made = [m for m in made if m[0] > until] + [(t, "chevrons", p) for t, p in accents]
        steps += made

    ready: list[tuple[float, str, list[tuple[_Piece, float]]]] = []
    for t, name, pieces in sorted(steps, key=lambda m: m[0]):
        fitting = []
        for p in pieces:
            d = min(p.duration_s, music.limit - t)
            if (t >= 0 and d >= 0.05 and is_clear(*p.shape) and _free(t, t + d, hidden)
                    and _free(t, t + d, music.silent)):
                fitting.append((p, d))
        if fitting:
            ready.append((t, name, fitting))
    # over the limit: whole steps go, spread evenly, so what stays is complete
    total = sum(len(f) for _, _, f in ready)
    share = min(ART_MAX / total, 1.0) if total else 1.0

    ends: list[float] = []
    walls: list[ArtWall] = []
    report: dict[str, int] = {}
    budget = 0.0
    for t, name, fitting in ready:
        budget += share * len(fitting)
        ends = [e for e in ends if e > t - 1.0]
        if len(fitting) > budget + 1e-9 or len(ends) + len(fitting) > ART_ALIVE:
            continue
        if len(walls) + len(fitting) > ART_MAX:
            break
        budget -= len(fitting)
        bright = 0.5 + 0.5 * music.loudness(t, music.beat_s)
        for p, d in fitting:
            color = None
            if palette is not None:
                rgb = _WHITE if p.color == "white" else getattr(palette, p.color)
                color = tuple(round(c * bright, 3) for c in rgb)
            walls.append(ArtWall(t, t * bpm / 60.0, d, d * bpm / 60.0, *p.shape[:4], p.length,
                                 p.shape[4], color, p.appear))
            ends.append(t + d)
        report[name] = report.get(name, 0) + len(fitting)
    return walls, report
