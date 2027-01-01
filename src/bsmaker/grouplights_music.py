"""What the lamps of the group light environments play, taken straight from the music.

The kick, the snare, the hi-hats and the melody have their own lamps. They play the pattern that repeats
from bar to bar in a section, on the beat, not every sound that is found. How many lamps play and how
bright follows the loudness. A section that comes back looks the same. A build-up pulses faster and
brighter and goes dark for its last beat, and the drop lights every lamp of the picture.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence, Set
from dataclasses import dataclass, replace

import numpy as np

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Note
from bsmaker.wallart import Section, _Music, _sections

FLOOR = 0.3  # the two busiest lamps never drop below, so the stage is never black

KICK, SNARE, HATS, MELODY = "kick", "snare", "hats", "melody"
_BANDS = {KICK: (0, 10), MELODY: (14, 42), SNARE: (36, 64), HATS: (62, 80)}  # mel bands
_DECAY = {KICK: 0.8, SNARE: 0.6, HATS: 0.3, MELODY: 1.75}  # beats until a hit has faded
_WAVE = {KICK: 0.0, SNARE: 0.2, HATS: 0.0, MELODY: 0.6}    # beats a hit takes to run through a lamp
_POWER = {KICK: 1.0, SNARE: 1.0, HATS: 0.6, MELODY: 0.8}
_ORDER = {"quiet": (MELODY, KICK, HATS, SNARE), "calm": (MELODY, KICK, SNARE, HATS),
          "mid": (KICK, SNARE, MELODY, HATS), "high": (KICK, SNARE, MELODY, HATS)}
_SPACING = {1: 1.0, 2: 0.5, 3: 0.5}  # least beats between two hits of one lamp: no strobing
_SLOTS = 16  # a bar
_USUAL = 0.5  # a slot hit in this share of a section's bars belongs to its pattern
_STEPS = {1: {KICK: 4, SNARE: 4, HATS: 16, MELODY: 8}, 2: {KICK: 1, SNARE: 2, HATS: 2, MELODY: 2},
          3: {KICK: 1, SNARE: 1, HATS: 1, MELODY: 2}}  # which slots each instrument may use
_MOST = {KICK: 6, SNARE: 4, HATS: 8, MELODY: 4}  # hits a bar
_HALF_TIME_BPM = (145.0, 180.0)  # faster than the second: felt at half; between them the drums tell
_SNAP_S = 0.04  # a hit this near a note is moved onto it
_DARK_BEATS = 1.0  # before a drop
_SWAP_BEATS = 8
_BOOST_STAGE = 0.85
_ACCENT_STAGE = 0.6
_CALM = 0.4  # below this stage a part of the song counts as quiet
_WHITE = 0.6  # how loud a part is when its strongest hits flash white
_BETWEEN = 0.2  # what a full chorus glows between its hits, over that
_GLOW = 0.1  # of every lamp of the picture, also in the quiet parts
_LOUDNESS = 0.8  # a part that is this loud is never lit like a quiet one, whatever its rank in the song
_JUMP, _JUMP_SHARE, _APART = 0.5, 0.35, 20.0  # how much louder it gets where the song comes in; beats between two
_BEFORE, _ARRIVED, _STEP = 6, 0.65, 0.25  # beats looked at before a drop; shares of the way up: a loud beat, a jump
_BOOM_BEATS = 3.0  # until the flash of a boom has faded


@dataclass(frozen=True)
class Pulse:
    beat: float
    colour: int
    top: float  # brightness as a share of the lamp's own
    rest: float  # what it falls back to
    decay: float  # beats; 0 only sets the rest
    wave: float
    voice: str = ""  # the instrument, if one plays it
    count: int = 0  # which of its hits in the section
    white: bool = False  # it starts white and cools down to its colour
    pale: bool = False  # it is white all the time
    slow: bool = False  # it goes from the top, a rest of its own, over to the other one: no hit
    was: tuple[int, bool] | None = None  # the colour a slow one comes from, and whether that was white


def hits(mel: np.ndarray, lo: int, hi: int) -> list[tuple[float, float]]:
    """(time, strength from 0 to 1) of the onsets in these bands that stand out from what is around them."""
    part = np.asarray(mel, dtype=np.float32)[:, lo:hi]
    if part.shape[0] < 3 or not part.shape[1]:
        return []
    flux = np.concatenate(([0.0], np.maximum(np.diff(part, axis=0), 0.0).mean(axis=1)))
    peaks = np.flatnonzero((flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:]) & (flux[1:-1] > 0)) + 1
    if not peaks.size:
        return []
    half = int(FRAMES_PER_SECOND)
    total = np.concatenate(([0.0], np.cumsum(flux)))
    a, b = np.maximum(peaks - half, 0), np.minimum(peaks + half, flux.size)
    around = (total[b] - total[a]) / (b - a)
    top = max(float(np.percentile(flux[peaks], 97)), 1e-6)
    return [(float(p) / FRAMES_PER_SECOND, min(float(flux[p]) / top, 1.0))
            for p, mean in zip(peaks, around) if flux[p] > 1.8 * mean]


def light_beat(bpm: float, offset_s: float, kicks: Sequence[tuple[float, float]],
               snares: Sequence[tuple[float, float]] = ()) -> tuple[float, float]:
    """(length of the beat the lights count, time of one of them). At the real tempo the kick and the snare
    take turns; where both keep to the same every other beat, the song is felt at half of it."""
    beat = 60.0 / bpm

    def sides(found: Sequence[tuple[float, float]]) -> tuple[float, float]:
        on = [0.0, 0.0]
        for t, strength in found:
            k = round((t - offset_s) / beat)
            if abs(t - offset_s - k * beat) <= 0.05:
                on[k % 2] += strength
        return on[0], on[1]

    kick, snare = sides(kicks), sides(snares)
    side = int(kick[1] > kick[0])
    slow, fast = _HALF_TIME_BPM
    same = int(snare[1] > snare[0]) == side and kick[side] + snare[side] >= 0.58 * (sum(kick) + sum(snare)) > 0
    if bpm > fast or (bpm > slow and same):
        return 2 * beat, offset_s + side * beat
    return beat, offset_s


def _entries(music: _Music) -> list[tuple[float, bool]]:
    """(time, whether it is loud for this song) of the beats at which the song comes in much louder than it was."""
    beat = music.beat_s
    level = music.mel.mean(axis=1) + music.mel[:, :_BANDS[KICK][1]].mean(axis=1) if len(music.mel) else np.zeros(0)
    times = music.grid(4 * beat, music.limit - 4 * beat, beat)
    if not times:
        return []
    after = np.array([level[music.frames(t, t + 8 * beat)].mean() for t in times])
    jump = after - [level[music.frames(t - 4 * beat, t)].mean() for t in times]
    loud = float(np.percentile(after, 50))
    least = max(_JUMP, _JUMP_SHARE * float(jump.max()))
    out: list[tuple[float, bool]] = []
    for i in np.argsort(-jump, kind="stable"):
        if jump[i] < least:
            break
        if all(abs(times[i] - t) >= _APART * beat for t, _ in out):
            out.append((times[i], bool(after[i] >= loud)))
    return sorted(out)


def _with_entries(sections: Sequence[Section], music: _Music) -> list[Section]:
    """The sections come in steps of four bars. Where the song breaks in between, or a little beside, they do too."""
    out = list(sections)
    near, beat = 3.5 * music.beat_s, music.beat_s
    for t, loud in _entries(music):
        i = next((i for i, s in enumerate(out) if s.start_s <= t < s.end_s), None)
        if i is None:
            continue
        s = out[i]
        if i and t - s.start_s < near:
            out[i - 1], n = replace(out[i - 1], end_s=t), i
            out[n] = replace(s, start_s=t)
        elif i + 1 < len(out) and s.end_s - t < near:
            out[i], n = replace(s, end_s=t), i + 1
            out[n] = replace(out[n], start_s=t)
        elif t - s.start_s < beat or s.end_s - t < near:
            continue
        else:  # the first piece is still what came before, the second already what comes next, if that is louder
            before = out[i - 1] if i and out[i - 1].kind >= 0 and not out[i - 1].drop else s
            after = out[i + 1] if i + 1 < len(out) and out[i + 1].energy >= s.energy and not out[i + 1].build else s
            out[i:i + 1] = [replace(before, start_s=s.start_s, end_s=t, drop=False), replace(after, start_s=t, end_s=s.end_s)]
            n = i + 1
        if out[n].kind >= 0:
            out[n] = replace(out[n], drop=out[n].drop or loud, build=out[n].build and not loud)
            if out[n].drop and n + 1 < len(out) and out[n + 1].start_s - t < _APART * beat:  # that was found a little late
                out[n + 1] = replace(out[n + 1], drop=False)
    return out


def _landed(sections: Sequence[Section], music: _Music) -> list[Section]:
    """A drop begins with the beat from which the song stays loud: not with the breath before it, and not late."""
    out, beat = list(sections), music.beat_s
    if not len(music.mel):
        return out
    level = music.mel.mean(axis=1) + music.mel[:, :_BANDS[KICK][1]].mean(axis=1)
    for n in range(1, len(out)):
        s = out[n]
        if not s.drop or s.start_s - _BEFORE * beat < 0 or s.start_s + 9 * beat > music.limit:
            continue

        def heard(k: float, lasts: float) -> float:
            return float(level[music.frames(s.start_s + k * beat, s.start_s + (k + lasts) * beat)].mean())

        def step(k: int) -> float:
            return heard(k, 0.5) - heard(k - 1, 0.5)

        beats = {k: heard(k, 1.0) for k in range(-_BEFORE, 9)}
        full = float(np.median([beats[k] for k in range(1, 9)]))
        low = min(beats[k] for k in range(-4, 2))
        if full - low < _JUMP:
            continue
        there = low + _ARRIVED * (full - low)
        starts = [k for k in range(1 - _BEFORE, 5) if heard(k - 1, 0.5) < there <= heard(k, 0.5) and step(k) > _STEP * (full - low)
                  and all(beats[k + i] >= there for i in range(4))]
        k = min(starts, key=abs, default=0)
        t = s.start_s + k * beat
        if k and out[n - 1].start_s + 2 * beat < t < s.end_s - 2 * beat:
            out[n - 1], out[n] = replace(out[n - 1], end_s=t), replace(s, start_s=t)
    return out


def _stage(sections: Sequence[Section]) -> dict[int, float]:
    """Section type -> how much of the stage it gets, 0 to 1. Half of it is the rank among the song's
    types: in a song that is loud all the way through, the verse still leaves room for the chorus."""
    kinds: dict[int, list[float]] = {}
    for s in sections:
        if s.kind >= 0:
            kinds.setdefault(s.kind, []).append(s.energy)
    mean = {k: sum(v) / len(v) for k, v in kinds.items()}
    order = sorted(mean, key=lambda k: mean[k])
    top = max(len(order) - 1, 1)
    return {k: 0.5 * mean[k] + 0.5 * (i / top if len(order) > 1 else mean[k]) for i, k in enumerate(order)}


class Score:
    """The sections of a song and the hits of its instruments. Times are seconds, beats are felt beats."""

    def __init__(self, mel: np.ndarray, notes: Sequence[Note], bpm: float, offset_s: float,
                 duration_s: float, level: int = 2) -> None:
        self.beat_s, self.offset_s = felt_beat_s(bpm), offset_s
        self.sections: list[Section] = []
        self.stage: dict[int, float] = {}
        self.hits: dict[str, list[tuple[float, float]]] = {}
        if not notes or not np.size(mel):
            return
        self.music = _Music(notes, mel, bpm, offset_s, duration_s)
        found = {name: hits(self.music.mel, *bands) for name, bands in _BANDS.items()}
        self.music.beat_s, self.music.offset_s = light_beat(bpm, offset_s, found[KICK], found[SNARE])
        self.beat_s, self.offset_s = self.music.beat_s, self.music.offset_s
        self.music.limit = duration_s  # the lights stay with the song after the last note
        self.sections = _landed(_with_entries(_sections(self.music), self.music), self.music)
        self.stage = _stage(self.sections)
        times = np.array(sorted({n.time_s for n in notes}))
        self.hits = {name: self._groove(name, found[name], times, level) for name in _BANDS}

    def _groove(self, name: str, found: list[tuple[float, float]], notes: np.ndarray, level: int
                ) -> list[tuple[float, float]]:
        """The pattern an instrument repeats in each type of section, played in all of its bars."""
        bar = 4 * self.beat_s
        slot = bar / _SLOTS
        reach = min(0.045, slot / 2)
        bars: dict[int, list[tuple[float, float]]] = {}
        for s in self.sections:
            # the first section starts with the file, not on a bar
            first = self.offset_s + math.floor((s.start_s - self.offset_s) / bar + 1e-6) * bar
            for k in range(math.ceil((s.end_s - first) / bar - 1e-6) if s.kind >= 0 else 0):
                bars.setdefault(s.kind, []).append((first + k * bar, s.start_s, min(first + (k + 1) * bar, s.end_s)))
        at = np.array([t for t, _ in found])
        out: list[tuple[float, float]] = []
        for spans in bars.values():
            pattern = []
            for i in range(0, _SLOTS, _STEPS[level][name]):
                heard = []
                for start, begin, end in spans:
                    t = start + i * slot
                    a, b = np.searchsorted(at, (t - reach, t + reach))
                    if begin <= t < end:
                        heard.append(max((found[j][1] for j in range(a, b)), default=0.0))
                there = [h for h in heard if h > 0]
                if heard and len(there) >= _USUAL * len(heard):
                    pattern.append((sum(there) / len(there), len(there) / len(heard), i))
            best = sorted(pattern, key=lambda p: -p[0] * p[1])[:_MOST[name]]
            for start, begin, end in spans:
                for strength, _, i in best:
                    t = start + i * slot
                    if begin <= t < end - 1e-6:
                        near = min(notes, key=lambda n: abs(n - t))
                        out.append((float(near) if abs(near - t) <= _SNAP_S else t, strength))
        return sorted(out)

    def at(self, t: float) -> Section | None:
        return next((s for s in self.sections if s.start_s <= t < s.end_s), None)

    def boosted(self, s: Section) -> bool:
        return s.kind >= 0 and not s.build and (s.drop or self.stage[s.kind] >= _BOOST_STAGE)

    def boosts(self) -> list[tuple[float, bool]]:
        """(time, on): the palette's second pair of light colours is for the drops and the biggest parts."""
        out: list[tuple[float, bool]] = []
        for s in self.sections:
            on = self.boosted(s)
            if on != (out[-1][1] if out else False):
                out.append((s.start_s, on))
        return out


def _parts(units: Sequence[tuple[int, ...]], section: Section, seed: str) -> dict[tuple[int, ...], str]:
    """The lamps that play in a section, and the instrument each one follows."""
    order = list(units)
    random.Random(f"{seed}:{section.kind}").shuffle(order)
    if not order:
        return {}
    instruments = _ORDER.get(section.mood, _ORDER["mid"])
    if len(order) < 3:  # few lamps: what matters most
        return dict(zip(order, instruments))
    return {unit: instruments[i % 4] for i, unit in enumerate(order)}


def _white(instrument: str, shine: float, since_s: float, beat_s: float) -> bool:
    """In the loud parts the snare and the first kick of a bar flash white."""
    if shine < _WHITE:
        return False
    return instrument == SNARE or instrument == KICK and abs((since_s / beat_s + 0.25) % 4 - 0.25) < 0.25


def main_colour(seed: str, kind: int, first_colour: int) -> int:
    """The colour that leads in the sections that sound alike."""
    return (first_colour + random.Random(f"{seed}:look:{kind}").randrange(2)) % 2


def lamp_pulses(score: Score, units: Sequence[tuple[int, ...]], always: Sequence[Set[int]], lit: Sequence[Set[int]],
                level: int, seed: str, first_colour: int, gain: Callable[[int, bool], float],
                accents: Set[int] = frozenset(), booms: Sequence[float] = ()) -> dict[int, list[Pulse]]:
    """Group id -> its pulses in order; `beat` is in light beats from the start of the song.

    `always`: per section, the lamps that do not go out. `lit`: per section, the lamps its picture lights.
    `gain`: how much of its brightness a colour gets, with the palette's second colours on or not.
    `accents`: flames, kept for the drops, the booms and the first beat of the bars in the loudest parts.
    `booms`: the times (s) when every lamp of the picture flashes together."""
    out: dict[int, list[Pulse]] = {g: [] for unit in units for g in unit}
    if not score.sections:
        return out
    music = score.music
    beat_s = music.beat_s

    def rest(g: int, energy: float) -> float:
        # any light at all sets a flame off, and what this picture does not light may hang in front of the track
        if g in accents or g not in lit[n]:
            return 0.0
        # a chorus glows between its hits too, and while the song plays nothing goes all black
        glow = _GLOW + _BETWEEN * energy ** 1.5 if energy > 0 else 0.0
        return FLOOR + glow if g in always[n] else glow

    n = 0

    def add(g: int, t: float, colour: int, top: float, energy: float, decay: float, wave: float,
            voice: str = "", count: int = 0, white: bool = False) -> None:
        low = rest(g, energy)
        out[g].append(Pulse(t / beat_s, colour, max(top, low), low, decay, wave, voice, count, white))

    for n, s in enumerate(score.sections):
        here_units = [u for u in (tuple(g for g in unit if g in lit[n]) for unit in units) if u]
        boosted = score.boosted(s)
        after = score.sections[n + 1] if n + 1 < len(score.sections) else None
        energy = score.stage.get(s.kind, 0.0)
        shine = max(energy, _LOUDNESS * s.energy) if s.kind >= 0 else 0.0
        main = main_colour(seed, s.kind, first_colour)
        special = [u for u in here_units if set(u) <= accents]
        parts = {} if s.kind < 0 else _parts([u for u in here_units if u not in special], s, seed)
        coloured = [u for u in (tuple(g for g in unit if g not in accents) for unit in here_units) if u]
        breathes = s.kind < 0 and not any(b.kind >= 0 for b in score.sections[:n])
        dark = s.end_s - _DARK_BEATS * beat_s if after is not None and after.drop else s.end_s

        def colour(t: float, instrument: str) -> int:
            swap = int((t - s.start_s) / beat_s / _SWAP_BEATS + 1e-6) if s.mood in ("mid", "high") else 0
            return (main + swap + (instrument in (SNARE, HATS))) % 2

        for unit in units:  # what the lamps fall back to here
            for g in unit:
                add(g, s.start_s, main, 0.0, shine, 0.0, 0.0)
                if dark < s.end_s:
                    add(g, dark, main, 0.0, 0.0, 0.0, 0.0)
        if s.kind < 0:  # before the song has begun, and while its end rings: a third of the lamps at a time
            k, many = 0, max(1, math.ceil(len(coloured) / 3))
            while coloured and (t := s.start_s + 2 * k * beat_s) < s.end_s - 0.5 * beat_s:
                loud = music.loudness(t, 1.0)
                if breathes or loud > 0.05:
                    c = (main + k // 4) % 2
                    for i in range(many):
                        for g in coloured[(k * many + i) % len(coloured)]:
                            add(g, t, c, gain(c, False) * (0.6 + 0.3 * loud), 0.1 if breathes else 0.0, 4.0, 0.5)
                k += 1

        if s.drop:
            for unit in here_units:
                for g in unit:
                    add(g, s.start_s, main, gain(main, boosted), shine, 2.0, 0.0, white=True)

        if s.build:
            length = s.end_s - s.start_s
            goal = 0.3 + 0.7 * (score.stage.get(after.kind, 0.0) if after is not None else 0.0)
            t, k = s.start_s, 0
            while t < dark - 1e-6:
                done = (t - s.start_s) / length
                step = 1.0 if done < 0.5 else 0.5 if done < 0.75 or level < 3 else 0.25
                for i, unit in enumerate(coloured):
                    for j, g in enumerate(unit):
                        if done < 0.5 and not any(set(unit) <= set(u) for u in parts):
                            continue
                        if step == 1.0 or (i + j + k) % 2 == 0:
                            c = (main + k // 4) % 2
                            add(g, t, c, gain(c, boosted) * min(0.3 + goal * done ** 1.5, 1.0),
                                goal * done, step, 0.0)
                t += step * beat_s
                k += 1
            continue

        if energy >= _ACCENT_STAGE and s.mood in ("mid", "high"):
            k = math.ceil((s.start_s - music.offset_s) / (4 * beat_s) - 1e-6)
            while special and (t := music.offset_s + k * 4 * beat_s) < dark - 1e-6:
                for g in special[k % len(special)]:
                    add(g, t, main, gain(main, boosted), shine, _DECAY[MELODY], 0.0)
                k += 1

        if s.kind >= 0 and energy < _CALM:  # few instruments, so what they leave over glows in turns
            idle = [u for u in coloured if not any(set(u) <= set(p) for p in parts)] or coloured
            for k in range(math.ceil((dark - s.start_s) / (2 * beat_s) - 0.25)):
                t = s.start_s + 2 * k * beat_s
                for i in range(math.ceil(len(idle) / 3)):
                    for g in idle[(k * math.ceil(len(idle) / 3) + i) % len(idle)]:
                        c = (main + k // 4) % 2
                        add(g, t, c, gain(c, boosted) * (0.5 + 0.3 * music.loudness(t, 1.0)), shine, 4.0, 0.5)

        for unit, instrument in parts.items():
            turn = 0
            for t, strength in score.hits[instrument]:
                if not s.start_s - 1e-6 <= t < dark:
                    continue
                # in the loudest parts every instrument shines with all it has
                power = _POWER[instrument] + (1 - _POWER[instrument]) * max(0.0, (shine - 0.6) / 0.4)
                top = power * (0.5 + 0.5 * shine ** 1.3) * (0.75 + 0.25 * music.loudness(t, 1.0)) * (0.75 + 0.25 * strength)
                # hi-hats and melody go from side to side, kick and snare light both sides
                c = colour(t, instrument)
                sides = unit if instrument in (KICK, SNARE) else (unit[turn % len(unit)],)
                for g in sides:
                    add(g, t, c, gain(c, boosted) * min(top, 1.0), shine, _DECAY[instrument], _WAVE[instrument],
                        instrument, turn // (len(unit) // len(sides)), _white(instrument, shine, t - s.start_s, beat_s))
                turn += 1

    for t in booms:
        n = next((i for i, s in enumerate(score.sections) if s.start_s <= t < s.end_s), None)
        if n is None or score.sections[n].kind < 0:
            continue
        s, boosted = score.sections[n], score.boosted(score.sections[n])
        main = main_colour(seed, s.kind, first_colour)
        for g in (g for unit in units for g in unit if g in lit[n]):
            # nothing right before it takes its place, and it may ring out
            until = min(t / beat_s + _BOOM_BEATS, s.end_s / beat_s - 1e-6)
            out[g] = [p for p in out[g] if not p.decay or not t / beat_s - _SPACING[level] < p.beat < until]
            add(g, t, main, gain(main, boosted), score.stage.get(s.kind, 0.0), _BOOM_BEATS, 0.0, white=True)

    n = len(score.sections) - 1
    last = score.sections[-1]
    for g in out:
        out[g].append(Pulse(last.end_s / beat_s, first_colour, rest(g, 0.0), rest(g, 0.0), 0.0, 0.0))
        out[g] = _spaced(out[g], _SPACING[level])
    return out


def _spaced(pulses: list[Pulse], spacing: float) -> list[Pulse]:
    """In order, with room between them: of two too close together the brighter one stays. What goes darker is
    always kept, so a lamp that is off in the next part does not ring out into it."""
    out: list[Pulse] = []
    for p in sorted(pulses, key=lambda p: (p.beat, p.decay)):
        if out and p.beat - out[-1].beat < spacing - 1e-6:
            if p.decay and (not out[-1].decay or p.top > out[-1].top + 0.2) and (
                    len(out) < 2 or p.beat - out[-2].beat >= spacing - 1e-6):
                out[-1] = p
            elif p.decay and not out[-1].decay and p.top > out[-2].top + 0.2 and (
                    len(out) < 3 or p.beat - out[-3].beat >= spacing - 1e-6):
                out[-2:] = [p]  # it hits right where the lamp was turned down
            elif not p.decay and out[-1].decay and p.rest < out[-1].rest - 1e-6 and p.beat > out[-1].beat + 1e-6:
                out.append(p)
            elif not p.decay:  # a new rest level reaches the pulse before it
                out[-1] = replace(out[-1], rest=p.rest)
            continue
        out.append(p)
    return out
