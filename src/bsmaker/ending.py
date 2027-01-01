"""How a song ends, and an end of the map that fits it.

The models stop wherever the last events happen to fall, often on single notes seconds apart in the
music's tail. `find_ending` looks for the last real hit and for how the song goes on from there;
`finish` closes the notes there with both hands. Nothing before the ending is touched.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bsmaker.audio.beats import felt_beat_s, to_beats
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Note
from bsmaker.playability.checker import check_exact
from bsmaker.playability.config import PlayabilityConfig

STOP, RING, FADE, JINGLE = "stop", "ring", "fade", "jingle"

# Tuned on the last notes of 125 human maps: neither early nor late on average.
_STRENGTH, _LEVEL_DB = 0.55, -12.0
_TAG_STRENGTH, _TAG_LEVEL_DB = 0.4, -24.0  # the quieter hits of a closing jingle
_TAG_GAP_S = 1.6  # least hits a second apart, or it is only the sound dying away
_TAG_MAX_HITS = 9  # more than this is the song still playing, only quieter
_HEARD_DB = 40.0
_FADE_DB = 5.0  # drop of the usual level over the last seconds of a fade-out

_SAME_S = 0.1  # a note this near the last hit is the note of that hit
_BIG_STRENGTH, _BIG_LEVEL_DB, _BIG_GAP_S = 0.8, -9.0, 4.5  # a last chord worth waiting for
_STILL_STRENGTH = 0.25
_TURN_S = 1.0  # time enough to turn the hand back for the last swing
_CLUSTER = 4  # fewer notes than this after a long gap are leftovers
_LOOK_BACK_S = 40.0
_NEAR_NOTES = 40
_UP, _DOWN = 0, 1


@dataclass(frozen=True)
class Hit:
    time_s: float
    strength: float  # 1: as strong as the song's strong hits
    level_db: float  # against the song's loud parts


@dataclass(frozen=True)
class Ending:
    kind: str
    last_s: float
    tag: tuple[float, ...]  # the hits of a closing jingle, `last_s` among them
    hits: tuple[Hit, ...]


def _levels_and_hits(mel: np.ndarray) -> tuple[np.ndarray, list[Hit]]:
    m = np.asarray(mel, dtype=np.float32)
    level = 10.0 * np.log10(np.exp(m).sum(axis=1) + 1e-9)
    level -= np.percentile(level, 80)
    # what lies far below the loud parts is not heard, however sudden it is
    m = np.maximum(m, np.percentile(m, 90) - _HEARD_DB * np.log(10) / 10)
    flux = np.concatenate(([0.0], np.maximum(np.diff(m, axis=0), 0.0).mean(axis=1)))
    wide = 9
    padded = np.pad(flux, wide, constant_values=-1.0)
    top = np.lib.stride_tricks.sliding_window_view(padded, 2 * wide + 1).max(axis=1)
    peaks = np.flatnonzero((flux == top) & (flux > 0))
    if not peaks.size:
        return level, []
    strong = max(float(np.percentile(flux[peaks], 80)), 1e-6)
    return level, [Hit(float(k) / FRAMES_PER_SECOND, float(flux[k]) / strong, float(level[k:k + 13].max()))
                   for k in peaks]


def find_ending(mel: np.ndarray, bpm: float, offset_s: float) -> Ending | None:
    """How the song ends, or None where nothing in it is a clear hit."""
    if np.shape(mel)[0] < 5 * FRAMES_PER_SECOND:
        return None
    level, hits = _levels_and_hits(mel)
    real = [h for h in hits if h.strength >= _STRENGTH and h.level_db >= _LEVEL_DB]
    if not real:
        return None
    last = real[-1].time_s

    def mean(a: float, b: float) -> float:
        part = level[max(int(a * FRAMES_PER_SECOND), 0):max(int(b * FRAMES_PER_SECOND), 0)]
        return float(part.mean()) if part.size else -90.0

    after = [h for h in hits if h.time_s > last and h.strength >= _TAG_STRENGTH and h.level_db >= _TAG_LEVEL_DB]
    # a fade-out: already quieter before the last hit, and the beat goes on under it
    if mean(last - 3, last) < mean(last - 14, last - 9) - _FADE_DB and mean(last + 1, last + 4) > -35.0:
        bar = 4 * felt_beat_s(bpm) if bpm > 0 else 0.0
        if bar:
            last = offset_s + np.floor((last + _SAME_S - offset_s) / bar) * bar
        return Ending(FADE, float(last), (), tuple(hits))
    tag: list[float] = []
    for h in after:
        if h.time_s - (tag[-1] if tag else last) > _TAG_GAP_S:
            break
        tag.append(h.time_s)
    if len(tag) > _TAG_MAX_HITS:
        last = after[-1].time_s
    elif len(tag) >= 3:
        return Ending(JINGLE, tag[-1], tuple(tag), tuple(hits))
    return Ending(STOP if mean(last + 0.8, last + 1.6) < -25.0 else RING, last, (), tuple(hits))


def _times(notes: Sequence[Note]) -> list[float]:
    return sorted({n.time_s for n in notes})


def _body_end(times: Sequence[float], beat_s: float) -> tuple[float, float]:
    """(where the steady playing ends, the longest gap that still belongs to it)."""
    recent = [t for t in times if t >= times[-1] - _LOOK_BACK_S]
    gaps = np.diff(recent)
    limit = max(1.7, 3.2 * beat_s, 3.0 * float(np.median(gaps)) if gaps.size else 0.0)
    k = len(times) - 1
    for i in range(len(times) - 1, 0, -1):
        if times[i] < times[-1] - _LOOK_BACK_S:
            break
        if times[i] - times[i - 1] > limit and k - i + 1 < _CLUSTER:
            k = i - 1
    return times[k], limit


def _final_time(times: Sequence[float], ending: Ending, beat_s: float) -> float:
    body, limit = _body_end(times, beat_s)
    end = ending.last_s
    played = sum(end + _SAME_S < t <= body for t in times)
    if ending.kind != FADE and played >= _CLUSTER:  # steady notes go on: so does the song, if it is still loud
        end = max([h.time_s for h in ending.hits if end < h.time_s <= body + 2.2 * beat_s
                   and h.strength >= _STILL_STRENGTH and h.level_db >= _BIG_LEVEL_DB], default=end)
        end = body if abs(end - body) <= 2 * _SAME_S else end
    if end <= body + limit:
        return end
    big = [h for h in ending.hits if abs(h.time_s - end) < _SAME_S
           and h.strength >= _BIG_STRENGTH and h.level_db >= _BIG_LEVEL_DB]
    if ending.kind == JINGLE or (big and end - body <= _BIG_GAP_S):
        return end
    # the music plays on without notes: close on the hit that ends the last phrase
    near = [h for h in ending.hits if body - _SAME_S <= h.time_s <= body + 2.2 * beat_s
            and h.strength >= _STRENGTH and h.level_db >= _LEVEL_DB]
    return max(near, key=lambda h: h.strength).time_s if near else body


def _ways(hands: Sequence[int]) -> list[tuple[tuple[int, int, int], ...]]:
    """(x, y, direction) for each of the hands, the most natural last swings first."""
    left = {_DOWN: ((1, 0), (0, 0), (0, 1)), _UP: ((1, 2), (0, 2), (0, 1))}
    right = {_DOWN: ((2, 0), (3, 0), (3, 1)), _UP: ((2, 2), (3, 2), (3, 1))}
    side = {0: left, 1: right}
    if len(hands) == 1:
        return [((*cell, d),) for d in (_DOWN, _UP) for cell in side[hands[0]][d]]
    return [((*left[a][i], a), (*right[b][i], b))
            for a, b in ((_DOWN, _DOWN), (_UP, _UP), (_DOWN, _UP), (_UP, _DOWN)) for i in range(3)]


def _place(notes: list[Note], t: float, hands: Sequence[int], bpm: float, cfg: PlayabilityConfig
           ) -> list[Note] | None:
    """The notes with one more for each of the hands at `t`, or None where no swing fits."""
    earlier = [n for n in notes if n.time_s <= t][-_NEAR_NOTES:]
    near = earlier + [n for n in notes if n.time_s > t]
    before = check_exact(near, cfg)
    rested = all(t - n.time_s >= _TURN_S for n in earlier if n.color in hands)
    for soft_too in ((False,) if rested else (True, False)):  # first without turning the hand back
        for way in _ways(hands):
            new = [Note(t, float(to_beats(t, bpm)), x, y, hand, d) for hand, (x, y, d) in zip(hands, way)]
            now = check_exact(near + new, cfg)
            if len(now.hard) <= len(before.hard) and (not soft_too or len(now.soft) <= len(before.soft)):
                return sorted(notes + new, key=lambda n: (n.time_s, n.color))
    return None


def _on_grid(t: float, bpm: float, offset_s: float) -> float:
    step = felt_beat_s(bpm) / 4
    slot = offset_s + round((t - offset_s) / step) * step
    return slot if abs(slot - t) <= 0.05 else t


def finish(notes: Sequence[Note], ending: Ending | None, bpm: float, offset_s: float,
           cfg: PlayabilityConfig) -> list[Note]:
    """The notes with a proper end. Notes before the ending stay exactly as they are."""
    notes = sorted(notes, key=lambda n: (n.time_s, n.color))
    if ending is None or bpm <= 0 or len(notes) < 2 * _CLUSTER:
        return notes
    beat_s = felt_beat_s(bpm)
    times = _times(notes)
    end = _final_time(times, ending, beat_s)
    if end < times[0] + _LOOK_BACK_S / 2:
        return notes
    body, _ = _body_end(times, beat_s)
    here = [t for t in times if abs(t - end) <= _SAME_S]
    last = min(here, key=lambda t: abs(t - end)) if here else _on_grid(end, bpm, offset_s)

    tag = [t for t in ending.tag if t < last - _SAME_S] if ending.kind == JINGLE else []
    start = tag[0] - _SAME_S if tag else body + 1e-6

    def kept(n: Note) -> bool:
        if n.time_s == last:
            return True
        if n.time_s > last - (0 if n.time_s <= body else _SAME_S):
            return False
        return n.time_s < start or any(abs(n.time_s - t) <= _SAME_S for t in tag)

    out = [n for n in notes if kept(n)]
    for t in tag:  # one note on every hit of the jingle, the hands taking turns
        if all(abs(n.time_s - t) > 0.2 for n in out) and last - t > 0.2:
            before = [n for n in out if n.time_s < t]
            hand = 1 - before[-1].color if before else 1
            out = _place(out, _on_grid(t, bpm, offset_s), (hand,), bpm, cfg) or out

    missing = [h for h in (0, 1) if all(n.color != h for n in out if n.time_s == last)]
    if missing:
        for hands in ([missing] if len(missing) == 1 else [missing, [1], [0]]):
            done = _place(out, last, hands, bpm, cfg)
            if done is not None:
                return done
    return out
