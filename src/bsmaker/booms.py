"""The few huge hits of a song that are felt as events, like a drop after a breakdown."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from bsmaker.formats.events import FRAMES_PER_SECOND

MAX_BOOMS = 3
_GAP_S = 16.0
_LOW_BANDS = 8
_GUARD_S = 0.06  # the frame window smears a hit backwards
_HIT_PAST_S, _HIT_NOW_S = 4.0, 0.2
_JUMP_PAST_S, _JUMP_NOW_S = 3.0, 0.8
_HIT_MIN = 1.8  # nats; 1 nat is 4.3 dB
_JUMP_MIN, _JUMP_HIT_MIN = 1.3, 1.0
_JUMP_WEIGHT = 1.2
_LIFT_PAST_S, _LIFT_NOW_S, _LIFT_MIN = 2.0, 1.0, 0.6
_OUTLIER_MADS = 3.5
_FULL_STRENGTH = 5.0
_SNAP_S = 0.03


@dataclass(frozen=True)
class Boom:
    time_s: float
    strength: float  # 0..1


def _frames(seconds: float) -> int:
    return max(1, round(seconds * FRAMES_PER_SECOND))


def _past(x: np.ndarray, seconds: float, percent: float) -> np.ndarray:
    """For each frame the percentile of the seconds before it, without the guard."""
    guard, size = _frames(_GUARD_S), _frames(seconds)
    padded = np.concatenate([np.full(size + guard, x[0]), x[:-guard]])
    windows = sliding_window_view(padded, size)[: len(x)]
    step = 2048  # keeps the memory small
    return np.concatenate([np.percentile(windows[i:i + step], percent, axis=1) for i in range(0, len(x), step)])


def _past_mean(x: np.ndarray, seconds: float) -> np.ndarray:
    """For each frame the mean of the seconds before it, without the guard."""
    guard, size = _frames(_GUARD_S), _frames(seconds)
    padded = np.concatenate([np.full(size + guard, x[0]), x[:-guard]])
    return sliding_window_view(padded, size)[: len(x)].mean(axis=1)


def _ahead(x: np.ndarray, seconds: float) -> np.ndarray:
    """For each frame the window that starts on it."""
    size = _frames(seconds)
    return sliding_window_view(np.concatenate([x, np.full(size - 1, x[-1])]), size)


def find_booms(mel: np.ndarray, notes_s: Sequence[float], beat_s: float) -> list[Boom]:
    """At most three huge hits, in time order. `mel` is the natural-log mel (frames, 80)."""
    if len(notes_s) == 0 or len(mel) < _frames(_HIT_PAST_S + 1.0) or beat_s <= 0:
        return []
    mel = np.asarray(mel, np.float32)
    first = max(0, min(_frames(min(notes_s)), len(mel) - 1))
    last = max(first + 1, min(_frames(max(notes_s)) + 1, len(mel)))
    level = mel.mean(axis=1)[first:last]
    # silence is clamped, or any soft sound after it would look like a huge jump
    floor = max(np.percentile(level, 10) - 2.0, np.percentile(level, 90) - 7.0)
    clamped = np.maximum(mel, floor)
    full, low = clamped.mean(axis=1), clamped[:, :_LOW_BANDS].mean(axis=1)

    hit = _ahead(low, _HIT_NOW_S).max(axis=1) - _past(low, _HIT_PAST_S, 90)
    jump = _ahead(full, _JUMP_NOW_S).mean(axis=1) - _past(full, _JUMP_PAST_S, 75)
    score = np.maximum(hit, _JUMP_WEIGHT * jump)

    loud = np.flatnonzero(full > floor + 1.0)
    if not loud.size:
        return []
    # the start of the music is not a boom: there is nothing before it to compare with
    start = max(loud[0] + _frames(_HIT_PAST_S), first + _frames(2.0))
    bar = _frames(4 * beat_s)
    peaks = np.array([score[i:i + bar].max() for i in range(first, last, bar)])
    usual = np.median(peaks)
    outlier = usual + _OUTLIER_MADS * np.median(np.abs(peaks - usual))

    passes = (hit >= _HIT_MIN) | ((jump >= _JUMP_MIN) & (hit >= _JUMP_HIT_MIN))
    passes &= score >= outlier
    passes &= _ahead(low, 0.25).max(axis=1) >= np.percentile(low[first:last], 85)
    passes &= _ahead(full, 0.25).mean(axis=1) >= np.percentile(full[first:last], 60)
    # the song has to get louder, or the hit is one of many in an equally loud part
    lift = _ahead(full, _LIFT_NOW_S).mean(axis=1) - _past_mean(full, _LIFT_PAST_S)
    passes[:start] = False
    passes[last + _frames(2.0):] = False

    onset = np.maximum(np.diff(low, prepend=low[0]), 0) + 0.5 * np.maximum(np.diff(full, prepend=full[0]), 0)
    found: list[Boom] = []
    candidates = np.flatnonzero(passes)
    for i in candidates[np.argsort(-score[candidates], kind="stable")]:
        if len(found) == MAX_BOOMS:
            break
        a = max(0, i - _frames(0.15))
        frame = a + int(np.argmax(onset[a:i + _frames(_HIT_NOW_S + _GUARD_S)]))
        if lift[frame] < _LIFT_MIN:
            continue
        time = float(frame / FRAMES_PER_SECOND)
        near = min(notes_s, key=lambda t: abs(t - time))
        if abs(near - time) <= _SNAP_S:
            time = float(near)
        if all(abs(time - b.time_s) >= _GAP_S for b in found):
            found.append(Boom(time, float(min(1.0, score[i] / _FULL_STRENGTH))))
    return sorted(found, key=lambda b: b.time_s)
