"""Beat grid detection and snapping of note times to the grid."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from bsmaker.audio.decode import SAMPLE_RATE

MIN_STEADY_BEATS = 16
MAX_STEADY_RESIDUAL_S = 0.020

ENV_HOP = 256
ENV_FPS = SAMPLE_RATE / ENV_HOP
MIN_AUDIO_S = 30.0
BPM_SEARCH_REL = 0.03  # search seed tempo +-3%
BPM_STEP_REL = 0.0001  # in steps of 0.01% of the seed
BPM_COARSE_STEP_REL = 0.0003  # first pass; its best is then refined at BPM_STEP_REL
COARSE_PHASE_S = 0.010
FINE_PHASE_S = 0.001
SEG_PHASE_S = 0.005
N_SEGMENTS = 4
MIN_CONTRAST = 1.5
MAX_SEGMENT_DEV_S = 0.030
# Lag of the onset-strength envelope behind the true beat: the median
# measured on 80 validation songs.
ENV_LAG_S = 0.030

# librosa's seed tempo is often 2/3 or 1/2 of the mappers' one. Thresholds tuned on 100 val songs
# with one constant tempo.
OTHER_RATIOS = (2 / 3, 1.5)  # no 0.5: a half tempo often has a higher comb mean than the true one
CANDIDATE_BPM = (60.0, 345.0)
# A tempo in a 2:3 relation to the true one is about as strong at thirds of its beat as on it.
ALIAS_THIRD_RATIO = 0.5
# Double a slow tempo when the middle of its beat carries onsets too. Above this BPM a half tempo
# looks like a true one with strong off-beats, so it is left alone.
DOUBLE_BELOW_BPM = 100.0
DOUBLE_MIN_MID_RATIO = 0.3
MAX_SEGMENT_DEV_BEATS = 0.08  # tighter than MAX_SEGMENT_DEV_S above 160 BPM
# A tempo other than the seed's must peak on the beat in every part of the song, not only on average.
MIN_MOVED_SEG_CONTRAST = 1.2
MAX_FELT_BPM = 220.0  # above this, rules that count beats (lights, walls, bars) count every other one

# Snapping of predicted events (tuned on 80 val songs: F1@10 ms 0.458 -> 0.629, F1@25 ms -0.003).
SNAP_DIVISIONS = (4, 3)  # per beat, coarse first; human notes: 71-82% on 1/4, ~2-3% on 1/3
SNAP_MAX_SHIFT_S = 0.045
# Two events closer than this are one hit split in two (left and right hand a few ms apart).
MERGE_GAP_S = 0.070
MERGE_MAX_QUARTER = 0.9  # but never merge 1/4-beat streams of very fast songs
SNAP_MAX_STEP_FRACTION = 0.45  # never move more than this share of the smallest step
SNAP_FINER_MARGIN_S = 0.008  # the 1/3 point must be this much closer than the 1/4 point
ALIGN_SIGMA_S = 0.015  # width of the event-to-grid score
ALIGN_STEP_S = 0.001
ALIGN_MIN_EVENTS = 8


@dataclass(frozen=True)
class Grid:
    bpm: float
    offset_s: float
    steady: bool


def fit_grid(beat_times_s: np.ndarray) -> Grid:
    """Least-squares line through beat index -> time."""
    t = np.asarray(beat_times_s, dtype=np.float64).ravel()
    if len(t) < 2:
        return Grid(120.0, 0.0, False)
    fallback_interval = float(np.median(np.diff(t)))
    if not fallback_interval > 0:
        return Grid(120.0, 0.0, False)
    # beat index from the time, so a missed beat does not shift later indices
    steps = np.maximum(1.0, np.round(np.diff(t) / fallback_interval))
    k = np.concatenate(([0.0], np.cumsum(steps)))
    slope, intercept = np.polyfit(k, t, 1)
    if not (slope > 0 and np.isfinite(slope) and np.isfinite(intercept)):
        if fallback_interval > 0:
            return Grid(60.0 / fallback_interval, 0.0, False)
        return Grid(120.0, 0.0, False)
    residual = np.abs(t - (intercept + k * slope))
    steady = len(t) >= MIN_STEADY_BEATS and float(np.median(residual)) < MAX_STEADY_RESIDUAL_S
    if not steady:
        return Grid(60.0 / fallback_interval if fallback_interval > 0 else 120.0, 0.0, False)
    return Grid(60.0 / float(slope), float(intercept % slope), True)


def _comb_scores(env: np.ndarray, bpms: np.ndarray, phases: np.ndarray, n_frames: int) -> np.ndarray:
    """Mean envelope at phase + k*P over the song, for one BPM, all phases. Shape (len(phases),)."""
    period = 60.0 / bpms
    return _comb_scores_ks(env, period, phases, np.arange(int(n_frames / ENV_FPS / period) - 1))


def _comb_scores_ks(env: np.ndarray, period: float, phases: np.ndarray, ks: np.ndarray) -> np.ndarray:
    if len(ks) == 0:
        return np.full(len(phases), -np.inf)
    pos = (phases[:, None] + ks[None, :] * period) * ENV_FPS
    return np.interp(pos.ravel(), np.arange(len(env)), env).reshape(pos.shape).mean(axis=1)


def _circ(d: float, period: float) -> float:
    return (d + period / 2) % period - period / 2


def _unsteady(bpm: float | None = None) -> Grid:
    if bpm is None or not np.isfinite(bpm) or bpm <= 0:
        return Grid(120.0, 0.0, False)
    return Grid(float(bpm), 0.0, False)


def onset_envelope(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute the onset strength envelope and hop duration in seconds."""
    import librosa

    y = np.asarray(audio, dtype=np.float32)
    env = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=ENV_HOP)
    return np.asarray(env, dtype=np.float32), ENV_HOP / SAMPLE_RATE


@dataclass(frozen=True)
class _Tempo:
    bpm: float
    phase: float  # of the envelope, ENV_LAG_S not yet removed
    score: float


def _best_bpm(env: np.ndarray, bpms: np.ndarray) -> float:
    best_score, best = -np.inf, float(bpms[len(bpms) // 2])
    for bpm in bpms:
        ph = np.arange(0.0, 60.0 / bpm, COARSE_PHASE_S)
        s = _comb_scores(env, bpm, ph, len(env)).max()
        if s > best_score:
            best_score, best = float(s), float(bpm)
    return best


def _fit_tempo(env: np.ndarray, center: float, search_rel: float) -> _Tempo:
    """Best comb within center +- search_rel."""
    # one lattice of BPM_STEP_REL steps: every third point first, then the neighbours of the best
    rel = np.arange(-search_rel, search_rel + 1e-12, BPM_STEP_REL)
    every = round(BPM_COARSE_STEP_REL / BPM_STEP_REL)
    bpms = center * (1 + rel)
    i = int(np.flatnonzero(bpms == _best_bpm(env, bpms[::every]))[0])
    bpm = _best_bpm(env, bpms[max(0, i - every):i + every + 1])
    phases = np.arange(0.0, 60.0 / bpm, FINE_PHASE_S)
    scores = _comb_scores(env, bpm, phases, len(env))
    i = int(np.argmax(scores))
    return _Tempo(bpm, float(phases[i]), float(scores[i]))


def _segments(env: np.ndarray, period: float) -> list[np.ndarray]:
    ks = np.arange(int(len(env) / ENV_FPS / period) - 1)
    return [ks[q * len(ks) // N_SEGMENTS:(q + 1) * len(ks) // N_SEGMENTS] for q in range(N_SEGMENTS)]


def _strength_ratio(env: np.ndarray, mean: float, t: _Tempo, ks: np.ndarray, fractions: tuple[float, ...]) -> float:
    """Onset strength above the mean at these fractions of a beat, relative to that on the beat."""
    period = 60.0 / t.bpm
    phases = (t.phase + period * np.array((0.0, *fractions))) % period
    v = _comb_scores_ks(env, period, phases, ks) - mean
    return float(v[1:].mean() / v[0]) if v[0] > 0 else 0.0


def _is_steady(env: np.ndarray, mean: float, t: _Tempo, moved: bool = False) -> bool:
    """Onsets clearly peak on the beat and every part of the song agrees on the phase."""
    period = 60.0 / t.bpm
    seg_phases = np.arange(0.0, period, SEG_PHASE_S)
    segdev = 0.0
    weakest = np.inf
    for ks in _segments(env, period):
        scores = _comb_scores_ks(env, period, seg_phases, ks)
        sp = float(seg_phases[int(np.argmax(scores))])
        weakest = min(weakest, float(scores.max()) / mean)
        segdev = max(segdev, abs(_circ(_circ(sp - t.phase, period), period / 2)))
    tolerance = min(MAX_SEGMENT_DEV_S, MAX_SEGMENT_DEV_BEATS * period)
    if moved and weakest < MIN_MOVED_SEG_CONTRAST:
        return False
    return t.score / mean >= MIN_CONTRAST and segdev <= tolerance


def _pick_tempo(env: np.ndarray, mean: float, seed: float) -> tuple[_Tempo, bool]:
    """Best tempo among multiples of the seed, and whether it is steady."""
    seed_fit = best = _fit_tempo(env, seed, BPM_SEARCH_REL)
    steady = _is_steady(env, mean, seed_fit)
    if not steady:  # a steady seed is rarely 2/3 of the true tempo, and triplets make 3/2 of a right one look good
        lo, hi = CANDIDATE_BPM
        fits = [seed_fit] + [_fit_tempo(env, seed * r, BPM_SEARCH_REL) for r in OTHER_RATIOS if lo <= seed * r <= hi]
        plain = [
            f for f in fits
            if _strength_ratio(env, mean, f, np.concatenate(_segments(env, 60.0 / f.bpm)), (1 / 3, 2 / 3))
            <= ALIAS_THIRD_RATIO
        ]
        best = max(plain or fits, key=lambda f: f.score)
        steady = _is_steady(env, mean, best, moved=best is not seed_fit)
    if best.bpm < DOUBLE_BELOW_BPM:
        period = 60.0 / best.bpm
        mid = np.median([_strength_ratio(env, mean, best, ks, (0.5,)) for ks in _segments(env, period)])
        if mid >= DOUBLE_MIN_MID_RATIO:
            double = _fit_tempo(env, 2 * best.bpm, BPM_COARSE_STEP_REL)
            if _is_steady(env, mean, double, moved=True):
                return double, True
    return best, steady


def detect_grid(audio: np.ndarray) -> Grid:
    """Comb-filter fit of one constant BPM and phase to the onset envelope."""
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < MIN_AUDIO_S * SAMPLE_RATE:
        return _unsteady()
    tempo, beats = librosa.beat.beat_track(y=audio, sr=SAMPLE_RATE, units="time")
    seed = float(np.atleast_1d(tempo)[0])
    if len(beats) < 4 or not (np.isfinite(seed) and seed > 0):
        return _unsteady()
    env = librosa.onset.onset_strength(y=audio, sr=SAMPLE_RATE, hop_length=ENV_HOP)
    kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.0) ** 2)
    env = np.convolve(env, kernel / kernel.sum(), mode="same")
    env = env - env.min()
    mean = float(env.mean())
    if not mean > 1e-9:
        return _unsteady(seed)

    best, steady = _pick_tempo(env, mean, seed)
    offset = (best.phase - ENV_LAG_S) % (60.0 / best.bpm)
    if not all(np.isfinite([best.bpm, best.score, offset])):
        return _unsteady(seed)
    if steady:
        return Grid(best.bpm, float(offset), True)
    return _unsteady(best.bpm)


def align_grid(grid: Grid, event_times_s: np.ndarray) -> Grid:
    """Same BPM, offset re-fitted to where the events sit.

    The offset (mod 1/4 beat) maximises the summed Gaussian closeness of the events to the
    1/4-beat points; of the four beat origins that leave, the one with most events near
    1/3-beat points is kept. Unsteady grids and fewer than `ALIGN_MIN_EVENTS` events: unchanged.
    """
    t = np.asarray(event_times_s, dtype=np.float64).ravel()
    if not grid.steady or len(t) < ALIGN_MIN_EVENTS:
        return grid
    beat = 60.0 / grid.bpm
    quarter = beat / 4
    cand = np.arange(0.0, quarter, ALIGN_STEP_S)
    d = (t[None, :] - cand[:, None] + quarter / 2) % quarter - quarter / 2
    o4 = float(cand[int(np.argmax(np.exp(-d ** 2 / (2 * ALIGN_SIGMA_S ** 2)).sum(axis=1)))])
    origins = o4 + quarter * np.arange(4)
    third = beat / 3
    d3 = (t[None, :] - origins[:, None] + third / 2) % third - third / 2
    best = float(origins[int(np.argmax(np.exp(-d3 ** 2 / (2 * ALIGN_SIGMA_S ** 2)).sum(axis=1)))])
    return Grid(grid.bpm, best % beat, True)


def snap_times(times_s: np.ndarray, grid: Grid, max_shift_s: float = SNAP_MAX_SHIFT_S) -> np.ndarray:
    """Snap to the 1/4- or 1/3-beat grid points; the 1/4 point unless the 1/3 one is clearly closer.

    Strictly increasing input in, strictly increasing output out: a snap is taken only if it
    lands between the previous output and the next original time.
    """
    times = np.asarray(times_s, dtype=np.float64)
    if len(times) > 1 and np.any(np.diff(times) <= 0):
        raise ValueError("times_s must be strictly increasing")
    if not grid.steady or len(times) == 0:
        return times.copy()
    beat = 60.0 / grid.bpm
    cap = min(max_shift_s, SNAP_MAX_STEP_FRACTION * beat / max(SNAP_DIVISIONS))
    out = times.copy()
    prev = -np.inf
    n = len(times)
    for i, t in enumerate(times):
        best = t
        best_shift = np.inf
        for div in SNAP_DIVISIONS:  # coarse first
            step = beat / div
            cand = grid.offset_s + np.round((t - grid.offset_s) / step) * step
            shift = abs(cand - t)
            if best_shift == np.inf or shift + SNAP_FINER_MARGIN_S < best_shift:
                best, best_shift = cand, shift
        upper = times[i + 1] if i + 1 < n else np.inf
        if best_shift <= cap and prev < best < upper:
            out[i] = best
        prev = out[i]
    return out


def merge_close(times_s: np.ndarray, grid: Grid) -> np.ndarray:
    """Merge events less than MERGE_GAP_S apart, keeping the one closest to a 1/4- or 1/3-beat point."""
    t = np.asarray(times_s, dtype=np.float64)
    if len(t) < 2:
        return t.copy()
    gap = MERGE_GAP_S
    off = np.zeros(len(t))
    if grid.steady:
        beat = 60.0 / grid.bpm
        gap = min(gap, MERGE_MAX_QUARTER * beat / 4)
        off = np.min([np.abs((t - grid.offset_s + s / 2) % s - s / 2) for s in (beat / 4, beat / 3)], axis=0)
    keep = [0]
    for i in range(1, len(t)):
        if t[i] - t[keep[-1]] >= gap:
            keep.append(i)
        elif off[i] < off[keep[-1]] - 1e-6:
            keep[-1] = i
    return t[keep]


def felt_beat_s(bpm: float) -> float:
    """Length of the beat a listener counts: the song's beat, or two of them at very high BPM."""
    return 60.0 / bpm * (2 if bpm > MAX_FELT_BPM else 1)


def to_beats(times_s: np.ndarray, bpm: float) -> np.ndarray:
    return np.asarray(times_s, dtype=np.float64) * bpm / 60.0


AUDIBLE_FRAME = int(0.05 * SAMPLE_RATE)
AUDIBLE_FRAME_S = AUDIBLE_FRAME / SAMPLE_RATE  # a hair under 50 ms: whole samples
AUDIBLE_REL_DB = -30.0  # frames this far below the track's typical (95th percentile) level count as silence
PAUSE_REL_DB = -40.0  # inside a song only real silence is a pause: a quiet verse can be 30 dB below the drop
MIN_PAUSE_S = 0.5
SPAN_PAD_S = 0.1  # onset times lead/lag the energy frames a little
END_MARGIN_S = 0.25  # onset/peak artifacts pile up on the last frame of a file


def _frame_levels(audio: np.ndarray) -> np.ndarray:
    """RMS of every 50 ms frame, relative to the typical level (empty for a silent file)."""
    y = np.asarray(audio, dtype=np.float32)
    n = AUDIBLE_FRAME
    frames = len(y) // n
    rms = np.sqrt(np.mean(y[: frames * n].reshape(frames, n) ** 2, axis=1)) if frames else np.zeros(0)
    ref = float(np.percentile(rms, 95)) if frames else 0.0
    return rms / ref if ref > 0 else np.zeros(0)


def audible_span(audio: np.ndarray) -> tuple[float, float]:
    """Return (start_s, end_s) of the audible part: first/last 50 ms RMS frame within 30 dB of the typical level."""
    y = np.asarray(audio, dtype=np.float32)
    idx = np.flatnonzero(_frame_levels(y) >= 10 ** (AUDIBLE_REL_DB / 20))
    if len(idx) == 0:
        return 0.0, len(y) / SAMPLE_RATE
    return float(idx[0] * AUDIBLE_FRAME_S), float((idx[-1] + 1) * AUDIBLE_FRAME_S)


def silent_pauses(audio: np.ndarray) -> list[tuple[float, float]]:
    """(start_s, end_s) of every stretch of silence of at least MIN_PAUSE_S: a full stop, a false ending."""
    silent = np.concatenate([[False], _frame_levels(audio) < 10 ** (PAUSE_REL_DB / 20), [False]])
    edges = np.flatnonzero(silent[1:] != silent[:-1]) * AUDIBLE_FRAME_S
    return [(float(a), float(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= MIN_PAUSE_S - 1e-6]


def gate_audible(times_s: np.ndarray, span: tuple[float, float], duration_s: float,
                 pauses: Sequence[tuple[float, float]] = ()) -> np.ndarray:
    """Keep only times inside the audible span, outside its pauses and clear of the file's last frame."""
    t = np.asarray(times_s, dtype=np.float64)
    hi = min(span[1] + SPAN_PAD_S, duration_s - END_MARGIN_S)
    keep = (t >= span[0] - SPAN_PAD_S) & (t <= hi)
    for start, end in pauses:
        keep &= (t <= start + SPAN_PAD_S) | (t >= end - SPAN_PAD_S)
    return t[keep]
