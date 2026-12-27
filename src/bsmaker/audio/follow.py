"""Follow a beat that speeds up and slows down (live recordings, film music, old songs).

The rest of the engine needs one constant BPM. When `detect_grid` finds none, the beats are
tracked one by one and the audio is stretched so they come at equal distances. The map is made
for the stretched ("flat") audio, and its times are moved back to the song afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bsmaker.audio.beats import ENV_FPS, ENV_LAG_S, MIN_AUDIO_S, Grid, onset_envelope
from bsmaker.audio.decode import SAMPLE_RATE

STEP_S = 0.002  # beat times and beat lengths are searched in these steps
RANGE_REL = 0.08  # the tempo may move this far from its centre
CENTRE_RATIOS = (2 / 3, 1.0, 1.5)  # of librosa's tempo, which is often off by a triplet
CENTRE_BPM = (70.0, 210.0)
CHANGE_COST = 1.0  # for a beat 1% longer or shorter than the one before
SUBDIVISION_WEIGHT = 0.3
LOCAL_MEAN_S = 8.0
SMOOTH_BEATS = 4  # on each side
# A track is used only when each eighth of the song (but one: intros and fade-outs are weak) has
# onsets this much above their local mean on its beats, most beats of every eighth have an onset,
# and the tempo stays in a narrow range. Pulseless music fails this. A jump between related tempos
# (2:3, 3:4) can pass: the beats then fit both, which still places notes better than no grid.
MIN_PART_CONTRAST = 1.6
MIN_PART_HITS = 0.55
MAX_SPREAD = 0.08  # 95th / 5th percentile of the tempo, minus 1
N_PARTS = 8
MAX_STRETCH = 1.15  # local; keeps every playability gap within 15% of the one that was checked
EDGE_BEATS = 40  # the first and last tempo go on this far outside the tracked beats
UPSAMPLE = 4
BLOCK = 1 << 19
MAX_AUDIO_S = 900.0  # memory grows with the length
# `settle`: slow drift of the events against the 1/4-beat grid
SETTLE_WINDOW_BEATS = 8
SETTLE_HOP_BEATS = 4
SETTLE_SIGMA_S = 0.015
SETTLE_COST = 0.2
SETTLE_MIN_EVENTS = 20


@dataclass(frozen=True)
class Warp:
    """Matching moments in the song and in its constant-tempo version, both increasing."""
    song_s: np.ndarray
    flat_s: np.ndarray
    bpm: float  # of the flat version

    def to_song(self, t):
        # Rounding can give -1e-18 for the very start, which no map may contain.
        return np.maximum(np.interp(t, self.flat_s, self.song_s), 0.0)

    def to_flat(self, t):
        return np.interp(t, self.song_s, self.flat_s)

    def flatten(self, audio: np.ndarray) -> np.ndarray:
        """The audio at constant tempo. Pitch moves with the tempo, by a few percent at most."""
        from scipy.signal import resample_poly

        audio = np.asarray(audio, dtype=np.float32)
        n = int(self.to_flat(len(audio) / SAMPLE_RATE) * SAMPLE_RATE)
        fine = resample_poly(audio, UPSAMPLE, 1)  # plain interpolation would dull the treble
        out = np.empty(n, np.float32)
        for a in range(0, n, BLOCK):  # in blocks, to keep the memory use low
            b = min(a + BLOCK, n)
            at = self.to_song(np.arange(a, b) / SAMPLE_RATE) * SAMPLE_RATE * UPSAMPLE
            lo, hi = int(at[0]), int(at[-1]) + 2
            out[a:b] = np.interp(at, np.arange(lo, min(hi, len(fine))), fine[lo:hi])
        return out


def _warp(song_s: np.ndarray, flat_s: np.ndarray, bpm: float) -> Warp | None:
    """Both clocks start together; None when some moment is stretched too much."""
    song_d, flat_d = np.diff(song_s), np.diff(flat_s)
    if min(song_d.min(), flat_d.min()) <= 0:
        return None
    if max((song_d / flat_d).max(), (flat_d / song_d).max()) > MAX_STRETCH:
        return None
    return Warp(song_s, flat_s - np.interp(0.0, song_s, flat_s), bpm)


def _strength(env: np.ndarray) -> np.ndarray:
    """Onset strength over its local mean, every STEP_S."""
    kernel = np.exp(-0.5 * np.arange(-4, 5) ** 2.0)
    env = np.convolve(np.asarray(env, dtype=np.float64), kernel / kernel.sum(), "same")
    env -= env.min()
    x = np.interp(np.arange(0, len(env) / ENV_FPS, STEP_S) * ENV_FPS, np.arange(len(env)), env)
    half = int(LOCAL_MEAN_S / STEP_S) // 2
    total = np.cumsum(np.r_[0.0, x])
    i = np.arange(len(x))
    lo, hi = np.maximum(0, i - half), np.minimum(len(x), i + half)
    return x / np.maximum((total[hi] - total[lo]) / (hi - lo), 0.15 * x.mean() + 1e-12)


def _track(x: np.ndarray, bpm: float) -> np.ndarray:
    """Best chain of beats as indices into `x`: strong onsets, few changes of beat length (Viterbi)."""
    periods = np.arange(int(np.floor(60 / (bpm * (1 + RANGE_REL)) / STEP_S)),
                        int(np.ceil(60 / (bpm * (1 - RANGE_REL)) / STEP_S)) + 1)
    first, last = int(periods[0]), int(periods[-1])
    n, padded = len(x), np.pad(x, (0, last + 2))

    def later(offset: float) -> np.ndarray:
        return padded[int(round(offset)):][:n]

    score = np.empty((n, len(periods)), np.float32)
    for j, p in enumerate(periods):
        score[:, j] = x + SUBDIVISION_WEIGHT * np.maximum(
            later(p / 2), 0.5 * (later(p / 3) + later(2 * p / 3)))
    cost = (CHANGE_COST * 100 * np.abs(periods[:, None] - periods) / periods.mean()).astype(np.float32)
    back = np.zeros(score.shape, np.int16)
    # A beat only looks back at least `first` steps, so that many can be done at once.
    for s in range(last, n, first):
        t = np.arange(s, min(s + first, n))
        for j, p in enumerate(periods):
            before = score[t - p] - cost[j]
            back[t, j] = before.argmax(axis=1)
            score[t, j] += before[np.arange(len(t)), back[t, j]]
    t = n - last + int(score[-last:].max(axis=1).argmax())
    j = int(score[t].argmax())
    beats = [t]
    while t >= last:
        t, j = t - int(periods[j]), int(back[t, j])
        beats.append(t)
    return np.array(beats[::-1])


def _smooth(beats_s: np.ndarray) -> np.ndarray:
    """Local parabola through the neighbouring beats (a line near the ends)."""
    k, w, n = np.arange(len(beats_s)), SMOOTH_BEATS, len(beats_s)
    out = np.empty(n)
    for j in range(n):
        near = slice(max(0, j - w), j + w + 1)
        out[j] = np.polyfit(k[near] - j, beats_s[near], 1 if j < w or j > n - w - 1 else 2)[-1]
    return out


def follow_beat(audio: np.ndarray) -> Warp | None:
    """Track a slowly moving beat; None when there is no clear one."""
    import librosa

    audio = np.asarray(audio, dtype=np.float32)
    if not MIN_AUDIO_S <= len(audio) / SAMPLE_RATE <= MAX_AUDIO_S:
        return None
    env, _ = onset_envelope(audio)
    if not float(np.ptp(env)) > 1e-9:
        return None
    tempo, _ = librosa.beat.beat_track(y=audio, sr=SAMPLE_RATE)
    seed_bpm = float(np.atleast_1d(tempo)[0])
    x = _strength(env)
    best, best_mean = None, -np.inf
    for ratio in CENTRE_RATIOS:
        if CENTRE_BPM[0] <= seed_bpm * ratio <= CENTRE_BPM[1]:
            beats = _track(x, seed_bpm * ratio)
            if x[beats].mean() > best_mean:
                best, best_mean = beats, float(x[beats].mean())
    if best is None or len(best) < N_PARTS * 4:
        return None
    parts = np.array_split(x[best], N_PARTS)
    if (sorted(p.mean() for p in parts)[1] < MIN_PART_CONTRAST
            or min((p > 1).mean() for p in parts) < MIN_PART_HITS):
        return None
    beats_s = _smooth(best * STEP_S)
    lengths = np.diff(beats_s)
    if lengths.min() <= 0 or np.percentile(lengths, 95) / np.percentile(lengths, 5) - 1 > MAX_SPREAD:
        return None
    beat = float(np.median(lengths))
    edge = EDGE_BEATS * beat
    last = (len(beats_s) - 1) * beat
    return _warp(np.r_[beats_s[0] - edge, beats_s, beats_s[-1] + edge] - ENV_LAG_S,
                 np.r_[-edge, np.arange(len(beats_s)) * beat, last + edge], 60.0 / beat)


def settle(warp: Warp, events_flat_s: np.ndarray, grid: Grid) -> Warp:
    """Remove the slow drift that is left between the events and the 1/4-beat grid."""
    t = np.asarray(events_flat_s, dtype=np.float64)
    if len(t) < SETTLE_MIN_EVENTS or not grid.steady:
        return warp
    beat = 60.0 / grid.bpm
    quarter = beat / 4
    phases = np.arange(0.0, quarter, STEP_S)
    near = np.exp(-((t - phases[:, None] + quarter / 2) % quarter - quarter / 2) ** 2
                  / (2 * SETTLE_SIGMA_S ** 2))
    centres = np.arange(0.0, t[-1] + SETTLE_HOP_BEATS * beat, SETTLE_HOP_BEATS * beat)
    fit = np.stack([near @ np.exp(-0.5 * ((t - c) / (SETTLE_WINDOW_BEATS * beat / 2)) ** 2) for c in centres])
    steps = np.abs(np.arange(len(phases))[:, None] - np.arange(len(phases)))
    cost = SETTLE_COST * np.minimum(steps, len(phases) - steps)
    total, back = fit[0], []
    for row in fit[1:]:
        before = total - cost
        back.append(before.argmax(axis=1))
        total = row + before.max(axis=1)
    path = [int(total.argmax())]
    for b in back[::-1]:
        path.append(int(b[path[-1]]))
    drift = np.unwrap(phases[path[::-1]], period=quarter)
    flat = np.union1d(warp.flat_s, centres)
    moved = flat - np.interp(flat, centres, drift)
    return _warp(np.interp(flat, warp.flat_s, warp.song_s), moved, warp.bpm) or warp
