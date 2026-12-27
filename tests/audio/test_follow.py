import numpy as np
import pytest

from bsmaker.audio.beats import Grid, detect_grid
from bsmaker.audio.decode import SAMPLE_RATE
from bsmaker.audio.follow import Warp, follow_beat, settle


def _beats(seconds: float, bpm_at) -> np.ndarray:
    t, out = 0.5, []
    while t < seconds - 0.2:
        out.append(t)
        t += 60.0 / bpm_at(t)
    return np.array(out)


def _clicks(beats: np.ndarray, seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    y = 0.002 * rng.standard_normal(int(seconds * SAMPLE_RATE)).astype(np.float32)
    n = int(0.05 * SAMPLE_RATE)
    hit = (rng.standard_normal(n) * np.exp(-np.arange(n) / (0.01 * SAMPLE_RATE))).astype(np.float32)
    half = (beats[:-1] + beats[1:]) / 2
    for times, gain in ((beats, 0.6), (half, 0.25)):
        for i in (times * SAMPLE_RATE).astype(int):
            y[i:i + n] += gain * hit[:len(y[i:i + n])]
    return y


def drifting(t: float) -> float:
    return 120.0 * (1 + 0.03 * np.sin(2 * np.pi * t / 45.0))


def test_follows_a_beat_that_speeds_up_and_slows_down():
    beats = _beats(90.0, drifting)
    audio = _clicks(beats, 90.0)
    assert not detect_grid(audio).steady
    warp = follow_beat(audio)
    flat = warp.to_flat(beats)
    assert warp.bpm == pytest.approx(120.0, rel=0.03)
    step = np.diff(flat) * warp.bpm / 60.0
    assert np.abs(step - np.round(step)).max() < 0.03 and np.round(step).min() >= 1
    np.testing.assert_allclose(warp.to_song(flat), beats, atol=1e-6)
    grid = detect_grid(warp.flatten(audio))
    assert grid.steady
    late = (flat - grid.offset_s + 0.25) % (60 / grid.bpm) - 0.25
    assert np.abs(late).max() < 0.02


def test_music_without_a_pulse_is_not_followed():
    rng = np.random.default_rng(3)
    assert follow_beat(rng.standard_normal(60 * SAMPLE_RATE).astype(np.float32) * 0.1) is None
    assert follow_beat(np.zeros(60 * SAMPLE_RATE, np.float32)) is None
    assert follow_beat(_clicks(np.sort(rng.uniform(0.5, 59.0, 140)), 60.0)) is None
    assert follow_beat(_clicks(_beats(10.0, drifting), 10.0)) is None


def test_one_weak_part_is_forgiven():
    beats = _beats(90.0, drifting)
    audio = _clicks(beats, 90.0)
    hiss = np.random.default_rng(1).standard_normal(len(audio)).astype(np.float32)
    audio += 0.25 * hiss * np.clip((np.arange(len(audio)) / SAMPLE_RATE - 80) / 10, 0, 1)
    assert follow_beat(audio) is not None


def test_settle_removes_slow_drift_of_the_events():
    grid = Grid(120.0, 0.0, True)
    ideal = np.arange(1.0, 90.0, 0.25)
    drift = 0.025 * np.sin(2 * np.pi * ideal / 40.0)
    clock = np.array([-20.0, 120.0])
    warp = settle(Warp(clock, clock, 120.0), ideal + drift, grid)
    after = warp.to_flat(ideal + drift)
    off = (after - after[0] + 0.0625) % 0.125 - 0.0625
    assert np.ptp(drift) > 0.045 and np.ptp(off) < 0.015
    assert warp.to_flat(0.0) == pytest.approx(0.0, abs=1e-9)


def test_settle_keeps_the_warp_with_few_events():
    clock = np.array([-20.0, 120.0])
    warp = Warp(clock, clock, 120.0)
    assert settle(warp, np.arange(5.0), Grid(120.0, 0.0, True)) is warp


def test_flatten_with_nothing_to_do_keeps_the_audio():
    clock = np.array([-20.0, 120.0])
    t = np.arange(50 * SAMPLE_RATE) / SAMPLE_RATE  # longer than one block
    audio = (0.5 * np.sin(2 * np.pi * 5000 * t)).astype(np.float32)
    flat = Warp(clock, clock, 120.0).flatten(audio)
    assert len(flat) == len(audio)
    assert np.abs(flat - audio)[100:-100].max() < 0.01


def test_song_times_are_never_negative():
    rng = np.random.default_rng(0)
    for _ in range(300):
        first, beat = rng.uniform(-0.03, 0.0), rng.uniform(0.4, 0.6)
        song = np.r_[first - 20 * beat, first, first + beat * rng.uniform(0.95, 1.05), 100.0]
        flat = np.r_[-20 * beat, 0.0, beat, 100.0]
        warp = Warp(song, flat - np.interp(0.0, song, flat), 60 / beat)
        assert warp.to_song(0.0) >= 0.0
