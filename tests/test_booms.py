import numpy as np
import pytest

from bsmaker.booms import find_booms
from bsmaker.formats.events import FRAMES_PER_SECOND

BEAT = 0.5
NOTES = list(np.arange(1.0, 58.0, BEAT))


def song(*parts, duration=60.0):
    """A quiet log-mel with kicks every beat: each part is (from, to, bed, kick)."""
    mel = np.full((int(duration * FRAMES_PER_SECOND), 80), -11.5, np.float32)
    for first, last, bed, kick in parts:
        mel[round(first * FRAMES_PER_SECOND):round(last * FRAMES_PER_SECOND)] = bed
        for t in np.arange(first, last - 1e-6, BEAT):
            hit(mel, t, kick)
    return mel


def hit(mel, t, loud, decay=0.15):
    k = round(t * FRAMES_PER_SECOND)
    n = min(len(mel) - k, int(0.3 * FRAMES_PER_SECOND))
    tail = loud - decay * np.arange(n)
    mel[k:k + n] = np.maximum(mel[k:k + n], tail[:, None])


def breakdown(duration=60.0):
    return song((0.0, 24.0, -1.0, 2.0), (24.0, 32.0, -4.0, -3.5), (32.0, duration, -1.0, 2.0), duration=duration)


def times(mel, notes=NOTES):
    return [b.time_s for b in find_booms(mel, notes, BEAT)]


def test_boom_after_a_breakdown():
    mel = breakdown()
    hit(mel, 32.0, 4.0, 0.02)
    assert times(mel) == [pytest.approx(32.0, abs=0.03)]


def test_a_full_drop_into_the_chorus():
    mel = song((0.0, 24.0, -3.0, -1.0), (24.0, 60.0, 0.0, 2.5))
    assert times(mel) == [pytest.approx(24.0, abs=0.03)]


def test_steady_kicks_have_none():
    assert times(song((0.0, 60.0, -1.0, 2.0))) == []


def test_the_start_after_silence_is_not_one():
    assert times(song((6.0, 60.0, -1.0, 2.0))) == []
    assert times(song((3.0, 60.0, -1.0, 2.0)), list(np.arange(3.0, 58.0, BEAT))) == []


def test_a_quiet_tap_in_a_breakdown_is_not_one():
    mel = song((0.0, 24.0, -1.0, 2.0), (24.0, 60.0, -6.0, -5.5))
    hit(mel, 40.0, -2.0)
    assert times(mel) == []


def test_at_most_three_and_far_apart():
    parts = []
    for a in range(0, 160, 20):
        parts += [(a, a + 14, -4.0, -3.5), (a + 14, a + 20, -1.0, 2.0)]
    found = times(song(*parts, duration=160.0), list(np.arange(1.0, 158.0, BEAT)))
    assert len(found) == 3
    assert min(np.diff(found)) >= 16.0


def test_gain_does_not_matter():
    mel = breakdown()
    a, b = find_booms(mel, NOTES, BEAT), find_booms(mel + 1.5, NOTES, BEAT)
    assert a and [x.time_s for x in a] == [x.time_s for x in b]
    assert [x.strength for x in a] == pytest.approx([x.strength for x in b], abs=1e-4)
    assert all(0.0 <= x.strength <= 1.0 for x in a)


def test_empty_short_silent_and_no_notes():
    assert find_booms(np.zeros((0, 80), np.float32), NOTES, BEAT) == []
    assert find_booms(np.zeros((100, 80), np.float32), NOTES, BEAT) == []
    assert find_booms(np.full((5000, 80), -11.5, np.float32), NOTES, BEAT) == []
    assert find_booms(breakdown(), [], BEAT) == []


def test_a_low_thump_in_an_equally_loud_part_is_not_one():
    mel = song((0.0, 60.0, -1.0, 1.0))
    mel[round(30.0 * FRAMES_PER_SECOND):][:20, :8] = 4.0
    assert times(mel) == []
