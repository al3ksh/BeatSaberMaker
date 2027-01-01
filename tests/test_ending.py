import numpy as np
import pytest

from bsmaker.ending import FADE, JINGLE, RING, STOP, find_ending, finish
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Note
from bsmaker.playability.checker import check_exact
from bsmaker.playability.config import PlayabilityConfig

BPM, OFFSET, BEAT = 120.0, 0.0, 0.5
CFG = PlayabilityConfig()


def song(hits, duration=70.0, hold=0.12):
    """A log-mel with a hit at each (time, loudness[, bands]), which then rings away `hold` a frame."""
    mel = np.full((int(duration * FRAMES_PER_SECOND), 80), -11.5, np.float32)
    for t, loud, *bands in hits:
        n = bands[0] if bands else 80
        k = round(t * FRAMES_PER_SECOND)
        tail = loud - hold * np.arange(len(mel) - k)
        mel[k:, :n] = np.maximum(mel[k:, :n], tail[:, None])
    return mel


def beats(first, last, step=BEAT, loud=2.0):
    return [(t, loud) for t in np.arange(first, last + 1e-6, step)]


def notes(times):
    """Hands take turns, each one down and up."""
    return [Note(float(t), float(t) / BEAT, 1 + i % 2, 0 if (i // 2) % 2 == 0 else 2, i % 2, 1 - (i // 2) % 2)
            for i, t in enumerate(times)]


PLAY = np.arange(1.0, 58.0 + 1e-6, BEAT)


def closed(result, t):
    last = [n for n in result if n.time_s == result[-1].time_s]
    return abs(result[-1].time_s - t) < 0.06 and {n.color for n in last} == {0, 1}


def check_rest(before, after, until):
    assert [n for n in before if n.time_s < until] == [n for n in after if n.time_s < until]
    assert not check_exact(after, CFG).hard


def test_sudden_stop_closes_with_both_hands():
    ending = find_ending(song(beats(0.5, 60.0), hold=0.5), BPM, OFFSET)
    assert ending.kind == STOP and ending.last_s == pytest.approx(60.0, abs=0.03)
    given = notes(np.append(PLAY, [59.0, 61.5]))
    result = finish(given, ending, BPM, OFFSET, CFG)
    assert closed(result, 60.0)
    check_rest(given, result, 59.5)


def test_nothing_is_left_in_the_ringing_of_the_last_chord():
    ending = find_ending(song(beats(0.5, 60.0), hold=0.03), BPM, OFFSET)
    assert ending.kind == RING
    given = notes(np.append(PLAY, [58.5, 59.0, 59.5, 60.0, 62.6, 65.1]))
    result = finish(given, ending, BPM, OFFSET, CFG)
    assert closed(result, 60.0)
    check_rest(given, result, 60.0)
    assert given[len(PLAY) + 3] in result  # the note that was there stays as it was


def test_fade_out_ends_on_a_bar():
    faded = [(t, 2.0 - max(0.0, t - 50.0) * 0.3) for t in np.arange(0.5, 69.0, BEAT)]
    ending = find_ending(song(faded, duration=72.0), BPM, OFFSET)
    assert ending.kind == FADE
    result = finish(notes(np.arange(1.0, 68.0, BEAT)), ending, BPM, OFFSET, CFG)
    assert result[-1].time_s % 2.0 == pytest.approx(0.0, abs=0.01) and 52.0 <= result[-1].time_s <= 64.0
    assert closed(result, result[-1].time_s)


def test_jingle_gets_a_note_on_every_hit():
    tag = [60.75, 61.0, 61.5, 62.0]
    ending = find_ending(song(beats(0.5, 60.0) + [(t, -3.6) for t in tag], hold=0.25), BPM, OFFSET)
    assert ending.kind == JINGLE and ending.tag == pytest.approx(tag, abs=0.03)
    given = notes(np.append(np.arange(1.0, 60.0 + 1e-6, BEAT), [61.25, 64.0]))
    result = finish(given, ending, BPM, OFFSET, CFG)
    assert closed(result, 62.0)
    for t in tag:
        assert any(abs(n.time_s - t) < 0.06 for n in result)
    assert not any(abs(n.time_s - 61.25) < 0.1 for n in result)
    check_rest(given, result, 60.5)


def test_leftovers_over_a_quiet_outro_are_dropped():
    outro = [(t, -2.2) for t in (63.0, 66.0)]
    ending = find_ending(song(beats(0.5, 58.0) + outro, hold=0.05), BPM, OFFSET)
    given = notes(np.append(PLAY, [60.6, 63.1, 65.6]))
    result = finish(given, ending, BPM, OFFSET, CFG)
    assert closed(result, 58.0)
    check_rest(given, result, 58.0)


def test_a_weaker_last_part_that_is_still_loud_is_played_to_its_end():
    weak = [(t, 2.0, 32) for t in np.arange(56.5, 60.0 + 1e-6, BEAT)]
    ending = find_ending(song(beats(0.5, 56.0) + weak, hold=0.05), BPM, OFFSET)
    assert ending.last_s == pytest.approx(56.0, abs=0.03)
    given = notes(np.arange(1.0, 60.0 + 1e-6, BEAT))
    result = finish(given, ending, BPM, OFFSET, CFG)
    assert closed(result, 60.0)
    check_rest(given, result, 60.0)


def test_silence_and_short_maps_stay_as_they_are():
    assert find_ending(np.full((8000, 80), -11.5, np.float32), BPM, OFFSET) is None
    assert find_ending(np.zeros((0, 80), np.float32), BPM, OFFSET) is None
    given = notes(PLAY)
    assert finish(given, None, BPM, OFFSET, CFG) == given
    ending = find_ending(song(beats(0.5, 60.0)), BPM, OFFSET)
    assert finish(given[:5], ending, BPM, OFFSET, CFG) == given[:5]
