"""Shows for the stages with the old lights."""
import random
from importlib import import_module

import numpy as np
import pytest

from bsmaker import loops
from bsmaker.basic_shows import _NAMES, LIGHTS, _fits, _swapped, _theme, build_basic_show
from bsmaker.grouplights_motion import MOTION
from test_wallart import DURATION, mel, notes

BPM = 120.0


def show(name="gaga", **how):
    return build_basic_show(notes(), mel(), f"{name}Environment",
                            **{"bpm": BPM, "offset_s": 0.0, "duration_s": DURATION, "level": 2, "seed": 1, **how})


@pytest.mark.parametrize("name", sorted(_NAMES))
def test_every_passage_can_stand_anywhere(name):
    """It says at its start how every light is, so nothing hangs over from what came before."""
    passages = import_module(f"{loops.__name__}.{name}").LOOPS
    assert len(passages) >= 5 and {mood for mood, _ in passages} & {1, 2}
    for _, rows in passages:
        for kind, row in rows.items():
            times = [beat for beat, *_ in row]
            assert times == sorted(times) and 0 <= times[0] and times[-1] < 16
            assert all(0 <= value <= 12 for _, value, *_ in row if kind in LIGHTS)
            if kind in LIGHTS:
                assert times[0] <= 0.05
            assert all(b - a > 0.1 for a, b in zip(times, times[1:]))


def test_the_new_stages_keep_their_own_shows():
    assert not _NAMES & {env.removesuffix("Environment").lower() for env in MOTION}
    assert show("Metallica") is None and show(level=0) is None


@pytest.mark.parametrize("name", sorted(_NAMES))
def test_a_song_gets_a_whole_show(name):
    events = show(name)
    assert events == show(name) and len(events) > 100
    keys = [(e.time_s, e.type) for e in events]
    assert keys == sorted(set(keys))
    assert all(0 <= e.time_s < DURATION and e.beat == pytest.approx(e.time_s * BPM / 60) for e in events)


def test_the_parts_the_stage_can_move_are_used():
    assert {6, 7, 10, 11, 16, 17, 18, 19} <= {e.type for e in show("Gaga")}
    assert {6, 7, 16, 17} <= {e.type for e in show("Interscope")}


def test_a_part_that_returns_looks_the_same_and_strong_parts_differ_from_quiet_ones():
    events = show()
    part = lambda k: [(round(e.time_s - 8 * k, 3), e.type, e.value) for e in events  # noqa: E731
                      if 8 * k <= e.time_s < 8 * (k + 1) - 0.01]
    assert part(1)[1:] == part(4)[1:] != part(3)[1:]


def test_a_song_keeps_to_a_few_passages_and_the_next_one_has_others():
    pools = tuple([{kind: ((float(n), 7),) for kind in range(1 + n % 4)} for n in range(8)] for _ in range(3))
    moods = [0, 1, 1, 2, 2, 2, None, 2, 1, 1, 2, 2]
    themes = [_theme(pools, moods, [np.arange(64.0) % 7] * 12, random.Random(seed)) for seed in range(20)]
    assert all([len(pool) for pool in theme] == [1, 2, 2] for theme in themes)
    assert all(theme[2][0] != theme[2][1] for theme in themes)
    assert len({str(theme) for theme in themes}) >= 10


def test_colours_swap_and_off_and_white_stay():
    assert [_swapped(v) for v in range(13)] == [0, 5, 6, 7, 8, 1, 2, 3, 4, 9, 10, 11, 12]


def test_the_passage_that_hits_with_the_song_fits_better():
    song = np.zeros(64)
    song[::4] = 1.0
    on = {0: tuple((n, 7) for n in range(16))}
    off = {0: tuple((n + 0.5, 7) for n in range(16))}
    assert _fits(on, song) > 0.9 > 0 > _fits(off, song)


def test_it_is_dark_after_the_song():
    for name in _NAMES:
        last = {e.type: e.value for e in show(name)}
        assert all(value == 0 for kind, value in last.items() if kind in LIGHTS), name


@pytest.mark.parametrize("bpm", [70.0, 90.0, 128.0, 159.0, 170.0, 210.0])
def test_no_light_becomes_a_strobe_at_any_tempo(bpm):
    for name in ("greenday", "skrillex", "bts"):
        last = {}
        for e in show(name, bpm=bpm):
            if e.type in LIGHTS and e.value:
                assert e.time_s - last.get(e.type, -1.0) > 0.11
                last[e.type] = e.time_s


def test_no_lamp_hangs_over_from_the_passage_before():
    """Some passages do not know the lights that others use."""
    events, block = show("nice"), 8.0
    kinds = {e.type for e in events} & LIGHTS
    for k in range(int(DURATION / block)):
        assert kinds <= {e.type for e in events if abs(e.time_s - k * block) < 0.1}, k


def test_what_shone_before_a_pause_shines_after_it():
    """A passage may say only once that a lamp is on; the pause puts it out and has to light it again."""
    sound, pauses = mel(), ((34.0, 35.0), (36.5, 37.5))  # inside one part
    per_s = len(sound) / DURATION
    for a, b in pauses:
        sound[int(a * per_s):int(b * per_s)] = -12.0
    hits = [n for n in notes() if not any(a <= n.time_s < b for a, b in pauses)]
    back = []
    for name in sorted(_NAMES):
        events = [e for e in build_basic_show(hits, sound, f"{name}Environment", bpm=BPM, offset_s=0.0,
                                              duration_s=DURATION, level=2, seed=1) if e.type in LIGHTS]
        for a, b in pauses:
            before = {e.type: e.value for e in events if e.time_s < a - 0.01}
            for kind, value in before.items():
                if value % 4 == 1:
                    back.append(any(abs(e.time_s - b) < 0.2 for e in events if e.type == kind))
    assert len(back) > 30 and np.mean(back) > 0.9  # the rest goes out or fades during the pause
