"""The shows of the stages."""
import math
import pkgutil
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest

from bsmaker.grouplights import _crossed, _eased, _in_role, _resting, _unseen
from bsmaker.grouplights_acts import R, SHOWS, T, Act, Part, Show, _in_the_way, _lopsided, _perform, _tops, changes, direct, furnished, show_boxes
from bsmaker.grouplights_bolts import bolt_lights, strikes
from bsmaker.formats.model import Note
from bsmaker.grouplights_music import KICK, Pulse, Score, _landed
from bsmaker import pictures
from bsmaker.pictures import has_pictures
from bsmaker.wallart import Section, _Music

END = 320.0


class Loud:
    def __init__(self, quiet=()):
        self.quiet = quiet

    def loudness(self, t, width=0.2):
        return 0.0 if any(a <= t < b for a, b in self.quiet) else 0.8


def score(kinds=(0, 1, 2, 2, 2, 0, 1, 2, 2, 2), quiet=()):
    one = Score.__new__(Score)
    one.beat_s, one.offset_s = 0.5, 0.0
    one.stage = {0: 0.1, 1: 0.5, 2: 1.0}
    one.sections = [Section(n * 16, (n + 1) * 16, kind, 0.5, "mid", False, False, 0) for n, kind in enumerate(kinds)]
    one.hits, one.music = {KICK: []}, Loud(quiet)
    return one


@pytest.mark.parametrize("env", SHOWS)
def test_a_show_knows_all_it_moves(env):
    show = SHOWS[env]
    rest = {part.key: part for part in show.rest}
    assert len(rest) == len(show.rest) and {g for _, g, _ in rest} <= set(show.lamps)
    for act in show.acts:
        assert all(part.key in rest for part in act.parts)
        assert len({part.key for part in act.parts}) == len(act.parts)
    for part in (*show.rest, *(p for act in show.acts for p in act.parts)):
        for values in (part.home, part.far, part.late or 0.0, part.turn, *part.figures):
            assert not isinstance(values, tuple) or len(values) == show.lamps[part.group], part


@pytest.mark.parametrize("env", SHOWS)
def test_the_picture_changes_and_nothing_stays_for_long(env):
    acts = direct(SHOWS[env], score(), "1")
    assert len(acts) == 10
    # a stage with few lamps makes its pictures from how they stand
    assert len({id(act) for act in acts}) >= 4 and len({act.lit for act in acts}) >= 3
    assert all(not (a is b is c is d) for a, b, c, d in zip(acts, acts[1:], acts[2:], acts[3:]))


def test_waves_keep_to_the_bars():
    part = Part(T, 0, 2, far=1.0, every=2.0)
    assert [t for t, _ in _tops(part, 0, 8, 1.0, 1.0)] == [1, 3, 5, 7]
    tops = _tops(part, 0, 30, 1.0, 0.0)
    assert all(b - a == 2 and lasts == 2 for (a, lasts), (b, _) in zip(tops, tops[1:]))


def test_a_wave_runs_from_lamp_to_lamp_and_ends_at_home():
    tracks = [[] for _ in range(4)]
    part = Part(T, 0, 1, home=0.5, far=1.0, late=(0.0, 0.5, 1.0, 1.5), every=4.0)
    _perform(part, 4, tracks, 0.0, 32.0, 1.0, 0.0, lambda b: 1.0)
    tops = [[b for b, v, _ in track if v == 1.5] for track in tracks]
    for n, one in enumerate(tops[1:], 1):
        assert set(one) <= {b + 0.5 * n for b in tops[0]} | {0.5 * n + 4 * k for k in range(9)} and len(one) > 3
    assert all(track[-1][1] == 0.5 and track[-1][0] <= 32 for track in tracks)


@pytest.mark.parametrize("env", SHOWS)
def test_no_wave_where_the_song_is_still(env):
    still = score((2,) * 10, quiet=((68, 88),))
    acts = direct(SHOWS[env], still, "1")
    boxes = show_boxes(SHOWS[env], acts, still, lambda t: t * 2, END, 1.0, 0.0)
    every = [*SHOWS[env].rest, *(part for act in SHOWS[env].acts for part in act.parts)]
    waves = {part.key for part in every if part.far} - {part.key for part in every if part.turn}
    homes = {key: {v for part in every if part.key == key for h in (part.home, *part.figures)
                   for v in (h if isinstance(h, tuple) else (h,))} for key in waves}
    tops = [g["b"] + e["b"] for kind in (R, T) for g in boxes[kind] for box in g["e"] for e in box["l"][1:]
            if (key := (kind, g["g"], box["a"])) in waves
            and all(abs(e["r" if kind == R else "t"] - v) % 360 > 0.01 for v in homes[key])]
    assert not [b for b in tops if 142 < b < 174]


@pytest.mark.parametrize("env", SHOWS)
def test_every_lamp_goes_on_from_where_it_was(env):
    one = score()
    acts = direct(SHOWS[env], one, "1")
    for kind, groups in show_boxes(SHOWS[env], acts, one, lambda t: t * 2, END, 1.0, 0.0).items():
        value = "r" if kind == R else "t"
        last: dict = {}
        for g in groups:
            for box in g["e"]:
                key = g["g"], box["a"], box["f"]["t"]
                if key in last:
                    gap = abs(last[key][1] - box["l"][0][value])
                    jumps = box["l"][0]["e"] == -1  # in the dark, from one picture to the next
                    assert last[key][0] < g["b"] + 1e-3
                    assert jumps or min(gap, 360 - gap if kind == R else math.inf) < 0.02
                last[key] = g["b"] + box["l"][-1]["b"], box["l"][-1][value]


def test_a_piece_that_turns_never_stops_or_goes_back():
    tracks = [[], []]
    part = Part(R, 0, 2, turn=(4.0, -3.0), figures=(90.0,), form=8.0)
    for n, home in enumerate((0.0, 90.0, 0.0)):
        _perform(Part(R, 0, 2, home=home, turn=part.turn), 2, tracks, n * 32.0, (n + 1) * 32.0, 1.0, 0.0, lambda b: 1.0,
                 move=8.0)
    for track, speed in zip(tracks, part.turn):
        steps = [((v - u) / (b - a)) for (a, u, _), (b, v, _) in zip(track, track[1:]) if b - a > 1e-6]
        assert steps[-1] == pytest.approx(speed) and all(abs(s) < 25 for s in steps)
        assert sum(b - a for (a, u, _), (b, v, _) in zip(track, track[1:])
                   if b - a > 1e-6 and (v - u) / (b - a) == pytest.approx(speed)) >= 96 - 3 * 8


def test_a_scene_that_comes_back_goes_on_with_its_next_figure():
    from bsmaker.grouplights_acts import Show
    part = Part(T, 0, 1, figures=(0.2, 0.4, 0.6, 0.8))
    one, other = Act(frozenset({0}), (part,)), Act(frozenset({1}))
    song = score((2, 0) * 5)
    show = Show({0: 1}, (Part(T, 0, 1),), (one,), (one,), (one,))
    boxes = show_boxes(show, [one, other] * 5, song, lambda t: t * 2, END, 1.0, 0.0)[T]
    seen = {e["t"] for g in boxes for box in g["e"] for e in box["l"]}
    assert {0.0, 0.2, 0.4, 0.6, 0.8} <= seen


def test_an_act_needs_no_parts():
    assert Act(frozenset({1})).parts == ()


CUT = [env for env in SHOWS if has_pictures(env)]


@pytest.mark.parametrize("env", CUT)
def test_a_part_that_returns_has_its_pictures_again(env):
    acts = direct(SHOWS[env], score(), "1")
    for was, first, again in zip(acts[4:], acts[:5], acts[5:]):  # the same song twice
        common = (was.seen & first.seen).bit_count() / max((was.seen | first.seen).bit_count(), 1)
        assert again is first or common > 0.7 and again is not was  # its own would look like the one before it
    assert len({id(a) for a in acts[2:5]}) == 2


@pytest.mark.parametrize("env", CUT)
def test_a_song_keeps_to_a_few_pictures_and_the_next_one_has_others(env):
    themes = set()
    for late in range(12):  # twelve songs
        one = score()
        one.sections = [replace(s, start_s=s.start_s + late, end_s=s.end_s + late) for s in one.sections]
        acts = direct(SHOWS[env], one, "1")
        assert len({id(act) for act in acts}) <= 6
        themes.add(frozenset(SHOWS[env].acts.index(act) for act in acts))
    assert len(themes) >= 4


@pytest.mark.parametrize("env", CUT)
def test_a_picture_is_a_few_things_and_the_rest_is_dark(env):
    show = SHOWS[env]
    assert all(len(pool) >= 2 for pool in (show.quiet, show.mid, show.loud))
    for act in show.acts:
        assert act.lit and not act.lit & act.idle
        assert set(act.only) <= act.lit and set(act.roles) <= act.lit
        for g, lamps in act.only.items():
            assert lamps and len(set(lamps)) == len(lamps)


@pytest.mark.parametrize("env", CUT)
def test_what_is_dark_and_carries_nothing_is_not_moved(env):
    show, one = SHOWS[env], score()
    acts = direct(show, one, "1")
    for groups in show_boxes(show, acts, one, lambda t: t * 2, END, 1.0, 0.0).values():
        for g in groups:
            at = min(int((g["b"] + 1e-3) // 32), 9)
            if at and g["g"] in acts[at].idle:
                assert all(len({e.get("r", e.get("t")) for e in box["l"]}) == 1 for box in g["e"]), (g["g"], g["b"])


def test_only_a_drop_begins_in_the_dark():
    """Elsewhere some lamps go on shining while the others change, and the big things of a picture never rest."""
    show = SHOWS["RockMixtapeEnvironment"]
    parts = [Section(a / 2, (a + 32) / 2, kind, 0.5, "mid", False, False, 0)
             for a, kind in ((0, 0), (32, 1), (64, 2), (96, 1), (128, 0))]
    one = Score.__new__(Score)
    parts[2] = replace(parts[2], drop=True)
    one.beat_s, one.offset_s, one.sections, one.stage = 0.5, 0.0, parts, {0: 0.1, 1: 0.5, 2: 1.0}
    acts = [show.quiet[0], show.mid[0], show.loud[0], show.mid[1], show.quiet[1]]
    units = [(g,) for g in sorted(show.lamps)]
    found = changes(show, acts, one, units, {}, set(), "1")
    assert set(found.late) == {1, 3, 4}
    assert all(2 in found.dark[g] for g in show.lamps)
    for n in found.late:
        assert 0 < len(found.late[n] & acts[n - 1].lit) < len(acts[n - 1].lit)
    for g, spans in found.resting.items():
        for a, b, left in spans:
            assert left > 0  # it grows dim, it does not vanish and come back
            n = int((a + 1e-6) // 32)
            assert b - a >= 4 and b <= 32 * (n + 1) + 1e-6 and g in acts[n].lit and g not in acts[n].anchor


def _song(*parts, drop=()):
    one = Score.__new__(Score)
    one.beat_s, one.offset_s, one.stage = 0.5, 0.0, {0: 0.1, 1: 0.5, 2: 1.0}
    one.sections = [replace(Section(n * 16, (n + 1) * 16, kind, 0.5, "mid", False, False, 0), drop=n in drop)
                    for n, kind in enumerate(parts)]
    one.hits, one.music = {KICK: []}, Loud()
    return one


def _two(crosses=()):
    """Two pictures of one solid lamp that stands at 0 in the first and at 1 in the second."""
    key = (T, 1, 0)
    acts = [Act(frozenset({1}), (Part(*key, home=float(n)),), number=n) for n in (0, 1)]
    return Show({1: 1}, (Part(*key),), (), tuple(acts), (), solid=frozenset({1}),
                crosses={way: frozenset({1}) for way in crosses}), acts


def _way(show, acts, one):
    swaps = changes(show, acts, one, [(1,)], {}, set(), "1")
    boxes = show_boxes(show, acts, one, lambda t: t * 2, 64.0, 1.0, 0.0, swaps.late, {}, swaps.glides)["translation"]
    return swaps, [(g["b"] + e["b"], e["t"]) for g in boxes for box in g["e"] for e in box["l"]]


def test_what_shines_in_both_pictures_goes_to_its_new_place_in_the_light():
    show, acts = _two()
    swaps, way = _way(show, acts, _song(1, 1))
    assert swaps.glides == {1: {1: 6.0}} and not swaps.dark[1]
    there = next(b for b, v in way if v == 1.0)
    assert 32 + 5 < there <= 32 + 6 + 2  # beats, and up to two more for the second half of the lamps


def test_what_would_go_through_the_track_goes_in_the_dark():
    show, acts = _two([(0, 1)])
    swaps, way = _way(show, acts, _song(1, 1))
    assert not swaps.glides and swaps.dark[1] == (1,)


def test_a_solid_thing_rushes_to_its_place_at_a_drop():
    show, acts = _two()
    swaps, way = _way(show, acts, _song(1, 2, drop=(1,)))
    assert swaps.dark[1] == (1,)  # its light goes out and comes with the drop
    assert 32.5 < next(b for b, v in way if v == 1.0) <= 34


def test_a_colour_goes_over_into_the_next_one():
    was, new = Pulse(0.0, 0, 0.5, 0.5, 0.0, 0.0), Pulse(32.0, 1, 1.0, 0.8, 1.0, 0.0, KICK)
    out = _crossed([was, new, replace(new, beat=33.0), replace(new, beat=36.0)], 32.0, 3.0)
    assert [p.beat for p in out] == [0.0, 32.0, 36.0]
    assert (out[1].was, out[1].colour, out[1].top, out[1].rest, out[1].slow) == ((0, False), 1, 0.5, 0.8, True)


@pytest.mark.parametrize("late", (-2, 0, 1, 3))
def test_a_drop_is_where_the_song_stays_loud(late):
    beat, frames = 0.5, 86.1328125
    mel = np.full((int(40 * frames), 80), -5.0, dtype=np.float32)
    mel[:int(14 * frames)] = 0.0
    mel[int((16 + late * beat) * frames):] = 0.0
    mel[int(15.7 * frames) - int(0.1 * frames):int(15.7 * frames)] = max(-5.0, float(late == 0) - 3.0)  # a little fill
    one = _song(1, 2, drop=(1,))
    notes = [Note(t, t * 2, 0, 0, 0, 0) for t in np.arange(0.5, 39, 0.5)]
    found = _landed(one.sections, _Music(notes, mel, 120.0, 0.0, 40.0))
    assert found[1].start_s == found[0].end_s == pytest.approx(16 + late * beat)


def test_both_sides_of_a_picture_stay_or_go():
    room = {1: (-5, 0, 0, -4, 1, 1), 2: (4, 0, 0, 5, 1, 1), 3: (4, 0, 0, 5, 1, 1)}
    old = Act(frozenset({1, 2}), anchor=frozenset({1, 2}), room={g: room[g] for g in (1, 2)}, number=0)
    new = Act(frozenset({3}), room={3: room[3]}, number=1)  # it stands where the right one of the two is
    show = Show({1: 1, 2: 1, 3: 1}, (), (), (old, new), ())
    assert furnished(show, [old, new], _song(1, 1), {}, (), [(1, 2), (3,)])[1].kept == frozenset()
    assert furnished(show, [old, new], _song(1, 1), {}, (), [(1,), (2,), (3,)])[1].kept == frozenset({1})


def test_a_lamp_at_rest_is_still_seen():
    pulses = [Pulse(b, 0, 1.0, 0.3, 1.0, 0.0, KICK) for b in (0.0, 2.0, 4.0, 6.0, 8.0)]
    dim, gone = (_resting(pulses, 4.0, 8.0, left) for left in (0.4, 0.0))
    assert [p.rest for p in dim if 4 <= p.beat < 8] == [pytest.approx(0.12)] and dim[-1].top == 1.0
    assert [p.rest for p in gone if 4 <= p.beat < 8] == [0.0]


def test_what_is_white_in_a_picture_never_takes_a_colour():
    pulse = Pulse(4.0, 0, 1.0, 0.3, 1.0, 0.0, KICK, white=True)
    white, second = (_in_role(pulse, role, 0, lambda colour, boosted: 1.0) for role in (2, 1))
    assert white.pale and 0 < white.rest < white.top < pulse.top
    assert not second.pale and second.white and second.colour == 1


def test_a_drop_shows_something_else_and_much_of_it():
    def act(full, *groups):
        return Act(frozenset(groups), full=full, seen=sum(1 << g for g in groups))

    same, small, new = act(60, 1, 2), act(5, 7), act(60, 3, 4)
    loud = (same, small, new, act(60, 1, 2, 5), act(60, 1, 2, 6))
    show = Show(dict.fromkeys(range(8), 1), (), (act(20, 0),), (act(60, 1, 2),), loud)
    for seed in "123456":
        one = score((0, 1, 2, 2))
        one.sections[2] = replace(one.sections[2], drop=True)
        acts = direct(show, one, seed)
        assert acts[2] is new


def test_the_stage_draws_back_before_a_drop_that_would_be_no_news():
    def act(full, seen):
        return Act(frozenset({0}), full=full, seen=seen)

    small, big = act(25, 0b1), (act(60, 0b11110), act(60, 0b11101), act(60, 0b11011))
    show = Show({0: 1}, (), (small,), (small,), big)
    one = score((2, 2, 2))
    one.sections[2] = replace(one.sections[2], drop=True)
    acts = direct(show, one, "1")
    assert acts[0] in big and acts[1] is small and acts[2] in big


def test_what_would_stand_in_the_way_of_the_next_picture_leaves_with_the_rest():
    box = (0, 0, 10, 5, 5, 15)
    old = Act(frozenset({0, 1, 2, 3}), room={0: box, 1: (50, 0, 10, 55, 5, 15)})
    new = Act(frozenset({4, 5}), room={4: box})
    assert _in_the_way(old, new, 0, {4}) and not _in_the_way(old, new, 1, {4}) and not _in_the_way(old, new, 0, set())
    show = Show(dict.fromkeys(range(6), 1), (), (), (old, new), ())
    for seed in "123456":
        late = changes(show, [old, new], score((1, 1)), [(g,) for g in range(6)], {}, set(), seed).late
        assert 0 not in late[1] and late[1]


def test_the_heads_of_daft_punk_stay_away():
    show = SHOWS["DaftPunkEnvironment"]
    away = {part.key: part.home for part in show.rest}
    heads = {*range(19, 25), *range(48, 56)}
    assert not any(heads & act.lit for act in show.acts)
    assert not any(part.group in heads for act in show.acts for part in act.parts)
    assert away[T, 23, 1] == away[T, 24, 1] == -60


def test_the_show_changes_where_the_song_comes_in():
    fps, beat = 22050 / 256, 0.5
    mel = np.full((round(80 * fps), 80), 0.2, np.float32)
    mel[round(37 * fps):round(70 * fps)] = 1.6  # beat 74, in the middle of a section
    one = Score(mel, [Note(n * beat, float(n), 1, 0, n % 2, 1) for n in range(4, 150)], 120.0, 0.0, 80.0)
    assert [s.start_s for s in one.sections if s.drop] == [pytest.approx(37, abs=1.1 * beat)]
    assert all(a.end_s == b.start_s for a, b in zip(one.sections, one.sections[1:]))


@pytest.mark.parametrize("env", [env for env in SHOWS if has_pictures(env)])
def test_a_new_part_never_begins_with_the_picture_that_is_there(env):
    for seed in "12345678":
        acts = direct(SHOWS[env], score((1, 2, 3, 4, 5, 6, 7, 8)), seed)
        assert all(a is not b for a, b in zip(acts, acts[1:]))


@pytest.mark.parametrize("env", sorted(f"{info.name}" for info in pkgutil.iter_modules(pictures.__path__)))
def test_no_picture_of_a_song_is_on_one_side(env):
    data = import_module(f"{pictures.__name__}.{env}").DATA["pictures"]
    left = [picture for picture in data if not _lopsided(picture[-1])]
    assert {mood for mood, *_ in left} == {0, 1, 2} and len(left) >= len(data) - 2


def test_lopsided():
    row = (1 << 24) - 1
    assert _lopsided(row) and _lopsided(row << 24) and not _lopsided(row | row << 24)
    assert not _lopsided(row | row << 24 + 48 * 3)


def test_the_light_goes_over_slowly_where_nothing_breaks_in():
    pulses = [Pulse(0.0, 0, 0.0, 0.3, 0.0, 0.0), Pulse(16.0, 0, 0.0, 0.0, 0.0, 0.0), Pulse(17.0, 1, 0.0, 0.0, 0.0, 0.0)]
    gone = _eased(pulses, 16.0, 4.0)
    assert (gone[1].top, gone[1].rest, gone[1].decay, gone[1].slow) == (0.3, 0.0, 4.0, True) and len(gone) == 2
    there = _unseen([Pulse(0.0, 0, 0.0, 0.3, 0.0, 0.0), Pulse(16.0, 0, 1.0, 0.3, 1.0, 0.0, KICK)], [(16.0, 16.0, 4.0)])
    assert [(p.beat, p.top, p.rest, p.slow) for p in there[1:]] == [(14.0, 0.3, 0.0, True), (pytest.approx(16.05), 0.0, 0.3, True)]


def test_the_room_goes_on_glowing_in_the_calm_parts():
    show = Show({1: 1}, (), (), (Act(frozenset({0, 1, 3})), Act(frozenset({1, 4}))), ())
    found = changes(show, show.mid, score((1, 1)), [(g,) for g in range(5)], {}, {3}, "1")
    assert found.glow == {1: {0}} and found.slow[1] > 1


def test_lightning_is_short_and_keeps_away_from_the_flames():
    one = score((0, 1, 2))
    one.stage, one.hits = {0: 0.1, 1: 0.5, 2: 1.0}, {KICK: [(n * 1.0, 1.0) for n in range(48)]}
    found = strikes(one, [0, 1, 2], "1")
    times = [t for t, _ in found]
    assert times and min(times) >= one.sections[1].start_s and {level for _, level in found} == {1, 2}
    assert all(1 <= (t / one.beat_s) % 4 <= 3 for t in times)
    assert sum(level == 2 for _, level in found) > sum(level == 1 for _, level in found)
    shown, places = bolt_lights("MetallicaEnvironment", one, [0, 1, 2], lambda t: 2 * t, 200.0, {20: 4}, "1")
    for row in shown[1:]:
        for box in row["e"]:
            assert box["e"][-1]["s"] == 0 and box["e"][-1]["b"] <= 2 or row["b"] == 0
    assert {row["g"] for row in places} == {20, 21}
    for row in places:
        side = [box["l"][0]["t"] for box in row["e"] if box["a"] == 0]
        assert len(side) == 4 and sum(side) == pytest.approx(0) and min(map(abs, side)) >= 0.4  # far from the track


def test_the_biggest_things_go_on_glowing_as_they_moved():
    box = (20, 0, 10, 25, 5, 15)
    window = Part(R, 0, 2, home=10.0, figures=(20.0,), form=6.0)
    old = Act(frozenset({0, 1}), (window,), anchor=frozenset({0}), room={0: box})
    new, same = Act(frozenset({2}), idle=frozenset({0, 1})), Act(frozenset({0}))
    show = Show(dict.fromkeys(range(3), 1), (Part(R, 0, 2),), (), (old, new), ())
    one = score((1, 1))
    found = furnished(show, [old, new], one, {})
    assert found[1].kept == {0} and window in found[1].parts
    assert changes(show, found, one, [(0,), (1,), (2,)], {}, set(), "1").glow == {1: {0}}
    assert furnished(show, [old, same], one, {})[1] is same
    way = [(row["b"] + e["b"], e["r"]) for row in show_boxes(show, found, one, lambda t: 2 * t, 64.0, 1.0, 0.0)[R]
           for box in row["e"] for e in box["l"]]
    assert max(abs((b - a + 180) % 360 - 180) for (s, a), (t, b) in zip(way, way[1:]) if t - s < 1) < 0.1  # no jump


def test_the_two_rings_of_daft_punk_hang_as_mirror_images():
    for _, lit, _, roles, frames, turns, sways, *_ in import_module(f"{pictures.__name__}.daftpunk").DATA["pictures"]:
        assert {14, 15} <= set(lit) and not {16, 17} & set(lit) and roles.get(14) == roles.get(15)
        assert all((g + 4 if g < 32 else g - 4) in lit for g in lit if 28 <= g < 36)
        assert not {14, 15, 44, 45} & {g for g, *_ in (*turns, *sways)}
        for frame in frames:
            at = {(kind, g, axis): np.array(value, float) for kind, g, axis, value in frame}
            assert np.allclose((at["r", 14, 1] + at["r", 15, 1]) % 360, 0)
            assert np.allclose((at["r", 44, 2] + at["r", 45, 2]) % 360, 0)
