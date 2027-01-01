import random

import numpy as np
import pytest

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Arc, Bomb, Chain, Layers, Note, Obstacle
from bsmaker.formats.writer import LevelData, _validate
from bsmaker.playability.layers import check_layers, wall_cells
from bsmaker.shows import (
    _PATTERNS, _TUNNELS, MAX_STEP_S, MIN_BREAK_S, MIN_WALL_STEP_S, SHOW_SPACING_S, Show, Sound, _pattern_walls,
    add_shows, map_energy)

BPM = 120.0
REACTION = 0.7


def note(t, color, x=None, y=0, d=1):
    return Note(t, t * BPM / 60, (1 if color == 0 else 2) if x is None else x, y, color, d)


def song(breaks, duration=120.0, dots=False):
    """Alternating hands every 0.5 s, with nothing inside the breaks (start, end)."""
    out = []
    for k in range(int(duration * 2)):
        t = k * 0.5
        if any(a < t < b for a, b in breaks):
            continue
        out += [note(t, 0, d=8 if dots else 1), note(t, 1, d=8 if dots else 1)]
    return out


def mel(duration=120.0, level=0.0, parts=()):
    """Flat loudness with a hit on every half beat; `parts` = (start, end, level)."""
    m = np.full((int(duration * FRAMES_PER_SECOND) + 1, 80), level, np.float32)
    for a, b, v in parts:
        m[int(a * FRAMES_PER_SECOND):int(b * FRAMES_PER_SECOND)] = v
    for k in range(int(duration * 4)):
        m[min(round(k * 0.25 * FRAMES_PER_SECOND), len(m) - 1)] += 1.0
    return m


def run(notes, sound, level=3, seed=0, duration=120.0, nps=5.0, styles=(), bpm=BPM, **layers):
    return add_shows(notes, sound, bpm, 0.0, duration, level, seed, REACTION, nps, styles, **layers)


BREAKS = [(10.0, 15.0), (30.0, 32.5), (50.0, 54.0), (70.0, 78.0), (95.0, 98.0)]


def results(**kw):
    notes = song(BREAKS)
    for seed in range(30):
        yield notes, run(notes, mel(), seed=seed, **kw)


def test_all_kinds_appear_and_never_break_a_rule():
    kinds, names = set(), set()
    for notes, r in results():
        kinds |= {s.kind for s in r.shows}
        names |= {s.name for s in r.shows}
        assert len(r.shows) == 4  # 2 per minute
        layers = Layers(tuple(r.bombs), tuple(r.obstacles), tuple(r.arcs), (), (), False, 0)
        assert check_layers(notes, layers) == []
    assert kinds == {"arcs", "walls", "bombs"}
    assert {"tunnel", "tunnel_floor", "pulses", "gates", "zipper", "corridor"} <= names
    assert any(n.startswith("arcs+") for n in names)


def test_middle_columns_stay_free_and_notes_have_room():
    for _, r in results():
        for w in r.obstacles:
            assert not {x for x, _ in wall_cells(w)} & {1, 2}
            a, b = next(g for g in BREAKS if g[0] < w.time_s < g[1])
            assert w.time_s >= a + 0.45 - 1e-6 and w.time_s + w.duration_s <= b - 0.75 + 1e-6
            assert -3 <= w.x and w.x + w.w <= 7 and w.y + w.h <= 5
        for q in r.bombs:
            assert q.x in (0, 3)
            a, b = next(g for g in BREAKS if g[0] < q.time_s < g[1])
            assert q.time_s >= a + 0.6 - 1e-6 and q.time_s <= b - 0.85 + 1e-6


def test_long_arc_joins_the_notes_around_the_break():
    notes = song([(30.0, 32.0)])
    r = run(notes, mel())  # too short for walls or bombs
    assert [s.kind for s in r.shows] == ["arcs"]
    assert {(a.color, a.time_s, a.tail_time_s) for a in r.arcs} == {(0, 30.0, 32.0), (1, 30.0, 32.0)}


@pytest.mark.parametrize("case", ["dots", "chain", "far_side", "one_hand_stops_early", "too_long"])
def test_no_arc_where_it_does_not_fit(case):
    end = 36.0 if case == "too_long" else 32.0
    notes = song([(30.0, end)], dots=case == "dots")
    chains = []
    if case == "far_side":
        notes = [note(n.time_s, n.color, x=3 - 3 * n.color) if n.time_s == 30.0 else n for n in notes]
    if case == "chain":
        chains = [Chain(30.0, 60.0, c, 1 + c, 0, 1, 30.1, 60.2, 1 + c, 0, 3, 1.0) for c in (0, 1)]
    if case == "one_hand_stops_early":
        notes = [n for n in notes if not (n.color == 0 and 28.0 < n.time_s <= 30.0)]
    r = run(notes, mel(), chains=chains)
    if case == "one_hand_stops_early":
        assert {a.color for a in r.arcs} == {1}
    else:
        assert r.arcs == []


def test_arcs_do_not_cross():
    notes = [n for n in song([(30.0, 32.0)]) if n.time_s != 32.0]
    notes += [note(32.0, 0, x=2), note(32.0, 1, x=1)]
    assert len(run(notes, mel()).arcs) == 1


def test_short_free_arc_is_replaced_and_a_finished_one_stays():
    notes = song([(30.0, 32.0)])
    short = Arc(30.0, 60.0, 0, 1, 0, 1, 30.5, 61.0, 1, 1, 1)
    full = Arc(30.0, 60.0, 1, 2, 0, 1, 32.0, 64.0, 2, 0, 1)
    arcs = run(notes, mel(), arcs=[short, full]).arcs
    assert short not in arcs and full in arcs and len(arcs) == 2


def test_silent_break_stays_empty():
    notes = song([(30.0, 36.0)])
    assert run(notes, mel(parts=[(30.0, 36.0, -9.0)])).shows == ()
    assert len(run(notes, mel()).shows) == 1


def test_quiet_break_gets_no_bombs():
    notes = song([(30.0, 36.0)])
    sound = mel(parts=[(30.0, 36.0, -3.7)])
    assert all(run(notes, sound, seed=s).shows[0].kind != "bombs" for s in range(20))


def test_rising_music_builds_up():
    notes = song([(30.0, 37.0)])
    sound = mel(parts=[(30.0, 32.3, -1.5), (34.6, 37.0, 1.0)])
    names = {s.name for k in range(20) for s in run(notes, sound, seed=k).shows if s.kind == "walls"}
    assert names == {"stairs", "countdown"}


def test_learned_decor_makes_room_but_a_duck_wall_stays():
    notes = song([(30.0, 36.0)])
    old = Obstacle(32.0, 64.0, 1.0, 2.0, 0, 0, 1, 5)
    bomb = Bomb(33.1, 66.2, 1, 0)
    r = run(notes, mel(), obstacles=[old], bombs=[bomb])
    assert r.shows and old not in r.obstacles and bomb not in r.bombs
    duck = Obstacle(32.0, 64.0, 0.5, 1.0, 0, 2, 4, 3)
    r = run(notes, mel(), obstacles=[duck], bombs=[bomb])
    assert r.shows == () and r.obstacles == [duck] and r.bombs == [bomb]


def test_number_and_spacing_of_shows():
    many = [(k * 6.0 + 1.0, k * 6.0 + 4.0) for k in range(19)]
    notes = song(many)
    counts = [len(run(notes, mel(), level=lv).shows) for lv in (0, 1, 2, 3)]
    assert counts == [0, 1, 3, 4]
    shows = run(notes, mel()).shows
    assert all(b.start_s - a.end_s >= SHOW_SPACING_S for a, b in zip(shows, shows[1:]))
    assert all(s.end_s - s.start_s >= MIN_BREAK_S for s in shows)


def test_level_zero_bad_tempo_and_few_notes_change_nothing():
    notes, wall = song(BREAKS), Obstacle(12.0, 24.0, 1.0, 2.0, 0, 0, 1, 5)
    assert run(notes, mel(), level=0, obstacles=[wall]).obstacles == [wall]
    assert add_shows(notes, mel(), 0.0, 0.0, 120.0, 3, 0, REACTION, 5.0).shows == ()
    assert run([], mel()).shows == () and run(notes[:1], mel()).shows == ()
    assert run(notes, np.zeros((0, 80), np.float32)).shows == ()


def test_same_seed_same_show_and_fast_tempo_does_not_strobe():
    notes = song(BREAKS)
    assert run(notes, mel(), seed=5) == run(notes, mel(), seed=5)
    r = run(notes, mel(), bpm=400.0, seed=1)
    times = sorted({o.time_s for o in (*r.obstacles, *r.bombs)})
    assert times and min(b - a for a, b in zip(times, times[1:])) >= MIN_WALL_STEP_S - 1e-6


def test_no_bomb_and_no_inner_wall_along_a_show_arc():
    notes = song([(30.0, 32.0)])
    # the blue hand starts its arc a little before the break
    notes = [n for n in notes if not (n.color == 1 and n.time_s == 30.0)]
    bombs = [Bomb(29.95, 59.9, 3, 0), Bomb(31.0, 62.0, 1, 0)]
    inner, outer = Obstacle(31.0, 62.0, 0.2, 0.4, 3, 0, 1, 5), Obstacle(31.0, 62.0, 0.2, 0.4, 4, 0, 1, 5)
    r = run(notes, mel(), bombs=bombs, obstacles=[inner, outer])
    assert len(r.arcs) == 2 and r.bombs == [] and r.obstacles == [outer]


@pytest.mark.parametrize("start", [32.0, 50.0])
def test_a_later_arc_of_the_same_hand_does_not_stop_a_show_arc(start):
    later = [Arc(start, start * 2, c, 1 + c, 0, 1, start + 0.5, start * 2 + 1, 1 + c, 0, 1) for c in (0, 1)]
    r = run(song([(30.0, 32.0)]), mel(), arcs=later)
    assert sorted(a.color for a in r.arcs if a.time_s == 30.0) == [0, 1]


def seen(nps, bpm=BPM, styles=(), seeds=60):
    notes, sound = song(BREAKS), mel()
    return [(s, r) for k in range(seeds)
            for r in [run(notes, sound, seed=k, nps=nps, bpm=bpm, styles=styles)] for s in r.shows]


def share(shows, kind):
    return sum(s.kind == kind for s, _ in shows) / len(shows)


def test_easy_maps_get_calm_shows_and_dense_maps_wild_ones():
    easy, wild = seen(1.5), seen(6.5)
    assert share(easy, "bombs") == 0 and share(wild, "bombs") > 0.2
    assert share(easy, "arcs") > share(wild, "arcs")
    easy_names = {s.name for s, _ in easy if s.kind == "walls"}
    wild_names = {s.name for s, _ in wild if s.kind == "walls"}
    assert "rails" in easy_names and not {"zipper", "pulses", "gates"} & easy_names
    assert "zipper" in wild_names and not {"rails", "canopy", "low_wave"} & wild_names
    walls = lambda shows: np.mean([len(r.obstacles) for _, r in shows])  # noqa: E731
    assert walls(wild) > walls(easy)


def test_every_pattern_is_used_somewhere():
    names = {s.name.removeprefix("arcs+") for nps in (1.5, 3.0, 5.0, 7.0) for s, _ in seen(nps)}
    rising = mel(parts=[(a, a + (b - a) / 2.2, -1.5) for a, b in BREAKS])
    names |= {s.name.removeprefix("arcs+") for k in range(30)
              for s in run(song(BREAKS), rising, seed=k).shows}
    assert set(_PATTERNS) | set(_TUNNELS) <= names


def test_songs_differ_even_with_the_same_seed():
    looks = {tuple(s.name for s in run(song(BREAKS), mel(), duration=120.0 + k).shows) for k in range(12)}
    assert len(looks) >= 8


@pytest.mark.parametrize("bpm", [60.0, 90.0, 175.0, 300.0])
def test_rules_hold_and_the_rhythm_fits_at_any_tempo(bpm):
    notes = song(BREAKS)
    for nps in (1.5, 3.5, 6.5):
        for _, r in seen(nps, bpm=bpm, seeds=12):
            layers = Layers(tuple(r.bombs), tuple(r.obstacles), tuple(r.arcs), (), (), False, 0)
            assert check_layers(notes, layers) == []
            for q in (r.obstacles, r.bombs):
                times = sorted({o.time_s for o in q})
                gaps = [y - x for x, y in zip(times, times[1:]) if y - x < 5]
                assert not gaps or min(gaps) >= MIN_WALL_STEP_S - 1e-6
    assert MAX_STEP_S < 1.0


def test_style_moves_the_energy():
    assert map_energy(3.0, ("speed",)) > map_energy(3.0) > map_energy(3.0, ("accuracy",))
    assert map_energy(0.5) == 0.0 and map_energy(20.0, ("speed",)) == 1.0


def test_walls_around_an_arc_stay_beside_the_track():
    framed = [r for nps in (1.5, 6.5) for s, r in seen(nps) if s.name.startswith("arcs+")]
    assert len(framed) > 10
    for r in framed:
        for a in r.arcs:
            assert not any(wall_cells(o) and a.time_s < o.time_s < a.tail_time_s for o in r.obstacles)


def test_silent_breaks_do_not_use_up_the_limit():
    # the two longest breaks are silent; level 1 allows one show in two minutes
    notes = song([(10.0, 18.0), (40.0, 47.0), (70.0, 73.0)])
    sound = mel(parts=[(10.0, 18.0, -9.0), (40.0, 47.0, -9.0)])
    assert [s.start_s for s in run(notes, sound, level=1).shows] == [70.0]


def test_breaks_quieter_than_the_whole_song_can_still_have_bombs():
    notes, sound = song(BREAKS), mel(parts=[(a, b, -1.5) for a, b in BREAKS])
    kinds = [s.kind for k in range(40) for s in run(notes, sound, seed=k, nps=6.0).shows]
    assert kinds.count("bombs") / len(kinds) > 0.1


@pytest.mark.parametrize("bpm", [60.0, 75.0, 90.0, 120.0, 174.0, 218.0])
def test_patterns_keep_their_shape_at_any_tempo(bpm):
    beat_s = felt_beat_s(bpm)
    sound = Sound(mel(), 0.0, 120.0)
    rng = random.Random(0)
    walls = _pattern_walls("countdown", 0.0, 8.0, beat_s, beat_s, 0.0, sound, rng)
    t = sorted({w[0] for w in walls})
    gaps = [b - a for a, b in zip(t, t[1:])]
    assert gaps[0] > 2.9 * gaps[-1] and max(gaps) <= 1.35 and min(gaps) >= MIN_WALL_STEP_S - 1e-6
    assert all(a[2] <= g for a, g in zip(sorted(walls)[::2], gaps))
    for name in ("canopy", "gates"):
        t = sorted({w[0] for w in _pattern_walls(name, 0.0, 6.0, 0.8, beat_s, 0.0, sound, rng)})
        assert max(b - a for a, b in zip(t, t[1:])) <= MAX_STEP_S + 1e-6


def test_a_short_break_never_gets_a_single_wall_on_one_side():
    notes = song([(10.0, 13.5), (40.0, 43.0)])
    for seed in range(60):
        for show in (r := run(notes, mel(), seed=seed, nps=1.0, bpm=90.0)).shows:
            if show.name.endswith("handover"):
                assert len({w.time_s for w in r.obstacles if show.start_s < w.time_s < show.end_s}) >= 2


def test_breaks_next_to_a_dodge_phrase_stay_empty():
    dodge = Show("dodge", "notes", 29.0, 33.0)
    for seed in range(10):
        assert all(s.end_s < 29.0 or s.start_s > 33.0 for s in run(song(BREAKS), mel(), seed=seed, keep_clear=[dodge]).shows)


def test_every_show_can_be_written(tmp_path):
    """The writer refuses walls outside its range: a pattern must never stop a map from being made."""
    shapes = {(w.x, w.y, w.w, w.h) for _, r in results() for w in r.obstacles}
    assert min(s[0] for s in shapes) < -1  # the wide ones are in it
    walls = [Obstacle(4.0 + k, 8.0 + 2 * k, 0.5, 1.0, *s) for k, s in enumerate(sorted(shapes))]
    _validate(LevelData("Expert", 16.0, 0.0, [note(1.0, 0)], obstacles=walls))
