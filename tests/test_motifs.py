import numpy as np
import pytest

from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Arc, Bomb, Layers, Note, Obstacle
from bsmaker.motifs import _MOTIFS, add_motifs
from bsmaker.playability.layers import check_layers, wall_cells
from bsmaker.shows import MIN_WALL_STEP_S, Show

BPM = 120.0
DURATION = 120.0


def song(step=0.5, columns=(1, 2), bpm=BPM):
    """The hands alternate, one note each `step` seconds."""
    return [Note(k * step, k * step * bpm / 60, columns[k % 2], 0, k % 2, 1) for k in range(int(DURATION / step))]


def mel(level=1.0):
    return np.full((int(DURATION * FRAMES_PER_SECOND) + 1, 80), level, np.float32)


def run(notes, nps=2.0, level=3, seed=0, bpm=BPM, **layers):
    return add_motifs(notes, mel(), bpm, 0.0, DURATION, level, seed, 0.8, nps, **layers)


def times(walls):
    return sorted({round(w.time_s, 4) for w in walls})


@pytest.mark.parametrize("columns", [(1, 2), (0, 3)])
@pytest.mark.parametrize("bpm", [60.0, 95.0, 120.0, 174.0, 260.0])
def test_rules_hold_and_the_middle_stays_free(bpm, columns):
    notes = song(columns=columns, bpm=bpm)
    for seed in range(8):
        walls, count = run(notes, seed=seed, bpm=bpm)
        assert count > 0
        assert check_layers(notes, Layers((), tuple(walls), (), (), (), False, 0)) == []
        assert not {x for w in walls for x, _ in wall_cells(w)} & {1, 2}
        t = times(walls)
        assert min(b - a for a, b in zip(t, t[1:])) >= MIN_WALL_STEP_S - 1e-3
        assert all(0 <= w.y <= 2 and 1 <= w.h <= 5 and w.x in (-1, 0, 3, 4) for w in walls)


def test_calm_maps_get_more_walls_than_dense_ones():
    per_minute = [np.mean([len(run(song(), nps=nps, seed=s)[0]) for s in range(20)]) / 2 for nps in (1.5, 4.0, 8.0)]
    assert per_minute[0] > per_minute[1] > per_minute[2]
    assert 50 <= per_minute[0] <= 75 and 34 <= per_minute[2] <= 55


def test_outer_columns_only_when_empty_and_calm():
    inner = [w for s in range(5) for w in run(song(), nps=2.0, seed=s)[0] if w.x in (0, 3)]
    assert inner and all(w.h <= 2 for w in inner)
    assert all(w.x in (-1, 4) for w in run(song(columns=(0, 3)), nps=2.0)[0])
    assert all(w.x in (-1, 4) for w in run(song(), nps=7.0)[0])


@pytest.mark.parametrize("bpm", [60.0, 90.0, 150.0, 218.0, 224.0])
def test_walls_per_minute_do_not_depend_on_the_tempo(bpm):
    count = np.mean([len(run(song(bpm=bpm), nps=3.0, level=2, seed=s, bpm=bpm)[0]) for s in range(10)]) / 2
    assert 38 <= count <= 58


def test_an_arc_keeps_the_walls_outside():
    arcs = [Arc(t, t * 2, 0, 1, 0, 1, t + 4.0, t * 2 + 8, 1, 0, 0) for t in np.arange(0.0, DURATION, 4.0)]
    assert all(w.x in (-1, 4) for s in range(5) for w in run(song(), seed=s, arcs=arcs)[0])


def test_a_bomb_in_the_way_moves_the_walls_outside():
    bombs = [Bomb(t / 4, t / 4 * 2, x, y) for t in range(480) for x in (0, 3) for y in range(3)]
    assert all(w.x in (-1, 4) for w in run(song(), bombs=bombs)[0])


def test_gameplay_walls_and_shows_are_left_alone():
    duck = [Obstacle(t, t * 2, 0.5, 1.0, 0, 2, 4, 3) for t in np.arange(1.0, DURATION, 2.0)]
    assert run(song(), obstacles=duck) == (duck, 0)
    walls, count = run(song(), shows=[Show("bombs", "tunnel", 0.0, 60.0)])
    assert count > 0 and min(w.time_s for w in walls) >= 60.0


def test_learned_side_walls_make_room():
    side = [Obstacle(t, t * 2, 1.0, 2.0, 4, 0, 1, 5) for t in np.arange(0.5, DURATION, 2.0)]
    walls, count = run(song(), obstacles=side)
    assert count > 0 and 0 < len(set(side) & set(walls)) < len(side)
    ordered = sorted((w.time_s, w.time_s + w.duration_s) for w in walls if w.x == 4)
    assert all(b[0] >= a[1] - 1e-6 for a, b in zip(ordered, ordered[1:]))


def test_silence_level_zero_and_too_few_notes_change_nothing():
    assert run(song(), level=0) == ([], 0)
    assert run(song()[:1]) == ([], 0)
    quiet = mel()
    quiet[int(60 * FRAMES_PER_SECOND):] = -9.0
    walls, _ = add_motifs(song(), quiet, BPM, 0.0, DURATION, 3, 0, 0.8, 2.0)
    assert walls and max(w.time_s for w in walls) < 60.0


@pytest.mark.parametrize("nps", [1.7, 3.3, 5.0])
def test_a_quiet_half_of_the_song_is_not_left_bare(nps):
    loud_then_quiet = mel(3.0)
    loud_then_quiet[int(60 * FRAMES_PER_SECOND):] = 1.0
    for seed in range(10):
        walls, _ = add_motifs(song(), loud_then_quiet, BPM, 0.0, DURATION, 1, seed, 0.8, nps)
        t = [0.0, *times(walls), DURATION]
        assert max(b - a for a, b in zip(t, t[1:])) <= 26.0


def test_same_seed_same_walls_and_every_motif_is_used():
    assert run(song(), seed=4) == run(song(), seed=4)
    shapes = {(w.y, w.h, round(w.duration_s, 3)) for s in range(40) for w in run(song(), nps=3.5, seed=s)[0]}
    for _, steps in _MOTIFS.values():
        assert {(y, h, round(size * 0.5, 3)) for _, _, y, h, size in steps} <= shapes
    energies = [(lo, hi) for (lo, hi), _ in _MOTIFS.values()]
    assert all(sum(lo <= e <= hi for lo, hi in energies) >= 3 for e in (0.0, 0.5, 1.0))


def test_many_learned_walls_are_thinned_but_shows_keep_theirs():
    side = [Obstacle(t, t * 2, 0.2, 0.4, 4, 0, 1, 5) for t in np.arange(0.0, DURATION, 0.75)]
    show = Show("walls", "gates", 50.0, 60.0)
    walls, count = run(song(), nps=6.0, level=2, obstacles=side, shows=[show])
    assert count > 0 and len(walls) <= 85 < len(side)
    assert {o for o in side if 50.0 <= o.time_s <= 60.0} <= set(walls)


def test_no_floating_walls_over_the_outer_columns():
    inner = [w for seed in range(6) for w in run(song(), nps=2.5, seed=seed)[0] if w.x in (0, 3)]
    assert inner and all(w.y + w.h <= 2 for w in inner)
