import numpy as np
import pytest

from bsmaker.dodges import SPACING_S, add_dodges
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import Arc, Bomb, Layers, Note, Obstacle
from bsmaker.playability.layers import check_layers, wall_cells

BPM = 120.0


def mel(duration, level=1.0):
    return np.full((int(duration * FRAMES_PER_SECOND) + 1, 80), level, np.float32)


def song(duration=180.0, step=0.5, breaks=(), columns=(0, 3), bpm=BPM):
    """Alternating hands in the outer columns, nothing inside the breaks."""
    return [Note(k * step, k * step * bpm / 60, columns[k % 2], 0, k % 2, 1) for k in range(int(duration / step))
            if not any(a < k * step < b for a, b in breaks)]


def run(notes, duration=180.0, nps=4.0, level=2, seed=0, bpm=BPM, sound=None, **layers):
    return add_dodges(notes, mel(duration) if sound is None else sound, bpm, 0.0, duration, level, seed, 0.7, nps,
                      **layers)


def sides(walls):
    return ["D" if o.w == 4 else "L" if o.x <= 1 else "R" for o in walls]


def groups(result):
    return [[o for o in result.obstacles if s.start_s - 1e-6 <= o.time_s <= s.end_s] for s in result.shows]


@pytest.mark.parametrize("duration, places", [(75.0, 1), (180.0, 2), (260.0, 3)])
def test_the_same_phrase_comes_back_as_often_as_the_song_is_long(duration, places):
    for seed in range(10):
        r = run(song(duration), duration, seed=seed)
        assert [s.name for s in r.shows] == ["notes"] * places
        gaps = {tuple(round(b.time_s - a.time_s, 3) for a, b in zip(g, g[1:])) for g in groups(r)}
        assert len(gaps) == 1
        starts = [s.start_s for s in r.shows]
        assert all(b - a >= SPACING_S for a, b in zip(starts, starts[1:]))


@pytest.mark.parametrize("nps, least", [(1.5, 1.2), (4.0, 0.9), (6.5, 0.7)])
@pytest.mark.parametrize("bpm", [64.0, 95.0, 128.0, 174.0, 250.0])
def test_sides_alternate_with_time_to_move(bpm, nps, least):
    # inner columns only: nothing in the way for a single middle wall would be too easy
    notes = song(200.0, columns=(0, 3), step=1.0, bpm=bpm)
    for seed in range(6):
        r = run(notes, 200.0, nps=nps, bpm=bpm, seed=seed)
        assert check_layers(notes, Layers((), tuple(r.obstacles), (), (), (), False, 0)) == []
        for g in groups(r):
            assert 2 <= len(g) <= 5
            assert all(a != b for a, b in zip(sides(g), sides(g)[1:]))
            assert all(b.time_s - a.time_s >= 0.98 * least - 1e-6 for a, b in zip(g, g[1:]))


def test_no_note_hides_behind_a_wall():
    rng = np.random.default_rng(3)
    for seed in range(20):
        t = np.sort(rng.choice(np.arange(0, 180, 0.25), 420, replace=False))
        notes = [Note(float(s), float(s) * 2, int(rng.integers(4)), 0, k % 2, 1) for k, s in enumerate(t)]
        for o in run(notes, nps=4.0, seed=seed).obstacles:
            cols = {x for x, _ in wall_cells(o)}
            assert not any(n.x in cols and o.time_s - 0.2 < n.time_s < o.time_s + o.duration_s + 0.38 for n in notes)


def test_a_break_gets_one_phrase_and_at_most_one_duck():
    notes = song(breaks=[(60.0, 70.0), (120.0, 128.0)], columns=(1, 2), step=0.25)
    seen = set()
    for seed in range(40):
        r = run(notes, seed=seed, nps=5.5)
        for show, g in zip(r.shows, groups(r)):
            assert show.name == "break"  # no room between the notes
            assert sides(g).count("D") <= 1 and "D" not in sides(g)[:-1]
            seen.add(sides(g)[-1] == "D")
            nxt = min(n.time_s for n in notes if n.time_s >= show.end_s)
            assert nxt - show.end_s >= 0.7
        assert len(r.shows) <= 1
    assert seen == {True} or seen == {True, False}


def test_phrases_replace_single_middle_walls_and_clear_their_place():
    single = [Obstacle(t, t * 2, 0.5, 1.0, 0, 0, 2, 5) for t in np.arange(12.0, 170.0, 15.0)]
    ducks = [Obstacle(t, t * 2, 0.5, 1.0, 0, 2, 4, 3) for t in np.arange(20.0, 170.0, 30.0)]
    side = [Obstacle(t, t * 2, 0.3, 0.6, 4, 0, 1, 5) for t in np.arange(0.0, 180.0, 1.0)]
    bombs = [Bomb(t, t * 2, 0, 0) for t in np.arange(0.25, 180.0, 1.0)]
    r = run(song(), obstacles=[*single, *ducks, *side], bombs=bombs)
    assert not set(single) & set(r.obstacles) and sum(o.w == 4 for o in r.obstacles) <= 1
    for s in r.shows:
        assert not any(s.start_s - 0.5 < q.time_s < s.end_s + 0.5 for q in r.bombs)
        assert not any(o.x == 4 and s.start_s - 0.5 < o.time_s < s.end_s + 0.5 for o in r.obstacles)
    assert 0 < len(r.bombs) < len(bombs)


def test_nothing_changes_without_room_music_or_level():
    wall = [Obstacle(20.0, 40.0, 0.5, 1.0, 0, 0, 2, 5)]
    full = song(columns=(1, 2), step=0.125)
    assert run(full, obstacles=wall, nps=8.0).obstacles == wall
    assert run(song(), level=0, obstacles=wall).obstacles == wall
    assert run(song()[:1], obstacles=wall).obstacles == wall
    arcs = [Arc(t, t * 2, 0, 1, 1, 1, t + 5.0, t * 2 + 10, 2, 1, 1) for t in np.arange(0.0, 180.0, 5.0)]
    assert run(song(), arcs=arcs).shows == ()


def test_deterministic_and_songs_differ():
    assert run(song(), seed=5) == run(song(), seed=5)
    assert len({tuple(s.start_s for s in run(song(), seed=k).shows) for k in range(10)}) > 3
