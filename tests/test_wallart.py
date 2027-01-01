import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bsmaker import generate as G
from bsmaker import wallart as W
from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.model import ArtWall, Layers, Note, Obstacle
from bsmaker.formats.reader import read_map
from bsmaker.formats.writer import LevelData, write_map_multi
from bsmaker.looks import PALETTES
from bsmaker.playability.layers import check_layers, wall_cells
from bsmaker.shows import Show

BPM = 120.0
BLOCK = 8.0  # a section at this tempo
PARTS = ("intro", "verse", "build", "drop", "verse", "build", "drop", "outro")
DURATION = BLOCK * len(PARTS)
AUDIO = Path(__file__).parent / "fixtures" / "maps" / "v2_basic" / "song.egg"


def notes():
    return [Note(k * 0.5, float(k), 1 + k % 2, 0, k % 2, 1) for k in range(int(DURATION * 2) - 2)]


def mel():
    """A quiet intro, then verse, build-up and drop twice, and a quiet end; hits on the half beats."""
    out = np.zeros((int(DURATION * FRAMES_PER_SECOND) + 1, 80), np.float32)
    for k, name in enumerate(PARTS):
        part = out[int(k * BLOCK * FRAMES_PER_SECOND):int((k + 1) * BLOCK * FRAMES_PER_SECOND)]
        if name == "build":
            part[:] = np.linspace(-2.0, 0.8, len(part))[:, None]
        else:
            part[:] = {"intro": -3.0, "verse": -1.0, "drop": 1.0, "outro": -3.0}[name]
            if name == "drop":
                part[:, :20] += 0.8
            if name == "verse":
                part[:, 30:60] += 0.8
    for i in range(int(DURATION * 4)):
        frame = min(round(i * 0.25 * FRAMES_PER_SECOND), len(out) - 1)
        out[frame] += 1.0
        if i % 2 == 0:
            out[frame, :12] += 1.5
        if i % 4 == 2:
            out[frame, 30:] += 1.5
    return out


def outer(level=2, seed=0, sound=None, **layers):
    return W.add_outer_walls(notes(), mel() if sound is None else sound, BPM, 0.0, DURATION, level, seed, 4.0,
                             **layers)


def art(seed=0, palette=PALETTES[0], sound=None, **layers):
    return W.add_wall_art(notes(), mel() if sound is None else sound, BPM, 0.0, DURATION, seed, 4.0, palette,
                          **layers)


def alive(walls):
    return max(sum(o.time_s < w.time_s + 1.0 - 1e-6 and o.time_s + o.duration_s > w.time_s for o in walls)
               for w in walls)


def part(walls, k):
    """The walls of one section, without their place in the song."""
    return sorted((round(w.time_s - k * BLOCK, 3), round(w.duration_s, 3), w.x, w.y, w.h)
                  for w in walls if k * BLOCK <= w.time_s < (k + 1) * BLOCK)


def sections():
    return W._sections(W._Music(notes(), mel(), BPM, 0.0, DURATION))


def test_sections_find_the_form_of_the_song():
    s = sections()
    assert len(s) == len(PARTS)
    assert [x.mood for x in s if x.mood == "quiet"] == ["quiet", "quiet"]
    assert [x.build for x in s] == [p == "build" for p in PARTS]
    assert [x.drop for x in s] == [p == "drop" for p in PARTS]
    assert s[1].kind == s[4].kind and s[3].kind == s[6].kind and len({s[0].kind, s[1].kind, s[3].kind}) == 3
    assert s[4].run == 1 and s[6].run == 1


def test_same_seed_same_walls_and_songs_differ():
    assert outer(seed=3) == outer(seed=3)
    assert art(seed=3) == art(seed=3)
    assert len({tuple(sorted(outer(seed=s)[1])) for s in range(12)}) >= 4
    assert len({tuple(sorted(art(seed=s)[1])) for s in range(12)}) >= 3


@pytest.mark.parametrize("level", [1, 2, 3])
def test_outer_walls_stay_far_out_and_within_budget(level):
    for seed in range(8):
        walls, report = outer(level, seed)
        assert walls and sum(report.values()) == len(walls)
        for w in walls:
            assert w.x >= -9 and w.x + w.w <= -2 or w.x >= 6 and w.x + w.w <= 13
            assert w.y >= 0 and w.h >= 1 and w.y + w.h <= 5 and w.duration_s > 0 and not wall_cells(w)
            assert 0 <= w.time_s and w.time_s + w.duration_s <= DURATION
            assert all(isinstance(v, int) for v in (w.x, w.y, w.w, w.h))
        assert alive(walls) <= W.OUTER_ALIVE
        for x in {w.x for w in walls}:
            column = [w for w in walls if w.x == x]
            assert all(b.time_s - a.time_s >= 0.12 - 1e-9 and b.time_s >= a.time_s + a.duration_s - 1e-9
                       for a, b in zip(column, column[1:]))
        assert check_layers(notes(), Layers((), tuple(walls), (), (), (), False, 0)) == []


def test_quiet_parts_are_sparse_and_drops_open_up():
    walls = outer()[0]
    counts = [len(part(walls, k)) for k in range(len(PARTS))]
    assert counts[0] <= 4 and counts[3] > 2 * counts[0] and counts[3] >= counts[1]
    assert 40 <= len(walls) / (DURATION / 60) <= 160
    assert len(outer(1)[0]) < len(outer(3)[0])
    pieces = art()[0]
    by_part = [sum(k * BLOCK <= w.time_s < (k + 1) * BLOCK for w in pieces) for k in range(len(PARTS))]
    assert by_part[0] <= 8 and by_part[3] > 3 * by_part[0]


def test_repeated_sections_share_a_figure():
    for seed in range(8):
        walls = outer(seed=seed)[0]
        first, again = part(walls, 1), part(walls, 4)
        shapes = lambda p: {(y, h) for _, _, _, y, h in p}  # noqa: E731
        assert first and again and shapes(first) & shapes(again)
    pieces = art(palette=None)[0]
    size = lambda k: {(w.w, w.length, w.appear) for w in pieces if k * BLOCK <= w.time_s < (k + 1) * BLOCK}  # noqa: E731
    assert size(1) == size(4)


def test_shows_silence_level_zero_and_gameplay_walls():
    show = Show("walls", "gates", 26.0, 30.0)
    duck = Obstacle(34.0, 68.0, 0.5, 1.0, 0, 2, 4, 3)
    walls = outer(shows=[show], obstacles=[duck])[0]
    assert duck not in walls
    assert not any(w.time_s < 30.3 and w.time_s + w.duration_s > 25.7 for w in walls)
    assert not any(w.time_s < 34.8 and w.time_s + w.duration_s > 33.7 for w in walls)
    assert not any(a.time_s < 30.3 and a.time_s + a.duration_s > 25.7 for a in art(shows=[show])[0])
    sound = mel()
    sound[int(32 * FRAMES_PER_SECOND):int(40 * FRAMES_PER_SECOND)] = -11.0
    for made in (outer(sound=sound)[0], art(sound=sound)[0]):
        assert made and not any(32.5 < w.time_s < 39.5 for w in made)
    assert outer(level=0) == ([], {})


def test_nothing_past_the_last_note():
    early = [n for n in notes() if n.time_s < 30.0]
    for made in (W.add_outer_walls(early, mel(), BPM, 0.0, DURATION, 2, 0, 4.0)[0],
                 W.add_wall_art(early, mel(), BPM, 0.0, DURATION, 0, 4.0, None)[0]):
        assert made and max(w.time_s + w.duration_s for w in made) <= early[-1].time_s + 2.0 + 1e-6


@pytest.mark.parametrize("segment", [(0, 0, 0, 3), (0, 0, 3, 0), (2, 1, -1, 5), (-4, 8, -6, 2)])
def test_bar_draws_the_segment(segment):
    x0, y0, x1, y1 = segment
    c = W.corners(*W.bar(x0, y0, x1, y1, 0.2))
    ends = [((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2), ((c[2][0] + c[3][0]) / 2, (c[2][1] + c[3][1]) / 2)]
    assert ends[0] == pytest.approx((x0, y0)) and ends[1] == pytest.approx((x1, y1))
    assert np.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]) == pytest.approx(0.2)


def test_clear_window():
    assert not W.is_clear(-1, 0, 2, 1) and not W.is_clear(-10, 2, 20, 0.2)
    assert W.is_clear(-10, 5, 20, 0.2) and W.is_clear(3.5, 0, 0.3, 9)
    assert not W.is_clear(*W.bar(5, 0, 2, 3, 0.2))  # leans into it
    assert not W.is_clear(*W.bar(-6, 2, 6, 3, 0.2))  # both ends outside


def test_art_walls_stay_outside_the_window_and_within_budget():
    seen = set()
    for seed in range(12):
        walls, report = art(seed)
        seen |= set(report)
        assert walls and len(walls) <= W.ART_MAX and sum(report.values()) == len(walls)
        assert alive(walls) <= W.ART_ALIVE
        for w in walls:
            assert 0.12 <= w.w <= 0.35 and w.h > 0 and w.color is not None
            assert W.is_clear(w.x, w.y, w.w, w.h, w.angle)
            for k in range(21):  # the edges, point by point
                c = W.corners(w.x, w.y, w.w, w.h, w.angle)
                for (ax, ay), (bx, by) in zip(c, c[1:] + c[:1]):
                    px, py = ax + (bx - ax) * k / 20, ay + (by - ay) * k / 20
                    assert abs(px) >= W.CLEAR_X - 2e-3 or py >= W.CLEAR_Y - 2e-3
    assert seen == set(W.ART_FIGURES) - {"rain"}  # only for fast songs
    assert all(w.color is None for w in art(palette=None)[0])


def test_a_long_song_keeps_the_art_limit(monkeypatch):
    monkeypatch.setattr(W, "ART_MAX", 100)
    assert 50 < len(art()[0]) <= 100


def _write(folder, level, colors=None):
    write_map_multi(folder, title="T", artist="A", bpm=BPM, levels=[level], audio_src=AUDIO, colors=colors)
    info = json.loads((folder / "Info.dat").read_text("utf-8"))
    beatmap = info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"][0]
    return beatmap, json.loads((folder / "ExpertStandard.dat").read_text("utf-8"))


def test_writer_art_walls_and_requirements(tmp_path):
    wall = Obstacle(2.0, 4.0, 1.0, 2.0, -5, 0, 1, 3)
    pieces = [ArtWall(3.0, 6.0, 0.15, 0.3, 4.12345, 0.0, 0.3, 5.0, 0.6, 12.5, (1.0, 0.5, 0.25), "pop"),
              ArtWall(1.0, 2.0, 0.15, 0.3, -5.0, 6.0, 0.2, 2.0, 0.3)]
    plain = LevelData("Expert", 16.0, 0.0, notes()[:4], obstacles=[wall])
    beatmap, diff = _write(tmp_path / "BSM - a", plain, PALETTES[0])
    assert "_requirements" not in beatmap["_customData"] and len(diff["obstacles"]) == 1
    assert "customData" not in diff["obstacles"][0]

    level = LevelData("Expert", 16.0, 0.0, notes()[:4], obstacles=[wall], art=pieces)
    beatmap, diff = _write(tmp_path / "BSM - b", level, PALETTES[0])
    assert beatmap["_customData"]["_requirements"] == ["Noodle Extensions"]
    assert beatmap["_customData"]["_suggestions"] == ["Chroma"]
    assert "_obstacleColor" in beatmap["_customData"] and "_colorLeft" in beatmap["_customData"]
    first, plain_wall, last = diff["obstacles"]
    assert plain_wall == {"b": 4.0, "x": -5, "y": 0, "d": 2.0, "w": 1, "h": 3,
                          "customData": {"noteJumpStartBeatOffset": 2.4}}  # seen 2.2 s ahead, the notes 1 s
    assert first == {"b": 2.0, "x": 0, "y": 0, "d": 0.3, "w": 1, "h": 1, "customData": {
        "coordinates": [-5.0, 6.0], "size": [0.2, 2.0, 0.3], "uninteractable": True,
        "noteJumpStartBeatOffset": 2.4, "animation": {"dissolve": [[0, 0], [1, 0.12]]}}}
    custom = last["customData"]
    assert custom["coordinates"] == [4.123, 0.0] and custom["localRotation"] == [0, 0, 12.5]
    assert custom["color"] == [1.0, 0.5, 0.25, 1]
    assert custom["animation"]["scale"] == [[0.05, 1, 1, 0.12], [1, 1, 1, 0.3, "easeOutBack"]]

    # scenery stands elsewhere than its x and y say: reading a map leaves it out of the walls
    read = read_map(tmp_path / "BSM - b", layers=True).difficulties[0].layers.obstacles
    assert [(o.x, o.h) for o in read] == [(-5, 3)]

    beatmap, _ = _write(tmp_path / "BSM - c", level)
    assert set(beatmap["_customData"]) == {"_requirements", "_suggestions"}
    beatmap, _ = _write(tmp_path / "BSM - d", plain)
    assert "_customData" not in beatmap


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"w": 0.0}, {"length": -1.0}, {"color": (1.0, 1.0)},
                                 {"appear": "spin"}, {"duration_s": float("inf")}])
def test_writer_rejects_bad_art_walls(tmp_path, bad):
    values = {"time_s": 1.0, "beat": 2.0, "duration_s": 0.2, "duration_beats": 0.4, "x": 5.0, "y": 0.0,
              "w": 0.2, "h": 2.0, "length": 0.3, **bad}
    level = LevelData("Expert", 16.0, 0.0, notes()[:4], art=[ArtWall(**values)])
    with pytest.raises(ValueError):
        _write(tmp_path / "BSM - t", level)


@pytest.mark.parametrize("x", [-10, *range(-9, -1), *range(4, 13)])
def test_writer_range_of_outer_walls(tmp_path, x):
    level = LevelData("Expert", 16.0, 0.0, notes()[:4], obstacles=[Obstacle(2.0, 4.0, 1.0, 2.0, x, 0, 1, 3)])
    if x == -10:
        with pytest.raises(ValueError):
            _write(tmp_path / "BSM - t", level)
    else:
        _write(tmp_path / "BSM - t", level)


def test_writer_lets_only_far_walls_hang_high(tmp_path):
    high = lambda x: LevelData("Expert", 16.0, 0.0, notes()[:4], obstacles=[Obstacle(2.0, 4.0, 1.0, 2.0, x, 4, 1, 1)])  # noqa: E731
    _write(tmp_path / "BSM - far", high(-4))
    with pytest.raises(ValueError):
        _write(tmp_path / "BSM - near", high(0))


def test_tempo_change_moves_art_walls():
    lv = SimpleNamespace(notes=[], bombs=[], obstacles=[], arcs=[], chains=[], dodges=(), measured_nps=0.0,
                         art=[ArtWall(23.0, 46.0, 1.15, 2.3, 5.0, 0.0, 0.2, 2.0, 0.3, 10.0)])
    G._to_song_time(lv, SimpleNamespace(to_song=lambda t: t / 1.15), BPM)
    (q,) = lv.art
    assert (q.time_s, q.duration_s, q.beat, q.duration_beats) == pytest.approx((20.0, 1.0, 40.0, 2.0))
    assert (q.x, q.angle) == (5.0, 10.0)


def test_generate_writes_art_only_when_asked(tmp_path):
    from test_generate import _gen, make_models, write_audio

    models = make_models()
    audio = write_audio(tmp_path / "s.wav")
    plain = _gen(models, audio, tmp_path / "a", ornaments=2)
    asked = _gen(models, audio, tmp_path / "b", ornaments=2, wall_art=True, colors="red-white")
    assert plain.decor_report["art_walls"] == 0 and plain.decor_report["outer_walls"] > 0
    assert asked.decor_report["art_walls"] > 0
    assert asked.n_walls == plain.n_walls  # art is not counted as walls
    dat = json.loads((asked.folder / f"{asked.rank}Standard.dat").read_text("utf-8"))
    assert len(dat["obstacles"]) == asked.n_walls + asked.decor_report["art_walls"]
    beats = [o["b"] for o in dat["obstacles"]]
    assert beats == sorted(beats)
    assert "customData" not in (plain.folder / f"{plain.rank}Standard.dat").read_text("utf-8")


@pytest.mark.parametrize("name, looks", [("diamonds", W._DIAMOND), ("pyramids", W._PYRAMID), ("doorways", W._DOORWAY)])
def test_silhouettes_come_out_whole(name, looks, monkeypatch):
    monkeypatch.setattr(W, "_OUTER_POOLS", dict.fromkeys(W._OUTER_POOLS, (name,)))
    walls, report = outer(level=3)
    assert report[name] >= 4 * len(looks)
    at = {}
    for w in walls:
        if w.x <= -3:
            at.setdefault(w.time_s, {})[-3 - w.x] = (w.y, w.h)
    whole = [t for t, seen in at.items() if tuple(seen[c] for c in sorted(seen)) == tuple(looks)]
    assert len(whole) * 2 * len(looks) >= 0.85 * report[name]


@pytest.mark.parametrize("name", [n for n in W.OUTER_FIGURES if n not in ("burst", "stairs", "funnel", "rain")])
def test_every_figure_can_carry_a_song(name, monkeypatch):
    monkeypatch.setattr(W, "_OUTER_POOLS", dict.fromkeys(W._OUTER_POOLS, (name,)))
    walls, report = outer(level=2)
    assert report[name] >= 8 and len({w.x for w in walls}) >= 2


def test_fast_drops_get_a_rain_of_small_walls():
    fast = lambda make, *more: make(notes(), mel(), 180.0, 0.0, DURATION, *more)
    walls, report = fast(W.add_outer_walls, 2, 0, 4.0)
    rain = [w for w in walls if w.h == 1 and w.duration_s <= 0.3 + 1e-6 and 6 * BLOCK <= w.time_s < 7 * BLOCK]
    assert report["rain"] > 100 and len(rain) > 5 * BLOCK  # many a second
    assert alive(walls) <= W.RAIN_ALIVE and not any(wall_cells(w) for w in walls)
    thin, report = fast(W.add_wall_art, 0, 4.0, PALETTES[0])
    assert report["rain"] > 60 and all(W.is_clear(w.x, w.y, w.w, w.h, w.angle) for w in thin)
    assert "rain" not in outer()[1] and "rain" not in art()[1]


def test_the_rain_stays_special():
    s = [W.Section(12.0 * k, 12.0 * k + 12, 0, 0.9, "high", False, k == 9, 0) for k in range(20)]
    music = W._Music(notes(), mel(), 180.0, 0.0, DURATION)
    music.hits, music.limit = lambda *_: [(k / 5, 1.0) for k in range(1200)], 240.0
    rain = W._rains(s, music, 180.0)
    assert {9, 10} <= rain and len(rain) <= 8 and W._rains(s, music, 120.0) == set()


def test_a_funnel_closes_in_before_the_drop(monkeypatch):
    monkeypatch.setattr(W, "_BUILDS", ("funnel",))
    for seed in range(4):
        walls = [w for w in outer(level=3, seed=seed)[0] if w.h == 5 and w.x <= -3]
        k = PARTS.index("build")
        rising = [w for w in walls if k * BLOCK <= w.time_s < (k + 1) * BLOCK]
        assert rising[0].x < rising[-1].x
        gaps = [b.time_s - a.time_s for a, b in zip(rising, rising[1:])]
        assert min(gaps) < 0.5 * max(gaps)
