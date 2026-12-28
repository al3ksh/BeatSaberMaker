import json
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bsmaker.cli import app
from bsmaker.formats.model import Arc, Bomb, Chain, Layers, Note, Obstacle
from bsmaker.playability.layers import (
    _line_cells,
    NoteIndex, arc_ok, bomb_forbidden_cells, bomb_mask_ok, chain_ok, check_layers, wall_cells, wall_ok,
    wall_on_ornament, ornament_points, LAYER_RULE_NAMES, arc_cells, bomb_on_arc)

RULES = ("wall_on_note", "bomb_in_swing", "chain_conflict", "arc_overrun")


def note(t, x=0, y=0, color=0, d=8):
    return Note(t, t * 2, x, y, color, d)


def wall(t, dur, x=0, y=0, w=1, h=1):
    return Obstacle(t, t * 2, dur, dur * 2, x, y, w, h)


def chain(t, tail_t, color=0, x=0, y=0, tx=1, ty=0):
    return Chain(t, t * 2, color, x, y, 8, tail_t, tail_t * 2, tx, ty, 3, 1.0)


def arc(t, tail_t, color=0):
    return Arc(t, t * 2, color, 0, 0, 8, tail_t, tail_t * 2, 1, 0, 8)


def test_wall_cells_clipped():
    assert wall_cells(wall(0, 1, x=-2, y=-1, w=3, h=2)) == {(0, 0)}
    assert wall_cells(wall(0, 1, x=4, w=2)) == set()
    assert wall_cells(wall(0, 1, x=2, w=5, y=0, h=5)) == {(x, y) for x in (2, 3) for y in range(3)}
    assert wall_cells(wall(0, 1, w=0)) == set()


def test_hanging_wall_also_blocks_row_below_its_bottom():
    # a hanging top wall (x, y=2, h=3) visibly clips a note cube in the middle row below it
    hang = wall(1.0, 1.0, x=3, y=2, w=1, h=3)
    assert wall_cells(hang) == {(3, 2), (3, 1)}
    assert not wall_ok(hang, [note(1.5, x=3, y=1)])
    assert wall_ok(hang, [note(1.5, x=3, y=0)])      # bottom row stays free (humans use it)
    assert wall_ok(hang, [note(1.5, x=2, y=1)])      # other lane
    # full-height / floor walls are unchanged
    assert wall_cells(wall(0, 1, x=1, y=0, w=1, h=5)) == {(1, y) for y in range(3)}
    assert wall_cells(wall(0, 1, x=1, y=0, w=1, h=1)) == {(1, 0)}


def test_wall_margin_boundaries():
    w = wall(1.0, 1.0)  # 1.0 s to 2.0 s, margin 0.1 s on both sides
    assert not wall_ok(w, [note(0.95)])
    assert wall_ok(w, [note(0.85)])
    assert not wall_ok(w, [note(2.05)])
    assert wall_ok(w, [note(2.15)])
    assert not wall_ok(w, [note(1.5)])
    assert wall_ok(w, [note(1.5, x=1)])  # another cell
    assert wall_ok(wall(1.0, -1.0, x=5), [note(1.0)])  # outside the grid covers nothing


@pytest.mark.parametrize("d,expected", [
    (0, {(1, 1), (1, 2), (1, 0)}), (1, {(1, 1), (1, 0), (1, 2)}),
    (2, {(1, 1), (0, 1), (2, 1)}), (3, {(1, 1), (2, 1), (0, 1)}),
    (4, {(1, 1), (0, 2), (2, 0)}), (5, {(1, 1), (2, 2), (0, 0)}),
    (6, {(1, 1), (0, 0), (2, 2)}), (7, {(1, 1), (2, 0), (0, 2)}),
    (8, {(1, 1)}),
])
def test_bomb_neighbours_all_directions(d, expected):
    assert bomb_forbidden_cells([note(5.0, 1, 1, d=d)], 5.0) == expected


def test_bomb_clipped_and_window():
    assert bomb_forbidden_cells([note(5.0, 0, 0, d=2)], 5.0) == {(0, 0), (1, 0)}
    assert bomb_forbidden_cells([note(5.39, 1, 1)], 5.0) == {(1, 1)}
    assert bomb_forbidden_cells([note(5.41, 1, 1)], 5.0) == set()
    assert bomb_forbidden_cells([note(4.61, 1, 1)], 5.0) == {(1, 1)}
    assert bomb_forbidden_cells([note(4.59, 1, 1)], 5.0) == set()
    assert bomb_forbidden_cells([], 5.0) == set()


def test_bomb_mask_ok():
    notes = [note(5.0, 1, 1, d=3)]
    assert not bomb_mask_ok(1 << (1 * 4 + 2), notes, 5.0)
    assert not bomb_mask_ok(1 << (1 * 4 + 0), notes, 5.0)
    assert bomb_mask_ok(1 << (2 * 4 + 3) | 1 << 3, notes, 5.0)
    assert bomb_mask_ok(0, notes, 5.0)
    assert bomb_mask_ok(1 << 5, notes, 6.0)


def test_chain_gap_boundary():
    assert chain_ok(chain(1.0, 1.5), [note(1.0), note(1.25, x=3, y=2)])
    assert not chain_ok(chain(1.0, 1.5), [note(1.0), note(1.2, x=3, y=2)])
    assert chain_ok(chain(1.0, 1.5), [note(1.0)])  # the hand has no later note


def test_chain_cells_free():
    head = note(1.0)
    assert not chain_ok(chain(1.0, 1.5), [head, note(1.3, x=1, y=0, color=1), note(2.0, x=3, y=2)])
    assert chain_ok(chain(1.0, 1.5), [head, note(2.0, x=3, y=2), note(2.1, x=1, y=0, color=1)])
    assert chain_ok(chain(1.0, 1.5), [head, note(2.0, x=1, y=0)])  # next note time is exclusive
    c = chain(1.0, 1.5, x=0, y=0, tx=2, ty=2)
    assert not chain_ok(c, [head, note(1.3, x=1, y=1, color=1)])
    assert chain_ok(c, [head, note(1.3, x=1, y=0, color=1)])


def test_arc_overrun_boundary():
    assert arc_ok(arc(1.0, 2.0), [note(2.0)])
    assert not arc_ok(arc(1.0, 2.1), [note(2.0)])
    assert arc_ok(arc(1.0, 9.0), [note(2.0, color=1)])
    assert arc_ok(arc(1.0, 9.0), [])


def test_check_layers_each_rule():
    notes = [note(1.0, 1, 1), note(4.0), note(4.1, x=2), note(7.5, x=2, y=2), note(10.0, x=3, y=1, color=1)]
    layers = Layers(bombs=(Bomb(10.0, 20.0, 3, 1),), obstacles=(wall(1.0, 0.5, x=1, y=1),),
                    arcs=(arc(7.0, 8.5),), chains=(chain(4.0, 4.5),), lights=(), group_lighting=False,
                    dropped=0)
    assert sorted(v.rule for v in check_layers(notes, layers)) == sorted(RULES)
    assert check_layers(notes, Layers((), (), (), (), (), False, 0)) == []


def test_note_index_accepts_prebuilt():
    idx = NoteIndex([note(2.0), note(1.0)])
    assert idx.times == [1.0, 2.0]
    assert wall_ok(wall(5, 1), idx)


def _cli_map(folder: Path) -> Path:
    folder.mkdir()
    info = {"_version": "2.0.0", "_songName": "S", "_songAuthorName": "A", "_levelAuthorName": "M",
            "_beatsPerMinute": 120, "_songFilename": "song.egg", "_environmentName": "NiceEnvironment",
            "_difficultyBeatmapSets": [{"_beatmapCharacteristicName": "Standard", "_difficultyBeatmaps": [
                {"_difficulty": "Expert", "_beatmapFilename": "E.dat", "_noteJumpMovementSpeed": 16,
                 "_noteJumpStartBeatOffset": 0}]}]}

    def n(b, x, y, c):
        return {"b": b, "x": x, "y": y, "c": c, "d": 8, "a": 0}

    diff = {"version": "3.2.0", "bpmEvents": [], "rotationEvents": [],
            "colorNotes": [n(2, 1, 1, 0), n(8, 0, 0, 0), n(8.2, 2, 0, 0), n(15, 2, 2, 0), n(20, 3, 1, 1)],
            "bombNotes": [{"b": 20, "x": 3, "y": 1}],
            "obstacles": [{"b": 2, "x": 1, "y": 1, "d": 1, "w": 1, "h": 1}],
            "burstSliders": [{"b": 8, "c": 0, "x": 0, "y": 0, "d": 8, "tb": 9, "tx": 1, "ty": 0,
                              "sc": 3, "s": 1}],
            "sliders": [{"b": 14, "c": 0, "x": 0, "y": 0, "d": 8, "mu": 1, "tb": 17, "tx": 1, "ty": 0,
                         "tc": 8, "tmu": 1, "m": 0}],
            "basicBeatmapEvents": []}
    (folder / "Info.dat").write_text(json.dumps(info), encoding="utf-8")
    (folder / "E.dat").write_text(json.dumps(diff), encoding="utf-8")
    return folder


def test_cli_check_layer_violations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = _cli_map(tmp_path / "m")
    result = CliRunner().invoke(app, ["check", str(folder)])
    assert result.exit_code == 0, result.output
    assert "layers: walls 1, bombs 1, arcs 1, chains 1, light events 0" in result.output
    for rule in RULES:
        assert f"{rule}=1" in result.output
    detail = [ln for ln in result.output.splitlines()
              if ln.strip().split(" ")[-1] in RULES and "=" not in ln]
    assert len(detail) == 4


def test_wall_cells_huge_untrusted_size_is_instant():
    assert wall_cells(wall(0, 1, x=-10**6, y=-10**6, w=2 * 10**6, h=2 * 10**6)) == {
        (x, y) for x in range(4) for y in range(3)}
    assert wall_cells(wall(0, 1, x=0, y=0, w=10**6, h=10**6)) == {(x, y) for x in range(4) for y in range(3)}


def test_line_cells_rounding_rule():
    assert _line_cells(0, 0, 2, 1) == {(0, 0), (1, 1), (2, 1)}  # halves round up
    assert _line_cells(2, 1, 0, 0) == {(2, 1), (1, 1), (0, 0)}
    assert _line_cells(1, 1, 1, 1) == {(1, 1)}


def test_exact_boundaries():
    assert not wall_ok(wall(1.0, 1.0), [note(0.9)])   # exactly 0.1 s before
    assert not wall_ok(wall(1.0, 1.0), [note(2.1)])   # exactly 0.1 s after the end
    assert bomb_forbidden_cells([note(5.4, 1, 1)], 5.0) == {(1, 1)}   # exactly 0.4 s
    assert bomb_forbidden_cells([note(4.6, 1, 1)], 5.0) == {(1, 1)}
    assert chain_ok(chain(1.0, 1.5), [note(1.0), note(1.25, x=3, y=2)])  # exactly 0.25 s
    assert not chain_ok(chain(1.0, 1.5), [note(1.0), note(1.2499, x=3, y=2)])


def test_cli_check_v4_map_has_no_layer_line(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fixture = Path(__file__).parent.parent / "fixtures" / "maps" / "v4_basic"
    result = CliRunner().invoke(app, ["check", str(fixture)])
    assert result.exit_code == 0, result.output
    assert "layers:" not in result.output and "Traceback" not in result.output


def test_cli_check_malformed_layers_do_not_crash(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = _cli_map(tmp_path / "m")
    diff = json.loads((folder / "E.dat").read_text(encoding="utf-8"))
    diff["bombNotes"] = "garbage"
    diff["obstacles"] = [{"b": "x", "x": None, "y": 1e999, "d": 1, "w": 10**9, "h": [1]}, 5, None]
    diff["burstSliders"] = {"a": 1}
    diff["sliders"] = [{"b": float("nan")}]
    # the reader accepts |v| <= 1e6, so this one survives parsing and must be clipped, not iterated
    diff["obstacles"].append({"b": 1, "x": -10**6, "y": 0, "d": 1, "w": 10**6, "h": 100})
    (folder / "E.dat").write_text(json.dumps(diff), encoding="utf-8")
    start = time.monotonic()
    result = CliRunner().invoke(app, ["check", str(folder)])
    assert result.exit_code == 0 and "Traceback" not in result.output, result.output
    assert time.monotonic() - start < 5.0


def test_wall_on_ornament_rule_registered():
    assert "wall_on_ornament" in LAYER_RULE_NAMES


def test_check_layers_reports_wall_on_bomb_arc_tail_and_chain_head():
    w = wall(10.0, 1.0, x=0, y=0, w=2, h=2)
    assert wall_on_ornament(w, ornament_points(bombs=[Bomb(10.5, 21.0, 1, 1)]))
    assert not wall_on_ornament(w, ornament_points(bombs=[Bomb(10.5, 21.0, 3, 1)]))
    assert not wall_on_ornament(w, ornament_points(bombs=[Bomb(11.2, 22.4, 1, 1)]))  # after the margin
    assert wall_on_ornament(w, ornament_points(bombs=[Bomb(11.05, 22.1, 1, 1)]))  # inside the margin
    a = Arc(5.0, 10.0, 0, 3, 0, 8, 10.5, 21.0, 1, 1, 8)
    c = Chain(10.2, 20.4, 0, 0, 0, 8, 10.3, 20.6, 1, 0, 3, 1.0)
    for layers in (Layers((Bomb(10.5, 21.0, 0, 0),), (w,), (), (), (), False, 0),
                   Layers((), (w,), (a,), (), (), False, 0),
                   Layers((), (w,), (), (c,), (), False, 0)):
        assert [v.rule for v in check_layers([], layers)] == ["wall_on_ornament"]


def test_bomb_on_arc_blocks_the_path_and_its_neighbours():
    # red arc along the left column, bottom to top, both cuts up
    arc = Arc(10.0, 20.0, 0, 0, 0, 0, 12.0, 24.0, 0, 2, 0)
    for t in (10.0, 10.5, 11.0, 11.5, 12.0):
        closed = arc_cells([arc], t)
        assert closed and not {x for x, _ in closed} & {2, 3}  # the far side stays open
    assert (0, 0) in arc_cells([arc], 10.0) and (0, 2) in arc_cells([arc], 12.0)
    assert (0, 1) in arc_cells([arc], 11.0) and (1, 1) in arc_cells([arc], 11.0)
    assert arc_cells([arc], 9.8) == set() == arc_cells([arc], 12.2)
    bomb = Bomb(11.0, 22.0, 0, 1)
    assert bomb_on_arc(bomb, [arc]) and not bomb_on_arc(Bomb(11.0, 22.0, 3, 1), [arc])
    layers = Layers((bomb,), (), (arc,), (), (), False, 0)
    assert [v.rule for v in check_layers([], layers)] == ["bomb_on_arc"]
    assert "bomb_on_arc" in LAYER_RULE_NAMES


def test_bomb_on_arc_covers_a_curve_that_swings_wide():
    # head cuts left, tail cuts right: the saber swings out over the columns on the left
    arc = Arc(10.0, 20.0, 1, 3, 1, 2, 12.0, 24.0, 3, 1, 3)
    assert (1, 1) in arc_cells([arc], 11.0) and (0, 1) not in arc_cells([arc], 10.0)


def test_bomb_on_arc_with_dots_and_no_length():
    dot = Arc(10.0, 20.0, 1, 3, 0, 8, 10.0, 20.0, 3, 0, 8)
    assert arc_cells([dot], 10.0) == {(3, 0), (2, 0), (3, 1), (2, 1)}


def test_bomb_on_arc_sees_the_bulge_of_a_very_short_arc():
    arc = Arc(10.0, 57.5, 0, 0, 1, 3, 10.07, 57.9, 0, 1, 2)
    assert bomb_on_arc(Bomb(10.0, 57.5, 2, 1), [arc])
