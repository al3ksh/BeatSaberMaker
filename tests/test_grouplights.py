import json

import pytest

from bsmaker.formats.layer_tokens import SUPPORTED_ENVIRONMENTS, TRAINING_ENVIRONMENTS
from bsmaker.formats.model import LightEvent, Note
from bsmaker.formats.writer import LevelData, _difficulty_json
from bsmaker.grouplights import FLOOR, GROUP_ENVIRONMENTS, TABLE, build_group_lights, retime
from bsmaker.lights_rules import rule_lights

BPM, DURATION = 128.0, 120.0
END = DURATION * BPM / 60.0
# a quiet start and a hole in the middle, both with notes still coming
NOTES = [Note(t, t * BPM / 60.0, 1, 0, i % 2, 1) for i, t in
         enumerate(x * 0.375 for x in range(2, 318)) if not 50 < t < 60]
EVENTS = [e for e in rule_lights(__import__("numpy").zeros((80, 10)), NOTES, BPM, 0.2, DURATION, 3, 1)
          if not 0 < e.time_s < 20]
EVENTS += [LightEvent(30.0, 64.0, 5, 1, 1.0)]

FILTER = {"f", "p", "t", "r", "c", "n", "s", "l", "d"}
BOXES = {
    "color": ({"f", "w", "d", "r", "t", "b", "i", "e"}, "e", {"b", "c", "s", "i", "f", "sb", "sf"}),
    "rotation": ({"f", "w", "d", "s", "t", "b", "a", "r", "i", "l"}, "l", {"b", "r", "o", "e", "l", "p"}),
    "translation": ({"f", "w", "d", "s", "t", "b", "a", "r", "i", "l"}, "l", {"b", "p", "e", "t"}),
}


def build(env, level=2, seed=7, events=EVENTS, notes=NOTES):
    return build_group_lights(events, notes, env, bpm=BPM, offset_s=0.2, duration_s=DURATION,
                              level=level, seed=seed)


def test_table_covers_the_group_environments():
    assert len(GROUP_ENVIRONMENTS) == 16
    assert set(GROUP_ENVIRONMENTS) == set(SUPPORTED_ENVIRONMENTS[-16:])
    assert not set(GROUP_ENVIRONMENTS) & set(TRAINING_ENVIRONMENTS)
    assert build("DefaultEnvironment") is None
    assert build("WeaveEnvironment", level=0) is None


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_structure_ids_and_times(env):
    lights = build(env, level=3)
    assert lights.color and lights.rotation and lights.boost == [{"b": 64.0, "o": True}]
    assert bool(lights.translation) == bool(TABLE[env]["translation"])
    for kind, (box_keys, inner, event_keys) in BOXES.items():
        groups = getattr(lights, kind)
        known = {(row[0],) if kind == "color" else (row[0], row[2]) for row in TABLE[env][kind]}
        assert [g["b"] for g in groups] == sorted(g["b"] for g in groups)
        assert len({(g["b"], g["g"]) for g in groups}) == len(groups)
        for g in groups:
            assert set(g) == {"b", "g", "e"} and g["e"]
            for box in g["e"]:
                assert set(box) == box_keys and set(box["f"]) == FILTER
                assert ((g["g"],) if kind == "color" else (g["g"], box["a"])) in known
                offsets = [e["b"] for e in box[inner]]
                assert offsets == sorted(offsets) and offsets[0] >= 0
                assert 0 <= g["b"] and g["b"] + offsets[-1] + box["w"] <= END + 1e-3
                assert all(set(e) == event_keys for e in box[inner])


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_poses_are_human_ones_and_end_at_home(env):
    lights = build(env, level=3)
    for kind, value in (("rotation", "r"), ("translation", "t")):
        allowed = {(r[0], r[2]): {p[0] for p in r[3]} for r in TABLE[env][kind]}
        home = {(r[0], r[2]): r[3][0][0] for r in TABLE[env][kind]}
        last = {}
        for g in getattr(lights, kind):
            for box in g["e"]:
                assert {e[value] for e in box["l"]} <= allowed[g["g"], box["a"]]
                last[g["g"], box["a"]] = box["l"][-1][value]
        assert last == home


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
@pytest.mark.parametrize("events", [EVENTS, []], ids=["events", "silent"])
def test_stage_is_never_black(env, events):
    lights = build(env, level=1, events=events)
    first_event: dict[int, dict] = {}
    always = set(g["g"] for g in lights.color if g["b"] == 0)
    for g in lights.color:
        first_event.setdefault(g["g"], g)
    # the groups lit at beat 0 never drop below the floor afterwards
    floor = {g for g in always if all(e["s"] >= FLOOR for o in lights.color if o["g"] == g
                                      for box in o["e"] for e in box["e"])}
    assert floor and all(first_event[g]["b"] == 0 and first_event[g]["e"][0]["w"] == 0 for g in floor)


def test_events_reach_the_groups_in_both_colours():
    lights = build("PyroEnvironment")
    events = [e for g in lights.color for box in g["e"] for e in box["e"]]
    assert {e["c"] for e in events} == {0, 1}
    assert {g["g"] for g in lights.color} == {g for g, _, _ in TABLE["PyroEnvironment"]["color"]}


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_counts_stay_near_human_ones(env):
    minutes = DURATION / 60.0
    lights = build(env, level=3)
    for groups, rate in zip((lights.color, lights.rotation, lights.translation), TABLE[env]["rate"]):
        # a quarter over for the loud bars and the starting poses
        assert len(groups) <= 1.25 * rate * minutes + 2 * len({g["g"] for g in groups})


def test_levels_and_determinism():
    env = "TheWeekndEnvironment"
    assert build(env) == build(env)
    assert build(env) != build(env, seed=8)
    assert len(build(env, 1).color) < len(build(env, 3).color)
    assert len(build(env, 1).rotation) <= len(build(env, 3).rotation)


def test_retime_moves_starts_and_offsets():
    lights = build("QueenEnvironment")
    moved = retime(lights, lambda b: 2 * b)
    a, b = lights.rotation[-1], moved.rotation[-1]
    assert b["b"] == pytest.approx(2 * a["b"])
    assert b["e"][0]["l"][-1]["b"] == pytest.approx(2 * a["e"][0]["l"][-1]["b"], abs=1e-3)
    assert moved.boost[0]["b"] == 128.0


def _tails(groups, inner):
    """(group, axis) -> (start, last event with its wave) of its boxes in order."""
    out: dict = {}
    for g in groups:
        for box in g["e"]:
            out.setdefault((g["g"], box.get("a")), []).append((g["b"], g["b"] + box[inner][-1]["b"] + box["w"]))
    return out


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_boxes_of_a_group_do_not_run_into_each_other(env):
    lights = build(env, level=3)
    for moved in (lights, retime(lights, lambda b: 1.000015 * b + 0.00004)):
        for groups, inner in ((moved.color, "e"), (moved.rotation, "l"), (moved.translation, "l")):
            for boxes in _tails(groups, inner).values():
                assert all(end < start for (_, end), (start, _) in zip(boxes, boxes[1:]))


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_nothing_is_thrown_off_the_stage(env):
    for group in build(env, level=3).translation:
        assert all(abs(e["t"]) <= 30 for box in group["e"] for e in box["l"])
    for kind in ("rotation", "translation"):
        for *_, poses in TABLE[env][kind]:
            assert poses and len({(p[0], p[1], p[3]) for p in poses if p[1] == 0}) == sum(p[1] == 0 for p in poses)


def test_off_events_do_not_thin_out_the_lit_ones():
    on = [LightEvent(t / 2, t / 2 * BPM / 60, 0, 1, 1.0) for t in range(2, 200, 2)]
    off = [LightEvent(e.time_s + 0.25, e.beat + 0.25 * BPM / 60, 0, 0, 1.0) for e in on]

    def lit(events):
        return sum(g["e"][0]["e"][0]["s"] > FLOOR for g in build("HipHopEnvironment", 1, events=events).color)
    assert lit(on + off) == lit(on)


def test_written_difficulty():
    level = LevelData("Expert", 16.0, 0.0, NOTES)
    lights = build("WeaveEnvironment")
    data = json.loads(json.dumps(_difficulty_json(level, BPM, EVENTS, lights)))
    assert data["useNormalEventsAsCompatibleEvents"] is False
    assert data["lightColorEventBoxGroups"] == lights.color
    assert data["lightRotationEventBoxGroups"] == lights.rotation
    assert data["basicBeatmapEvents"]  # the preview reads these
    plain = _difficulty_json(level, BPM, EVENTS)
    assert plain["useNormalEventsAsCompatibleEvents"] is True and plain["lightColorEventBoxGroups"] == []
