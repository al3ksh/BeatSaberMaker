import itertools
import json
import math

import numpy as np
import pytest

from bsmaker.formats.events import FRAMES_PER_SECOND
from bsmaker.formats.layer_tokens import SUPPORTED_ENVIRONMENTS, TRAINING_ENVIRONMENTS
from bsmaker.formats.model import Note
from bsmaker.formats.writer import LevelData, _difficulty_json
from bsmaker.grouplights_bolts import BOLTS
from bsmaker.grouplights import FLOOR, GROUP_ENVIRONMENTS, TABLE, build_group_lights, retime
from bsmaker.grouplights_lamps import LAMPS
from bsmaker.grouplights_motion import MOTION, STANDS
from bsmaker.grouplights_music import KICK, Score, light_beat
from bsmaker.grouplights_acts import SHOWS
from bsmaker.lights_rules import rule_lights
from bsmaker.looks import PALETTES

BPM, DURATION = 128.0, 120.0
END = DURATION * BPM / 60.0
# a quiet start and a hole in the middle, both with notes still coming
NOTES = [Note(t, t * BPM / 60.0, 1, 0, i % 2, 1) for i, t in
         enumerate(x * 0.375 for x in range(2, 318)) if not 50 < t < 60]
EVENTS = rule_lights(np.zeros((80, 10)), NOTES, BPM, 0.2, DURATION, 3, 1)

BEAT, OFFSET = 60.0 / BPM, 0.2
# (first beat, last beat, loudness, kick every, snare every, hi-hat every), 0: none
SONG = [(0, 64, -7.0, 0, 0, 2), (64, 128, -3.0, 1, 2, 0.5), (128, 176, -6.0, 2, 0, 1),
        (176, 240, -3.0, 1, 2, 0.5), (240, 256, -7.0, 0, 0, 0)]


def song():
    mel = np.full((int(DURATION * FRAMES_PER_SECOND), 80), -11.0, np.float32)
    for first, last, loud, *steps in SONG:
        a, b = (int((OFFSET + k * BEAT) * FRAMES_PER_SECOND) for k in (first, last))
        mel[a:b] = loud
        for step, (lo, hi) in zip(steps, ((0, 10), (36, 64), (64, 80))):
            for k in np.arange(first, last, step) if step else ():
                f = round((OFFSET + k * BEAT) * FRAMES_PER_SECOND)
                for i in range(8):
                    if f + i < len(mel):
                        mel[f + i, lo:hi] = np.maximum(mel[f + i, lo:hi], loud + 3.0 - 0.35 * i)
    return mel


MEL = song()

FILTER = {"f", "p", "t", "r", "c", "n", "s", "l", "d"}
BOXES = {
    "color": ({"f", "w", "d", "r", "t", "b", "i", "e"}, "e", {"b", "c", "s", "i", "f", "sb", "sf"}),
    "rotation": ({"f", "w", "d", "s", "t", "b", "a", "r", "i", "l"}, "l", {"b", "r", "o", "e", "l", "p"}),
    "translation": ({"f", "w", "d", "s", "t", "b", "a", "r", "i", "l"}, "l", {"b", "p", "e", "t"}),
}


def build(env, level=2, seed=7, notes=NOTES, mel=MEL):
    return build_group_lights(notes, mel, env, bpm=BPM, offset_s=0.2, duration_s=DURATION,
                              level=level, seed=seed)


def test_table_covers_the_group_environments():
    assert len(GROUP_ENVIRONMENTS) == 26
    assert set(GROUP_ENVIRONMENTS) == set(SUPPORTED_ENVIRONMENTS[-26:])
    assert not set(GROUP_ENVIRONMENTS) & set(TRAINING_ENVIRONMENTS)
    assert build("DefaultEnvironment") is None
    assert build("WeaveEnvironment", level=0) is None


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_structure_ids_and_times(env):
    lights = build(env, level=3)
    assert lights.color
    for kind, (box_keys, inner, event_keys) in BOXES.items():
        groups = getattr(lights, kind)
        known = ({(row[0],) for row in TABLE[env]["color"]} if kind == "color" else
                 {(g, axis) for k, g, axis in STANDS.get(env, ()) if k == kind}
                 | {part.key[1:] for part in SHOWS[env].rest if part.kind == kind})
        assert [g["b"] for g in groups] == sorted(g["b"] for g in groups)
        assert len({(g["b"], g["g"]) for g in groups}) == len(groups)
        for g in groups:
            assert set(g) == {"b", "g", "e"} and g["e"]
            for box in g["e"]:
                assert set(box) == box_keys and set(box["f"]) == FILTER
                assert ((g["g"],) if kind == "color" else (g["g"], box["a"])) in known
                offsets = [e["b"] for e in box[inner]]
                assert offsets == sorted(offsets) and offsets[0] >= 0
                assert 0 <= g["b"] and g["b"] + max(offsets[-1], box["w"]) <= END + 1e-3
                assert all(set(e) == event_keys for e in box[inner])
                assert kind == "color" or all(e["e"] in (-1, 0, 1, 2, 3) for e in box[inner])  # 4 to 18 are not in the game


@pytest.mark.parametrize("env", STANDS)
def test_what_is_outside_the_pictures_stands_at_zero(env):
    lights = build(env, level=3)
    for kind, groups, value in (("rotation", lights.rotation, "r"), ("translation", lights.translation, "t")):
        for what, group, axis in STANDS[env]:
            found = [(g["b"], e[value]) for g in groups if g["g"] == group for box in g["e"] if box["a"] == axis
                     for e in box["l"]]
            if what == kind and env != "MetallicaEnvironment":  # its lightning moves its bolts later on
                assert found == [(0.0, 0.0)]
            elif what == kind:
                assert found[0] == (0.0, 0.0)


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_the_stage_keeps_moving(env):
    lights = build(env, level=2)
    keys: dict[tuple, list] = {}
    for groups, what in ((lights.rotation, "r"), (lights.translation, "t")):
        for g in groups:
            for box in g["e"]:
                f = box["f"]
                own = keys.setdefault((what, g["g"], box["a"], f["f"], f["p"], f["t"]), [])
                own += [(g["b"] + e["b"], e["e"], e["p"], (e[what], e.get("l", 0), e.get("o", 0))) for e in box["l"]]
    moving = {b for own in keys.values() for (a, *_, was), (c, ease, same, to) in zip(own, own[1:])
              if not same and ease >= 0 and was != to for b in range(math.floor(a), math.ceil(c))}
    assert len(moving & set(range(66, 126))) >= 40  # figures pause for a moment now and then


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_only_lamps_a_picture_lights_are_lit(env):
    lights = build(env, level=3)
    lit = {g["g"] for g in lights.color for box in g["e"] for e in box["e"] if e["s"] > FLOOR + 0.2}
    assert lit <= set().union(*(act.lit for act in SHOWS[env].acts)) | set(MOTION[env]["accents"]) | {
        g for one in BOLTS.get(env, ()) for g in one}


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
@pytest.mark.parametrize("mel", [MEL, np.full_like(MEL, -11.5), MEL[:0]], ids=["song", "silent", "empty"])
def test_stage_is_never_black(env, mel):
    lights = build(env, level=1, mel=mel)
    at = np.arange(0.0, max(g["b"] + e["b"] for g in lights.color for box in g["e"] for e in box["e"]) + 1, 0.05)
    shines = np.zeros(len(at))
    lamps: dict[int, list] = {}
    for g in lights.color:
        for box in g["e"]:
            lamps.setdefault(g["g"], []).extend((g["b"] + e["b"], e["s"], e["i"]) for e in box["e"])
    for events in lamps.values():
        events.sort(key=lambda e: e[0])
        for (b, s, _), (after, goal, way) in zip(events, [*events[1:], (at[-1] + 1, events[-1][1], 0)]):
            here = (at >= b) & (at < after)  # a light that changes slowly shines on its way
            shines[here] = np.maximum(shines[here], s + (goal - s) * (at[here] - b) / max(after - b, 1e-9) if way == 1 else s)
    dark = np.flatnonzero(shines < FLOOR)
    runs = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1)
    # only for a blink, while the stage changes places where nobody sees it
    assert all(len(run) * 0.05 <= 1.5 * BPM / 60 * 0.5 for run in runs), [at[run[[0, -1]]] for run in runs if len(run) > 20]


def test_music_reaches_the_groups_in_both_colours():
    lights = build("PyroEnvironment")
    events = [e for g in lights.color for box in g["e"] for e in box["e"]]
    assert {e["c"] for e in events} == {0, 1, 2}


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_the_file_does_not_blow_up(env):
    lights = build(env, level=3)
    lamps = len(TABLE[env]["color"])
    assert len(lights.color) <= 45 * lamps * DURATION / 60.0
    assert max(e["s"] for g in lights.color for box in g["e"] for e in box["e"]) <= 1.5


def test_levels_and_determinism():
    env = "TheWeekndEnvironment"
    assert build(env) == build(env)
    assert build(env) != build(env, seed=8)

    def changes(level):
        return sum(len(box["e"]) for g in build(env, level).color for box in g["e"])
    assert changes(1) < changes(3)
    assert len(build(env, 1).rotation) <= len(build(env, 3).rotation)


def test_retime_moves_starts_and_offsets():
    lights = build("QueenEnvironment")
    moved = retime(lights, lambda b: 2 * b)
    a, b = lights.rotation[-1], moved.rotation[-1]
    assert b["b"] == pytest.approx(2 * a["b"])
    assert b["e"][0]["l"][-1]["b"] == pytest.approx(2 * a["e"][0]["l"][-1]["b"], abs=1e-3)
    assert moved.boost[0]["b"] == pytest.approx(2 * lights.boost[0]["b"])


def _picked(f, count):
    """The lamps a filter picks, in order."""
    lamps = list(range(count))
    if f["f"] == 1:
        size = -(-count // f["p"])
        lamps = lamps[f["t"] * size:(f["t"] + 1) * size]
    else:
        lamps = lamps[f["p"]::f["t"]]
    return lamps[::-1] if f["r"] else lamps


def _lamps(env, groups, inner):
    """(group, axis, lamp) -> (start, last event) of its boxes in order: every lamp for itself."""
    out: dict = {}
    for g in groups:
        for box in g["e"]:
            count = LAMPS[env].get(g["g"], 1) if inner == "e" else SHOWS[env].lamps.get(g["g"], 12)
            last, picked = box[inner][-1]["b"], _picked(box["f"], count)
            assert picked or inner == "l"  # how many pieces a group moves is only known for the shows
            for i, lamp in enumerate(picked):
                late = i * max(box["w"] - last, 0) / max(len(picked) - 1, 1)
                out.setdefault((g["g"], box.get("a"), lamp), []).append((g["b"] + late, g["b"] + late + last))
    return out


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_boxes_of_a_group_do_not_run_into_each_other(env):
    lights = build(env, level=3)
    for moved in (lights, retime(lights, lambda b: 1.000015 * b + 0.00004)):
        for groups, inner in ((moved.color, "e"), (moved.rotation, "l"), (moved.translation, "l")):
            for boxes in _lamps(env, groups, inner).values():
                assert all(end < start + 1e-6 for (_, end), (start, _) in zip(boxes, boxes[1:]))


def pulses(lights, first, last):
    """(beat, brightness, group) of the lamps that light up between two beats of the song."""
    grid = OFFSET / BEAT
    return [(g["b"] + e["b"] - grid, e["s"], g["g"]) for g in lights.color for box in g["e"] for e in box["e"]
            if e["i"] == 0 and e["s"] > FLOOR + 0.02 and first <= g["b"] + e["b"] - grid < last]


@pytest.mark.parametrize("env", GROUP_ENVIRONMENTS)
def test_loud_parts_get_more_light(env):
    lights = build(env, level=3)
    quiet, loud = pulses(lights, 0, 63.5), pulses(lights, 64, 128)
    # a picture is seen in quiet parts too, and a loud one may have fewer hits that are brighter
    assert sum(s for _, s, _ in loud) > 1.25 * sum(s for _, s, _ in quiet)
    assert np.mean([s for _, s, _ in loud]) > np.mean([s for _, s, _ in quiet] or [0])


def test_lights_hit_with_the_drums_not_only_with_the_notes():
    few = NOTES[::16]
    found = pulses(build("BritneyEnvironment", level=3, notes=few), 68, 126)
    beats = {round(b * 2) / 2 for b, *_ in found}
    assert all(abs(b * 2 - round(b * 2)) < 0.2 for b, *_ in found)
    assert {float(k) for k in range(68, 126)} <= beats


def test_some_hits_run_through_the_lamps_of_a_group():
    # the game counts a wave from the start of the box, so it has to reach past the last event
    boxes = [box for g in build("MetallicaEnvironment").color for box in g["e"] if box["w"]]
    assert boxes and all(box["w"] > box["e"][-1]["b"] for box in boxes)


def test_second_colours_are_for_the_loud_parts():
    grid = OFFSET / BEAT
    changes = [(round(e["b"] - grid), e["o"]) for e in build("BritneyEnvironment").boost]
    assert changes == [(64, True), (128, False), (176, True), (240, False)]


def test_a_fast_song_is_felt_at_half_the_tempo_where_its_drums_say_so():
    def drums(bpm, *on):
        return [(0.1 + 60 / bpm * k, 1.0) for k in range(64) if k % 4 in on]
    half, whole = 2 * 60 / 160, 60 / 160
    assert light_beat(192.0, 0.1, drums(192, 1), drums(192, 3)) == pytest.approx((2 * 60 / 192, 0.1 + 60 / 192))
    assert light_beat(160.0, 0.1, drums(160, 0), drums(160, 2)) == pytest.approx((half, 0.1))
    assert light_beat(160.0, 0.1, drums(160, 0, 2), drums(160, 1, 3)) == pytest.approx((whole, 0.1))
    assert light_beat(128.0, 0.1, drums(128, 0), drums(128, 2)) == pytest.approx((60 / 128, 0.1))


def test_a_sound_that_does_not_repeat_is_not_part_of_the_rhythm():
    mel = MEL.copy()
    odd = round((OFFSET + 70.3 * BEAT) * FRAMES_PER_SECOND)
    mel[odd:odd + 6, :10] = 2.0
    score = Score(mel, NOTES[::16], BPM, OFFSET, DURATION)
    kicks = [(t - OFFSET) / BEAT for t, _ in score.hits[KICK]]
    assert not any(abs(b - 70.3) < 0.12 for b in kicks)
    assert all(any(abs(b - k) < 0.1 for b in kicks) for k in range(68, 126))


def test_white_lamps_glare_less():
    white, red = (next(p for p in PALETTES if p.id == i) for i in ("white-black", "orange-blue"))

    def top(colors):
        lights = build_group_lights(NOTES, MEL, "BritneyEnvironment", bpm=BPM, offset_s=0.2, duration_s=DURATION,
                                    level=2, seed=7, colors=colors)
        return max(e["s"] for g in lights.color for box in g["e"] for e in box["e"] if e["c"] == 0)
    assert top(white) < 0.9 * top(red)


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
