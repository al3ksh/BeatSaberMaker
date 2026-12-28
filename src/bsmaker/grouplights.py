"""Group lights (v3 event box groups) for the newer environments, made from the basic light events.

Rules, not a model. The environments ignore most basic events, so every group that human maps use
gets a role: the basic channels drive the colour groups, and the rotation and translation groups move
between poses human maps use, on the bar grid. Times in the result are beats.
"""
from __future__ import annotations

import bisect
import math
import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from bsmaker.audio.beats import felt_beat_s
from bsmaker.formats.model import LightEvent, Note
from bsmaker.grouplights_table import TABLE as _HUMAN_TABLE

# some maps hide a light by moving it far away; as one of our poses it would only go missing
_MAX_DISTANCE = 30


def _usable(table: dict) -> dict:
    """The environment's table without lights thrown off the stage and poses listed twice."""
    def clean(rows: tuple, limit: float) -> tuple:
        out = []
        for g, twin, axis, poses in rows:
            kept = {(value, spread, spread_type if spread else 1, flip): None
                    for value, spread, spread_type, flip in poses if abs(value) <= limit}
            if kept:
                out.append((g, twin, axis, tuple(kept)))
        return tuple(out)

    return {**table, "rotation": clean(table["rotation"], math.inf),
            "translation": clean(table["translation"], _MAX_DISTANCE)}


TABLE = {env: _usable(table) for env, table in _HUMAN_TABLE.items()}
GROUP_ENVIRONMENTS = tuple(TABLE)

# brightness the two busiest colour groups never drop below, so the stage is never black
FLOOR = 0.3

_BACK, _RING, _LEFT, _RIGHT, _CENTRE, _BOOST, _SPIN, _ZOOM = 0, 1, 2, 3, 4, 5, 8, 9
_SPEEDS = (12, 13)
_INSTANT, _LINEAR = 0, 1
_IN_OUT = 3  # easing of rotations and translations
_SHARE = {1: 0.4, 2: 0.7, 3: 1.0}       # of the box groups per minute human maps have
_SPACING = {1: 1.0, 2: 0.5, 3: 0.25}    # least beats between two colour events of a group
_PERIOD_BARS = {1: 4, 2: 2, 3: 2}       # bars per movement, halved in loud bars
_N_POSES = {1: 3, 2: 4, 3: 6}
_GAP = 0.01                             # beats left free between two boxes of a group


@dataclass(frozen=True)
class GroupLights:
    color: list[dict]
    rotation: list[dict]
    translation: list[dict]
    boost: list[dict]


def _units(rows: Sequence[tuple]) -> list[tuple[int, ...]]:
    """Groups with their mirror twin, in the table's order (busiest first)."""
    units: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for row in rows:
        g, twin = row[0], row[1]
        if g not in seen:
            unit = (g,) if twin is None else tuple(sorted((g, twin)))
            units.append(unit)
            seen.update(unit)
    return units


def _roles(units: list[tuple[int, ...]]) -> dict[int, list[int]]:
    """Basic light type -> the colour groups it drives."""
    roles: dict[int, list[int]] = {t: [] for t in (_BACK, _RING, _LEFT, _RIGHT, _CENTRE)}
    pairs = singles = 0
    for unit in units:
        if len(unit) == 2:
            turn = ("sides", _BACK, _RING, "sides", _CENTRE)[pairs % 5]
            pairs += 1
        else:
            turn = (_BACK, _RING, _CENTRE)[singles % 3]
            singles += 1
        if turn == "sides":
            roles[_LEFT].append(unit[0])
            roles[_RIGHT].append(unit[1])
        else:
            roles[turn].extend(unit)
    for typ, groups in roles.items():
        if not groups:  # few groups: share the busiest ones
            groups.extend(units[typ % len(units)])
    return roles


def _colour(value: int) -> int:
    """v3 colour of a basic event value: 0 = first environment colour, 1 = second, 2 = white."""
    return 1 if value <= 4 else 0 if value <= 8 else 2


def _filter(reverse: int = 0) -> dict:
    """Every light of the group."""
    return {"f": 1, "p": 1, "t": 0, "r": reverse, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}


def _colour_event(b: float, c: int, s: float, transition: int) -> dict:
    return {"b": round(b, 4), "c": c, "s": round(s, 3), "i": transition, "f": 0, "sb": 0, "sf": 0}


def _colour_groups(events: Sequence[LightEvent], table: dict, beat: Callable[[float], float],
                   end: float, felt: float, grid: float, level: int, minutes: float,
                   first_colour: int) -> list[dict]:
    units = _units(table["color"])
    roles = _roles(units)
    bright = {g: s for g, _, s in table["color"]}
    floor = {g: FLOOR for unit in units[:2] for g in unit}
    lit = [e for e in events if e.type in roles and 0 <= beat(e.time_s) < end - _GAP]

    # a channel the song never uses would leave its groups dark: they join the busiest one
    used = [e.type for e in lit if e.value]
    if used:
        busiest = max(roles, key=used.count)
        for typ in [t for t in roles if t not in used]:
            roles[busiest] += [g for g in roles.pop(typ) if g not in roles[busiest]]
            roles[typ] = []

    # thin out: with many groups per role, each one takes every stride-th event of its channel
    budget = table["rate"][0] * _SHARE[level] * minutes
    wanted = sum(len(roles[e.type]) for e in lit if e.value)
    stride = max(1, math.ceil(wanted / budget)) if budget > 0 else 1
    # a channel with few events still reaches each of its groups
    strides = {t: min(stride, max(1, used.count(t))) for t in roles}

    timeline: dict[int, list[tuple[float, int, int, int]]] = {}  # group -> (beat, kind, colour, type)
    counts: dict[int, int] = {}
    on: set[int] = set()
    last_colour: dict[int, int] = {}
    for g in floor:  # seeded first, so nothing replaces the start of the floor groups
        timeline[g] = [(0.0, -1, first_colour, _BACK)]
        last_colour[g] = first_colour
    for ev in sorted(lit, key=lambda e: (e.time_s, e.type)):
        b = beat(ev.time_s)
        n = counts.get(ev.type, 0)
        counts[ev.type] = n + bool(ev.value)
        for i, g in enumerate(roles[ev.type]):
            if ev.value == 0:
                if g not in on:
                    continue
                kind, c = 0, last_colour[g]
            elif (i - n) % strides[ev.type]:
                continue
            else:
                kind, c = (ev.value - 1) % 4 + 1, _colour(ev.value)  # 1 on, 2 flash, 3 fade, 4 transition
            line = timeline.setdefault(g, [])
            if line and b - line[-1][0] < _SPACING[level] * felt - 1e-6:
                continue
            line.append((b, kind, c, ev.type))
            last_colour[g] = c
            on.discard(g) if kind in (0, 3) else on.add(g)  # a fade goes out by itself

    out = []
    for g, line in timeline.items():
        low = floor.get(g, 0.0)
        full = bright[g]
        for i, (b, kind, c, typ) in enumerate(line):
            gap = (line[i + 1][0] if i + 1 < len(line) else end) - b
            waves = (_BACK, _RING, _LEFT, _RIGHT) if level == 3 else (_BACK, _RING)
            wave = level > 1 and kind in (1, 2, 3) and typ in waves and gap >= felt
            spread = round(min(felt, 0.4 * gap), 4) if wave else 0.0
            # the last light of the wave is done before the group's next event
            tail = min(0.9 * gap - spread, 1.5 * felt)
            if kind <= 0:  # the floor's start, or off
                inner = [_colour_event(0, c, low, _INSTANT)]
            elif kind == 2:  # flash
                inner = [_colour_event(0, c, 1.25 * full, _INSTANT),
                         _colour_event(min(0.5 * felt, 0.8 * tail), c, full, _LINEAR)]
            elif kind == 3:  # fade
                inner = [_colour_event(0, c, full, _INSTANT), _colour_event(tail, c, low, _LINEAR)]
            else:
                inner = [_colour_event(0, c, full, _INSTANT if kind == 1 else _LINEAR)]
            reverse = int(math.floor((b - grid) / (4 * felt)) % 2) if spread else 0
            out.append({"b": round(b, 4), "g": g, "e": [{
                "f": _filter(reverse), "w": spread, "d": 1, "r": 0, "t": 1, "b": 0, "i": 0, "e": inner}]})
    return sorted(out, key=lambda o: (o["b"], o["g"]))


def _bar_loudness(notes: Sequence[Note], starts: list[float], bar: float,
                  beat: Callable[[float], float]) -> list[int]:
    """Per bar: -1 without notes, 1 clearly busier than usual, else 0."""
    times = sorted(beat(n.time_s) for n in notes)
    counts = [bisect.bisect_left(times, s + bar) - bisect.bisect_left(times, s) for s in starts]
    usual = statistics.median([c for c in counts if c] or [0])
    return [-1 if c == 0 else 1 if c > 1.25 * usual else 0 for c in counts]


def _motion_box(axis: int, pose: tuple, events: list[dict], opening: bool = False) -> dict:
    """The spread skips the first event, which holds the last pose, except in the opening box."""
    _, spread, spread_type, flip = pose
    return {"f": _filter(), "w": 0, "d": 1, "s": spread, "t": spread_type, "b": int(opening), "a": axis,
            "r": flip, "i": 0, "l": events}


def _motion_event(kind: str, b: float, value: float, hold: bool) -> dict:
    if kind == "rotation":
        return {"b": round(b, 4), "r": value, "o": 0, "e": _IN_OUT, "l": 0, "p": int(hold)}
    return {"b": round(b, 4), "p": int(hold), "e": _IN_OUT, "t": value}


def _motion_groups(kind: str, table: dict, events: Sequence[LightEvent], notes: Sequence[Note],
                   beat: Callable[[float], float], end: float, bar: float, grid: float, level: int,
                   minutes: float, rng: random.Random) -> list[dict]:
    rows = table[kind]
    if not rows:
        return []
    poses: dict[int, dict[int, tuple]] = {}  # group -> axis -> poses, the usual start first
    for g, _, axis, known in rows:
        poses.setdefault(g, {})[axis] = known[:_N_POSES[level]]
    # a twin without a second pose never moves, so it is not in the rows
    units = [tuple(g for g in unit if g in poses) for unit in _units(rows)]

    starts = []
    k = math.ceil(-grid / bar - 1e-9)
    while grid + k * bar < end - bar / 2:
        starts.append(max(grid + k * bar, 0.0))
        k += 1
    loud = _bar_loudness(notes, starts, bar, beat)
    speeds = [(beat(e.time_s), e.value) for e in events if e.type in _SPEEDS]
    cue = _SPIN if kind == "rotation" else _ZOOM
    cues = [beat(e.time_s) for e in events if e.type == cue]

    base = _PERIOD_BARS[level]
    pace = []  # per bar: 1 where the movement is twice as fast, and whether the event is in it
    for i, start in enumerate(starts):
        speed = max((v for t, v in speeds if start - 4 * bar < t <= start + 1e-6), default=0)
        pace.append((loud[i] == 1 or speed >= 5, any(start <= t < start + bar for t in cues)))

    def bars_of_moves(period: int, cued_unit: bool) -> list[int]:
        """Indexes of the bars where a unit starts to move."""
        moves, since = [], 0
        for i, (fast, cued) in enumerate(pace):
            since += 1
            if since >= max(1, period // 2 if fast else period) or (
                    cued_unit and cued and since >= max(1, period // 2)):
                moves.append(i)
                since = 0
        return moves

    # many groups move less often, so a song gets about as many box groups as a human map of it
    budget = table["rate"][1 if kind == "rotation" else 2] * _SHARE[level] * minutes
    for stretch in range(1, 17):
        total = sum(len(unit) * len(bars_of_moves(base * stretch, n == 0)) for n, unit in enumerate(units))
        if total <= budget:
            break

    out = []
    for g, axes in sorted(poses.items()):
        first = [_motion_box(axis, known[0], [_motion_event(kind, 0, known[0][0], False)], True)
                 for axis, known in sorted(axes.items())]
        out.append({"b": 0.0, "g": g, "e": first})

    for n_unit, unit in enumerate(units):
        moves = bars_of_moves(base * stretch, n_unit == 0)
        current = {g: {axis: known[0] for axis, known in poses[g].items()} for g in unit}
        axes = sorted({a for g in unit for a in poses[g]})
        for n, i in enumerate(moves):
            start = starts[i]
            stop = starts[moves[n + 1]] if n + 1 < len(moves) else end
            length = round(min(stop - start - _GAP, 2 * bar, end - start), 4)
            if length <= 0 or start <= 0:  # the opening pose holds the first beat
                continue
            # home every fourth move, when the song is quiet and at the end
            home = n % 4 == 3 or loud[i] == -1 or n == len(moves) - 1
            axis = rng.choice(axes)
            pick = rng.randrange(1, 64)
            for g in unit:
                boxes = []
                for a, known in sorted(poses[g].items()):
                    target = known[0]
                    if not home and a == axis:
                        target = known[1 + pick % (len(known) - 1)] if len(known) > 1 else known[0]
                    if target != current[g][a]:
                        boxes.append(_motion_box(a, target, [
                            _motion_event(kind, 0, current[g][a][0], True),
                            _motion_event(kind, length, target[0], False)]))
                        current[g][a] = target
                if boxes:
                    out.append({"b": round(start, 4), "g": g, "e": boxes})
    return sorted(out, key=lambda o: (o["b"], o["g"]))


def build_group_lights(events: Sequence[LightEvent], notes: Sequence[Note], environment: str, *,
                       bpm: float, offset_s: float, duration_s: float, level: int,
                       seed: int) -> GroupLights | None:
    """Group lights for one song, or None for an environment that needs none (or level 0)."""
    if environment not in TABLE or level <= 0 or bpm <= 0 or duration_s <= 0:
        return None
    level = min(level, 3)
    table = TABLE[environment]
    rng = random.Random(f"{seed}:{environment}")

    def beat(t: float) -> float:
        return t * bpm / 60.0

    end = beat(duration_s)
    felt = beat(felt_beat_s(bpm))
    grid = beat(offset_s)
    colour = _colour_groups(events, table, beat, end, felt, grid, level, duration_s / 60.0,
                            rng.randrange(2))
    rotation, translation = (
        _motion_groups(kind, table, events, notes, beat, end, 4 * felt, grid, level, duration_s / 60.0, rng)
        for kind in ("rotation", "translation"))
    boost = [{"b": round(beat(e.time_s), 4), "o": bool(e.value)}
             for e in sorted(events, key=lambda e: e.time_s)
             if e.type == _BOOST and 0 <= e.time_s <= duration_s]
    return GroupLights(colour, rotation, translation, boost)


def retime(lights: GroupLights, move: Callable[[float], float]) -> GroupLights:
    """The same lights with every beat passed through `move` (for songs with a moving tempo)."""
    def group(g: dict) -> dict:
        start = g["b"]
        new = round(move(start), 4)

        def rel(offset: float) -> float:
            return round(move(start + offset) - new, 4) if offset else 0

        boxes = []
        for box in g["e"]:
            key = "e" if "e" in box else "l"
            boxes.append({**box, "w": rel(box["w"]), key: [{**e, "b": rel(e["b"])} for e in box[key]]})
        return {"b": new, "g": g["g"], "e": boxes}

    return GroupLights(
        [group(g) for g in lights.color], [group(g) for g in lights.rotation],
        [group(g) for g in lights.translation],
        [{**e, "b": round(move(e["b"]), 4)} for e in lights.boost])
