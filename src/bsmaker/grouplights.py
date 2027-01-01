"""Group lights (v3 event box groups) for the newer environments.

Rules, not a model. The environments ignore most basic events, so the colour groups play the music
(grouplights_music) and the stage goes from picture to picture with it (grouplights_acts, `bsmaker.pictures`). The
few things outside the pictures stand still (grouplights_motion.STANDS). Times in the result are beats.
"""
from __future__ import annotations

import bisect
import itertools
import math
import random
from collections.abc import Callable, Collection, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

from bsmaker.booms import find_booms
from bsmaker.formats.model import Note
from bsmaker.grouplights_acts import LATE, SHOWS, Act, Changes, _level_of, changes, direct, furnished, show_boxes
from bsmaker.grouplights_bolts import BOLTS, bolt_lights
from bsmaker.grouplights_designed import DESIGNED
from bsmaker.grouplights_motion import MOTION, STANDS
from bsmaker.grouplights_moves import standing
from bsmaker.grouplights_music import FLOOR, Pulse, Score, lamp_pulses, main_colour
from bsmaker.grouplights_lamps import LAMPS
from bsmaker.grouplights_patterns import ALL, CHANGE, SWEEP, SWEEP_BEATS, WHITE, Figure, figure, play
from bsmaker.grouplights_table import TABLE as _HUMAN_TABLE
from bsmaker.looks import Palette

# the two sides of a stage that belong together, where the table does not say so or does not know the lamps at all
_SIDES = {"EDMEnvironment": ((6, 9), (7, 10)), "LatticeEnvironment": ((17, 24), (19, 26), (20, 27)),
          "DaftPunkEnvironment": ((3, 5), (7, 9), (14, 15), (28, 32), (29, 33), (30, 34), (31, 35)),
          "HipHopEnvironment": ((0, 1),), "Halloween2026Environment": ((43, 44),),
          "ProdigyEnvironment": ((3, 5), (8, 9)), "RockMixtapeEnvironment": ((25, 27),)}

# and the ones that hang as each other's mirror image, which shine as one: the second is given the light of the first
_AS_ONE = {"DaftPunkEnvironment": ((14, 15), (28, 32), (29, 33), (30, 34), (31, 35))}


def _usable(table: dict, sides: Sequence[tuple[int, int]] = ()) -> dict:
    """The environment's table with these sides as each other's twins."""
    twin = {g: other for a, b in sides for g, other in ((a, b), (b, a))}
    strength = {g: s for g, _, s in table["color"]}
    return {"color": tuple((g, twin.get(g, was), s) for g, was, s in table["color"]) + tuple(
        (g, other, 1.0) for g, other in twin.items() if g not in strength)}


TABLE = {env: _usable(table, _SIDES.get(env, ())) for env, table in {**_HUMAN_TABLE, **DESIGNED}.items()}
GROUP_ENVIRONMENTS = tuple(TABLE)

_INSTANT, _LINEAR = 0, 1
_SETTLE = 0.25                          # light beats the opening light keeps to itself
_VERSION_S = 20.0                       # least time between two new versions of the stage
_FADE = 0.6                             # light beats a lamp takes to go out before it jumps
_DARK = 0.05                            # light beats after which a lamp that jumped may shine again
_TRAVEL = 0.35                          # the least it shines on its way in
_ALWAYS = 2                             # lamps (with their twins) that never go out
_FLASH = 1.5                            # how much brighter than a colour white starts
_VIVID, _GLARE = 2.0, 1.4                # pictures shine brighter than the table says, up to a limit
_BACK = 0.8                              # how bright a lamp is that comes back from a rest
_CALM_REST = 2.0                        # light beats that takes, both ways, in a quiet part
_SOFTLY = 0.25                          # how much brighter than its rest a hit is there at most
_GLOW = 0.06                             # what a lamp of the room keeps when its picture is gone
_LIT = 0.05                              # a rest above this counts as lit
_SEEN, _GLOWS, _BRIM = 0.22, 1.6, 0.8    # it is then at least the first, more in a loud part, up to the last
_PALE = 0.75                             # what white needs of a colour's strength to look as bright
_COOLS, _COOLED = 0.35, 0.6             # share of the way at which it has its colour, and how bright that is
_ONLY = "only"                          # the way some lamps of a group shine while the others stay dark
_GAP = 0.01                             # beats left free between two boxes of a group


@dataclass(frozen=True)
class GroupLights:
    color: list[dict]
    rotation: list[dict]
    translation: list[dict]
    boost: list[dict]


def _with_pairs(rows: Sequence[tuple], pairs: Sequence[tuple[int, int]]) -> list[tuple]:
    """The rows with these twins instead of the table's own."""
    here = {row[0] for row in rows}
    twin = {a: b for one in pairs if here.issuperset(one) for a, b in (one, one[::-1])}
    return [(row[0], twin.get(row[0], None if row[1] in twin else row[1]), *row[2:]) for row in rows]


def _units(rows: Sequence[tuple]) -> list[tuple[int, ...]]:
    """Groups with their mirror twin, in the table's order."""
    units: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for row in rows:
        g, twin = row[0], row[1]
        if g not in seen:
            unit = (g,) if twin is None else tuple(sorted((g, twin)))
            units.append(unit)
            seen.update(unit)
    return units


def _colour_event(b: float, c: int, s: float, transition: int) -> dict:
    return {"b": round(b, 4), "c": c, "s": round(s, 3), "i": transition, "f": 0, "sb": 0, "sf": 0}


def _eased(pulses: Sequence[Pulse], at: float, beats: float) -> list[Pulse]:
    """The pulses of a lamp that grows brighter, or goes out, over so many beats from `at` on instead of at once."""
    before = [p for p in pulses if p.beat < at - 1e-6]
    after = [p for p in pulses if p.beat >= at - 1e-6]
    was = before[-1].rest if before else 0.0
    new = next((p for p in reversed(after) if p.beat < at + _DARK), None)
    if new is None or (was > _GLOW) == (new.rest > _GLOW) and (was > 0) == (new.rest > 0):
        return list(pulses)
    first = replace(new, beat=at, top=was, rest=new.rest, decay=beats, wave=0.0, voice="", white=False, slow=True,
                    **({} if new.rest > 0 else {"colour": before[-1].colour, "pale": before[-1].pale}))
    return [*before, first, *(p for p in after if p.beat >= at + beats - 1e-6)]


def _crossed(pulses: Sequence[Pulse], at: float, beats: float) -> list[Pulse]:
    """The pulses of a lamp that shines before `at` and after it: its light and its colour go over into the new ones."""
    before = [p for p in pulses if p.beat < at - 1e-6]
    after = [p for p in pulses if p.beat >= at - 1e-6]
    new = next((p for p in reversed(after) if p.beat < at + _DARK), None)
    if not before or new is None or new.slow or not before[-1].rest or not new.rest:
        return list(pulses)
    old = before[-1]
    if (old.colour, old.pale) == (new.colour, new.pale) and abs(old.rest - new.rest) < _GLOW:
        return list(pulses)
    first = replace(new, beat=at, top=old.rest, decay=beats, wave=0.0, voice="", white=False, slow=True,
                    was=(old.colour, old.pale))
    return [*before, first, *(p for p in after if p.beat >= at + beats - 1e-6)]


def _glowing(pulses: Sequence[Pulse], start: float, until: float) -> list[Pulse]:
    """The pulses of a lamp that from `start` until then only glows, in the colour it had."""
    before = [p for p in pulses if p.beat < start - 1e-6]
    if not before:
        return list(pulses)
    still = replace(before[-1], beat=start, top=0.0, rest=_GLOW, decay=0.0, wave=0.0, voice="", white=False, slow=False)
    return [*before, still, *(p for p in pulses if p.beat >= until - 1e-6)]


def _unseen(pulses: Sequence[Pulse], jumps: Sequence[tuple[float, ...]]) -> list[Pulse]:
    """The pulses of a lamp that goes out before it jumps to another place and is lit on its way in from there.
    `jumps`: (when it jumps, when it has arrived), in light beats, and how long it takes to go out and to come up again
    where that is slow."""
    out = list(pulses)
    for start, rest, *slow in jumps:
        # it goes out in half the time, so some of the last picture is still there while the next one comes up
        fade, grows = (max(slow[0] / 2, _FADE), slow[0]) if slow else (_FADE, 0.0)
        landed = start + _DARK
        before = [p for p in out if p.beat < start - fade]
        inside = [p for p in out if start - 1e-3 <= p.beat <= landed]
        after = [p for p in out if p.beat > landed]
        if before:
            last = before[-1]
            gone = (start - fade - last.beat) / last.decay if last.decay else 1.0
            level = last.rest + (last.top - last.rest) * max(0.0, 1 - gone)
            before.append(replace(last, beat=start - fade, top=level, rest=0.0, decay=fade - 0.3 * _FADE, wave=0.0, voice="",
                                  white=False, slow=bool(slow)))
        now = inside[-1] if inside else next((p for p in reversed(out) if p.beat < start), None)
        travels = rest - start > 0.5
        if slow and now is not None:
            goal = next((p for p in reversed(out) if p.beat < start + grows), now)
            if goal.rest > 0:
                after = [replace(goal, beat=landed, top=0.0, decay=grows, wave=0.0, voice="", white=False, slow=True),
                         *(p for p in after if p.beat >= start + grows)]
            else:
                after = [replace(goal, beat=landed, top=0.0, decay=0.0, voice="", white=False), *after]
        elif now is not None:
            level = max(now.rest, _TRAVEL) if travels and now.rest > 0 else now.rest
            back = replace(now, beat=landed, rest=level, wave=0.0)
            if not inside:  # nothing hits here: it comes up by itself
                back = replace(back, top=0.0, decay=0.5, voice="", white=False)
            after = [back] + [replace(p, rest=max(p.rest, _TRAVEL)) if travels and p.beat < rest and p.rest > 0 else p
                              for p in after]
        out = before + after
    return out


def _put_off(pulses: Sequence[Pulse], start: float, until: float) -> list[Pulse]:
    """The pulses of a lamp that stays as it is from `start` and only then goes on with what it was to do."""
    inside = [p for p in pulses if start - 1e-6 <= p.beat < until]
    after = [p for p in pulses if p.beat >= until]
    if inside and not (after and after[0].beat < until + _DARK):
        after = [replace(inside[-1], beat=until, top=inside[-1].rest, decay=0.0, wave=0.0, voice="", white=False), *after]
    return [p for p in pulses if p.beat < start - 1e-6] + after


def _resting(pulses: Sequence[Pulse], start: float, until: float, left: float = 0.0, slow: float = 0.0) -> list[Pulse]:
    """The pulses of a lamp that goes down to the share `left` of its light for a while, and comes back with a hit, or
    just as slowly as it went, in `slow` beats."""
    before = [p for p in pulses if p.beat < start - 1e-6]
    inside = [p for p in pulses if start - 1e-6 <= p.beat < until - 1e-6]
    after = [p for p in pulses if p.beat >= until - 1e-6]
    now = inside[-1] if inside else before[-1] if before else None
    if now is None:
        return after
    was = before[-1].rest if before else 0.0
    out = replace(now, beat=start, top=was, rest=left * now.rest, decay=(slow or _FADE) if was else 0.0, wave=0.0, voice="",
                  white=False, slow=bool(slow and was))
    if slow and now.rest:
        back = replace(now, beat=until, top=left * now.rest, decay=slow, wave=0.0, voice="", white=False, slow=True)
        return [*before, out, back, *(p for p in after if p.beat >= until + slow)]
    if not after or after[0].beat > until + _DARK:
        after = [replace(now, beat=until, top=max(now.rest, _BACK) if now.rest else 0.0, decay=1.0 if now.rest else 0.0,
                         wave=0.0, voice="", white=False), *after]
    return [*before, out, *after]


def _colour_groups(score: Score, table: dict, shines: Sequence[Set[int]], end: float,
                   felt: float, grid: float, level: int, seed: str, first_colour: int,
                   gain: Callable[[int, bool], float], accents: Set[int], booms: Sequence[float],
                   jumps: dict[int, list[tuple[float, ...]]], acts: Sequence[Act],
                   lamps: Mapping[int, int] = MappingProxyType({}), vivid: float = 1.0,
                   swaps: Changes = Changes({}, {}, {}), strikes: Collection[int] = ()) -> list[dict]:
    units = _units(table["color"])
    bright = {g: s for g, _, s in table["color"]}
    often = sorted((unit for unit in units if not set(unit) <= accents),
                   key=lambda unit: -sum(set(unit) <= here for here in shines))
    lit = [set(here) | accents for here in shines]
    floors = [{g for unit in [u for u in often if set(u) & here][:_ALWAYS] for g in unit if g in here} for here in lit]
    opening = floors[0]
    first = {g: min(unit) for unit in units for g in unit}
    mains = [main_colour(seed, s.kind, first_colour) for s in score.sections]
    starts = [s.start_s / score.beat_s for s in score.sections]
    out = []

    def section(b: float) -> int:
        return max(bisect.bisect_right(starts, b + 1e-6) - 1, 0)

    def act_of(g: int, b: float) -> int:
        """The section whose picture a group shows at a beat."""
        n = section(b)
        return n - 1 if g in swaps.late.get(n, ()) and b < starts[n] + LATE - 1e-6 else n

    def shone(g: int, n: int) -> int:
        """The section whose picture a group has its colour from: what only glows keeps the one it had."""
        while n and g in swaps.glow.get(n, ()):
            n -= 1
        return n

    def figure_of(g: int, p: Pulse) -> tuple[Figure, float | tuple[float, ...]]:
        """How the lamps of a group share a hit, and the felt beats the light takes to run through them, or the lamps
        that shine if not all do."""
        n = act_of(g, p.beat)
        if g in acts[n].only:
            return Figure(_ONLY), acts[n].only[g]
        if g in accents or not p.voice or n in swaps.calm:  # nothing flickers in a quiet part
            return ALL, 0.0
        s = score.sections[n]
        one = figure(p.voice, score.stage.get(s.kind, 0.0) if s.kind >= 0 else 0.0, lamps.get(g, 1),
                     f"{seed}:figure:{s.kind}:{first[g]}", int((p.beat - starts[n]) // CHANGE))
        return one, SWEEP_BEATS if one.name == SWEEP else 0.0

    for g, pulses in lamp_pulses(score, units, floors, lit, level, seed, first_colour, gain, accents,
                                 booms).items():
        if g in strikes:
            continue
        for n in sorted(swaps.late):
            if g in swaps.late[n]:
                pulses = _put_off(pulses, starts[n], starts[n] + LATE)
        for n in sorted(swaps.glow):
            if g in swaps.glow[n]:
                pulses = _glowing(pulses, starts[n] + (LATE if g in swaps.late.get(n, ()) else 0.0),
                                  starts[n + 1] if n + 1 < len(starts) else math.inf)
        for a, b, left in swaps.resting.get(g, ()):
            pulses = _resting(pulses, a, b, left, _CALM_REST if section(a) in swaps.calm else 0.0)
        for n, beats in swaps.slow.items():
            pulses = _eased(pulses, starts[n] + (LATE if g in swaps.late.get(n, ()) else 0.0), beats)
        if any(act.roles for act in acts):
            pulses = [_in_role(p, acts[n].roles[g], mains[n], gain) if g in acts[n].roles else p
                      for p in pulses for n in (shone(g, act_of(g, p.beat)),)]
        for n, beats in swaps.slow.items():
            if n not in swaps.dark.get(g, ()):
                pulses = _crossed(pulses, starts[n] + (LATE if g in swaps.late.get(n, ()) else 0.0), beats)
        pulses = _unseen(pulses, [(a / felt, b / felt, *slow) for a, b, *slow in jumps.get(g, ())])
        start = 0.0
        if g in opening:  # on its own, so nothing replaces it
            out.append({"b": 0.0, "g": g, "e": [_colour_box(ALL, 0, [_colour_event(0, first_colour, FLOOR, _INSTANT)])]})
            start = _SETTLE * felt
        pulses = [p for p in pulses if start <= p.beat * felt < end - _GAP]
        most = min(bright[g], 1.0) * vivid

        def shown(share: float, colour: int) -> float:
            # the floor is a brightness, not a share of the lamp's own
            rest = max(share * most, FLOOR if share >= FLOOR else 0.0)
            if vivid > 1.0 and share > _LIT:  # a lamp of a picture is seen in a calm song too
                rest = max(rest, min(_SEEN + _GLOWS * share, _BRIM) * gain(colour, False))
            return rest

        def events(p: Pulse, at: float, following: float) -> list[dict]:
            rest = shown(p.rest, p.colour)
            hue = WHITE if p.pale else p.colour
            if not p.decay:
                return [_colour_event(at, hue, rest, _INSTANT)]
            limit = _GLARE * gain(p.colour, False)
            if p.slow:
                top, lasts = min(shown(p.top, p.colour), max(limit, rest)), min(p.decay * felt, 0.95 * (following - at))
                # it is soon seen, and takes its time for the rest of the way
                half = [_colour_event(at + 0.35 * lasts, hue, top + 0.65 * (rest - top), _LINEAR)] if rest > top else []
                old = (WHITE if p.was[1] else p.was[0]) if p.was else hue
                return [_colour_event(at, old, top, _INSTANT), *half, _colour_event(at + lasts, hue, rest, _LINEAR)]
            top, lasts = max(min(p.top * most, limit), rest), min(p.decay * felt, 0.75 * (following - at))
            quiet = section(p.beat) in swaps.calm
            if quiet:
                top = min(top, rest + _SOFTLY)
            if p.pale or quiet or not p.white:
                return [_colour_event(at, hue, top, _INSTANT), _colour_event(at + lasts, hue, rest, _LINEAR)]
            return [_colour_event(at, WHITE, max(min(top * _FLASH, limit), top), _INSTANT),
                    _colour_event(at + _COOLS * lasts, p.colour, max(_COOLED * top, rest), _LINEAR),
                    _colour_event(at + lasts, p.colour, rest, _LINEAR)]

        # one box holds the pulses of two bars, as long as the lamps share them in the same way
        rows: list[tuple[list[Pulse], Figure, float | tuple[float, ...]]] = []
        phrase: tuple | None = None
        way: tuple[Figure, float | tuple[float, ...]] | None = None
        for p in pulses:
            here = _phrase(p.beat * felt, grid, felt), act_of(g, p.beat)
            shares = figure_of(g, p)
            if not rows or here != phrase or way and shares != way:
                rows.append(([], ALL, 0.0))
                phrase, way = here, None
            if way is None:
                way = shares
                rows[-1] = (rows[-1][0], *shares)
            rows[-1][0].append(p)
        late = 0.0  # how much later than the first lamp the last one starts the next box, if the light runs there
        boxes = []
        for n, (members, one, runs) in reversed(list(enumerate(rows))):
            begin = members[0].beat * felt
            after = rows[n + 1][0][0].beat * felt if n + 1 < len(rows) else end
            if one.name == _ONLY:
                boxes.append({"b": round(begin, 4), "g": g, "e": _some(lamps[g], runs, [
                    e for p, q in zip(members, [*members[1:], None])
                    for e in events(p, p.beat * felt - begin, (q.beat * felt if q else after) - begin)])})
                late = 0.0
                continue
            shared = []
            for i in range(one.classes):
                own = [q for q in (play(one, p, i) for p in members) if q is not None]
                inner = [e for p, q in zip(own, [*own[1:], None])
                         for e in events(p, p.beat * felt - begin, (q.beat * felt if q else after) - begin)]
                if inner:
                    shared.append((i, inner))
            wave = runs * felt if runs else max((p.wave * felt for p in members if p.decay), default=0.0)
            if one.classes > 1:
                wave = 0.0
            last = max(inner[-1]["b"] for _, inner in shared)
            wave = max(min(wave, after - begin - last - 2 * _GAP + (late if runs else 0.0)), 0.0)
            late = wave if runs else 0.0
            # the game counts it from the start of the box, not from its last event
            boxes.append({"b": round(begin, 4), "g": g, "e": [
                _colour_box(one, i, inner, last + wave if wave > 0 else 0.0, 0 if runs else n % 2)
                for i, inner in shared]})
        out += boxes
    return _joined(out)


def _some(count: int, shine: Collection[int], events: list[dict]) -> list[dict]:
    """The boxes of a group of which only some lamps shine; neighbours that do the same share one."""
    dark = [_colour_event(0, events[0]["c"], 0.0, _INSTANT)]
    boxes, first = [], 0
    while first < count:
        size = next(k for k in range(count, 0, -1) if count % k == 0 and first % k == 0
                    and len({i in shine for i in range(first, first + k)}) == 1)
        each = Figure("single", count // size, True)
        boxes.append(_colour_box(each, first // size, events if first in shine else dark))
        first += size
    return boxes


def _in_role(p: Pulse, role: int, main: int, gain: Callable[[int, bool], float]) -> Pulse:
    """The pulse in the colour that its lamp has in the picture."""
    colour = (main + (role > 0)) % 2
    share = min(gain(colour, False) / gain(p.colour, False), 1.0) * (_PALE if role == 2 else 1.0)
    return replace(p, colour=colour, top=p.top * share, rest=p.rest * share, pale=role == 2)


def _colour_box(one: Figure, i: int, events: list[dict], wave: float = 0.0, reverse: int = 0) -> dict:
    return {"f": {**one.filter(i), "r": reverse if one.classes == 1 else 0}, "w": round(wave, 4), "d": 1, "r": 0,
            "t": 1, "b": 0, "i": 0, "e": events}


def _joined(*lists: Sequence[dict]) -> list[dict]:
    """One box group for each beat and group."""
    found: dict[tuple[float, int], list[dict]] = {}
    for row in itertools.chain(*lists):
        found.setdefault((row["b"], row["g"]), []).extend(row["e"])
    return [{"b": b, "g": g, "e": boxes} for (b, g), boxes in sorted(found.items())]


def _phrase(b: float, grid: float, felt: float) -> int:
    return math.floor((b - grid) / (8 * felt) + 1e-6)


def _choruses(score: Score) -> list[int]:
    """The sections where the song breaks into its loudest type of part."""
    top = max(score.stage.values(), default=0.0)
    out: list[int] = []
    inside, heard = False, False  # a song that opens with it has not broken into anything yet
    for n, s in enumerate(score.sections):
        stage = score.stage[s.kind] if s.kind >= 0 and not s.build else 0.0
        if stage >= max(top - 0.1, 0.5):
            if heard and not inside and (not out or s.start_s - score.sections[out[-1]].start_s >= _VERSION_S):
                out.append(n)
            inside = True
        elif stage < top - 0.15:
            inside = False
        heard = heard or s.kind >= 0
    return out


def _gain(colors: Palette | None) -> Callable[[int, bool], float]:
    """White lamps glare where coloured ones of the same strength do not: they get less."""
    def gain(colour: int, boosted: bool) -> float:
        if colors is None:
            return 1.0
        rgb = ((colors.boost_left, colors.boost_right) if boosted else (colors.env_left, colors.env_right))[colour]
        return min(1.0, 1.7 - sum(rgb) / 3)
    return gain


def build_group_lights(notes: Sequence[Note], mel: np.ndarray, environment: str, *,
                       bpm: float, offset_s: float, duration_s: float, level: int, seed: int,
                       colors: Palette | None = None) -> GroupLights | None:
    """Group lights for one song, or None for an environment that needs none (or level 0)."""
    if environment not in TABLE or level <= 0 or bpm <= 0 or duration_s <= 0:
        return None
    level = min(level, 3)
    facts = MOTION[environment]
    table = {"color": _with_pairs(TABLE[environment]["color"], facts["pairs"])}
    name = f"{seed}:{environment}"

    def beat(t: float) -> float:
        return t * bpm / 60.0

    end = beat(duration_s)
    score = Score(mel, notes, bpm, offset_s, duration_s, level)
    felt, grid = beat(score.beat_s), beat(score.offset_s)
    booms = find_booms(mel, [n.time_s for n in notes], score.beat_s)
    show = SHOWS[environment]
    acts = direct(show, score, name)
    # the flash of a boom also greets a new version of the stage
    flashes = sorted({b.time_s for b in booms} | {score.sections[n].start_s for n in _choruses(score)})
    acts = furnished(show, acts, score, facts["above"], facts["accents"], _units(table["color"]))
    swaps = changes(show, acts, score, _units(table["color"]), facts["above"], set(facts["accents"]), name)
    dark = {g: [(b, b, *((swaps.slow[n],) if n in swaps.slow else ())) for n in swaps.dark.get(g, ())
                for b in (beat(score.sections[n].start_s) + LATE * felt * (g in swaps.late.get(n, ())),)]
            for g, *_ in table["color"]}
    bolts = {g for one in BOLTS.get(environment, ()) for g in one} if acts else set()
    # a song too short to have a section still has the stage lit
    colour = _colour_groups(score, table, [act.lit for act in acts] or [show.quiet[0].lit], end, felt, grid, level, name,
                            random.Random(name).randrange(2), _gain(colors), set(facts["accents"]), flashes,
                            dark, acts, LAMPS.get(environment, {}), _VIVID, swaps, bolts)
    for g, other in _AS_ONE.get(environment, ()) if acts else ():
        colour = _joined([x for x in colour if x["g"] != other], [{**x, "g": other} for x in colour if x["g"] == g])
    if bolts:
        struck, places = bolt_lights(environment, score, [_level_of(s, score) for s in score.sections], beat, end,
                                     LAMPS.get(environment, {}), name)
        colour = _joined(colour, struck)
    rotation, translation = (standing(kind, STANDS.get(environment, ())) for kind in ("rotation", "translation"))
    if bolts:
        translation = _joined(translation, places)
    if acts:
        own = show_boxes(show, acts, score, beat, end, felt, grid, swaps.late, facts["above"], swaps.glides)
        rotation, translation = _joined(rotation, own["rotation"]), _joined(translation, own["translation"])
    boost = [{"b": round(beat(t), 4), "o": on} for t, on in score.boosts() if beat(t) < end]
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
