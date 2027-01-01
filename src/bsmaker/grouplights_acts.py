"""The show of a stage: every part of a song is an act made of one of its whole pictures (`bsmaker.pictures`).

An act says which lamps are lit and how each piece moves. The pieces of a show belong to it alone: they stand in
the picture, a lamp of a group each in its own place, and go from one figure of it to the next. Waves run through
some of them: a lamp starts its wave a little after the one before it. The waves follow the loudness: they are small
where the song is soft and stop where it is still. A song keeps to a few pictures, and a part that returns has its
pictures again. Beats are felt beats; values are the game's own units of a group.
"""
from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType

import numpy as np

from bsmaker.grouplights_bolts import BOLTS
from bsmaker.grouplights_moves import _CUT, _GAP, _LINEAR, _LOUD, _QUIET, _SINE, Axis
from bsmaker.grouplights_music import Score
from bsmaker.grouplights_motion import MOTION
from bsmaker.pictures import pictures

R, T = "rotation", "translation"
_SOFT, _FULL = 0.35, 0.95  # share of the loudness of the loud bars at which a wave stops, and has its full height
_STILL = 0.05  # of the same: hardly a sound
_PHRASE = 8  # beats of one box
_JUMP = -1  # the ease of no way at all
_TOP = 0.35  # share of a swell until its top
_FIGURE = 16  # beats a figure stays
_ARRIVE = 4.0  # beats a piece takes to its place in a new act


@dataclass(frozen=True)
class Part:
    """How a group moves along or round one axis. One number for all of its lamps, or one for each."""
    kind: str
    group: int
    axis: int
    home: float | tuple[float, ...] = 0.0
    far: float | tuple[float, ...] = 0.0  # how far a wave carries it from there
    late: tuple[float, ...] = ()  # beats after the first lamp
    every: float = 4.0  # beats of a wave
    turn: float | tuple[float, ...] = 0.0  # degrees a beat; it never stands still
    figures: tuple[float | tuple[float, ...], ...] = ()  # other homes, that take turns with the first
    form: float = 1.5  # beats it takes to form one
    hold: float = _FIGURE  # beats from one to the next

    @property
    def key(self) -> Axis:
        return self.kind, self.group, self.axis


@dataclass(frozen=True)
class Act:
    lit: frozenset[int]
    parts: tuple[Part, ...] = ()
    only: Mapping[int, tuple[int, ...]] = field(default_factory=dict)  # the lamps of a group that shine, if not all
    # the part of a group in the colours: 1 has the second one, 2 starts white; without any, the instruments decide
    roles: Mapping[int, int] = field(default_factory=dict)
    idle: frozenset[int] = frozenset()  # groups that are dark and carry nothing lit: they wait where they are
    anchor: frozenset[int] = frozenset()  # the biggest things of a picture, which always shine in it
    room: Mapping[int, Sequence[int]] = MappingProxyType({})  # group -> the corners of the space it fills, in metres
    full: int = 100  # percent of the view that shines
    seen: int = 0  # a bit for each field of the view: whether it shines
    kept: frozenset[int] = frozenset()  # lamps of the picture before, which only glow here and go on moving as they did
    number: int = -1  # which picture of the stage it is
    stands: Mapping[int, int] = MappingProxyType({})  # group -> the picture it stands in, if it is another one


@dataclass(frozen=True)
class Show:
    lamps: Mapping[int, int]  # group -> its lamps; the groups the show owns
    rest: tuple[Part, ...]  # where the pieces wait, or stand when their act says nothing else
    quiet: tuple[Act, ...]
    mid: tuple[Act, ...]
    loud: tuple[Act, ...]
    # picture, another one, and the groups that would go through the track on the straight way between the two
    crosses: Mapping[tuple[int, int], frozenset[int]] = MappingProxyType({})
    solid: frozenset[int] = frozenset()  # groups with things that are seen in the dark too

    @property
    def acts(self) -> tuple[Act, ...]:
        return (*self.quiet, *self.mid, *self.loud)


def _steps(count: int, each: float, group: int = 1) -> tuple[float, ...]:
    return tuple(i // group * each for i in range(count))


_GLIDE, _STAY = 6.0, 8.0  # beats a frame of a picture takes to become the next, and from one to the next
_SETS_OFF, _FLOWS = 2.0, 0.75  # beats until it begins to, and the share of the time between two it may take
_LOPSIDED = 0.3  # how much more of its light a picture may have on one side: few of them stay for long
_VIEW = 48, 27  # fields of Act.seen across and down
_PICTURES_OF_A_PART = 3  # a part that goes on for longer starts again with its first


def _lopsided(seen: int) -> bool:
    across, down = _VIEW
    half = sum(((1 << across // 2) - 1) << across * row for row in range(down))
    one, both = (seen & half).bit_count(), seen.bit_count()
    return abs(2 * one - both) > _LOPSIDED * both


def _pictured(environment: str) -> Show:
    """A show made of whole pictures. In each a few things are lit and all the rest is dark."""
    data = pictures(environment)
    names = {"r": R, "t": T}
    above = MOTION[environment]["above"]
    bolts = {g for one in BOLTS.get(environment, ()) for g in one}  # they strike when they like, in any picture
    rest = {(names[k], g, axis): home for k, g, axis, home in data["rest"]}
    solid = frozenset(data["solid"])
    pools: tuple[list[Act], ...] = ([], [], [])
    for number, (mood, lit, only, roles, frames, turns, sways, anchor, room, full, seen) in enumerate(data["pictures"]):
        if _lopsided(seen):
            continue
        lit = [g for g in lit if g not in bolts]
        rows = [{(names[k], g, axis): v for k, g, axis, v in frame} for frame in frames]
        speeds = {(R, g, axis): speed for g, axis, speed in turns}
        leans = {(R, g, axis): degrees for g, axis, degrees in sways}
        used = {*lit, *(over for g in lit for over in above.get(g, ()))}
        parts = []
        for key in rest:
            kind, g, axis = key
            if g in bolts:
                continue
            homes = [row.get(key, rest[key]) for row in (rows if g in used else rows[:1])]
            if key in speeds:
                parts.append(Part(*key, home=homes[0], turn=speeds[key]))
            elif len(set(homes)) > 1:
                brisk = mood == 2 and g in data.get("brisk", ())
                parts.append(Part(*key, home=homes[0], figures=tuple(homes[1:]), form=_GLIDE * (0.6 if brisk else 1),
                                  hold=_STAY / (2 if brisk else 1)))
            elif key in leans:
                count = data["lamps"][g]
                parts.append(Part(*key, home=homes[0], far=leans[key], late=_steps(count, 4.0 / count), every=8.0))
            elif homes[0] != rest[key]:
                parts.append(Part(*key, home=homes[0]))
        pools[mood].append(Act(frozenset(lit), tuple(parts), only={g: v for g, v in only.items() if g not in bolts},
                               roles={g: roles.get(g, 0) for g in lit},
                               idle=frozenset(data["lamps"]) - used - solid, anchor=frozenset(anchor) - bolts,
                               room={g: box for g, *box in room}, full=full, seen=seen, number=number))
    return Show(data["lamps"], tuple(Part(*key, home=home) for key, home in rest.items()), *map(tuple, pools),
                crosses={(i, j): frozenset(groups) for i, j, *groups in data.get("crosses", ())}, solid=solid)


class Lazy[V](Mapping[str, V]):
    """Something for every stage, made when it is first asked for: a map needs one of them."""

    def __init__(self, makers: Mapping[str, Callable[[], V]]):
        self._makers, self._made = dict(makers), {}

    def __getitem__(self, name: str) -> V:
        if name not in self._made:
            self._made[name] = self._makers[name]()
        return self._made[name]

    def __iter__(self):
        return iter(self._makers)

    def __len__(self) -> int:
        return len(self._makers)


SHOWS: Lazy[Show] = Lazy({environment: partial(_pictured, environment) for environment in MOTION})


def direct(show: Show, score: Score, seed: str) -> list[Act]:
    """The act of every section."""
    return _recalled(show, score, [_level_of(s, score) for s in score.sections], seed)


def _theme(show: Show, levels: Sequence[int], shared: Callable[[Act, Act], float], alike: float,
           rng: random.Random) -> list[list[Act]]:
    """The few pictures a song keeps to, quiet, between and loud: two that look different for its loud parts and for
    what there is much of, three for what goes on and on, one for the rest. They go together: the things of the first shine in the others too."""
    main = max((2, 1, 0), key=lambda level: (sum(v == level for v in levels), level))
    out: list[list[Act]] = [[], [], []]
    chosen: list[Act] = []

    def rich(pool: Sequence[Act]) -> list[Act]:
        usual = sorted(act.full for act in pool)[len(pool) // 2]
        return [act for act in pool if act.full >= _RICH * usual]

    def kin(act: Act) -> float:
        return len(act.lit & chosen[0].lit) / len(act.lit | chosen[0].lit)

    def nearest(act: Act) -> float:  # how much it has in common with what it looks most like
        return max(shared(act, one) for one in chosen)

    for level in sorted((0, 1, 2), key=lambda level: (level != main, -level)):
        pool = (show.quiet, show.mid, show.loud)[level]
        many = sum(v == level for v in levels)
        for _ in range(3 if many >= 2 * _OFTEN else 2 if level in (main, 2) or many >= _OFTEN else 1):
            left = [act for act in (rich(pool) if level == 2 and pool else pool) if act not in chosen] or \
                [act for act in pool if act not in out[level]]
            if not left:
                break
            # so few pictures have to do for a whole song: none of them stands still
            left = [act for act in left if any(p.figures or p.turn or p.far for p in act.parts)] or left
            rng.shuffle(left)
            new = left[0]
            if chosen:
                fresh = sorted((act for act in left if nearest(act) <= alike), key=lambda act: -kin(act))
                new = rng.choice(fresh[:_KIN] or sorted(left, key=nearest)[:2])
            chosen.append(new)
            out[level].append(new)
    for act in (*out[1], *out[0]):  # a drop after it has to be news
        if out[2] and all(shared(act, one) > alike for one in out[2]):
            out[2][-1] = min(rich(show.loud), key=lambda one: (shared(act, one) > alike, one in chosen,
                                                               -kin(one) if shared(act, one) <= alike else shared(act, one)))
            break
    return out


def _recalled(show: Show, score: Score, levels: Sequence[int], seed: str) -> list[Act]:
    """The picture of every section: a new one for each while a part goes on, the same ones again when it returns.
    What a drop shows has little in common with what was there before it."""

    def shared(act: Act, other: Act | None = None) -> float:
        was = other or out[-1]
        return 1.0 if act is was else (act.seen & was.seen).bit_count() / max((act.seen | was.seen).bit_count(), 1)

    def old_hat(act: Act) -> bool:
        """Whether it would hardly be seen as something else: it fills the same view, or lights the same things anew."""
        was = out[-1].lit | out[-1].kept
        return shared(act) > alike or len(act.lit - was) < _NEWS * len(act.lit)

    # where something big shines in every picture, two of them are only alike if they share more than most do
    pairs = sorted(shared(one, two) for one, two in itertools.combinations(show.acts, 2))
    alike = max(_ALIKE, pairs[len(pairs) // 2]) if pairs else _ALIKE
    song = ",".join(f"{s.start_s:.2f}" for s in score.sections)  # two songs on one stage have themes of their own
    pools = _theme(show, levels, shared, alike, random.Random(f"{seed}:{song}:theme"))
    given = [0, 0, 0]
    known: dict[tuple[int, int], list[Act]] = {}
    out: list[Act] = []
    before, stayed = None, 0
    for s, level in zip(score.sections, levels):
        part = s.kind, level
        stayed = stayed + 1 if part == before else 0
        before = part
        mine = known.setdefault(part, [])
        at = stayed % _PICTURES_OF_A_PART
        if s.drop and out:
            pool = pools[level]
            usual = sorted(act.full for act in pool)[len(pool) // 2]
            fresh = pool[given[level] % len(pool):]
            # the song's own pictures first, and only if none of them is news any other of the stage
            rich = [act for act in pool if act.full >= _RICH * usual] + [act for act in show.loud if act.full >= usual]
            new = min(rich, key=lambda act: (old_hat(act), act not in pool, act not in fresh, -act.full))
            if shared(new) > alike:  # so much shines already that nothing would be news: it draws back before
                out[-1] = min((act for act in (*show.mid, *show.quiet) if act not in out[-2:-1]),
                              key=lambda act: (act.full < _LEAST * usual, shared(act, new)), default=out[-1])
            if at == len(mine):
                mine.append(new)
                if new in fresh and new in pool:  # the others keep their turn
                    pool.remove(new)
                    pool.insert(given[level] % (len(pool) + 1), new)
                    given[level] += 1
            elif old_hat(mine[at]) or mine[at].full < _RICH * usual:  # it would not be seen as a change
                out.append(new)
                continue
        if at == len(mine):
            pool = pools[level]
            turn = given[level] % len(pool)
            if out and shared(pool[turn]) > alike:  # the next one in turn that looks different goes first
                other = min(((turn + n) % len(pool) for n in range(len(pool))),
                            key=lambda n: (pool[n] in mine, shared(pool[n]) > alike, 0 if shared(pool[n]) <= alike else shared(pool[n])))
                pool[turn], pool[other] = pool[other], pool[turn]
            given[level] += 1
            mine.append(pool[turn])
        elif out and shared(mine[at]) > max(alike, _SAME):  # a part that returns brings another of its own, or a new one
            out.append(min((*mine, *pools[level]), key=lambda act: (shared(act) > alike, act not in mine, shared(act))))
            continue
        out.append(mine[at])
    return out


LATE = 2.0  # light beats after which the second half of the lamps goes over to the next picture
_RICH = 0.8  # share of the usual picture that the one of a drop fills at least
_LEAST = 0.35  # of the same: what is left on where the stage draws back before a drop
_NEWS = 0.4  # share of the lit groups of a drop's picture that were not lit before it
_ALIKE = 0.5  # share two pictures have in common at which one does not look like a change after the other
_SAME = 0.7  # the same where a part returns, which should rather have its own pictures again
_WHOLE = 8.0  # light beats after a drop in which all of its picture shines
_OFTEN = 4  # sections as loud as each other that want two pictures
_KIN = 3  # the next picture of a theme is one of that many that go best with its first
_DIM = 0.4  # share of its light a lamp keeps while it rests: a thing that goes out and comes back looks like a fault
_SLOW = (3.0, 2.0, 1.0)  # quiet, between, loud: light beats a lamp takes to go out or come up with a new picture
_GLIDES = (8.0, 6.0, 4.0)  # the same: light beats in which what stands in both pictures goes to its new place
_RUSH = 1.5  # and where the song breaks into something loud
_THIN = (8.0, 4.0, 4.0)  # quiet, between, loud: light beats after which other lamps of the picture take a rest


@dataclass(frozen=True)
class Changes:
    """How the pictures of a song give way to one another."""
    late: Mapping[int, frozenset[int]]  # section -> the groups that still have the picture before when it begins
    dark: Mapping[int, tuple[int, ...]]  # group -> the sections for which it goes out and turns up in a new place
    # group -> from when to when it rests, in light beats, and the share of its light it keeps meanwhile
    resting: Mapping[int, tuple[tuple[float, float, float], ...]]
    slow: Mapping[int, float] = MappingProxyType({})  # section -> beats its picture takes to take over from the last
    # section -> the lamps of the room itself that the pictures before it lit: they go on glowing, so it stays a room
    glow: Mapping[int, frozenset[int]] = MappingProxyType({})
    calm: frozenset[int] = frozenset()  # the quiet sections
    # section -> group -> light beats it takes to its place in the new picture, with its light on
    glides: Mapping[int, Mapping[int, float]] = MappingProxyType({})


def _level_of(s, score: Score) -> int:
    """0 quiet to 2 loud. What leads to a drop keeps something back for it."""
    stage = score.stage.get(s.kind, 0.0) if s.kind >= 0 else 0.0
    return 1 if s.build else 2 if stage >= _LOUD or s.drop else 0 if stage < _QUIET else 1


def _in_the_way(old: Act, new: Act, g: int, others: Collection[int]) -> bool:
    """Whether a group that still stands as in the old picture is where the new one puts another. What reaches into
    one another in either of the pictures themselves is meant to."""
    def meet(one: Sequence[int], two: Sequence[int]) -> bool:
        return all(one[i] < two[i + 3] and two[i] < one[i + 3] for i in range(3))

    here = old.room[g]
    return any(meet(here, new.room[k]) and not (k in old.room and meet(here, old.room[k])) and
               not (g in new.room and meet(new.room[g], new.room[k])) for k in others)


def _breaks(score: Score, n: int) -> bool:
    """Whether the song breaks into something else with this section, rather than goes over to it."""
    s, was = score.sections[n], score.sections[n - 1]
    return s.drop or _level_of(s, score) - _level_of(was, score) == 2 or s.kind < 0 <= was.kind


def furnished(show: Show, acts: Sequence[Act], score: Score, above: Mapping[int, Collection[int]],
              accents: Collection[int] = (), units: Sequence[Sequence[int]] = ()) -> list[Act]:
    """The acts with what stays of the picture before in the calm parts: its biggest things go on as they did and only
    glow, so the room is still there. What the new picture needs, or what would stand in its way, goes."""
    out: list[Act] = []
    for n, act in enumerate(acts):
        if n and act is acts[n - 1]:
            out.append(out[-1])
            continue
        out.append(act)
        if not n or _level_of(score.sections[n], score) == 2 or _breaks(score, n):
            continue
        old = out[n - 1]
        needed = {k for g in act.lit for k in (g, *above.get(g, ()))}
        stay = {g for g in old.anchor | old.kept if g in old.room and g not in accents
                and not {g, *above.get(g, ())} & needed and {g, *above.get(g, ())} & set(show.lamps)}
        stay = {g for g in stay if not _in_the_way(old, act, g, {k for k in act.room if k not in stay})}
        stay -= {g for unit in units for g in unit if not set(unit) <= stay}  # both sides or none
        moved = {k for g in stay for k in (g, *above.get(g, ()))} & set(show.lamps)
        if stay:
            out[-1] = replace(act, kept=frozenset(stay), stands={g: old.stands.get(g, old.number) for g in moved | stay}, idle=act.idle - moved, room={**act.room, **{g: old.room[g] for g in stay}},
                              parts=(*(p for p in act.parts if p.group not in moved), *(p for p in old.parts if p.group in moved)))
    return out


def changes(show: Show, acts: Sequence[Act], score: Score, units: Sequence[Sequence[int]],
            above: Mapping[int, Collection[int]], accents: Collection[int], seed: str) -> Changes:
    """Only where the song breaks into something loud does everything go out at once. Elsewhere one half of the lamps
    changes first and the other keeps the stage lit, all of it slowly, and within a part a third of them rests in turn."""
    whole = {g: g for g in {*show.lamps, *(g for unit in units for g in unit)}}  # what has to change together

    def head(g: int) -> int:
        while whole[g] != g:
            g = whole[g]
        return g

    for one in (*units, *((g, *over) for g, over in above.items())):
        for g in one:
            if g in whole and one[0] in whole:
                whole[head(g)] = head(one[0])

    def pose(act: Act, g: int) -> object:
        """What tells whether a group stands in two pictures alike; None if it cannot be told."""
        chain = {g, *above.get(g, ())}
        parts = [p for p in act.parts if p.group in chain]
        return None if chain & act.idle or any(p.figures for p in parts) else parts

    bound: dict[int, set[int]] = {}  # the groups that change together
    for g in whole:
        bound.setdefault(head(g), set()).add(g)

    def glides(old: Act, new: Act, g: int) -> bool:
        """Whether a group can go to its place in the new picture in everyone's sight."""
        them = bound[head(g)]
        if them & (old.idle | new.idle):
            return False
        ways = {(min(a, b), max(a, b)) for k in them for a, b in ((old.stands.get(k, old.number), new.stands.get(k, new.number)),)}
        return not any(them & show.crosses.get(way, frozenset()) for way in ways)

    going: dict[int, dict[int, float]] = {}
    late: dict[int, frozenset[int]] = {}
    slow: dict[int, float] = {}
    glow: dict[int, frozenset[int]] = {}
    accents = set(accents)
    dark: dict[int, list[int]] = {g: [] for g in whole}
    for n in range(1, len(acts)):
        old, new, s = acts[n - 1], acts[n], score.sections[n]
        if old is new:
            if s.kind >= 0 and n - 1 in glow:
                glow[n] = glow[n - 1]
            if (s.kind < 0) != (score.sections[n - 1].kind < 0):  # its figures begin anew
                for g in whole:
                    if pose(old, g) is None:
                        dark[g].append(n)
            continue
        before = _level_of(score.sections[n - 1], score)
        now = _level_of(s, score)
        hard = _breaks(score, n)
        if not hard:
            slow[n] = _SLOW[min(before, now)]
            if now < 2:
                glow[n] = new.kept | {g for g in (*old.lit, *glow.get(n - 1, ())) if g in whole and not (
                    g in accents or g in new.lit or {g, *above.get(g, ())} & set(show.lamps))}
        if not hard and s.end_s - s.start_s > 2 * LATE * score.beat_s:
            lit = sorted({head(g) for g in old.lit if g in whole})
            random.Random(f"{seed}:halves:{score.sections[n - 1].kind}:{s.kind}").shuffle(lit)
            lit.sort(key=lambda h: h not in {head(g) for g in old.anchor if g in whole})
            waits: set[int] = set()
            for h in lit:
                if len(waits) < len(lit) / 2 and not any(_in_the_way(old, new, g, {k for k in new.room if k not in whole or
                                                         head(k) not in waits | {h}}) for g in old.room if g in whole and head(g) == h):
                    waits.add(h)
            fresh = {head(g) for g in new.lit if g in whole}
            if len(waits) > 1 and fresh and fresh <= waits:  # something of the new picture has to be there first
                waits.remove(next(h for h in reversed(lit) if h in fresh))
            late[n] = frozenset(g for g in whole if head(g) in waits)
        for g in whole:
            if g in glow.get(n, ()):
                continue
            if hard or (was := pose(old, g)) is None or was != pose(new, g):
                if (g in show.solid or not hard) and glides(old, new, g):
                    going.setdefault(n, {})[g] = _RUSH if hard else _GLIDES[min(before, now)]
                    if not hard:
                        continue
                dark[g].append(n)

    resting: dict[int, list[tuple[float, float, float]]] = {g: [] for g in whole}
    for n, (act, s) in enumerate(zip(acts, score.sections)):
        mine = [tuple(g for g in unit if g in act.lit and g not in accents) for unit in units]
        mine = [unit for unit in mine if unit]
        free = len(mine)
        mine = [unit for unit in mine if not act.anchor & set(unit)]
        if s.kind < 0 or free < 4 or len(mine) < 2:
            continue
        random.Random(f"{seed}:rests:{s.kind}:{sorted(act.lit)}").shuffle(mine)
        start, end = s.start_s / score.beat_s, s.end_s / score.beat_s
        step, level = _THIN[_level_of(s, score)], _level_of(s, score)
        steps = int((end - start) / step + 1e-6)
        if s.build:  # it fills up on the way to the drop
            for i, unit in enumerate(mine[len(mine) // 3:], 1):
                until = start + step * math.floor(i * steps / (len(mine) - len(mine) // 3 + 1))
                if until > start + LATE:
                    for g in unit:
                        resting[g].append((start + LATE if g in late.get(n, ()) else start, until, 0.0))
            continue
        many = min(max(free // 3, 1), len(mine) - 1)
        for k in range(math.ceil(_WHOLE / step) if s.drop else 1, steps):  # the first bars belong to the whole picture
            if level == 2 and k == steps // 2:  # and so does the middle of a loud part
                continue
            for i in range(many):
                for g in mine[(k * many + i) % len(mine)]:
                    a, b = start + k * step, min(start + (k + 1) * step, end)
                    resting[g] = [*resting[g][:-1], (resting[g][-1][0], b, _DIM)] if resting[g] and \
                        abs(resting[g][-1][1] - a) < 1e-6 else [*resting[g], (a, b, _DIM)]
    return Changes(late, {g: tuple(v) for g, v in dark.items()}, {g: tuple(v) for g, v in resting.items() if v},
                   slow, {n: g for n, g in glow.items() if g},
                   frozenset(n for n, s in enumerate(score.sections) if _level_of(s, score) == 0), going)


def _each(value: float | tuple[float, ...], count: int) -> list[float]:
    return list(value) if isinstance(value, tuple) else [value] * count


Key = tuple[float, float, int]  # beat, value, ease of the way there


def _tops(part: Part, a: float, b: float, felt: float, bar: float) -> list[tuple[float, float]]:
    """When the waves of a part are at their height, and how long each lasts: they keep to the bars."""
    every = part.every * felt
    beats = [bar + n * every for n in range(math.ceil((a - bar) / every - 1e-6), math.ceil((b - bar) / every - 1e-6))]
    return [(t, min(every, after - t)) for t, after in zip(beats, [*beats[1:], math.inf])]


def _perform(part: Part, count: int, tracks: list[list[Key]], a: float, b: float, felt: float, bar: float,
             force: Callable[[float], float], move: float = _ARRIVE,
             most: float = 0.4) -> None:
    """Adds what the part does from `a` to `b` to the track of every lamp. `most`: share of it for the way there."""
    home, far, turn = _each(part.home, count), _each(part.far, count), _each(part.turn, count)
    late = [v * felt for v in part.late] if part.late else [0.0] * count
    length = b - a
    there = a + min(move * felt, most * length)
    tops = _tops(part, a, b, felt, bar) if part.far else []
    for i, track in enumerate(tracks):
        now = track[-1][1] if track else home[i]
        if track and track[-1][0] < a - _GAP:
            track.append((a, now, _LINEAR))
        elif not track:
            track.append((a, now, _LINEAR))
        if part.turn:
            # one clock for the whole song, so it goes on through every change of figure without a stop
            speed = turn[i] / felt
            other = (home[i] + speed * there - now - speed * (there - a) + 180) % 360 - 180
            for share in (0.25, 0.5, 0.75, 1.0) if move >= _ARRIVE else (1.0,):
                at = a + share * (there - a)
                track.append((at, now + speed * (at - a) + other * share * share * (3 - 2 * share), _LINEAR))
            start, pieces = track[-1], max(1, math.ceil((b - there) * abs(speed) / 90))
            for n in range(pieces):
                past = (b - there) * (n + 1) / pieces
                track.append((there + past, start[1] + speed * past, _LINEAR))
            continue
        goal = home[i]
        if part.kind == R:
            goal = now + (goal - now + 180) % 360 - 180
        settled = there + (min(late[i], 0.2 * length) if move >= _ARRIVE else 0.0)  # all at once in the dark
        if abs(goal - now) > 1e-4:
            if settled - (there - a) > a + _GAP:
                track.append((settled - (there - a), now, _LINEAR))
            track.append((settled, goal, _SINE))
        if not far[i]:
            continue
        rise = _TOP * part.every * felt
        for top, lasts in tops:
            power = force(top)
            begin, stop = top - rise + late[i], top - rise + lasts + late[i]
            if begin < track[-1][0] - 1e-6 or stop > b or power <= 0:
                continue
            if begin > track[-1][0] + _GAP:
                track.append((begin, goal, _LINEAR))
            track.append((top + late[i], goal + far[i] * power, _SINE))
            track.append((stop, goal, _SINE))


def show_boxes(show: Show, acts: Sequence[Act], score: Score, beat: Callable[[float], float], end: float,
               felt: float, grid: float, late: Mapping[int, Collection[int]] = MappingProxyType({}),
               above: Mapping[int, Collection[int]] = MappingProxyType({}),
               glides: Mapping[int, Mapping[int, float]] = MappingProxyType({})) -> dict[str, list[dict]]:
    """The rotation and translation box groups of the pieces the show owns. `late`: section -> the groups that take
    their places in it a little later."""
    lags = {beat(score.sections[n].start_s): groups for n, groups in late.items()}
    going = {beat(score.sections[n].start_s): groups for n, groups in glides.items()}
    rest = {part.key: part for part in show.rest}
    spans: list[tuple[float, float, Act, bool]] = []
    for s, act in zip(score.sections, acts):
        a, b = beat(s.start_s), min(beat(s.end_s), end - 2 * _GAP)
        if b - a <= felt:
            continue
        if spans and spans[-1][2] is act and spans[-1][3] == (s.kind >= 0):
            spans[-1] = (spans[-1][0], b, act, spans[-1][3])
        else:
            spans.append((a, b, act, s.kind >= 0))
    bar_s = 2 * score.beat_s

    bars = [score.music.loudness(t, bar_s) for s in score.sections if s.kind >= 0
            for t in np.arange(s.start_s, s.end_s, bar_s)]
    usual = max(float(np.percentile(bars, 80)), 0.1) if bars else 1.0

    def force(b: float) -> float:
        loud = score.music.loudness(b * score.beat_s / felt, bar_s) / usual
        power = min(1.0, max(0.0, (loud - _SOFT) / (_FULL - _SOFT)))
        return max(power, 0.5) if loud > _STILL else power  # a picture breathes in quiet parts too

    # sections start on a bar, but for the first one, which starts with the file
    starts = [a for a, *_ in spans[1:]] or [grid]
    bars_at = [grid + round((starts[max(n - 1, 0)] - grid) / felt) * felt for n in range(len(spans))]

    still = {id(act): {k for g in act.kept for k in (g, *above.get(g, ()))} for act in acts}
    found: dict[str, dict[tuple[float, int], list[dict]]] = {R: {}, T: {}}
    for key in rest:
        kind, g, axis = key
        count = show.lamps[g]
        tracks: list[list[Key]] = [[] for _ in range(count)]
        shown: dict[tuple, int] = {}  # figures that come back go on with the next one
        for n, (a, b, act, plays) in enumerate(spans):
            ways = going.get(a, {}) if n else {}
            if n and g in lags.get(a, ()):
                a += LATE * felt
            if n + 1 < len(spans) and g in lags.get(b, ()):
                b += LATE * felt
            if n and plays and g in act.idle:
                continue
            part = next((p for p in act.parts if p.key == key), rest[key])
            goes_on = bool(n) and g in still[id(act)]
            if not plays:
                part = replace(part, far=0.0)
            homes = [part.home, *part.figures] if plays else [part.home]
            cuts = [0.0 if not n else a]
            if goes_on and len(homes) == 1:
                continue
            if len(homes) > 1:  # they change on a bar, and not right at the end
                hold = part.hold * felt
                # a whole picture comes in the dark, so it need not stand before it begins to change
                at = a + (_SETS_OFF + max(ways.values(), default=0.0)) * felt
                while at < b - 0.5 * hold:
                    cuts.append(at)
                    at += hold
            first = shown.get(part.figures, 0)
            shown[part.figures] = first + len(cuts)
            for i, (start, stop) in enumerate(zip(cuts, [*cuts[1:], b])):
                _perform(replace(part, home=homes[(first + i) % len(homes)]), count, tracks, start, stop, felt, bars_at[n],
                         force, part.form if i or goes_on else ways[g] if g in ways else _CUT / felt, _FLOWS)
        if not spans:
            tracks = [[(0.0, v, _LINEAR)] for v in _each(rest[key].home, count)]
        # most of a picture stands still, and what stands needs no word
        for track in tracks:
            while len(track) > 1 and track[-1][1] == track[-2][1]:
                track.pop()
        tracks = [[one for n, one in enumerate(track) if not 0 < n < len(track) - 1
                   or not track[n - 1][1] == one[1] == track[n + 1][1]] for track in tracks]
        for where, track in _shared(tracks):
            for b, events in _boxes(kind, track, felt):
                found[kind].setdefault((round(b, 4), g), []).append({
                    "f": where, "w": 0, "d": 1, "s": 0, "t": 1, "b": 1, "a": axis, "r": 0, "i": 0, "l": events})
    return {kind: [{"b": b, "g": g, "e": boxes} for (b, g), boxes in sorted(rows.items())]
            for kind, rows in found.items()}


def _shared(tracks: Sequence[list[Key]]) -> list[tuple[dict, list[Key]]]:
    """Filter and track; lamps next to each other that do the same share a box."""
    count = len(tracks)
    size = next(k for k in sorted((k for k in range(1, count + 1) if count % k == 0), reverse=True)
                if all(tracks[i] == tracks[i // k * k] for i in range(count)))
    parts = count // size
    return [({"f": 1, "p": parts, "t": i, "r": 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}, tracks[i * size])
            for i in range(parts)]


def _boxes(kind: str, track: Sequence[Key], felt: float) -> list[tuple[float, list[dict]]]:
    out: list[tuple[float, list[dict]]] = []
    was = track[0][1]

    def event(b: float, value: float, before: float, ease: int) -> dict:
        if kind == R:
            way = 0 if abs(value - before) < 1e-6 else 1 if value > before else 2
            return {"b": round(b, 4), "r": round(value % 360, 2) % 360, "o": way, "e": ease, "l": 0, "p": 0}
        return {"b": round(b, 4), "p": 0, "e": ease, "t": round(value, 4)}

    start = track[0][0]
    events = [event(0.0, was, was, _LINEAR)]
    for n, (b, value, ease) in enumerate(track[1:], 1):
        if b - start > _PHRASE * felt and len(events) > 1:  # a new box, from where the last one ended
            events[-1]["b"] = round(max(events[-1]["b"] - _GAP, 0.0), 4)
            out.append((start, events))
            start, events = track[n - 1][0], [event(0.0, was, was, _LINEAR)]
        events.append(event(b - start, value, was, ease))
        was = value
    out.append((start, events))
    # what turns up in its new place in the dark is said in one word
    for at, them in out:
        if len(them) > 1 and them[1]["b"] <= _CUT + 1e-3:
            them[:2] = [{**them[1], "b": 0.0, "e": _JUMP}]
    return out
