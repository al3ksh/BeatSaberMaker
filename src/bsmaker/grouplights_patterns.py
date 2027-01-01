"""How the light of one group moves over its lamps.

Without this every lamp of a group flashes at once. Here a hit plays single lamps, every second one or a block,
and white cools down to a colour. Each
instrument has its own figures, a section that comes back has the same ones, and after eight bars they change.
A figure splits the lamps into classes; a hit is played by some of them.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, replace

from bsmaker.grouplights_music import HATS, KICK, MELODY, SNARE, Pulse

WHITE = 2
WHOLE, SWEEP, SWAP, TURNS, MARCH, BLOCKS, OPEN, SPARKLE = (
    "whole", "sweep", "swap", "turns", "march", "blocks", "open", "sparkle")
_CALM, _LOUD = 0.4, 0.75  # how loud the section is
_FIGURES = {  # quiet, in between, loud
    KICK: ((WHOLE,), (WHOLE, OPEN, SWAP), (SWAP, OPEN, SWEEP)),
    SNARE: ((WHOLE,), (TURNS, WHOLE), (WHOLE, TURNS, SWAP)),
    HATS: ((TURNS,), (SPARKLE, MARCH), (SPARKLE, MARCH)),
    MELODY: ((SWEEP, BLOCKS), (BLOCKS, SWEEP, MARCH), (MARCH, BLOCKS, SWEEP)),
}
CHANGE = 32  # beats after which the other figure plays
SWEEP_BEATS = 0.75  # what a sweep takes to run through a group
_BEHIND = 0.45  # brightness of the lamps the light has just left


@dataclass(frozen=True)
class Figure:
    name: str
    classes: int = 1
    blocks: bool = False  # lamps next to each other, instead of every n-th

    def filter(self, i: int) -> dict:
        kind, p, t = (1, 1, 0) if self.classes == 1 else (1, self.classes, i) if self.blocks else (2, i, self.classes)
        return {"f": kind, "p": p, "t": t, "r": 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}


ALL = Figure(WHOLE)


def _figure(name: str, lamps: int) -> Figure:
    if name in (WHOLE, SWEEP) or lamps < 2:
        return Figure(name if lamps > 2 else WHOLE)
    if name == OPEN and lamps < 4:
        name = TURNS
    if name == TURNS:
        return Figure(name, 2)
    if name == SPARKLE:
        return Figure(name, min(lamps, 8))
    if name in (SWAP, MARCH):
        return Figure(name, 4 if lamps >= 8 else 2 if name == SWAP else min(lamps, 4))
    classes = 4 if lamps >= 4 else lamps
    while -(-lamps // classes) * (classes - 1) >= lamps:  # the game gives the first blocks more, none may be empty
        classes -= 1
    if name == OPEN and classes < 4:
        return Figure(TURNS, 2)
    return Figure(name, classes, True)


def figure(voice: str, loud: float, lamps: int, seed: str, turn: int) -> Figure:
    """The figure of a group in a section; `seed` names the section and the group with its twin."""
    if voice not in _FIGURES:
        return ALL
    names = _FIGURES[voice][0 if loud < _CALM else 2 if loud >= _LOUD else 1]
    return _figure(names[(random.Random(seed).randrange(len(names)) + turn) % len(names)], lamps)


def play(one: Figure, p: Pulse, i: int) -> Pulse | None:
    """What the i-th class of the lamps makes of a hit; None if it is not its turn."""
    k, n = p.count, one.classes
    if n == 1 or not p.voice:
        return p
    if one.name == SWAP:
        return replace(p, colour=(p.colour + (i // 2 if n == 4 else i) + k) % 2, white=p.white and (i + k) % 2 == 0)
    if one.name == TURNS:
        return p if i == k % 2 else None
    if one.name == OPEN:
        return p if (i in (1, 2)) == (k % 2 == 0) else None
    if one.name == MARCH:
        if i == k % n:
            return replace(p, white=True)
        return replace(p, top=max(_BEHIND * p.top, p.rest), white=False) if n > 2 and i == (k - 1) % n else None
    if one.name == BLOCKS:
        way = [*range(n), *range(n - 2, 0, -1)]  # there and back
        return p if i == way[k % len(way)] else None
    order = random.Random(k // n).sample(range(n), n)  # sparkle: every lamp once before one comes again
    return replace(p, white=True) if i == order[k % n] or n > 4 and i == order[(k + n // 2) % n] else None


def lead(pulses: Sequence[Pulse]) -> Pulse | None:
    """The hit that decides which figure a box has."""
    return next((p for p in pulses if p.voice), None)
