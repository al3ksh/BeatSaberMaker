"""What the moves of the group light stages share, and the boxes of what stands still outside their pictures.

Times are beats of the song; `felt` is how many of them the lights count as one.
"""
from __future__ import annotations

from collections.abc import Sequence

Axis = tuple[str, int, int]  # "rotation" or "translation", group, axis

_GAP = 0.01
_CUT = 0.03
_LINEAR, _SINE = 0, 3  # eases of the game
_LOUD, _QUIET = 0.6, 0.3  # share of the stage a section gets


def standing(kind: str, axes: Sequence[Axis]) -> list[dict]:
    """The rotation or translation box groups that put these axes at zero when the song starts."""
    found: dict[int, list[dict]] = {}
    for what, g, axis in sorted(axes):
        if what != kind:
            continue
        where = {"f": 1, "p": 1, "t": 0, "r": 0, "c": 0, "n": 0, "s": 0, "l": 0, "d": 0}  # all lamps
        event = {"b": 0, "r": 0.0, "o": 0, "e": _LINEAR, "l": 0, "p": 0} if kind == "rotation" else \
            {"b": 0, "p": 0, "e": _LINEAR, "t": 0.0}
        found.setdefault(g, []).append(
            {"f": where, "w": 0, "d": 1, "s": 0.0, "t": 1, "b": 1, "a": axis, "r": 0, "i": 0, "l": [event]})
    return [{"b": 0.0, "g": g, "e": boxes} for g, boxes in sorted(found.items())]
