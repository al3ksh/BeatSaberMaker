"""Whole pictures of the stages, our own: put together by rule (fans, steps, waves, rings, arches) from the parts each
stage has, and chosen by eye. A picture says what is lit, how every lamp stands and where it goes next. One module of data for each stage, read only when a map is made on it.

DATA["lamps"]: group -> how many pieces it moves. DATA["rest"]: (kind, group, axis, one value or one for each lamp).
DATA["solid"]: the groups with things that are seen in the dark too, so they always stand as in the picture.
DATA["brisk"], if any: groups that go from frame to frame twice as fast in a loud picture.
DATA["crosses"], if any: (picture, another one, the groups that would go through the track on the way between them).
DATA["pictures"]: (mood 0 quiet to 2 loud, lit groups, group -> the only lamps of it that shine, group -> its part in
the colours: 1 the second colour, 2 white; frames of what does not stand as in rest; (group, axis, degrees
a beat); (group, axis, degrees) of what leans over and comes back while the rest stands; the groups that fill most of the view; (group, low x, y, z, high x, y, z) of the
space in metres that its things fill; percent of the view that shines; a bit for each of the 48 x 27 fields of the view that does). Every picture and every way
from one frame to the next was checked against the track.
"""
import pkgutil
from importlib import import_module

_NAMES = {info.name for info in pkgutil.iter_modules(__path__)}


def has_pictures(environment: str) -> bool:
    return _name(environment) in _NAMES


def pictures(environment: str) -> dict:
    return import_module(f"{__name__}.{_name(environment)}").DATA


def _name(environment: str) -> str:
    return environment.removesuffix("Environment").lower()
