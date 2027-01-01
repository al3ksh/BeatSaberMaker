"""The look of a map: saber, light and wall colours plus the environment, picked per song."""
from __future__ import annotations

import colorsys
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bsmaker.formats.layer_tokens import SUPPORTED_ENVIRONMENTS

RGB = tuple[float, float, float]

# CIE Lab distance between the two hands. Human maps: 5th percentile 46, 25th 68, median 90.
MIN_HAND_DISTANCE = 60.0


@dataclass(frozen=True)
class Palette:
    id: str
    label: str
    left: RGB
    right: RGB
    env_left: RGB
    env_right: RGB
    boost_left: RGB
    boost_right: RGB
    wall: RGB
    weight: float


# The arrow on a note is white, so "white" notes stay a bit below 1. Black notes are lighter than bombs, so the two do not get mixed up.
# Lights and walls are never dark: a black light is no light.
PALETTES: tuple[Palette, ...] = (
    Palette("white-black", "White + dark violet",  # black notes got lost on the dark stages
            left=(0.82, 0.82, 0.84), right=(0.30, 0.10, 0.55),
            env_left=(0.85, 0.90, 1.00), env_right=(0.55, 0.30, 0.95),
            boost_left=(1.00, 1.00, 1.00), boost_right=(0.30, 0.70, 1.00),
            wall=(0.55, 0.50, 0.75), weight=25),
    Palette("violet-white", "Light violet + white",
            left=(0.67, 0.44, 0.95), right=(0.82, 0.82, 0.84),
            env_left=(0.60, 0.25, 1.00), env_right=(0.75, 0.82, 1.00),
            boost_left=(1.00, 0.45, 0.90), boost_right=(0.45, 0.75, 1.00),
            wall=(0.60, 0.35, 0.90), weight=25),
    Palette("red-white", "Red + white",
            left=(0.85, 0.08, 0.10), right=(0.85, 0.87, 0.90),
            env_left=(0.95, 0.10, 0.12), env_right=(0.70, 0.80, 0.95),
            boost_left=(1.00, 0.45, 0.10), boost_right=(1.00, 1.00, 1.00),
            wall=(0.85, 0.15, 0.20), weight=7),
    Palette("orange-blue", "Orange + blue",
            left=(0.95, 0.50, 0.04), right=(0.08, 0.38, 0.95),
            env_left=(1.00, 0.45, 0.05), env_right=(0.10, 0.45, 1.00),
            boost_left=(1.00, 0.80, 0.25), boost_right=(0.30, 0.85, 1.00),
            wall=(0.20, 0.45, 0.90), weight=7),
    Palette("violet-cyan", "Violet + cyan",
            left=(0.55, 0.12, 0.90), right=(0.08, 0.85, 0.90),
            env_left=(0.60, 0.15, 1.00), env_right=(0.10, 0.90, 0.95),
            boost_left=(1.00, 0.25, 0.75), boost_right=(0.45, 0.60, 1.00),
            wall=(0.40, 0.25, 0.95), weight=7),
    Palette("pink-ice", "Pink + ice blue",
            left=(0.95, 0.20, 0.60), right=(0.55, 0.85, 0.95),
            env_left=(1.00, 0.25, 0.65), env_right=(0.50, 0.80, 1.00),
            boost_left=(0.80, 0.35, 1.00), boost_right=(0.90, 0.95, 1.00),
            wall=(0.90, 0.40, 0.70), weight=7),
    Palette("yellow-violet", "Yellow + violet",
            left=(0.92, 0.82, 0.08), right=(0.45, 0.10, 0.80),
            env_left=(1.00, 0.85, 0.15), env_right=(0.55, 0.15, 0.95),
            boost_left=(1.00, 0.55, 0.10), boost_right=(0.90, 0.30, 0.90),
            wall=(0.55, 0.20, 0.85), weight=6),
    Palette("teal-black", "Teal + black",
            left=(0.05, 0.76, 0.66), right=(0.09, 0.11, 0.12),
            env_left=(0.05, 0.85, 0.70), env_right=(0.75, 0.85, 0.90),
            boost_left=(0.30, 1.00, 0.55), boost_right=(0.20, 0.60, 1.00),
            wall=(0.10, 0.65, 0.60), weight=6),
    Palette("crimson-azure", "Crimson + azure",
            left=(0.90, 0.05, 0.28), right=(0.05, 0.62, 0.95),
            env_left=(0.95, 0.08, 0.30), env_right=(0.08, 0.60, 1.00),
            boost_left=(1.00, 0.35, 0.60), boost_right=(0.35, 0.90, 1.00),
            wall=(0.85, 0.10, 0.35), weight=5),
    Palette("lime-magenta", "Lime + magenta",
            left=(0.55, 0.90, 0.08), right=(0.80, 0.06, 0.75),
            env_left=(0.55, 0.95, 0.15), env_right=(0.90, 0.10, 0.85),
            boost_left=(0.15, 0.95, 0.60), boost_right=(0.60, 0.25, 1.00),
            wall=(0.75, 0.15, 0.70), weight=5),
)
_BY_ID = {p.id: p for p in PALETTES}
_CUSTOM = re.compile(r"custom-([0-9a-f]{6})-([0-9a-f]{6})")

# Roughly how often human maps use each environment, with the default one less dominant.
ENVIRONMENT_WEIGHTS = {
    "DefaultEnvironment": 20, "BigMirrorEnvironment": 16, "NiceEnvironment": 10,
    "PanicEnvironment": 9, "BTSEnvironment": 8, "OriginsEnvironment": 8,
    "TriangleEnvironment": 8, "DragonsEnvironment": 7, "KaleidoscopeEnvironment": 7,
    "TimbalandEnvironment": 7,
    "FitBeatEnvironment": 7, "BillieEnvironment": 4, "GreenDayEnvironment": 3, "KDAEnvironment": 3,
    "InterscopeEnvironment": 2, "MonstercatEnvironment": 2, "SkrillexEnvironment": 2,
    "RocketEnvironment": 2, "LinkinParkEnvironment": 2, "HalloweenEnvironment": 1,
    "GagaEnvironment": 1, "CrabRaveEnvironment": 1,
    # mostly from music packs, which not everyone has
    "WeaveEnvironment": 2, "PyroEnvironment": 2, "TheWeekndEnvironment": 2, "TheSecondEnvironment": 2,
    "RockMixtapeEnvironment": 2, "LizzoEnvironment": 1, "Panic2Environment": 1, "Dragons2Environment": 1,
    "ColliderEnvironment": 1, "EDMEnvironment": 1, "TheRollingStonesEnvironment": 1,
    "LatticeEnvironment": 1, "DaftPunkEnvironment": 1, "QueenEnvironment": 1, "LinkinPark2Environment": 1,
    "BritneyEnvironment": 1, "Monstercat2Environment": 1, "MetallicaEnvironment": 1,
    "GridEnvironment": 1, "PrismEnvironment": 1,
    # only when asked for: few or no human maps to learn from, or (Glass Desert) made for 360 degree maps
    "HipHopEnvironment": 0, "ColdplayEnvironment": 0, "ProdigyEnvironment": 0,
    "RockMixtape2Environment": 0, "HipHopMixtape2Environment": 0, "Halloween2026Environment": 0,
    "GreenDayGrenadeEnvironment": 0, "GlassDesertEnvironment": 0, "Halloween2Environment": 0,
}
# newer than Beat Saber 1.37: 'auto' takes them only when the game is known to have them
_NEW_IN_GAME = {"BritneyEnvironment", "Monstercat2Environment", "MetallicaEnvironment", "GridEnvironment",
                "PrismEnvironment"}


def _lab(rgb: RGB) -> tuple[float, float, float]:
    """CIE Lab (D65) of an sRGB colour."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    xyz = ((0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
           0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
           (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883)
    fx, fy, fz = (v ** (1 / 3) if v > (6 / 29) ** 3 else v / (3 * (6 / 29) ** 2) + 4 / 29 for v in xyz)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def color_distance(a: RGB, b: RGB) -> float:
    """Perceived difference of two sRGB colours (CIE76)."""
    return sum((p - q) ** 2 for p, q in zip(_lab(a), _lab(b))) ** 0.5


def song_key(audio_path: Path) -> str:
    """Hash of the audio file, so a song always looks the same."""
    digest = hashlib.sha256()
    with Path(audio_path).open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _pick(key: str, stream: str, items: Sequence, weights: Sequence[float]):
    # not hash() or random: the pick must not change between runs or Python versions
    raw = hashlib.sha256(f"{stream}:{key}".encode()).digest()[:8]
    point = int.from_bytes(raw, "big") / 2**64 * sum(weights)
    for item, weight in zip(items, weights):
        point -= weight
        if point < 0:
            return item
    return items[-1]


def _playable(rgb: RGB) -> RGB:
    """A note must not hide its white arrow, nor look like a bomb."""
    top = max(rgb)
    if top < 0.12:
        return 0.10, 0.10, 0.12
    if min(rgb) > 0.84:
        return 0.82, 0.82, 0.84
    return rgb


def custom_palette(name: str) -> Palette:
    """The palette of 'custom-rrggbb-rrggbb' (left and right hand): lights and walls take after the notes."""
    left, right = (_playable(tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)))
                   for h in _CUSTOM.fullmatch(name).groups())

    def light(rgb: RGB, turn: float) -> tuple[RGB, RGB]:
        hue, sat, val = colorsys.rgb_to_hsv(*rgb)
        if sat * val < 0.15:  # white, grey or black: a pale light, as a dark one would be none
            return ((0.80, 0.88, 1.00), (1.00, 1.00, 1.00))
        return (colorsys.hsv_to_rgb(hue, max(sat, 0.75), 1.0),
                colorsys.hsv_to_rgb((hue + turn) % 1.0, max(min(sat, 0.8), 0.6), 1.0))

    (env_left, boost_left), (env_right, boost_right) = light(left, 0.09), light(right, -0.09)
    if env_left == env_right:  # two hands without a colour
        model = _BY_ID["white-black"]
        env_left, env_right, boost_left, boost_right = (
            model.env_left, model.env_right, model.boost_left, model.boost_right)
    strong = max((env_left, env_right), key=lambda c: max(c) - min(c))
    return Palette(name, "Custom", left, right, env_left, env_right, boost_left, boost_right,
                   wall=tuple(0.9 * c for c in strong), weight=0)


def parse_colors(name: str) -> str:
    """Canonical colour choice: 'auto', 'default', a palette id or 'custom-rrggbb-rrggbb'."""
    key = name.strip().lower()
    if key in ("auto", "default") or key in _BY_ID or _CUSTOM.fullmatch(key):
        return key
    raise ValueError(f"unknown colors {name!r}; expected one of "
                     f"{', '.join(('auto', 'default', *_BY_ID, 'custom-rrggbb-rrggbb'))}")


def resolve_look(
    song_key: str, environment: str, colors: str, in_game: Sequence[str] | None = None,
) -> tuple[str, Palette | None]:
    """Turn the requested environment and colours into the ones to write.

    in_game: the environments the player's game has, for 'auto'; None when that is not known.
    Colours None means no override: the game's own colours.
    """
    if environment == "auto":
        # first out of all of them, so a song looks the same in every game that has its environment
        environment = _pick(song_key, "environment", tuple(ENVIRONMENT_WEIGHTS),
                            tuple(ENVIRONMENT_WEIGHTS.values()))
        if in_game is None:
            in_game = [e for e in ENVIRONMENT_WEIGHTS if e not in _NEW_IN_GAME]
        if environment not in in_game:
            left = {e: w for e, w in ENVIRONMENT_WEIGHTS.items() if w and e in in_game}
            environment = (_pick(song_key, "environment", tuple(left), tuple(left.values()))
                           if left else "DefaultEnvironment")
    elif environment not in SUPPORTED_ENVIRONMENTS:
        raise ValueError(f"unsupported environment {environment!r}; expected one of "
                         f"{', '.join(('auto', *SUPPORTED_ENVIRONMENTS))}")
    colors = parse_colors(colors)
    if colors == "auto":
        return environment, _pick(song_key, "colors", PALETTES, [p.weight for p in PALETTES])
    if colors.startswith("custom-"):
        return environment, custom_palette(colors)
    return environment, _BY_ID.get(colors)
