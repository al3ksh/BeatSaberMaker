"""Write a generated map as a Beat Saber folder (Info v2.1.0 + difficulty v3.3.0)."""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from bsmaker.formats.model import Arc, ArtWall, Bomb, Chain, LightEvent, Note, Obstacle
from bsmaker.grouplights import GroupLights
from bsmaker.looks import RGB, Palette

_RANK_NUMBERS = {"Easy": 1, "Normal": 3, "Hard": 5, "Expert": 7, "ExpertPlus": 9}
_AUTHOR = "BeatSaberMaker"
_FFMPEG_TIMEOUT_S = 300


def _png(size: int, rgb: tuple[int, int, int]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * size
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size))
            + chunk(b"IEND", b""))


def _run_ffmpeg(cmd: list[str], what: str) -> None:
    kwargs: dict = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": _FFMPEG_TIMEOUT_S,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        res = subprocess.run(cmd, **kwargs)
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"ffmpeg timed out after {_FFMPEG_TIMEOUT_S} s {what}") from e
    except FileNotFoundError as e:
        raise RuntimeError(f"ffmpeg not found on PATH; cannot {what}") from e
    if res.returncode != 0:
        lines = res.stderr.strip().splitlines()
        raise RuntimeError(f"ffmpeg failed (exit {res.returncode}): {lines[-1] if lines else ''}")


def _encode_audio(src: Path, dst: Path, *, ffmpeg_path: Path | None = None) -> None:
    exe = str(ffmpeg_path) if ffmpeg_path is not None else "ffmpeg"
    cmd = [exe, "-nostdin", "-y", "-loglevel", "error", "-i", str(src), "-vn",
           "-c:a", "libvorbis", "-q:a", "6", "-f", "ogg", str(dst)]
    _run_ffmpeg(cmd, "encoding song.egg")


def _convert_cover(src: Path, dst: Path, *, ffmpeg_path: Path | None = None) -> None:
    exe = str(ffmpeg_path) if ffmpeg_path is not None else "ffmpeg"
    cmd = [exe, "-nostdin", "-y", "-loglevel", "error", "-i", str(src),
           "-frames:v", "1", "-q:v", "2", str(dst)]
    _run_ffmpeg(cmd, "converting cover.jpg")


@dataclass(frozen=True)
class LevelData:
    rank: str
    njs: float
    njs_offset: float
    notes: Sequence[Note]
    bombs: Sequence[Bomb] = ()
    obstacles: Sequence[Obstacle] = ()
    arcs: Sequence[Arc] = ()
    chains: Sequence[Chain] = ()
    art: Sequence[ArtWall] = ()


def _in_grid(x: int, y: int) -> bool:
    return 0 <= x <= 3 and 0 <= y <= 2


def _time_ok(v: float) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v) and v >= 0


def _validate(level: LevelData) -> None:
    r = level.rank
    for i, b in enumerate(level.bombs):
        if not _time_ok(b.time_s):
            raise ValueError(f"{r}: bomb {i} has an invalid time: {b.time_s}")
        if not _in_grid(b.x, b.y):
            raise ValueError(f"{r}: bomb {i} outside the grid: ({b.x}, {b.y})")
    for i, o in enumerate(level.obstacles):
        if not _time_ok(o.time_s) or not math.isfinite(o.duration_s):
            raise ValueError(f"{r}: wall {i} has an invalid time or duration: {o}")
        if not o.duration_s > 0 or o.w <= 0:
            raise ValueError(f"{r}: wall {i} needs a positive duration and width: {o}")
        # over or beside the track, or far out as decoration
        x_ok = -1 <= o.x <= 4 or (o.x >= -9 and o.x + o.w <= -1) or (o.x >= 5 and o.x + o.w <= 13)
        aside = o.x + o.w <= -1 or o.x >= 5  # there it may hang as high as a full wall reaches
        y_ok = 0 <= o.y <= 2 or (aside and 0 <= o.y and o.y + o.h <= 5)
        if not x_ok or not y_ok or not 1 <= o.h <= 5:
            raise ValueError(f"{r}: wall {i} outside the allowed range: {o}")
    for i, q in enumerate(level.art):
        values = (q.duration_s, q.x, q.y, q.w, q.h, q.length, q.angle, *(q.color or ()))
        if not _time_ok(q.time_s) or not all(math.isfinite(v) for v in values):
            raise ValueError(f"{r}: art wall {i} has an invalid time or value: {q}")
        if not (q.duration_s > 0 and q.w > 0 and q.h > 0 and q.length > 0):
            raise ValueError(f"{r}: art wall {i} needs a positive duration and size: {q}")
        if q.appear not in ("fade", "pop") or (q.color is not None and len(q.color) != 3):
            raise ValueError(f"{r}: art wall {i} has an unknown colour or appearance: {q}")
    for i, a in enumerate(level.arcs):
        if not _time_ok(a.time_s) or not _time_ok(a.tail_time_s):
            raise ValueError(f"{r}: arc {i} has an invalid time: {a}")
        if not _in_grid(a.x, a.y) or not _in_grid(a.tx, a.ty):
            raise ValueError(f"{r}: arc {i} outside the grid: {a}")
        if not 0 <= a.d <= 8 or not 0 <= a.td <= 8:
            raise ValueError(f"{r}: arc {i} has a direction outside 0-8: {a}")
        if not all(math.isfinite(m) and 0 <= m <= 2 for m in (a.mu, a.tmu)):
            raise ValueError(f"{r}: arc {i} needs mu and tmu in [0, 2]: {a}")
    for i, c in enumerate(level.chains):
        if not _time_ok(c.time_s) or not _time_ok(c.tail_time_s):
            raise ValueError(f"{r}: chain {i} has an invalid time: {c}")
        if not _in_grid(c.x, c.y) or not _in_grid(c.tx, c.ty):
            raise ValueError(f"{r}: chain {i} outside the grid: {c}")
        if not 0 <= c.d <= 8:
            raise ValueError(f"{r}: chain {i} has a direction outside 0-8: {c}")
        if c.segments < 1 or not (math.isfinite(c.squish) and 0 < c.squish <= 1):
            raise ValueError(f"{r}: chain {i} needs segments >= 1 and squish in (0, 1]: {c}")


def _multiplier(v: float) -> float:
    """1 stays an int, so maps with untouched arcs come out byte for byte as before."""
    return 1 if v == 1 else v


def base_half_jump_beats(bpm: float, njs: float) -> float:
    """The game's half jump duration in beats before the start-beat offset is applied."""
    beat = 60.0 / bpm
    hjd = 4.0
    while njs * beat * hjd > 17.999:
        hjd /= 2.0
    return hjd


# Walls that are only something to look at come into view this long before they reach the player;
# at the distance of the notes they would pop up right beside the track.
VIEW_S = 2.2


def _view_offset(level: LevelData, bpm: float) -> float:
    """Start-beat offset of the decorative walls, never a later start than the notes have."""
    base = base_half_jump_beats(bpm, level.njs)
    return round(max(VIEW_S * bpm / 60.0 - base, level.njs_offset), 3)


def _beside_track(o: Obstacle) -> bool:
    """Two lanes or more away from the notes: decoration, not something to dodge."""
    return o.x + o.w <= -2 or o.x >= 6


def _art_json(q: ArtWall, bpm: float, offset: float) -> dict:
    def num(v: float) -> float:
        return round(float(v), 3)

    custom: dict = {"coordinates": [num(q.x), num(q.y)], "size": [num(q.w), num(q.h), num(q.length)]}
    if num(q.angle):
        custom["localRotation"] = [0, 0, num(q.angle)]
    custom["uninteractable"] = True
    custom["noteJumpStartBeatOffset"] = offset
    if q.color is not None:
        custom["color"] = [*(num(c) for c in q.color), 1]
    animation: dict = {"dissolve": [[0, 0], [1, 0.12]]}
    if q.appear == "pop":
        animation["scale"] = [[0.05, 1, 1, 0.12], [1, 1, 1, 0.3, "easeOutBack"]]
    custom["animation"] = animation
    return {"b": num(q.time_s * bpm / 60.0), "x": 0, "y": 0, "d": num(q.duration_s * bpm / 60.0),
            "w": 1, "h": 1, "customData": custom}


def _difficulty_json(level: LevelData, bpm: float, lights: Sequence[LightEvent],
                     groups: GroupLights | None = None) -> dict:
    def beat(t: float) -> float:
        return t * bpm / 60.0

    ordered = sorted(level.notes, key=lambda n: (n.beat, n.color, n.x, n.y))
    obstacles = [{"b": beat(o.time_s), "x": o.x, "y": o.y, "d": beat(o.duration_s), "w": o.w, "h": o.h}
                 for o in sorted(level.obstacles, key=lambda o: (o.time_s, o.x, o.y))]
    if level.art:  # the map needs Noodle Extensions anyway: the plain walls beside the track gain too
        offset = _view_offset(level, bpm)
        for o in obstacles:
            if _beside_track(Obstacle(0.0, 0.0, 0.0, 0.0, o["x"], o["y"], o["w"], o["h"])):
                o["customData"] = {"noteJumpStartBeatOffset": offset}
        obstacles += [_art_json(q, bpm, offset) for q in sorted(level.art, key=lambda q: (q.time_s, q.x, q.y))]
        obstacles.sort(key=lambda o: o["b"])
    return {
        "version": "3.3.0",
        "bpmEvents": [], "rotationEvents": [],
        "colorNotes": [{"b": n.beat, "x": n.x, "y": n.y, "c": n.color, "d": n.direction, "a": 0}
                       for n in ordered],
        "bombNotes": [{"b": beat(b.time_s), "x": b.x, "y": b.y}
                      for b in sorted(level.bombs, key=lambda b: (b.time_s, b.x, b.y))],
        "obstacles": obstacles,
        "sliders": [{"b": beat(a.time_s), "c": a.color, "x": a.x, "y": a.y, "d": a.d, "mu": _multiplier(a.mu),
                     "tb": beat(a.tail_time_s), "tx": a.tx, "ty": a.ty, "tc": a.td,
                     "tmu": _multiplier(a.tmu), "m": 0}
                    for a in sorted(level.arcs, key=lambda a: (a.time_s, a.color, a.x, a.y))],
        "burstSliders": [{"b": beat(c.time_s), "x": c.x, "y": c.y, "c": c.color, "d": c.d,
                          "tb": beat(c.tail_time_s), "tx": c.tx, "ty": c.ty, "sc": c.segments, "s": c.squish}
                         for c in sorted(level.chains, key=lambda c: (c.time_s, c.color, c.x, c.y))],
        "waypoints": [],
        "basicBeatmapEvents": [{"b": beat(e.time_s), "et": e.type, "i": e.value, "f": e.float_value}
                               for e in sorted(lights, key=lambda e: (e.time_s, e.type))],
        "colorBoostBeatmapEvents": groups.boost if groups else [],
        "lightColorEventBoxGroups": groups.color if groups else [],
        "lightRotationEventBoxGroups": groups.rotation if groups else [],
        "lightTranslationEventBoxGroups": groups.translation if groups else [],
        "vfxEventBoxGroups": [],
        "_fxEventsCollection": {"_il": [], "_fl": []},
        "basicEventTypesWithKeywords": {"d": []},
        # with group lights the game must not also turn the basic events into its own
        "useNormalEventsAsCompatibleEvents": groups is None,
    }


def _rgb(color: RGB) -> dict:
    return dict(zip("rgb", color))


def _apply_colors(info: dict, environment: str, colors: Palette) -> None:
    """Add the colour override to Info: a colour scheme, plus _customData for older game versions."""
    fields = (  # scheme key, _customData key, colour
        ("saberAColor", "_colorLeft", colors.left),
        ("saberBColor", "_colorRight", colors.right),
        ("environmentColor0", "_envColorLeft", colors.env_left),
        ("environmentColor1", "_envColorRight", colors.env_right),
        ("obstaclesColor", "_obstacleColor", colors.wall),
        ("environmentColor0Boost", "_envColorLeftBoost", colors.boost_left),
        ("environmentColor1Boost", "_envColorRightBoost", colors.boost_right),
    )
    info["_environmentNames"] = [environment]
    scheme = {"colorSchemeId": f"BSM-{colors.id}"}
    scheme.update({key: {**_rgb(c), "a": 1} for key, _, c in fields})
    info["_colorSchemes"] = [{"useOverride": True, "colorScheme": scheme}]
    for beatmap in info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]:
        beatmap["_beatmapColorSchemeIdx"] = 0
        beatmap["_environmentNameIdx"] = 0
        beatmap["_customData"] = {key: _rgb(c) for _, key, c in fields}


def write_map_multi(folder: Path, *, title: str, artist: str, bpm: float, levels: Sequence[LevelData],
                    lights: Sequence[LightEvent] = (), environment: str = "DefaultEnvironment",
                    audio_src: Path, overwrite: bool = False,
                    cover_src: Path | None = None,
                    ffmpeg_path: Path | None = None,
                    colors: Palette | None = None,
                    group_lights: GroupLights | None = None) -> Path:
    """Write one v3 difficulty file per level (ascending rank order in Info).

    Layer objects are placed on the beat grid from their `time_s` and `bpm`; their own
    `beat` fields are ignored. `colors` None keeps the game's own colours.
    """
    folder = Path(folder)
    if not levels:
        raise ValueError("at least one level is required")
    ranks = [lv.rank for lv in levels]
    for r in ranks:
        if r not in _RANK_NUMBERS:
            raise ValueError(f"unknown rank {r!r}")
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"duplicate ranks: {ranks}")
    if not isinstance(environment, str) or not environment:
        raise ValueError("environment must be a non-empty string")
    if cover_src is not None:
        cover_path = Path(cover_src)
        if not cover_path.is_file():
            raise ValueError(f"cover file not found: {cover_src}")
        cover_name = "cover.jpg"
    else:
        cover_path = None
        cover_name = "cover.png"
    for lv in levels:
        _validate(lv)
    for i, e in enumerate(lights):
        if not _time_ok(e.time_s) or not math.isfinite(e.float_value):
            raise ValueError(f"light event {i} has an invalid time or value: {e}")
    if folder.exists():
        if not overwrite:
            raise FileExistsError(f"{folder} already exists")
        if not folder.name.startswith("BSM - "):
            raise ValueError(f"refusing to overwrite {folder.name!r}: name must start with 'BSM - '")

    ordered = sorted(levels, key=lambda lv: _RANK_NUMBERS[lv.rank])
    info = {
        "_version": "2.1.0",
        "_songName": title,
        "_songSubName": "",
        "_songAuthorName": artist,
        "_levelAuthorName": _AUTHOR,
        "_beatsPerMinute": bpm,
        "_shuffle": 0,
        "_shufflePeriod": 0.5,
        "_previewStartTime": 12,
        "_previewDuration": 10,
        "_songFilename": "song.egg",
        "_coverImageFilename": cover_name,
        "_environmentName": environment,
        "_songTimeOffset": 0,
        "_difficultyBeatmapSets": [{
            "_beatmapCharacteristicName": "Standard",
            "_difficultyBeatmaps": [{
                "_difficulty": lv.rank,
                "_difficultyRank": _RANK_NUMBERS[lv.rank],
                "_beatmapFilename": f"{lv.rank}Standard.dat",
                "_noteJumpMovementSpeed": lv.njs,
                "_noteJumpStartBeatOffset": lv.njs_offset,
            } for lv in ordered],
        }],
    }
    if colors is not None:
        _apply_colors(info, environment, colors)
    for lv, beatmap in zip(ordered, info["_difficultyBeatmapSets"][0]["_difficultyBeatmaps"]):
        if lv.art:  # the colour keys stay beside these
            beatmap["_customData"] = {**beatmap.get("_customData", {}),
                                      "_requirements": ["Noodle Extensions"], "_suggestions": ["Chroma"]}
    diffs = {f"{lv.rank}Standard.dat": _difficulty_json(lv, bpm, lights, group_lights) for lv in ordered}

    tmp = folder.with_name(folder.name + ".tmp-writing")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        _encode_audio(Path(audio_src), tmp / "song.egg", ffmpeg_path=ffmpeg_path)
        (tmp / "Info.dat").write_text(json.dumps(info, indent=2), encoding="utf-8")
        for name, diff in diffs.items():
            (tmp / name).write_text(json.dumps(diff), encoding="utf-8")
        if cover_path is not None:
            if cover_path.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copyfile(cover_path, tmp / "cover.jpg")
            else:
                _convert_cover(cover_path, tmp / "cover.jpg", ffmpeg_path=ffmpeg_path)
        else:
            (tmp / "cover.png").write_bytes(_png(256, (40, 90, 160)))
        if folder.exists():
            shutil.rmtree(folder)
        tmp.rename(folder)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return folder


def write_map(folder: Path, *, title: str, artist: str, bpm: float, rank: str, njs: float,
              njs_offset: float, notes: Sequence[Note], audio_src: Path,
              overwrite: bool = False) -> Path:
    return write_map_multi(folder, title=title, artist=artist, bpm=bpm,
                           levels=[LevelData(rank, njs, njs_offset, notes)],
                           audio_src=audio_src, overwrite=overwrite)
