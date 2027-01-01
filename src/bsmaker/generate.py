"""Audio file in, playable Beat Saber map folder out."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from bsmaker.audio.bar_similarity import BarRepeats, bar_repeats
from bsmaker.audio.beats import Grid, align_grid, audible_span, detect_grid, gate_audible, onset_envelope, silent_pauses, snap_times, to_beats
from bsmaker.audio.decode import SAMPLE_RATE, decode_mono
from bsmaker.audio.follow import Warp, follow_beat, settle
from bsmaker.audio.mel import log_mel
from bsmaker.basic_shows import build_basic_show
from bsmaker.dodges import add_dodges
from bsmaker.ending import find_ending, finish
from bsmaker.errors import GenerateCancelled
from bsmaker.flow_rules import FlowReport, apply_flow, final_flow_ok
from bsmaker.formats.events import to_events
from bsmaker.formats.layer_tokens import SUPPORTED_ENVIRONMENTS
from bsmaker.formats.model import Arc, ArtWall, Bomb, Chain, Layers, Note, Obstacle
from bsmaker.formats.writer import LevelData, base_half_jump_beats, write_map_multi
from bsmaker.grouplights import build_group_lights, retime
from bsmaker.layers_generate import LayerModels, generate_decor, generate_lights, lights_report
from bsmaker.looks import parse_colors, resolve_look, song_key
from bsmaker.models.ornaments.sample import OrnamentReport, sample_ornaments, soften_arcs
from bsmaker.models.pattern.sample import LoadedPattern, SampleReport, sample_notes
from bsmaker.models.timing.decode import LoadedTiming, TimingCurve, predict_events
from bsmaker.motifs import add_motifs
from bsmaker.phrase import plan_rhythm
from bsmaker.playability.checker import Report, check, exact_events
from bsmaker.playability.config import PlayabilityConfig
from bsmaker.playability.layers import (NoteIndex, bomb_mask_ok, bomb_on_arc, chain_ok, check_layers,
                                        ornament_points, wall_ok, wall_on_ornament)
from bsmaker.shows import Show, add_shows
from bsmaker.wallart import add_outer_walls, add_wall_art

MIN_AUDIO_S = 30.0
MIN_EVENTS = 20
SILENCE_PEAK = 1e-3
DENSITY_TOLERANCE = 0.10
MAX_DENSITY_ROUNDS = 3
_RANKS = ("Easy", "Normal", "Hard", "Expert", "ExpertPlus")
_RANK_BY_KEY = {r.lower(): r for r in _RANKS}
_RANK_ORDER = {r: i for i, r in enumerate(_RANKS)}
_ENV_BY_SHORT = {e.removesuffix("Environment").lower(): e for e in SUPPORTED_ENVIRONMENTS}
# How fast notes fly goes with the difficulty, much less with how many there are: medians of
# 37 788 well rated human difficulties as (notes a second, speed, seconds from spawn to hit), and
# how both follow the density inside one difficulty. The tempo of the song hardly matters.
RANK_PACE = {
    "Easy": (1.56, 11.0, 1.12), "Normal": (2.28, 12.0, 0.98), "Hard": (3.19, 14.0, 0.83),
    "Expert": (4.16, 16.0, 0.69), "ExpertPlus": (5.23, 18.0, 0.59),
}
NJS_BY_DENSITY, REACTION_BY_DENSITY = 0.25, -0.35
MIN_HALF_JUMP_BEATS = 0.25  # the game's own lower limit


class GenerateError(Exception):
    """The song cannot be turned into a map (too short, no usable events, ...)."""


ProgressCallback = Callable[[str, int], None]
CancelCheck = Callable[[], bool]


def _check_cancel(is_cancelled: CancelCheck | None) -> None:
    if is_cancelled is not None and is_cancelled():
        raise GenerateCancelled("cancelled")


class _ProgressTracker:
    def __init__(self, callback: ProgressCallback | None) -> None:
        self._callback = callback
        self._last_pct = 0

    def emit(self, stage: str, pct: int) -> None:
        clamped = max(self._last_pct, min(100, int(pct)))
        self._last_pct = clamped
        if self._callback is not None:
            self._callback(stage, clamped)


@dataclass(frozen=True)
class LevelResult:
    rank: str
    target_nps: float
    n_notes: int
    nps: float
    n_skipped: int
    density_rounds: int
    n_arcs: int = 0
    n_chains: int = 0
    ornament_report: OrnamentReport | None = None
    n_walls: int = 0
    n_bombs: int = 0
    flow_report: FlowReport | None = None


@dataclass(frozen=True)
class GenerateResult:
    folder: Path
    n_notes: int
    nps: float
    bpm: float
    grid_steady: bool
    rank: str
    n_skipped: int
    density_rounds: int
    warnings: tuple[str, ...]
    levels: tuple[LevelResult, ...] = ()
    n_walls: int = 0
    n_bombs: int = 0
    n_lights: int = 0
    environment: str = "DefaultEnvironment"
    decor_report: dict | None = None
    lights_report: dict | None = None
    colors: str = "default"


@dataclass
class _BuiltLevel:
    rank: str
    target_nps: float
    notes: list[Note]
    measured_nps: float
    grid: Grid
    report: SampleReport
    rounds: int
    early_stop: str
    njs: float
    njs_offset: float
    arcs: list[Arc]
    chains: list[Chain]
    ornament_report: OrnamentReport
    obstacles: list[Obstacle] = field(default_factory=list)
    bombs: list[Bomb] = field(default_factory=list)
    decor_report: dict = field(default_factory=dict)
    flow_report: FlowReport | None = None
    dodges: Sequence[Show] = ()
    art: list[ArtWall] = field(default_factory=list)


def _merge_decor_reports(reps: list[dict]) -> dict:
    """Sum per-level decor reports (counts add up, flags are OR-ed)."""
    if len(reps) == 1:
        return reps[0]
    out: dict = {}
    for rep in reps:
        for k, v in rep.items():
            out[k] = (out.get(k, False) or v) if isinstance(v, bool) else out.get(k, 0) + v
    return out


def parse_levels(levels: Sequence[str] | str) -> tuple[str, ...]:
    """Validate and canonicalise difficulty names into ascending rank order."""
    raw = levels.split(",") if isinstance(levels, str) else list(levels)
    if not raw:
        raise ValueError("at least one difficulty level is required")
    seen: set[str] = set()
    parsed: list[str] = []
    for item in raw:
        key = item.strip().lower()
        if not key:
            raise ValueError("empty difficulty name in levels")
        rank = _RANK_BY_KEY.get(key)
        if rank is None:
            raise ValueError(
                f"unknown level {item.strip()!r}; expected one of easy, normal, hard, expert, expertplus"
            )
        if rank in seen:
            raise ValueError(f"duplicate level: {rank}")
        seen.add(rank)
        parsed.append(rank)
    return tuple(sorted(parsed, key=lambda r: _RANK_ORDER[r]))


def parse_environment(name: str) -> str:
    """Resolve a case-insensitive short environment name (without 'Environment') to Info name.

    'auto' stays 'auto'.
    """
    if name.strip().lower() == "auto":
        return "auto"
    env = _ENV_BY_SHORT.get(name.strip().lower())
    if env is None:
        short_names = ", ".join(e.removesuffix("Environment") for e in SUPPORTED_ENVIRONMENTS)
        raise ValueError(f"unknown environment {name!r}; expected one of auto, {short_names}")
    return env


_AUTO_OUTER = 2  # walls out beside the track are in nobody's way, so a dense map has as many of them


def auto_ornaments_level(nps: float) -> int:
    """Auto ornament/decor level: 2 below 5.3 nps, 1 for 5.3-8 nps, 0 above."""
    if nps < 5.3:
        return 2
    if nps <= 8.0:
        return 1
    return 0


def safe_title(text: str) -> str:
    """A title usable in a Windows folder name."""
    t = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    t = t[:80].rstrip(". ")
    return t or "untitled"


STATS_KEYS = ("coverage_median", "mel_mean", "mel_std", "nps_bins",
              "double_share_by_bin")


def require_stats(stats: dict, keys: Sequence[str] = STATS_KEYS) -> None:
    """Raise GenerateError naming the dataset-stats keys a checkpoint is missing."""
    missing = [k for k in keys if k not in (stats or {})]
    if missing:
        raise GenerateError(f"checkpoint has no dataset stats ({', '.join(missing)}); "
                            "retrain or use a newer checkpoint")


# Our maps aim above the median of human ones, which those who pick a difficulty find slow.
_RANK_LIFT = {"Easy": 1.1, "Normal": 1.1, "Hard": 1.1, "Expert": 1.14, "ExpertPlus": 1.25}
_SONG_RANGE = (0.92, 1.15)  # so that even a calm song gets no fewer notes than the human median


def rank_nps(stats: dict) -> dict[str, float]:
    """Notes a second to aim at for each difficulty in a song of middling energy."""
    return {rank: float(nps) * _RANK_LIFT.get(rank, 1.0)
            for rank, nps in stats.get("rank_median_nps", {}).items()}


def song_density(mel: np.ndarray) -> float:
    """How many more or fewer notes than usual people put into a song like this one.

    Fitted to 1000 well rated songs: full, unbroken sound and many hits make maps denser, the
    tempo does not. Only differences inside the song count, so the volume of the file does not.
    """
    mel = mel.astype(np.float32)
    loud = mel.mean(axis=1)
    heard = loud > np.percentile(loud, 95) - 4.0  # without silence, breaks and fades
    if heard.sum() < 2:
        return 1.0
    hits = np.maximum(np.diff(mel, axis=0), 0.0).mean(axis=1)[heard[1:]]
    full = float(mel[heard].mean() - np.percentile(mel[heard].max(axis=1), 95))
    return float(np.clip(np.exp(0.152 * full + 2.138 * float(hits.mean()) + 0.561), *_SONG_RANGE))


def pick_rank(nps: float, stats: dict) -> str:
    medians = rank_nps(stats)
    known = [r for r in _RANKS if r in medians]
    if not known:
        return "Expert"
    return min(known, key=lambda r: abs(float(medians[r]) - nps))


def pick_njs(rank: str, nps: float) -> float:
    """Note jump speed for this difficulty, a little higher in a denser map."""
    usual, njs, _ = RANK_PACE[rank]
    return float(round(njs * (nps / usual) ** NJS_BY_DENSITY))


def reaction_time(rank: str, nps: float) -> float:
    """Seconds from a note's spawn to its hit for this difficulty, a little less in a denser map."""
    usual, _, seconds = RANK_PACE[rank]
    return seconds * (nps / usual) ** REACTION_BY_DENSITY


def reaction_offset(seconds: float, njs: float, bpm: float) -> float:
    """Start-beat offset that gives this reaction time.

    An offset in beats means a different time at every BPM, and the detected BPM is often half
    the real one, so the offset is solved from a reaction time in seconds instead.
    """
    base = base_half_jump_beats(bpm, njs)
    return round(max(seconds / (60.0 / bpm), MIN_HALF_JUMP_BEATS) - base, 3)


def _measured_nps(notes: Sequence[Note]) -> float:
    if len(notes) < 2:
        return 0.0
    span = notes[-1].time_s - notes[0].time_s
    return len(notes) / span if span > 0 else 0.0


def check_exact(notes: Sequence[Note], cfg: PlayabilityConfig) -> Report:
    """Playability check on the exact note times: group identical times, no frame rounding."""
    return check(exact_events(notes), cfg)


def _generate_level_notes(
    mel: np.ndarray,
    base_grid: Grid,
    target_nps: float,
    styles: Sequence[str],
    seed: int,
    timing: LoadedTiming,
    pattern: LoadedPattern,
    mask_cfg: PlayabilityConfig,
    device: str,
    *,
    repeats: BarRepeats | None = None,
    audible: tuple[float, float] | None = None,
    pauses: Sequence[tuple[float, float]] = (),
    duration_s: float = 0.0,
    is_cancelled: CancelCheck | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[Note], Grid, SampleReport, int, str, float]:
    count_scale = 1.0
    best = None  # (relative error, notes, planned, report, aligned grid)
    rounds = 0
    early_stop = ""
    for rnd in range(1, MAX_DENSITY_ROUNDS + 1):
        _check_cancel(is_cancelled)
        rounds = rnd
        curve_out: list[TimingCurve] = []
        events = predict_events(
            timing, mel, target_nps, styles, device, count_scale,
            bar_s=4 * 60.0 / base_grid.bpm if base_grid.steady and base_grid.bpm > 0 else None,
            curve_out=curve_out,
        )
        _check_cancel(is_cancelled)
        if len(events) < MIN_EVENTS:
            if best is None:
                raise GenerateError(f"only {len(events)} events found; the audio looks silent "
                                    "or has no usable rhythm")
            early_stop = f"density search stopped early: only {len(events)} events in round {rnd}"
            break
        round_grid = align_grid(base_grid, events)
        planned = snap_times(events, round_grid)
        planned, hand_rhythm = plan_rhythm(planned, curve_out[-1] if curve_out else None, repeats, round_grid)
        if audible is not None:  # no notes in silence, nor on the last frame (also after bar replays)
            planned = gate_audible(planned, audible, duration_s, pauses)
            if len(planned) < MIN_EVENTS:
                raise GenerateError("too few events inside the audible part of the audio")
        notes, report = sample_notes(
            pattern, planned, mel, target_nps, styles, seed, mask_cfg, device,
            hand_rhythm=hand_rhythm, is_cancelled=is_cancelled, on_progress=on_progress,
        )
        measured = _measured_nps(notes)
        err = abs(measured / target_nps - 1.0) if measured > 0 else float("inf")
        if best is None or err < best[0]:
            best = (err, notes, planned, report, round_grid)
        if err <= DENSITY_TOLERANCE:
            break
        count_scale *= target_nps / measured if measured > 0 else 2.0
    _, notes, _, report, grid = best  # the grid aligned in the kept round
    if len(notes) < 2:
        raise GenerateError("no notes could be placed")

    notes = [replace(n, beat=float(to_beats(n.time_s, grid.bpm))) for n in notes]
    final_events, dropped = to_events(notes)
    if dropped or check(final_events, mask_cfg).hard:
        raise RuntimeError("generated map breaks a hard playability rule on frame times (bug)")
    if check_exact(notes, mask_cfg).hard:
        raise RuntimeError("generated map breaks a hard playability rule on exact times (bug)")
    return notes, grid, report, rounds, early_stop, _measured_nps(notes)


def _constant_tempo(
    audio: np.ndarray, nps: float, styles: Sequence[str], timing: LoadedTiming, device: str,
    is_cancelled: CancelCheck | None = None,
) -> tuple[Warp, np.ndarray, Grid] | None:
    """For a song without a steady beat: its beat map, the audio at constant tempo and that grid."""
    warp = follow_beat(audio)
    if warp is None:
        return None
    _check_cancel(is_cancelled)
    flat = warp.flatten(audio)
    grid = detect_grid(flat)
    if not grid.steady:
        return None
    _check_cancel(is_cancelled)
    # The model's events sit closer to the real hits than the tracked beats do.
    events = predict_events(timing, log_mel(flat), nps, styles, device, bar_s=4 * 60.0 / grid.bpm)
    _check_cancel(is_cancelled)
    settled = settle(warp, events, grid)
    if settled is not warp:
        better = settled.flatten(audio)
        better_grid = detect_grid(better)
        if better_grid.steady:
            return settled, better, better_grid
    return warp, flat, grid


def _to_song_time(lv: _BuiltLevel, warp: Warp, bpm: float) -> None:
    """Move a level made for the constant-tempo audio back onto the song."""
    at = lambda t: float(warp.to_song(t))  # noqa: E731
    beat = lambda t: float(to_beats(at(t), bpm))  # noqa: E731
    lv.notes = [replace(n, time_s=at(n.time_s), beat=beat(n.time_s)) for n in lv.notes]
    lv.bombs = [replace(b, time_s=at(b.time_s), beat=beat(b.time_s)) for b in lv.bombs]
    lv.obstacles = [
        replace(o, time_s=at(o.time_s), beat=beat(o.time_s),
                duration_s=at(o.time_s + o.duration_s) - at(o.time_s),
                duration_beats=beat(o.time_s + o.duration_s) - beat(o.time_s))
        for o in lv.obstacles
    ]
    lv.art = [
        replace(q, time_s=at(q.time_s), beat=beat(q.time_s),
                duration_s=at(q.time_s + q.duration_s) - at(q.time_s),
                duration_beats=beat(q.time_s + q.duration_s) - beat(q.time_s))
        for q in lv.art
    ]
    lv.arcs, lv.chains = ([
        replace(a, time_s=at(a.time_s), beat=beat(a.time_s),
                tail_time_s=at(a.tail_time_s), tail_beat=beat(a.tail_time_s))
        for a in slides
    ] for slides in (lv.arcs, lv.chains))
    # a tempo change can move objects nearer to each other: a chain to the next note, a bomb to
    # an arc or a swing, a wall to a note or an ornament
    idx = NoteIndex(lv.notes)
    lv.chains = [c for c in lv.chains if chain_ok(c, idx)]
    lv.bombs = [b for b in lv.bombs if not bomb_on_arc(b, lv.arcs)
                and bomb_mask_ok(1 << (b.y * 4 + b.x), idx, b.time_s)]
    points = ornament_points(lv.bombs, lv.arcs, lv.chains)
    kept = [o for o in lv.obstacles if wall_ok(o, idx) and not wall_on_ornament(o, points)]
    # a dodge phrase that lost a wall goes as a whole: the sides would no longer alternate
    for s in lv.dodges:
        t0, t1 = at(s.start_s) - 1e-6, at(s.end_s) + 1e-6
        if sum(t0 <= o.time_s <= t1 for o in kept) < sum(t0 <= o.time_s <= t1 for o in lv.obstacles):
            kept = [o for o in kept if not t0 <= o.time_s <= t1]
    lv.obstacles = kept
    lv.measured_nps = _measured_nps(lv.notes)


def generate_map(
    audio_path: Path,
    *,
    nps: float | None = None,
    styles: Sequence[str],
    seed: int,
    out_dir: Path,
    timing: LoadedTiming,
    pattern: LoadedPattern,
    mask_cfg: PlayabilityConfig,
    stats: dict,
    device: str,
    overwrite: bool = False,
    unique_folder: bool = False,
    title: str | None = None,
    artist: str = "Unknown",
    cover_src: Path | None = None,
    extra_warnings: Sequence[str] = (),
    levels: Sequence[str] | None = None,
    ornaments: int | None = 0,
    lights: int = 0,
    flow: int = 0,
    environment: str = "DefaultEnvironment",
    colors: str = "default",
    layer_models: LayerModels | None = None,
    layer_stats: dict | None = None,
    lights_rules: bool = False,
    wall_art: bool = False,
    in_game: Sequence[str] | None = None,
    ffmpeg_path: Path | None = None,
    progress: ProgressCallback | None = None,
    is_cancelled: CancelCheck | None = None,
) -> GenerateResult:
    if (nps is None) == (levels is None):
        raise ValueError("pass either nps or levels, not both or neither")
    if nps is not None and not 0 < nps < float("inf"):
        raise ValueError(f"nps must be positive, got {nps}")
    if ornaments is not None and ornaments not in (0, 1, 2, 3):
        raise ValueError(f"ornaments must be 0-3 or None, got {ornaments}")
    if lights not in (0, 1, 2, 3):
        raise ValueError(f"lights must be 0-3, got {lights}")
    if flow not in (0, 1, 2, 3):
        raise ValueError(f"flow must be 0-3, got {flow}")
    if environment != "auto" and environment not in SUPPORTED_ENVIRONMENTS:
        raise ValueError(
            f"unsupported environment {environment!r}; expected one of auto, {', '.join(SUPPORTED_ENVIRONMENTS)}"
        )
    colors = parse_colors(colors)

    if levels is not None:
        ranks = parse_levels(levels)
        medians = rank_nps(stats)
        missing_ranks = [r for r in ranks if r not in medians]
        if missing_ranks:
            raise GenerateError(f"checkpoint stats missing median nps for rank(s): {', '.join(missing_ranks)}")
        targets = [(r, medians[r]) for r in ranks]
        if len({t for _, t in targets}) != len(targets):
            raise GenerateError("selected levels map to identical median nps")
    else:
        assert nps is not None
        targets = [(pick_rank(nps, stats), float(nps))]

    tracker = _ProgressTracker(progress)
    _check_cancel(is_cancelled)
    tracker.emit("analyzing", 0)

    audio_path = Path(audio_path)
    audio = decode_mono(audio_path, ffmpeg_path=ffmpeg_path)
    _check_cancel(is_cancelled)
    tracker.emit("analyzing", 5)

    duration_s = len(audio) / SAMPLE_RATE
    if duration_s < MIN_AUDIO_S:
        raise GenerateError(f"audio is shorter than {MIN_AUDIO_S:g} s")
    if float(np.abs(audio).max()) < SILENCE_PEAK:
        raise GenerateError("audio is silent")
    key = song_key(audio_path) if "auto" in (environment, colors) else ""
    environment, palette = resolve_look(key, environment, colors, in_game)
    base_grid: Grid = detect_grid(audio)
    warp = None
    if not base_grid.steady:
        _check_cancel(is_cancelled)
        moving = _constant_tempo(audio, max(t for _, t in targets), styles, timing, device, is_cancelled)
        if moving is not None:  # from here on, times are on the constant-tempo clock
            warp, audio, base_grid = moving
            duration_s = len(audio) / SAMPLE_RATE
    mel = log_mel(audio)
    if levels is not None:  # a density asked for by hand stays as it is
        energy = song_density(mel)
        targets = [(rank, round(target * energy, 2)) for rank, target in targets]
    _check_cancel(is_cancelled)
    tracker.emit("analyzing", 10)

    audible = audible_span(audio)
    pauses = silent_pauses(audio)
    repeats = (bar_repeats(audio, base_grid.bpm, offset_s=base_grid.offset_s)
               if base_grid.steady and base_grid.bpm > 0 else None)
    onset_env, onset_hop_s = onset_envelope(audio) if flow > 0 else (np.zeros(0, np.float32), 0.0)
    _check_cancel(is_cancelled)
    tracker.emit("analyzing", 15)

    ending = find_ending(mel, base_grid.bpm, base_grid.offset_s) if base_grid.steady else None
    models = layer_models or LayerModels()
    built: list[_BuiltLevel] = []
    n_targets = len(targets)
    for idx, (rank, target_nps) in enumerate(targets):
        _check_cancel(is_cancelled)
        band_start = 15 + int(round(60 * idx / n_targets))
        band_end = 15 + int(round(60 * (idx + 1) / n_targets))
        tracker.emit("notes", band_start)

        def _on_note_progress(done: int, total: int, *, _s=band_start, _e=band_end) -> None:
            if total > 0:
                tracker.emit("notes", _s + int(round((_e - _s) * done / total)))

        notes, grid, report, rounds, early_stop, measured = _generate_level_notes(
            mel, base_grid, target_nps, styles, seed, timing, pattern, mask_cfg, device,
            repeats=repeats, audible=audible, pauses=pauses, duration_s=duration_s,
            is_cancelled=is_cancelled, on_progress=_on_note_progress,
        )
        if flow > 0:
            pre_flow = notes
            notes, flow_report = apply_flow(
                notes, bpm=grid.bpm, onset_env=onset_env, onset_hop_s=onset_hop_s,
                level=flow, seed=seed, mask_cfg=mask_cfg, repeats=repeats,
            )
            # Without the added stack dots the map must pass the mask profile like any base map;
            # with them (as slider tails) it must add no hard violation.
            if not final_flow_ok(pre_flow, notes, mask_cfg):
                raise RuntimeError("flow layer broke a hard playability rule (bug)")
            measured = _measured_nps(notes)
        else:
            flow_report = FlowReport(level=0)
        if grid.steady:
            ended = finish(notes, ending, grid.bpm, grid.offset_s, mask_cfg)
            if len(check_exact(ended, mask_cfg).hard) <= len(check_exact(notes, mask_cfg).hard):
                notes = ended
                measured = _measured_nps(notes)
        tracker.emit("notes", band_end)

        njs = pick_njs(rank, target_nps)
        njs_offset = reaction_offset(reaction_time(rank, target_nps), njs, grid.bpm)
        orn_level = auto_ornaments_level(target_nps) if ornaments is None else ornaments
        _check_cancel(is_cancelled)
        if orn_level > 0 and models.ornaments is not None and layer_stats is not None:
            arcs, chains, orn_rep = sample_ornaments(
                models.ornaments, notes, mel, target_nps, orn_level,
                layer_stats, grid.bpm, seed, device, is_cancelled=is_cancelled,
            )
        else:
            arcs, chains, orn_rep = [], [], OrnamentReport(0, 0, 0, 0, 0, 0)
        built.append(_BuiltLevel(
            rank=rank, target_nps=target_nps, notes=notes, measured_nps=measured,
            grid=grid, report=report, rounds=rounds, early_stop=early_stop,
            njs=njs, njs_offset=njs_offset, arcs=arcs, chains=chains,
            ornament_report=orn_rep, flow_report=flow_report,
        ))

    _check_cancel(is_cancelled)
    tracker.emit("layers", 80)

    densest = max(built, key=lambda lv: (lv.measured_nps, _RANK_ORDER[lv.rank]))
    for i, lv in enumerate(built):
        _check_cancel(is_cancelled)
        # dense maps get no arcs on their own, but human ones still have some walls
        decor_level = max(auto_ornaments_level(lv.target_nps), 1) if ornaments is None else ornaments
        lv.obstacles, lv.bombs, lv.decor_report = generate_decor(
            models, mel, lv.notes, lv.target_nps, base_grid.bpm, duration_s,
            decor_level, layer_stats, seed, device, arcs=lv.arcs, chains=lv.chains,
            is_cancelled=is_cancelled,
        )
        dodged = add_dodges(
            lv.notes, mel, base_grid.bpm, lv.grid.offset_s, duration_s, decor_level, seed,
            reaction_time(lv.rank, lv.target_nps), lv.target_nps, arcs=lv.arcs, chains=lv.chains,
            obstacles=lv.obstacles, bombs=lv.bombs,
        )
        lv.obstacles, lv.bombs, lv.dodges = dodged.obstacles, dodged.bombs, dodged.shows
        shown = add_shows(
            lv.notes, mel, base_grid.bpm, lv.grid.offset_s, duration_s, decor_level, seed,
            reaction_time(lv.rank, lv.target_nps), lv.target_nps, styles, arcs=lv.arcs, chains=lv.chains,
            obstacles=lv.obstacles, bombs=lv.bombs, keep_clear=dodged.shows,
        )
        lv.arcs, lv.obstacles, lv.bombs = shown.arcs, shown.obstacles, shown.bombs
        lv.arcs = soften_arcs(lv.arcs, lv.target_nps, base_grid.bpm)
        lv.obstacles, motifs = add_motifs(
            lv.notes, mel, base_grid.bpm, lv.grid.offset_s, duration_s, decor_level, seed,
            reaction_time(lv.rank, lv.target_nps), lv.target_nps, styles, arcs=lv.arcs, chains=lv.chains,
            obstacles=lv.obstacles, bombs=lv.bombs, shows=(*dodged.shows, *shown.shows),
        )
        looked_at = (*dodged.shows, *shown.shows)
        n_outer = n_art = 0
        if decor_level > 0:
            outer, _ = add_outer_walls(
                lv.notes, mel, base_grid.bpm, lv.grid.offset_s, duration_s,
                _AUTO_OUTER if ornaments is None else decor_level, seed,
                lv.target_nps, styles, obstacles=lv.obstacles, shows=looked_at,
            )
            lv.obstacles = sorted([*lv.obstacles, *outer], key=lambda o: (o.time_s, o.x, o.y))
            n_outer = len(outer)
        if wall_art:
            lv.art, _ = add_wall_art(
                lv.notes, mel, base_grid.bpm, lv.grid.offset_s, duration_s, seed, lv.target_nps,
                palette, styles, shows=looked_at,
            )
            n_art = len(lv.art)
        kinds = [show.kind for show in shown.shows]
        lv.decor_report = {**lv.decor_report, **{f"shows_{k}": kinds.count(k)
                                                 for k in ("arcs", "walls", "bombs")},
                           "motifs": motifs, "dodges": len(dodged.shows),
                           "outer_walls": n_outer, "art_walls": n_art}
        tracker.emit("layers", 80 + int(round(6 * (i + 1) / len(built))))
    decor_rep = _merge_decor_reports([lv.decor_report for lv in built])

    _check_cancel(is_cancelled)
    show = None if lights_rules else build_basic_show(
        densest.notes, mel, environment, bpm=base_grid.bpm, offset_s=densest.grid.offset_s,
        duration_s=duration_s, level=lights, seed=seed,
    )
    if show is not None:
        light_events, lights_rep = show, lights_report(requested=len(show), placed=len(show))
    else:
        light_events, lights_rep = generate_lights(
            models, mel, densest.notes, densest.target_nps, base_grid.bpm,
            densest.grid.offset_s, duration_s, lights, layer_stats, seed, device,
            use_rules=lights_rules, is_cancelled=is_cancelled,
        )
    group_lights = build_group_lights(
        densest.notes, mel, environment, bpm=base_grid.bpm, offset_s=densest.grid.offset_s,
        duration_s=duration_s, level=lights, seed=seed, colors=palette,
    )

    for lv in built:
        lv_layers = Layers(
            tuple(lv.bombs), tuple(lv.obstacles), tuple(lv.arcs), tuple(lv.chains),
            tuple(light_events), False, 0,
        )
        if check_layers(lv.notes, lv_layers):
            raise RuntimeError(f"generated map ({lv.rank}) breaks a hard layer rule (bug)")
    if warp is not None:
        for lv in built:
            _to_song_time(lv, warp, base_grid.bpm)
        light_events = [replace(e, time_s=float(warp.to_song(e.time_s)),
                                beat=float(to_beats(warp.to_song(e.time_s), base_grid.bpm)))
                        for e in light_events]
        if group_lights is not None:
            group_lights = retime(group_lights, lambda b: float(
                to_beats(warp.to_song(b * 60.0 / base_grid.bpm), base_grid.bpm)))
    tracker.emit("layers", 92)

    warnings: list[str] = list(extra_warnings)
    if not base_grid.steady:
        warnings.append("no steady beat grid found; notes are not snapped to beats")
    multi = levels is not None
    for lv in built:
        prefix = f"{lv.rank}: " if multi else ""
        if lv.report.n_skipped:
            warnings.append(f"{prefix}{lv.report.n_skipped} events skipped by the playability mask")
        if lv.report.n_frame_collisions:
            warnings.append(
                f"{prefix}{lv.report.n_frame_collisions} planned events dropped: "
                "two events fell into one mel frame"
            )
        if lv.early_stop:
            warnings.append(f"{prefix}{lv.early_stop}")
        if abs(lv.measured_nps / lv.target_nps - 1.0) > DENSITY_TOLERANCE:
            warnings.append(
                f"{prefix}density {lv.measured_nps:.2f} nps is outside 10% of the requested "
                f"{lv.target_nps:g}"
            )

    raw = title or audio_path.stem
    name = re.sub(r"[\x00-\x1f\x7f]", "", raw).strip()[:120] or "untitled"
    clean_artist = re.sub(r"[\x00-\x1f\x7f]", "", artist).strip()[:120] or "Unknown"
    style = "+".join(styles) or "unknown"
    tag = f"nps {nps:g}" if levels is None else "+".join(lv.rank for lv in built)
    base_name = f"BSM - {safe_title(name)} [{tag}, {style}]"
    folder = Path(out_dir) / base_name
    if unique_folder and not overwrite and folder.exists():
        n = 2
        while (Path(out_dir) / f"{base_name} ({n})").exists():
            n += 1
        folder = Path(out_dir) / f"{base_name} ({n})"
    level_data = [
        LevelData(
            rank=lv.rank, njs=lv.njs, njs_offset=lv.njs_offset, notes=lv.notes,
            bombs=lv.bombs, obstacles=lv.obstacles, arcs=lv.arcs, chains=lv.chains,
            art=lv.art,
        )
        for lv in built
    ]
    _check_cancel(is_cancelled)
    tracker.emit("writing", 92)
    try:
        write_map_multi(
            folder, title=name, artist=clean_artist, bpm=base_grid.bpm,
            levels=level_data, lights=light_events, environment=environment,
            audio_src=audio_path, overwrite=overwrite,
            cover_src=cover_src, ffmpeg_path=ffmpeg_path, colors=palette, group_lights=group_lights,
        )
    except FileExistsError:
        raise
    except OSError as e:
        raise GenerateError(f"cannot write the map to {out_dir}: {e}") from e
    tracker.emit("writing", 100)

    level_results = tuple(
        LevelResult(
            rank=lv.rank, target_nps=lv.target_nps, n_notes=len(lv.notes),
            nps=lv.measured_nps, n_skipped=lv.report.n_skipped, density_rounds=lv.rounds,
            n_arcs=len(lv.arcs), n_chains=len(lv.chains), ornament_report=lv.ornament_report,
            n_walls=len(lv.obstacles), n_bombs=len(lv.bombs), flow_report=lv.flow_report,
        )
        for lv in built
    )
    return GenerateResult(
        folder=folder,
        n_notes=len(densest.notes),
        nps=densest.measured_nps,
        bpm=base_grid.bpm,
        grid_steady=base_grid.steady,
        rank=densest.rank,
        n_skipped=sum(lv.report.n_skipped for lv in built),
        density_rounds=max(lv.rounds for lv in built),
        warnings=tuple(warnings),
        levels=level_results,
        n_walls=len(densest.obstacles),
        n_bombs=len(densest.bombs),
        n_lights=len(light_events),
        environment=environment,
        decor_report=decor_rep,
        lights_report=lights_rep,
        colors=palette.id if palette is not None else "default",
    )
