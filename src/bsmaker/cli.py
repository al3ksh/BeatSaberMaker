"""Command line interface."""
import json
import os
from collections import Counter
from pathlib import Path

import typer

from bsmaker.audio.decode import FfmpegMissingError, require_ffmpeg
from bsmaker.config import load_config
from bsmaker.formats.events import to_events
from bsmaker.formats.reader import read_map
from bsmaker.playability.calibrate import (
    HARD_RULE_NAMES,
    calibrate,
    collect_event_lists,
    render_report,
    write_playability_toml,
)
from bsmaker.playability.checker import check as check_events
from bsmaker.playability.layers import LAYER_RULE_NAMES, check_layers
from bsmaker.data.beatsaver import BeatSaverClient
from bsmaker.data.features import build_features
from bsmaker.data.fetch_metadata import fetch_metadata
from bsmaker.data.index_local import index_folder, reindex_tempo
from bsmaker.data.manifest import open_manifest
from bsmaker.data.songs import resplit
from bsmaker.data.styles import STYLES, styles_from_tags
from bsmaker.playability.config import PROFILES, load_playability_config

app = typer.Typer(help="BeatSaberMaker: Beat Saber map generator.", no_args_is_help=True)
data_app = typer.Typer(help="Dataset commands.", no_args_is_help=True)
app.add_typer(data_app, name="data")


def _require_ffmpeg() -> None:
    """Exit with code 2 and a clear message when ffmpeg or ffprobe is not on PATH."""
    try:
        require_ffmpeg()
    except FfmpegMissingError as e:
        typer.echo(f"{e}; install ffmpeg and put it on PATH", err=True)
        raise typer.Exit(2) from None


def _summarise(conn, s, report_name: str, cfg, source: str) -> None:
    per_rank = Counter(r["rank"] for r in conn.execute(
        "SELECT d.rank FROM difficulties d JOIN maps m ON m.key = d.map_key "
        "WHERE d.accepted = 1 AND m.source = ?", (source,)))
    lines = [f"n_maps (unique folders): {s.n_maps}",
             f"n_duplicate_keys skipped: {s.n_duplicate_keys}",
             f"unreadable: {s.reasons.get('unreadable', 0)}",
             f"n_difficulties: {s.n_difficulties}",
             f"n_accepted: {s.n_accepted}",
             "accepted per rank:"]
    lines += [f"  {k}: {v}" for k, v in sorted(per_rank.items())]
    lines.append("rejections by reason (a difficulty can have several):")
    lines += [f"  {k}: {v}" for k, v in sorted(s.reasons.items())]
    text = "\n".join(lines)
    print(text)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / report_name).write_text(text + "\n", encoding="utf-8")


@data_app.command("index-local")
def index_local() -> None:
    """Index the local CustomLevels folder into the manifest (data playability profile)."""
    _require_ffmpeg()
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    s = index_folder(conn, cfg.custom_levels,
                     load_playability_config(cfg.playability_path, "data"), progress_every=100)
    _summarise(conn, s, "index-local.txt", cfg, "local")


@data_app.command("index-raw")
def index_raw() -> None:
    """Index the downloaded BeatSaver maps in the raw folder (data playability profile)."""
    _require_ffmpeg()
    cfg = load_config()
    if not cfg.raw_dir.is_dir():
        print(f"raw folder does not exist: {cfg.raw_dir}")
        return
    conn = open_manifest(cfg.manifest_path)
    s = index_folder(conn, cfg.raw_dir, load_playability_config(cfg.playability_path, "data"),
                     source="beatsaver", progress_every=100)
    _summarise(conn, s, "index-raw.txt", cfg, "beatsaver")


@data_app.command("reindex-tempo")
def reindex_tempo_cmd() -> None:
    """Re-index only maps with tempo reject reasons (keeps splits; safe to repeat)."""
    _require_ffmpeg()
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    counts = reindex_tempo(conn, load_playability_config(cfg.playability_path, "data"))
    for k, v in counts.items():
        print(f"{k}: {v}")


@data_app.command("resplit")
def resplit_cmd() -> None:
    """Group maps into songs and re-assign train/val/test by song (safe to repeat)."""
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    before = {r[0]: r[1] for r in conn.execute(
        "SELECT split, COUNT(*) FROM difficulties GROUP BY split")}
    rows_before = {r[0]: r[1] for r in conn.execute("SELECT rowid, split FROM difficulties")}
    after = resplit(conn)
    rows_after = {r[0]: r[1] for r in conn.execute("SELECT rowid, split FROM difficulties")}
    changed = sum(1 for k, v in rows_after.items() if rows_before.get(k) != v)
    n_maps, n_songs = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT song_id) FROM maps").fetchone()
    lines = [f"difficulties per split before: {dict(sorted(before.items(), key=str))}",
             f"difficulties per split after: {after}",
             f"maps: {n_maps}, songs: {n_songs}"]
    big = conn.execute(
        "SELECT song_id, COUNT(*) AS n FROM maps GROUP BY song_id ORDER BY n DESC, song_id "
        "LIMIT 5").fetchall()
    lines.append("largest groups:")
    for r in big:
        titles = [t[0] for t in conn.execute(
            "SELECT DISTINCT title FROM maps WHERE song_id = ? LIMIT 3", (r["song_id"],))]
        lines.append(f"  {r['song_id']}: {r['n']} maps, titles {titles}")
    text = "\n".join(lines)
    print(text)
    if changed:
        print(f"WARNING: {changed} difficulties changed split; the event cache still holds the "
              "old splits. Rebuild it with `data build-events` and retrain the models.")
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "resplit.txt").write_text(text + "\n", encoding="utf-8")


@data_app.command("features")
def features(workers: int = typer.Option(
        max(1, min(8, (os.cpu_count() or 2) - 2)), "--workers",
        help="Worker processes for decoding (>= 1)."),
        tempo_candidates: bool = typer.Option(
            False, "--tempo-candidates",
            help="Also build features for maps with a difficulty awaiting tempo verification.")
        ) -> None:
    """Compute log-mel features for every map with an accepted difficulty."""
    if workers < 1:
        raise typer.BadParameter("must be >= 1", param_hint="--workers")
    _require_ffmpeg()
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    print(f"workers: {workers}")
    computed, failed = build_features(conn, cfg.features_dir, progress_every=100, workers=workers,
                                    tempo_candidates=tempo_candidates)
    print(f"computed: {computed}, failed: {failed}")


@data_app.command("verify-tempo")
def verify_tempo_cmd(dry_run: bool = typer.Option(
        False, "--dry-run", help="Report only: store no scores and accept nothing.")) -> None:
    """Check audio alignment of tempo-map difficulties and accept those that pass."""
    from bsmaker.data.align import calibrate_threshold, render_report, verify_tempo
    from bsmaker.data.manifest import get_meta
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    calibrated = get_meta(conn, "align_threshold") is None
    if calibrated:
        try:
            calibrate_threshold(conn, cfg.features_dir)
        except ValueError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
    text = render_report(verify_tempo(conn, cfg, write=not dry_run), calibrated)
    print(text)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / ("verify-tempo-dry.txt" if dry_run else "verify-tempo.txt")).write_text(text + "\n", encoding="utf-8")


@data_app.command("build-events")
def build_events() -> None:
    """Pack accepted maps into the event cache and write dataset_stats.json."""
    from bsmaker.data.events_cache import EventCache, build_event_cache
    from bsmaker.data.stats import compute_stats, write_stats

    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    left_out = build_event_cache(conn, cfg.events_dir, cfg.features_dir, progress_every=500)
    cache = EventCache.load(cfg.events_dir)
    print(f"cached: {len(cache.entries)}, left out: {left_out}", flush=True)
    stats = compute_stats(cache, cfg.features_dir)
    write_stats(stats, cfg.base_dir / "dataset_stats.json")
    print(f"wrote {cfg.base_dir / 'dataset_stats.json'}")


@data_app.command("build-layers")
def build_layers() -> None:
    """Pack lights, walls, bombs and ornaments into the layer cache; write layer_stats.json."""
    from bsmaker.data.events_cache import EventCache
    from bsmaker.data.layer_stats import compute_layer_stats, write_layer_stats
    from bsmaker.data.layers_cache import LayerCache, build_layer_cache
    from bsmaker.data.stats import load_stats

    cfg = load_config()
    stats_path = cfg.base_dir / "dataset_stats.json"
    if not (cfg.events_dir / "index.json").is_file() or not (cfg.events_dir / "events.npz").is_file():
        _fail(f"event cache not found in {cfg.events_dir}; run `bsmaker data build-events`")
    if not stats_path.is_file():
        _fail(f"{stats_path} not found; run `bsmaker data build-events`")
    conn = open_manifest(cfg.manifest_path)
    t = build_layer_cache(conn, cfg.layers_dir, cfg.events_dir, progress_every=500)
    ls = compute_layer_stats(LayerCache.load(cfg.layers_dir), EventCache.load(cfg.events_dir),
                             load_stats(stats_path))
    out = cfg.base_dir / "layer_stats.json"
    write_layer_stats(ls, out)
    print(f"difficulties: {t['entries']}, v4 skipped: {t['v4']}, unreadable or missing: {t['empty']}")
    print(f"arcs: {t['n_arcs']} (unmatched {t['arcs_unmatched']}), chains: {t['n_chains']} "
          f"(unmatched {t['chains_unmatched']}), walls: {t['n_walls']}, "
          f"bomb groups: {t['n_bomb_groups']}, light events: {t['n_lights']}")
    print(f"wall classes over ALL parsed walls: flash {t['wall_flash']}, side {t['wall_side']}, "
          f"centre {t['wall_centre']}; unsupported flash/side shapes (not tokenisable): "
          f"{t['walls_unsupported']}; `walls` above = tokenised subset")
    print(f"notes with no token: {t['notes_unencodable']}")
    print(f"dropped objects: {t['dropped']}, light events skipped: {t['lights_skipped']}, "
          f"duplicate light events: {t['lights_duplicate']}")
    print(f"lightshow-eligible difficulties: {t['lights_ok']}")
    print(f"bomb vocabulary: {len(ls['bomb_vocab'])} masks, coverage {ls['bomb_coverage']:.3f}")
    print(f"wrote {out}")


@data_app.command("fetch-metadata")
def fetch_metadata_cmd() -> None:
    """Fetch BeatSaver metadata (tags, ratings, flags) for indexed maps; safe to repeat."""
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    with BeatSaverClient() as client:
        updated, not_found = fetch_metadata(conn, client)
        n_requests = client.n_requests
    print(f"updated: {updated}, not found: {not_found}, requests: {n_requests}")
    per_style: Counter = Counter()
    n_styled = 0
    for r in conn.execute("SELECT bs_tags FROM maps WHERE bs_tags IS NOT NULL"):
        styles = [s for s in styles_from_tags(json.loads(r["bs_tags"])) if s in STYLES]
        n_styled += bool(styles)
        per_style.update(styles)
    print(f"maps with at least one style tag: {n_styled}")
    for s in STYLES:
        print(f"  {s}: {per_style[s]}")
    for col in ("ranked", "bl_ranked", "curated", "automapper"):
        n = conn.execute(f"SELECT COUNT(*) FROM maps WHERE bs_{col} = 1").fetchone()[0]
        print(f"{col}: {n}")


@data_app.command("calibrate-playability")
def calibrate_playability() -> None:
    """Calibrate both playability profiles on local maps; writes playability.toml and a report."""
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    print("reading calibration maps...", flush=True)
    lists = collect_event_lists(conn)
    print(f"{len(lists)} difficulties", flush=True)
    cal = calibrate(lists, progress=lambda m: print(m, flush=True))
    write_playability_toml(cal.mask.config, cal.data.config, cfg.base_dir / "playability.toml")
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / "playability-calibration.md").write_text(render_report(cal), encoding="utf-8")
    print(f"data profile: pass_share={cal.data.pass_share:.4f} "
          f"(<=0.02: {cal.data.pass_share_02:.4f}); mask: pass_share={cal.mask.pass_share:.4f}")
    if cal.data.pass_share < 0.95:
        print("data profile pass_share still below 0.95; thresholds not loosened further.")
        raise typer.Exit(1)


def _mmss(t: float) -> str:
    ms = round(t * 1000)
    return f"{ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


def stack_aware_cfg(pcfg):
    """`pcfg` with stacks as one swing: the flow layer's slider/stack definition (same-hand
    notes < 0.12 s apart with a compatible direction), shared with generation's validation."""
    from dataclasses import replace

    from bsmaker.flow_rules import validation_cfg

    return replace(pcfg, slider_gap_s=max(pcfg.slider_gap_s, validation_cfg(pcfg).slider_gap_s))


@app.command("check")
def check_map(folder: str, profile: str = typer.Option(
        "mask", "--profile", help="Playability profile: mask or data."),
        stacks: bool = typer.Option(True, "--stacks/--no-stacks", help="Treat same-hand "
                                    "dot/window stacks and sliders as one swing (default).")) -> None:
    """Report playability rule violations for every difficulty of a map folder."""
    if profile not in PROFILES:
        typer.echo(f"unknown profile {profile!r}; expected one of {', '.join(PROFILES)}", err=True)
        raise typer.Exit(2)
    try:
        bm = read_map(Path(folder), layers=True)
        if not bm.difficulties:
            raise ValueError("no readable difficulties")
    except Exception as e:  # noqa: BLE001 - untrusted input, one-line message only
        typer.echo(f"not a readable map: {folder}: {type(e).__name__}: {e}".splitlines()[0], err=True)
        raise typer.Exit(2) from None
    try:
        pcfg = load_playability_config(load_config().playability_path, profile)
    except FileNotFoundError:
        pcfg = load_playability_config(None, profile)
        typer.echo("warning: no playability.toml found; using built-in defaults "
                   "(no rare-token blocking)", err=True)
    except ValueError as e:
        typer.echo(str(e).splitlines()[0], err=True)
        raise typer.Exit(2) from None
    if stacks:
        pcfg = stack_aware_cfg(pcfg)
    print(f"profile: {profile}")
    for d in bm.difficulties:
        events, _ = to_events(d.notes)
        report = check_events(events, pcfg)
        n_notes = len(d.notes)
        times = [n.time_s for n in d.notes]
        span = max(times) - min(times) if len(times) > 1 else 0.0
        nps = n_notes / span if span > 0 else 0.0
        counts = Counter(v.rule for v in report.hard)
        per_rule = ", ".join(f"{r}={counts.get(r, 0)}" for r in HARD_RULE_NAMES)
        print(f"{d.characteristic} {d.rank}: notes {n_notes}, events {len(events)}, nps {nps:.2f}, "
              f"hard rate {report.hard_rate:.4f}, {per_rule}")
        for v in sorted(report.hard, key=lambda v: v.time_s)[:20]:
            print(f"  {_mmss(v.time_s)} {'left' if v.hand == 0 else 'right'} {v.rule}")
        ly = d.layers
        if ly is not None and (ly.obstacles or ly.bombs or ly.arcs or ly.chains or ly.lights):
            lviol = check_layers(d.notes, ly)
            lcounts = Counter(v.rule for v in lviol)
            per_layer = ", ".join(f"{r}={lcounts.get(r, 0)}" for r in LAYER_RULE_NAMES)
            print(f"  layers: walls {len(ly.obstacles)}, bombs {len(ly.bombs)}, arcs {len(ly.arcs)}, "
                  f"chains {len(ly.chains)}, light events {len(ly.lights)}, {per_layer}")
            for v in lviol[:20]:
                print(f"  {_mmss(v.time_s)} {v.rule}")


@data_app.command("scrape")
def scrape_cmd(max_maps: int = typer.Option(20000, "--max-maps", help="Maximum maps to consider.")) -> None:
    """Download curated BeatSaver maps into the raw folder and index them; safe to repeat."""
    import time

    from bsmaker.data.scrape import scrape

    _require_ffmpeg()
    cfg = load_config()
    conn = open_manifest(cfg.manifest_path)
    t0 = time.monotonic()
    with BeatSaverClient() as client:
        s = scrape(conn, client, cfg, max_maps=max_maps)
        n_req, n_429 = client.n_requests, client.n_429
    print(f"downloaded: {s.downloaded}, skipped existing: {s.skipped_existing}, "
          f"failed: {s.failed}, stopped for low disk: {s.stopped_low_disk}")
    print(f"requests: {n_req}, HTTP 429: {n_429}, seconds: {time.monotonic() - t0:.0f}")


train_app = typer.Typer(help="Model training commands.", no_args_is_help=True)
app.add_typer(train_app, name="train")


def _register_train_subcommands(target: typer.Typer) -> None:
    """Attach ornament and layer training commands without top-level circular imports."""
    from bsmaker.models.layers.cli import register as register_layers
    from bsmaker.models.ornaments.cli import register as register_ornaments

    register_ornaments(target)
    register_layers(target)


_register_train_subcommands(train_app)


_NO_PLAYABILITY_WARNING = ("playability.toml not found next to bsmaker.toml; "
                           "using built-in mask defaults")


def _fail(message: str, code: int = 1) -> None:
    typer.echo(message, err=True)
    raise typer.Exit(code)


PATTERN_SIZES = {"s": dict(d_model=384, n_layers=8, n_heads=6),
                 "m": dict(d_model=512, n_layers=12, n_heads=8),
                 "l": dict(d_model=768, n_layers=12, n_heads=12)}
TIMING_SIZES = {"s": dict(d_model=256, n_layers=6, n_heads=4),
                "m": dict(d_model=384, n_layers=8, n_heads=6)}
DEFAULT_WARMUP = 1000  # TrainSettings.warmup (kept here so the CLI loads without torch)


def _check_train_args(size: str, sizes: dict, lr: float) -> None:
    if size not in sizes:
        _fail(f"--size must be one of {', '.join(sizes)}", 2)
    if not 0 < lr < float("inf"):
        _fail("--lr must be positive", 2)


def _log_start(size: str, model, options: dict) -> None:
    n = sum(p.numel() for p in model.parameters())
    print(f"size {size}: {n:,} parameters; options: "
          + ", ".join(f"{k}={v}" for k, v in options.items()), flush=True)


def _train_weights(entries: list, stats: dict, weighting: str, cache=None):
    """Sampling weights for the train entries (None for `none`); logs the mode and spread.

    `quality+pattern` (needs `cache`) multiplies in the pattern factor, computed here from the
    cached token streams.
    """
    import numpy as np

    from bsmaker.models.sampling import entry_weights

    modes = ("none", "quality") if cache is None else ("none", "quality", "quality+pattern")
    if weighting not in modes:
        _fail(f"--weighting must be {' or '.join(modes)}", 2)
    print(f"weighting: {weighting}", flush=True)
    if weighting == "none":
        return None
    factors = _pattern_factors(cache, entries) if weighting == "quality+pattern" else None
    w = entry_weights(entries, stats, factors=factors)
    nz = w[w > 0]
    if len(nz) == 0:
        _fail("every training entry has sampling weight 0 (all excluded); "
              "check the quality fields in the event cache", 2)
    print(f"weighting: {len(w) - len(nz)} of {len(w)} entries excluded (weight 0); "
          f"non-zero weights min {nz.min():.3f} median {np.median(nz):.3f} max {nz.max():.3f}",
          flush=True)
    return w


def _pattern_factors(cache, entries: list):
    """Pattern factor per entry, logged as counts overall and per rank."""
    from bsmaker.models.sampling import pattern_factors

    f = pattern_factors(cache, entries)
    live = [k for k, e in enumerate(entries) if not e.flags]

    def counts(ks) -> str:
        c = Counter(float(f[k]) for k in ks)
        return " ".join(f"x{v:.1f}: {c.get(v, 0)}" for v in (1.5, 1.0, 0.5))

    print(f"pattern factor (unflagged entries): {counts(live)}", flush=True)
    for rank in ("Easy", "Normal", "Hard", "Expert", "ExpertPlus"):
        ks = [k for k in live if entries[k].rank == rank]
        if ks:
            print(f"pattern factor {rank}: {counts(ks)}", flush=True)
    return f


@train_app.command("timing")
def train_timing(
        max_steps: int = typer.Option(40000, "--max-steps", help="Optimizer steps to train for."),
        batch_size: int = typer.Option(32, "--batch-size"),
        num_workers: int = typer.Option(4, "--num-workers"),
        device: str = typer.Option("cuda", "--device", help="cuda or cpu."),
        eval_every: int = typer.Option(2000, "--eval-every", help="Steps between evaluations."),
        save_every: int = typer.Option(1000, "--save-every", help="Steps between checkpoints."),
        weighting: str = typer.Option("quality", "--weighting",
                                      help="Sampling of training difficulties: none or quality."),
        size: str = typer.Option("s", "--size", help="Model size: s|m."),
        lr: float = typer.Option(3e-4, "--lr", help="Peak learning rate."),
        out: Path | None = typer.Option(None, "--out", help="Checkpoint folder "
                                        "(default: <data_dir>/checkpoints/timing).")) -> None:
    """Train the timing model on the event cache; resumes from the checkpoint folder."""
    from dataclasses import asdict

    import torch

    from bsmaker.data.events_cache import EventCache
    from bsmaker.data.stats import load_stats
    from bsmaker.models.timing.dataset import TimingWindows
    from bsmaker.models.timing.decode import make_timing_eval, timing_better
    from bsmaker.models.timing.model import (
        TimingConfig, TimingModel, timing_eval, timing_step)
    from bsmaker.models.train_loop import TrainSettings, run_training

    _check_train_args(size, TIMING_SIZES, lr)
    cfg = load_config()
    stats_path = cfg.base_dir / "dataset_stats.json"
    if not (cfg.events_dir / "index.json").is_file() or not (cfg.events_dir / "events.npz").is_file():
        _fail(f"event cache not found in {cfg.events_dir}; run `bsmaker data build-events`")
    if not stats_path.is_file():
        _fail(f"{stats_path} not found; run `bsmaker data build-events`")
    if device == "cuda" and not torch.cuda.is_available():
        _fail("--device cuda requested but CUDA is not available; use --device cpu")
    cache = EventCache.load(cfg.events_dir)
    stats = load_stats(stats_path)
    mcfg = TimingConfig(**TIMING_SIZES[size])
    train_entries = cache.select("train")
    val_all = cache.select("val")
    if not train_entries or not val_all:
        _fail("event cache has no train or val entries")
    step = max(1, len(val_all) // 512)
    val_entries = val_all[::step][:512]
    common = dict(features_dir=cfg.features_dir, stats=stats, window=mcfg.window,
                  events_dir=cfg.events_dir)
    weights = _train_weights(train_entries, stats, weighting)
    train_ds = TimingWindows(cache, train_entries, seed=0, **common)
    val_ds = TimingWindows(cache, val_entries, seed=1, fixed=True, **common)
    settings = TrainSettings(max_steps=max_steps, batch_size=batch_size, num_workers=num_workers,
                             device=device, eval_every=eval_every, save_every=save_every, lr=lr)
    options = {"weighting": weighting, "size": size, "lr": lr, "max_steps": max_steps,
               "batch_size": batch_size}
    model = TimingModel(mcfg)
    _log_start(size, model, options)
    result = run_training(
        model, train_ds, val_ds, timing_step,
        make_timing_eval(cache, val_all, cfg.features_dir, stats, timing_eval),
        out if out is not None else cfg.checkpoints_dir / "timing", settings, asdict(mcfg),
        timing_better,
        lambda m: print(m, flush=True), stats=stats,
        sample_weights=weights, train_options=options)
    print(f"done at step {result['step']}, best {result['best']}")


@train_app.command("pattern")
def train_pattern(
        max_steps: int = typer.Option(60000, "--max-steps", help="Optimizer steps to train for."),
        batch_size: int = typer.Option(32, "--batch-size"),
        num_workers: int = typer.Option(4, "--num-workers"),
        device: str = typer.Option("cuda", "--device", help="cuda or cpu."),
        eval_every: int = typer.Option(2000, "--eval-every", help="Steps between evaluations."),
        save_every: int = typer.Option(1000, "--save-every", help="Steps between checkpoints."),
        weighting: str = typer.Option("quality", "--weighting",
                                      help="Sampling of training difficulties: none, quality or "
                                      "quality+pattern (also favours reference-like patterns "
                                      "on Hard and above)."),
        corrupt_p: float = typer.Option(0.1, "--corrupt-p", help="Chance (0-0.5) that a previous "
                                        "token in the training input is replaced by another "
                                        "token of the run."),
        size: str = typer.Option("s", "--size", help="Model size: s|m|l."),
        lr: float = typer.Option(3e-4, "--lr", help="Peak learning rate."),
        warmup: int = typer.Option(DEFAULT_WARMUP, "--warmup", help="Learning-rate warmup steps."),
        init_ckpt: Path | None = typer.Option(None, "--init-ckpt", help="Fine-tune: start from "
                                              "this checkpoint's model weights (fresh optimizer, "
                                              "step 0) in a fresh --out; resume without it."),
        out: Path | None = typer.Option(None, "--out", help="Checkpoint folder "
                                        "(default: <data_dir>/checkpoints/pattern).")) -> None:
    """Train the pattern model on the event cache; resumes from the checkpoint folder."""
    from dataclasses import asdict

    import torch

    from bsmaker.data.events_cache import EventCache
    from bsmaker.data.stats import load_stats
    from bsmaker.models.pattern.dataset import PatternSequences
    from bsmaker.models.pattern.model import (
        PatternConfig, PatternModel, pattern_better, pattern_eval, pattern_step)
    from bsmaker.models.train_loop import TrainSettings, run_training

    _check_train_args(size, PATTERN_SIZES, lr)
    if not 0.0 <= corrupt_p <= 0.5:
        _fail("--corrupt-p must be in [0, 0.5]", 2)
    if warmup < 0:
        _fail("--warmup must be 0 or more", 2)
    cfg = load_config()
    out = out if out is not None else cfg.checkpoints_dir / "pattern"
    if init_ckpt is not None:
        if not init_ckpt.is_file():
            _fail(f"--init-ckpt {init_ckpt} not found", 2)
        held = [n for n in ("last.pt", "prev.pt") if (out / n).exists()]
        if held:
            _fail(f"{out} already holds {', '.join(held)}; --init-ckpt needs a fresh --out "
                  "(to resume this run, drop --init-ckpt)", 2)
    stats_path = cfg.base_dir / "dataset_stats.json"
    if not (cfg.events_dir / "index.json").is_file() or not (cfg.events_dir / "events.npz").is_file():
        _fail(f"event cache not found in {cfg.events_dir}; run `bsmaker data build-events`")
    if not stats_path.is_file():
        _fail(f"{stats_path} not found; run `bsmaker data build-events`")
    if device == "cuda" and not torch.cuda.is_available():
        _fail("--device cuda requested but CUDA is not available; use --device cpu")
    cache = EventCache.load(cfg.events_dir)
    stats = load_stats(stats_path)
    mcfg = PatternConfig(**PATTERN_SIZES[size])
    train_entries = cache.select("train")
    val_all = cache.select("val")
    if not train_entries or not val_all:
        _fail("event cache has no train or val entries")
    stride = max(1, len(val_all) // 256)
    val_entries = val_all[::stride][:256]
    common = dict(features_dir=cfg.features_dir, stats=stats, context=mcfg.context,
                  events_dir=cfg.events_dir)
    weights = _train_weights(train_entries, stats, weighting, cache)
    train_ds = PatternSequences(cache, train_entries, seed=0, corrupt_p=corrupt_p, **common)
    val_ds = PatternSequences(cache, val_entries, seed=1, fixed=True, **common)
    settings = TrainSettings(max_steps=max_steps, batch_size=batch_size, num_workers=num_workers,
                             device=device, eval_every=eval_every, save_every=save_every, lr=lr,
                             warmup=warmup)
    options = {"weighting": weighting, "corrupt_p": corrupt_p, "size": size, "lr": lr,
               "max_steps": max_steps, "batch_size": batch_size}
    if warmup != DEFAULT_WARMUP:  # only when changed, so older checkpoints keep resuming
        options["warmup"] = warmup
    model = PatternModel(mcfg)
    _log_start(size, model, options)
    result = run_training(
        model, train_ds, val_ds, pattern_step, pattern_eval, out, settings, asdict(mcfg),
        pattern_better, lambda m: print(m, flush=True), stats=stats,
        sample_weights=weights, train_options=options, init_ckpt=init_ckpt)
    print(f"done at step {result['step']}, best {result['best']}")


@app.command("generate")
def generate_cmd(
        audio: Path = typer.Argument(..., help="Song file (mp3, ogg, wav, ...)."),
        nps: float | None = typer.Option(None, "--nps", help="Target notes per second (0.5-12)."),
        levels: str | None = typer.Option(
            None, "--levels",
            help="Comma-separated difficulties (easy, normal, hard, expert, expertplus)."),
        style: list[str] = typer.Option([], "--style", help="Style tag; repeat for several."),
        seed: int = typer.Option(0, "--seed"),
        out: Path | None = typer.Option(None, "--out", help="Output folder "
                                        "(default: the CustomLevels folder)."),
        overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing BSM map."),
        device: str | None = typer.Option(None, "--device", help="cuda or cpu."),
        ozdoby: int | None = typer.Option(
            None, "--ozdoby", help="Ornaments and decor level 0-3 (default: auto from nps)."),
        swiatla: int = typer.Option(2, "--swiatla", help="Lights level 0-3 (default: 2)."),
        waz: int | None = typer.Option(
            None, "--waz", help="Snake and dot-stack level 0-3 (default: auto from style)."),
        tlo: str = typer.Option(
            "auto", "--tlo", help="Environment name (default: auto, picked from the song)."),
        kolory: str = typer.Option(
            "auto", "--kolory",
            help="Colour palette id, default (game colours) or auto (default: picked from the song)."),
        swiatla_reguly: bool = typer.Option(
            False, "--swiatla-reguly", help="Plain lights instead of the scenes, only for the older backgrounds."),
        sztuka_scian: bool = typer.Option(
            False, "--sztuka-scian", help="Wall art around the track (needs the Noodle Extensions mod)."),
        timing_ckpt: Path | None = typer.Option(None, "--timing-ckpt", help="Timing checkpoint "
                                                "(default: <data_dir>/checkpoints/timing/best.pt)."),
        pattern_ckpt: Path | None = typer.Option(None, "--pattern-ckpt", help="Pattern checkpoint "
                                                 "(default: <data_dir>/checkpoints/pattern/best.pt).")) -> None:
    """Generate a Beat Saber map folder from a song."""
    from bsmaker.generate import (
        GenerateError, auto_ornaments_level, generate_map, parse_environment, parse_levels,
        require_stats)
    from bsmaker.looks import parse_colors

    if (nps is None) == (levels is None):
        typer.echo("pass either --nps or --levels", err=True)
        raise typer.Exit(2)
    if nps is not None and not 0.5 <= nps <= 12:
        typer.echo("--nps must be between 0.5 and 12", err=True)
        raise typer.Exit(2)
    parsed_levels: tuple[str, ...] | None = None
    if levels is not None:
        try:
            parsed_levels = parse_levels(levels)
        except ValueError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
    if ozdoby is not None and ozdoby not in (0, 1, 2, 3):
        typer.echo("--ozdoby must be 0, 1, 2, or 3", err=True)
        raise typer.Exit(2)
    if swiatla not in (0, 1, 2, 3):
        typer.echo("--swiatla must be 0, 1, 2, or 3", err=True)
        raise typer.Exit(2)
    if waz is not None and waz not in (0, 1, 2, 3):
        typer.echo("--waz must be 0, 1, 2, or 3", err=True)
        raise typer.Exit(2)
    try:
        environment = parse_environment(tlo)
        colors = parse_colors(kolory)
    except ValueError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    if device not in (None, "cuda", "cpu"):
        typer.echo("--device must be cuda or cpu", err=True)
        raise typer.Exit(2)
    unknown = [s for s in style if s not in STYLES]
    if unknown:
        typer.echo(f"unknown style {unknown[0]!r}; expected one of {', '.join(STYLES)}", err=True)
        raise typer.Exit(2)

    from bsmaker.audio.decode import AudioDecodeError
    from bsmaker.pipeline import load_pipeline, run_generate

    cfg = load_config()
    if not audio.is_file():
        _fail(f"audio file not found: {audio}")
    try:
        require_ffmpeg()
    except FfmpegMissingError as e:
        _fail(f"{e}; install ffmpeg and put it on PATH")
    maybe_need_layers = (ozdoby is None or ozdoby > 0) or (swiatla > 0 and not swiatla_reguly)
    try:
        pipe = load_pipeline(
            cfg,
            device,
            timing_ckpt=timing_ckpt,
            pattern_ckpt=pattern_ckpt,
            load_layers=maybe_need_layers,
        )
        if pipe.playability_missing:
            typer.echo(f"warning: {_NO_PLAYABILITY_WARNING}", err=True)
        result = run_generate(
            pipe,
            audio,
            out_dir=out if out is not None else cfg.custom_levels,
            nps=nps,
            levels=parsed_levels,
            styles=tuple(style),
            seed=seed,
            overwrite=overwrite,
            ornaments=ozdoby,
            lights=swiatla,
            flow=waz,
            environment=environment,
            colors=colors,
            lights_rules=swiatla_reguly,
            wall_art=sztuka_scian,
        )
    except (GenerateError, AudioDecodeError, FileExistsError, ValueError, FfmpegMissingError) as e:
        _fail(str(e).splitlines()[0] if str(e) else type(e).__name__)
    for w in result.warnings:
        typer.echo(f"warning: {w}")
    typer.echo(f"wrote {result.folder}")
    for lv in result.levels:
        if lv.flow_report is not None:
            fr = lv.flow_report
            typer.echo(
                f"flow {lv.rank}: {fr.runs_rewritten} snake runs ({fr.notes_rewritten} notes), "
                f"{fr.dot_stacks} dot stacks ({fr.dots_added} dots), "
                f"{fr.dots_repaired} loose dots repaired, {fr.reverted} reverted"
            )
    per_level = "; ".join(
        f"{lv.rank}: {lv.n_notes} notes, {lv.nps:.2f} nps, {lv.n_arcs} arcs, {lv.n_chains} chains "
        f"({lv.density_rounds} density round(s))"
        for lv in result.levels
    )
    typer.echo(
        f"{per_level} | {result.n_walls} walls, {result.n_bombs} bombs, "
        f"{result.n_lights} light events, {result.environment}, colors {result.colors}, "
        f"{result.bpm:.1f} bpm (grid {'steady' if result.grid_steady else 'not steady'})"
    )


@app.command()
def preview(folder: Path = typer.Argument(..., help="Map folder."),
            rank: str | None = typer.Option(None, "--rank", help="Difficulty (default: highest)."),
            out: Path | None = typer.Option(None, "--out", help="Output WAV file.")) -> None:
    """Render the song with a click at every note, to check sync by ear."""
    from bsmaker.audio.decode import AudioDecodeError
    from bsmaker.preview import inside, render_preview

    if out is None:
        if inside(Path.cwd(), folder):
            _fail("preview output must not be inside the map folder; pass --out")
        target = Path.cwd() / f"preview - {folder.resolve().name}.wav"
    else:
        target = out
    try:
        levels = load_config().custom_levels
    except Exception:  # noqa: BLE001 - no usable config: nothing to guard
        levels = None
    if levels is not None and inside(target, levels):
        _fail("preview output must not be inside the CustomLevels folder; pass --out elsewhere")
    try:
        path = render_preview(folder, target, rank=rank)
    except (ValueError, OSError, AudioDecodeError, FfmpegMissingError) as e:
        _fail(str(e).splitlines()[0] if str(e) else type(e).__name__)
    typer.echo(f"wrote {path}")


@app.command("eval")
def eval_cmd(
        split: str = typer.Option("val", "--split", help="val or test."),
        n: int = typer.Option(200, "--n", help="Difficulties for timing and pattern metrics."),
        n_generated: int = typer.Option(10, "--n-generated", help="Difficulties to generate for."),
        seed: int = typer.Option(0, "--seed"),
        device: str | None = typer.Option(None, "--device", help="cuda or cpu."),
        timing_ckpt: Path | None = typer.Option(None, "--timing-ckpt", help="Timing checkpoint."),
        pattern_ckpt: Path | None = typer.Option(None, "--pattern-ckpt", help="Pattern checkpoint."),
        entries_from: Path | None = typer.Option(
            None, "--entries-from", help="index.json: evaluate only the difficulties it lists."),
        tag: str | None = typer.Option(None, "--tag", help="Report name suffix (eval-<split>-<tag>)."),
        n_sampled: int = typer.Option(40, "--n-sampled",
                                      help="Difficulties for the sampled-pattern section; 0 skips it."),
        layers: bool = typer.Option(False, "--layers", help="Also evaluate the layers "
                                    "(ornaments, decoration, lights) at levels 1-3."),
        n_layers: int = typer.Option(30, "--n-layers", help="Difficulties (one per song) for --layers.")
) -> None:
    """Evaluate both models on held-out songs and write reports/eval-<split>[-<tag>].md and .json."""
    if split not in ("val", "test"):
        typer.echo("--split must be val or test", err=True)
        raise typer.Exit(2)
    if device not in (None, "cuda", "cpu"):
        typer.echo("--device must be cuda or cpu", err=True)
        raise typer.Exit(2)

    import re
    if tag is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        typer.echo("--tag may contain only letters, digits, '-', '_' and '.'", err=True)
        raise typer.Exit(2)

    import json
    import tempfile

    from bsmaker.generate import GenerateError, require_stats
    from datetime import date

    import torch

    from bsmaker.data.events_cache import EventCache
    from bsmaker.evaluate import (
        eval_generated, eval_pattern, eval_pattern_sampled, eval_timing, json_safe,
        load_entry_keys, render_eval_report, render_summary, select_entries)
    from bsmaker.models.common import load_checkpoint
    from bsmaker.models.pattern.sample import load_pattern
    from bsmaker.models.timing.decode import load_timing

    cfg = load_config()
    timing_ck = timing_ckpt or cfg.checkpoints_dir / "timing" / "best.pt"
    pattern_ck = pattern_ckpt or cfg.checkpoints_dir / "pattern" / "best.pt"
    for ck in (timing_ck, pattern_ck):
        if not ck.is_file():
            _fail(f"checkpoint not found: {ck}; train the models first")
    if not (cfg.events_dir / "index.json").is_file() or not (cfg.events_dir / "events.npz").is_file():
        _fail(f"event cache not found in {cfg.events_dir}; run `bsmaker data build-events`")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cuda" and not torch.cuda.is_available():
        _fail("--device cuda requested but CUDA is not available; use --device cpu")
    try:
        cache = EventCache.load(cfg.events_dir)
        in_split = cache.select(split)
        if not in_split:
            _fail(f"no {split} difficulties in the event cache")
        pool = None
        if entries_from is not None:
            if not entries_from.is_file():
                _fail(f"--entries-from file not found: {entries_from}")
            pool = select_entries(cache, split, load_entry_keys(entries_from))
            if not pool:
                _fail(f"--entries-from {entries_from} leaves no {split} difficulty "
                      f"(0 of {len(in_split)} kept)")
        timing = load_timing(timing_ck, dev)
        pattern = load_pattern(pattern_ck, dev)
        require_stats(timing.stats)
        require_stats(pattern.stats, ("mel_mean", "mel_std"))
        mask_cfg = load_playability_config(cfg.playability_path, "mask")
        if cfg.playability_path is None:
            typer.echo(f"warning: {_NO_PLAYABILITY_WARNING}", err=True)
    except (GenerateError, ValueError, KeyError) as e:
        _fail(str(e).splitlines()[0] if str(e) else type(e).__name__)
    cks = {name: load_checkpoint(ck) for name, ck in (("timing", timing_ck), ("pattern", pattern_ck))}
    setup = {"timing_checkpoint": str(timing_ck), "pattern_checkpoint": str(pattern_ck),
             "split": split, "n": n, "n_generated": n_generated, "n_sampled": n_sampled,
             "seed": seed, "date": date.today().isoformat()}
    for name, ck in cks.items():
        setup[f"{name}_step"] = ck.get("step", "?")
        setup[f"{name}_model_config"] = ck.get("model_config")
        if ck.get("train_options"):
            setup[f"{name}_train_options"] = ck["train_options"]
    if entries_from is not None:
        setup.update(entries_from=str(entries_from), entries_kept=len(pool),
                     entries_in_split=len(in_split))
    results = {
        "timing": eval_timing(timing, cache, cfg.features_dir, split, n, dev, pool),
        "pattern": eval_pattern(pattern, cache, cfg.features_dir, split, n, dev, pool),
        "generated": eval_generated(timing, pattern, cache, cfg.features_dir, mask_cfg,
                                    split, n_generated, seed, dev, pool),
        "setup": setup,
    }
    if n_sampled > 0:
        results["pattern_sampled"] = eval_pattern_sampled(
            pattern, cache, cfg.features_dir, mask_cfg, split, n_sampled, seed, dev, pool)
    if layers:
        from bsmaker.data.layer_stats import load_layer_stats
        from bsmaker.data.layers_cache import LayerCache
        from bsmaker.evaluate import eval_layers
        from bsmaker.layers_generate import load_layer_models
        stats_path = cfg.base_dir / "layer_stats.json"
        if not (cfg.layers_dir / "index.json").is_file() or not stats_path.is_file():
            _fail(f"layer cache or layer_stats.json not found ({cfg.layers_dir}); "
                  "run `bsmaker data build-layers`")
        try:
            layer_models, layer_warnings = load_layer_models(cfg.checkpoints_dir, dev)
            for w in layer_warnings:
                typer.echo(f"warning: {w}", err=True)
            results["layers"] = eval_layers(
                layer_models, load_layer_stats(stats_path), timing, pattern, cache,
                LayerCache.load(cfg.layers_dir), cfg.features_dir, mask_cfg, split, n_layers, seed,
                dev, pool)
        except (ValueError, KeyError, IndexError, OSError) as e:
            _fail(str(e).splitlines()[0] if str(e) else type(e).__name__)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"eval-{split}-{tag}" if tag else f"eval-{split}"
    target = cfg.reports_dir / f"{stem}.md"
    (cfg.reports_dir / f"{stem}.json").write_text(
        json.dumps(json_safe(results), indent=1), encoding="utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=cfg.reports_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(render_eval_report(results))
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    typer.echo(render_summary(results))
    typer.echo(f"wrote {target}")


@app.command("engine")
def engine_cmd(
    checkpoints_dir: Path | None = typer.Option(
        None, "--checkpoints-dir", help="Checkpoints root directory."
    ),
    playability: Path | None = typer.Option(
        None, "--playability", help="Path to playability.toml."
    ),
    layer_stats: Path | None = typer.Option(
        None, "--layer-stats", help="Path to layer_stats.json."
    ),
    ffmpeg: Path | None = typer.Option(
        None, "--ffmpeg", help="Explicit path to ffmpeg executable."
    ),
    ytdlp: Path | None = typer.Option(
        None, "--ytdlp", help="Explicit path to yt-dlp executable."
    ),
    device: str = typer.Option("auto", "--device", help="auto, cuda, or cpu."),
    log_file: Path | None = typer.Option(
        None, "--log-file", help="Log file for internal engine errors."
    ),
) -> None:
    """Start the UTF-8 JSON-lines desktop engine server over stdin/stdout."""
    import sys

    from bsmaker.engine.server import EngineConfig, run_engine

    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if device not in ("auto", "cuda", "cpu"):
        typer.echo("--device must be auto, cuda, or cpu", err=True)
        raise typer.Exit(2)

    if checkpoints_dir is None:
        cfg = load_config()
        ckpts = cfg.checkpoints_dir
        play_path = playability if playability is not None else cfg.playability_path
        ls_path = layer_stats if layer_stats is not None else cfg.layer_stats_path
    else:
        ckpts = checkpoints_dir
        play_path = playability
        ls_path = layer_stats

    code = run_engine(
        EngineConfig(
            checkpoints_dir=ckpts,
            playability_path=play_path,
            layer_stats_path=ls_path,
            ffmpeg_path=ffmpeg,
            ytdlp_path=ytdlp,
            device=None if device == "auto" else device,
            log_path=log_file,
        )
    )
    raise typer.Exit(code)
