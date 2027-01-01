from dataclasses import asdict
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_generate import LAYER_STATS, STATS, make_layer_models, make_models, write_audio  # noqa: E402
from bsmaker.config import Config
from bsmaker.data.layer_stats import write_layer_stats
from bsmaker.models.common import save_checkpoint
from bsmaker.pipeline import (
    MissingModelsError, load_pipeline, pipeline_to_cpu, pipeline_to_device, run_generate,
)


def _setup_pack(tmp_path: Path, *, with_layers: bool = False) -> Config:
    ckpts = tmp_path / "checkpoints"
    t, p = make_models()
    for name, loaded in (("timing", t), ("pattern", p)):
        save_checkpoint(ckpts / name / "best.pt", {
            "model": loaded.model.state_dict(), "model_config": asdict(loaded.config),
            "stats": STATS, "step": 1, "best": {},
        })
    play = tmp_path / "playability.toml"
    play.write_text("[mask]\n[data]\n", encoding="utf-8")
    lstats = tmp_path / "layer_stats.json"
    write_layer_stats(LAYER_STATS, lstats)
    if with_layers:
        lm = make_layer_models()
        save_checkpoint(ckpts / "layers" / "ornaments" / "best.pt", {
            "model": lm.ornaments.model.state_dict(),
            "model_config": asdict(lm.ornaments.config), "stats": STATS,
        })
    return Config.from_paths(
        tmp_path / "CustomLevels", checkpoints_dir=ckpts,
        playability_path=play, layer_stats_path=lstats,
    )


def test_load_pipeline_missing_core_checkpoint_raises(tmp_path: Path) -> None:
    cfg = Config.from_paths(tmp_path / "CustomLevels", checkpoints_dir=tmp_path / "empty")
    with pytest.raises(MissingModelsError, match="checkpoint not found"):
        load_pipeline(cfg, device="cpu")


def test_load_pipeline_records_custom_missing_layer_stats_path(tmp_path: Path) -> None:
    cfg = _setup_pack(tmp_path, with_layers=False)
    missing_stats = tmp_path / "custom" / "my_layer_stats.json"
    cfg_custom = Config.from_paths(
        cfg.custom_levels,
        checkpoints_dir=cfg.checkpoints_dir,
        playability_path=cfg.playability_path,
        layer_stats_path=missing_stats,
    )
    pipe = load_pipeline(cfg_custom, device="cpu", load_layers=True)
    assert pipe.layer_stats is None
    assert pipe.layer_stats_missing_path == missing_stats


def test_run_generate_filters_layer_warnings_by_options(tmp_path: Path) -> None:
    cfg = _setup_pack(tmp_path, with_layers=False)
    pipe = load_pipeline(cfg, device="cpu", load_layers=True)
    audio = write_audio(tmp_path / "song.wav")

    res_off = run_generate(
        pipe, audio, out_dir=tmp_path / "out1", nps=3.0, ornaments=0, lights=0,
    )
    assert not any("checkpoint" in w for w in res_off.warnings)

    res_on = run_generate(
        pipe, audio, out_dir=tmp_path / "out2", nps=3.0, ornaments=2, lights=2,
        environment="GlassDesertEnvironment",  # the only stage without shows of its own
    )
    assert any("ornaments" in w for w in res_on.warnings)
    assert any("lights-when" in w for w in res_on.warnings)
    assert res_on.lights_report is not None and res_on.lights_report["used_rules"] is True

    pipeline_to_cpu(pipe)
    pipeline_to_device(pipe, "cpu")


def test_dense_maps_on_auto_still_use_the_learned_walls(tmp_path: Path, monkeypatch) -> None:
    import bsmaker.pipeline as P
    from types import SimpleNamespace

    pipe = load_pipeline(_setup_pack(tmp_path, with_layers=False), device="cpu", load_layers=True)
    pipe.layer_models = make_layer_models()
    seen = []
    monkeypatch.setattr(P, "generate_map", lambda *a, **kw: seen.append(kw["layer_models"]) or SimpleNamespace())
    for ornaments in (None, 0):
        run_generate(pipe, tmp_path / "song.wav", out_dir=tmp_path / "o", nps=9.0, ornaments=ornaments)
    auto, off = seen
    assert auto.ornaments is None and auto.decor_when is not None and auto.decor_what is not None
    assert off.decor_when is None and off.decor_what is None


def test_run_generate_resolves_auto_flow_level(tmp_path: Path) -> None:
    cfg = _setup_pack(tmp_path, with_layers=False)
    pipe = load_pipeline(cfg, device="cpu", load_layers=False)
    audio = write_audio(tmp_path / "song.wav")
    tech = run_generate(pipe, audio, out_dir=tmp_path / "o1", nps=3.0, styles=("tech",),
                        ornaments=0)
    plain = run_generate(pipe, audio, out_dir=tmp_path / "o2", nps=3.0, ornaments=0)
    forced = run_generate(pipe, audio, out_dir=tmp_path / "o3", nps=3.0, ornaments=0, flow=0)
    assert tech.levels[0].flow_report.level == 2
    assert plain.levels[0].flow_report.level == 1
    assert forced.levels[0].flow_report.level == 0


def test_run_generate_defaults_to_balanced_style(tmp_path: Path) -> None:
    cfg = _setup_pack(tmp_path, with_layers=False)
    pipe = load_pipeline(cfg, device="cpu", load_layers=False)
    audio = write_audio(tmp_path / "song.wav")
    plain = run_generate(pipe, audio, out_dir=tmp_path / "o1", nps=3.0, ornaments=0)
    styled = run_generate(pipe, audio, out_dir=tmp_path / "o2", nps=3.0, ornaments=0,
                          styles=("dance",))
    assert plain.folder.name.endswith(", balanced]")
    assert styled.folder.name.endswith(", dance]")
