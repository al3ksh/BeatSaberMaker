from collections import Counter

import pytest

from bsmaker.formats.layer_tokens import SUPPORTED_ENVIRONMENTS, TRAINING_ENVIRONMENTS
from bsmaker.looks import (
    ENVIRONMENT_WEIGHTS, MIN_HAND_DISTANCE, PALETTES, color_distance, resolve_look, song_key)


def test_color_distance_is_cie_lab():
    assert color_distance((0, 0, 0), (1, 1, 1)) == pytest.approx(100.0, abs=0.1)
    assert color_distance((1, 0, 0), (0, 0, 1)) == pytest.approx(176.3, abs=0.2)
    assert color_distance((0.3, 0.4, 0.5), (0.3, 0.4, 0.5)) == 0


@pytest.mark.parametrize("pal", PALETTES, ids=lambda p: p.id)
def test_palette_is_readable(pal):
    assert color_distance(pal.left, pal.right) >= MIN_HAND_DISTANCE
    for light in (pal.env_left, pal.env_right, pal.boost_left, pal.boost_right, pal.wall):
        assert max(light) >= 0.5, light
    assert pal.env_left != pal.env_right
    for hand in (pal.left, pal.right):
        assert 0.05 <= max(hand) <= 0.95, hand


def test_palette_ids_are_unique_and_every_environment_has_a_weight():
    assert len({p.id for p in PALETTES}) == len(PALETTES)
    assert set(ENVIRONMENT_WEIGHTS) == set(SUPPORTED_ENVIRONMENTS)
    assert max(ENVIRONMENT_WEIGHTS.values()) == ENVIRONMENT_WEIGHTS["DefaultEnvironment"] == 20


def test_offering_more_environments_does_not_change_the_training_ones():
    assert TRAINING_ENVIRONMENTS == (
        "DefaultEnvironment", "BigMirrorEnvironment", "NiceEnvironment", "TriangleEnvironment",
        "PanicEnvironment", "OriginsEnvironment", "DragonsEnvironment", "TimbalandEnvironment",
        "BTSEnvironment", "KaleidoscopeEnvironment")
    assert set(TRAINING_ENVIRONMENTS) < set(SUPPORTED_ENVIRONMENTS)


def test_auto_is_deterministic():
    env, pal = resolve_look("some song", "auto", "auto")
    assert resolve_look("some song", "auto", "auto") == (env, pal)
    # pinned: a changed value means every song gets a new look
    assert (env, pal.id) == ('BillieEnvironment', 'violet-white')


def test_auto_varies_and_favours_the_recommended_palettes():
    n = 4000
    looks = [resolve_look(f"song {i}", "auto", "auto", SUPPORTED_ENVIRONMENTS) for i in range(n)]
    envs = Counter(e for e, _ in looks)
    pals = Counter(p.id for _, p in looks)
    assert set(envs) == {e for e, w in ENVIRONMENT_WEIGHTS.items() if w}
    unknown_game = {resolve_look(f"song {i}", "auto", "auto")[0] for i in range(n)}
    assert set(envs) - unknown_game == {
        "BritneyEnvironment", "Monstercat2Environment", "MetallicaEnvironment", "GridEnvironment",
        "PrismEnvironment"}
    assert resolve_look("k", "HipHopEnvironment", "default")[0] == "HipHopEnvironment"
    assert set(pals) == {p.id for p in PALETTES}
    assert 0.45 < (pals["white-black"] + pals["violet-white"]) / n < 0.55
    assert min(pals["white-black"], pals["violet-white"]) > 2 * max(
        c for i, c in pals.items() if i not in ("white-black", "violet-white"))
    assert envs["DefaultEnvironment"] / n == pytest.approx(
        20 / sum(ENVIRONMENT_WEIGHTS.values()), abs=0.02)
    # the two picks are independent: one environment gets many palettes
    assert len({p.id for e, p in looks if e == "NiceEnvironment"}) == len(PALETTES)


def test_fixed_choices_and_errors():
    assert resolve_look("k", "NiceEnvironment", "default") == ("NiceEnvironment", None)
    assert resolve_look("k", "NiceEnvironment", "red-white")[1].id == "red-white"
    with pytest.raises(ValueError, match="white-black"):
        resolve_look("k", "auto", "nope")
    with pytest.raises(ValueError, match="environment"):
        resolve_look("k", "SpaceEnvironment", "auto")


def test_song_key_follows_the_file_content(tmp_path):
    a, b, c = (tmp_path / n for n in ("a.mp3", "b.mp3", "c.mp3"))
    a.write_bytes(b"x" * 3_000_000)
    b.write_bytes(b"x" * 3_000_000)
    c.write_bytes(b"x" * 2_999_999 + b"y")
    assert song_key(a) == song_key(b) != song_key(c)


def test_custom_colors_make_a_whole_palette():
    _, pal = resolve_look("", "NiceEnvironment", " Custom-C81E5A-2090E0 ")
    assert pal.id == "custom-c81e5a-2090e0"
    assert pal.left == pytest.approx((200 / 255, 30 / 255, 90 / 255))
    assert pal.right == pytest.approx((32 / 255, 144 / 255, 224 / 255))
    # lights and walls are bright and stay on the side of their hand
    for near, far, lit in ((pal.left, pal.right, pal.env_left), (pal.right, pal.left, pal.env_right)):
        assert max(lit) == 1.0
        assert color_distance(near, lit) < color_distance(far, lit)
    assert max(pal.wall) > 0.8


def test_custom_white_and_black_stay_playable():
    _, pal = resolve_look("", "NiceEnvironment", "custom-ffffff-000000")
    assert max(pal.left) < 0.9  # the arrow is white
    assert min(pal.right) >= 0.10  # a bomb is darker
    for lit in (pal.env_left, pal.env_right, pal.boost_left, pal.boost_right, pal.wall):
        assert max(lit) > 0.6
    assert color_distance(pal.env_left, pal.env_right) > 30


@pytest.mark.parametrize("name", ["custom", "custom-fff-000", "custom-ffffff", "custom-gggggg-000000"])
def test_bad_custom_colors(name):
    with pytest.raises(ValueError):
        resolve_look("", "NiceEnvironment", name)


def test_auto_takes_only_environments_the_game_has():
    old_game = ("DefaultEnvironment", "NiceEnvironment", "HipHopEnvironment")
    for i in range(200):
        free = resolve_look(f"song {i}", "auto", "auto")
        env, pal = resolve_look(f"song {i}", "auto", "auto", old_game)
        assert env in ("DefaultEnvironment", "NiceEnvironment")
        assert pal == free[1]
        if free[0] in old_game:
            assert env == free[0]
    assert resolve_look("song", "auto", "auto", ())[0] == "DefaultEnvironment"
