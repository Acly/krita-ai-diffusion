import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from ai_diffusion.settings import PerformancePreset, ServerMode, Setting, Settings
from ai_diffusion.style import (
    SamplerPreset,
    SamplerPresets,
    Style,
    Styles,
    StyleSettings,
    sort_recent_styles,
)
from ai_diffusion.style import legacy_map as style_legacy_map


def test_get_set():
    s = Settings()
    assert (
        s.history_size == Settings._history_size.default
        and s.server_mode == Settings._server_mode.default
    )
    s.history_size = 5
    s.server_mode = ServerMode.external
    assert s.history_size == 5 and s.server_mode == ServerMode.external


def test_restore():
    s = Settings()
    assert s.server_mode == Settings._server_mode.default

    s.history_size = 5
    s.server_mode = ServerMode.external
    s.restore()
    assert s.history_size == Settings._history_size.default and s.server_mode is ServerMode.managed


def test_save():
    original = Settings()
    original.history_size = 5
    original.server_mode = ServerMode.external
    original.performance_preset = PerformancePreset.low
    result = Settings()
    with TemporaryDirectory(dir=Path(__file__).parent) as dir:
        filepath = Path(dir) / "test_settings.json"
        original.save(filepath)
        result.load(filepath)
    assert (
        result.history_size == 5
        and result.server_mode == ServerMode.external
        and result.performance_preset == PerformancePreset.low
    )


def test_performance_preset():
    s = Settings()
    s.performance_preset = PerformancePreset.low
    assert s.batch_size == 2 and s.max_pixel_count == 2 and s.resolution_multiplier == 1


def style_is_default(style):
    return all(
        getattr(style, name) == s.default
        for name, s in StyleSettings.__dict__.items()
        if isinstance(s, Setting) and name != "name"
    )


def test_styles(tmp_path_factory):
    builtin_dir = tmp_path_factory.mktemp("builtin")
    user_dir = tmp_path_factory.mktemp("user")

    style = Style(user_dir / "test_style.json")
    style.name = "Test Style"
    style.save()

    styles = Styles(builtin_dir, user_dir)
    assert len(styles) == 1
    loaded_style = styles[0]
    assert loaded_style.filename == style.filename
    assert loaded_style.name == "Test Style"
    assert styles.find(style.filename) == loaded_style
    assert styles.find("nonexistent.json") is None
    assert style_is_default(loaded_style)


def test_style_folders(tmp_path_factory):
    builtin_dir = tmp_path_factory.mktemp("builtin")
    user_dir = tmp_path_factory.mktemp("user")

    builtin = Style(builtin_dir / "test_style.json")
    builtin.name = "Built-in Style"
    builtin.save()

    user = Style(user_dir / "test_style.json")
    user.name = "User Style"
    user.save()

    styles = Styles(builtin_dir, user_dir)
    assert len(styles) == 2
    for style in styles:
        if style.filepath == builtin.filepath:
            assert style.name == "Built-in Style"
        elif style.filepath == user.filepath:
            assert style.name == "User Style"
        else:
            assert False

    only_user = styles.filtered(show_builtin=False)
    assert len(only_user) == 1
    assert only_user[0].name == "User Style"


def test_bad_style_file(tmp_path_factory):
    builtin_dir = tmp_path_factory.mktemp("builtin")
    user_dir = tmp_path_factory.mktemp("user")

    path = user_dir / "test_style.json"
    path.write_text("bad json")
    styles = Styles(builtin_dir, user_dir)
    assert len(styles) == 1  # no error, default style inserted
    assert style_is_default(styles[0])


def test_bad_style_type():
    with TemporaryDirectory(dir=Path(__file__).parent) as dir:
        path = Path(dir) / "test_style.json"
        path.write_text(json.dumps({"cfg_scale": "bad", "sampler": "bad", "style_prompt": -1}))
        style = Style.load(path)
        assert (
            style is not None
            and style.cfg_scale == StyleSettings.cfg_scale.default
            and style.sampler == StyleSettings.sampler.default
            and style.style_prompt == StyleSettings.style_prompt.default
        )


def test_preferred_style():
    checkpoints = ["cats", "birds", "snakes"]
    style = Style(Path("test_style.json"))
    assert style.preferred_checkpoint(checkpoints) == "not-found"
    style.checkpoints = ["birds"]
    assert style.preferred_checkpoint(checkpoints) == "birds"
    style.checkpoints = ["dogs", "cats"]
    assert style.preferred_checkpoint(checkpoints) == "cats"


def test_default_style(tmp_path_factory):
    styles = Styles(tmp_path_factory.mktemp("builtin"), tmp_path_factory.mktemp("user"))
    style = styles.default
    assert style_is_default(style)


def test_duplicate_style(tmp_path_factory):
    styles = Styles(tmp_path_factory.mktemp("builtin"), tmp_path_factory.mktemp("user"))
    original = styles.create("original.json")
    original.loras.append({"name": "lora", "strength": 1.0})
    original.name = "Original"
    original.live_sampler_steps = 42

    copy = styles.create(original.filename, copy_from=original)
    assert copy.filename == "original-1.json"
    assert copy.name == "Original (Copy)"
    assert copy.loras == original.loras
    assert copy.live_sampler_steps == original.live_sampler_steps

    copy.loras[0] = {"name": "lora2", "strength": 2.0}
    assert copy.loras != original.loras


def test_sampler_presets(tmp_path_factory):
    dir = tmp_path_factory.mktemp("presets")

    builtin_file = dir / "builtin.json"
    builtin_file.write_text(
        json.dumps({
            "Builtin": {"sampler": "dpmpp_2m", "scheduler": "normal", "steps": 42, "cfg": 7.0},
        })
    )

    user_file = dir / "user.json"
    user_file.write_text(
        json.dumps({
            "User": {"sampler": "user_sampler", "scheduler": "normal", "steps": 13, "cfg": 1.0},
        })
    )

    presets = SamplerPresets(builtin_file, user_file)
    assert len(presets) == 2

    builtin = presets["Builtin"]
    assert builtin == SamplerPreset("dpmpp_2m", "normal", 42, 7.0)

    user = presets["User"]
    assert user == SamplerPreset("user_sampler", "normal", 13, 1.0)

    presets.add_missing("DDIM", 99, 2.3)
    assert len(presets) == 3
    assert presets["DDIM"] == SamplerPreset("ddim", "ddim_uniform", 99, 2.3)


@pytest.mark.parametrize("is_live", [False, True])
def test_fixed_sampler_steps(is_live):
    style = Style(Path("test_style.json"))
    style.sampler = style.live_sampler = "Qwen 2.1 Turbo - Euler"
    style.sampler_steps = style.live_sampler_steps = 42

    preset = SamplerPresets.instance()[style.sampler]
    assert preset.fixed_step_count
    assert style.get_steps(is_live) == (0, 8)


@pytest.mark.parametrize("is_live", [False, True])
def test_sampler_steps_override(is_live):
    style = Style(Path("test_style.json"))
    style.sampler_steps = style.live_sampler_steps = 42
    preset = SamplerPresets.instance()[style.live_sampler if is_live else style.sampler]
    assert not preset.fixed_step_count
    assert style.get_steps(is_live) == (preset.minimum_steps, 42)


def test_sampler_preset_conversion():
    presets = SamplerPresets()
    for old, new in style_legacy_map.items():
        assert presets[old] == presets[new]


def _make_style(tmp_path, filename: str, name: str) -> Style:
    style = Style(tmp_path / filename)
    style.name = name
    return style


def test_sort_recent_styles(tmp_path):
    a = _make_style(tmp_path, "alpha.json", "Alpha")
    b = _make_style(tmp_path, "beta.json", "Beta")
    c = _make_style(tmp_path, "gamma.json", "Gamma")
    d = _make_style(tmp_path, "delta.json", "Delta")
    all_styles = [a, b, c, d]  # alphabetical order

    # Normal case: 2 recent styles at the top
    recent, remaining = sort_recent_styles(all_styles, ["gamma.json", "alpha.json"], 2)
    assert recent == [c, a]
    assert remaining == [b, d]

    # count=0: feature disabled, all styles go to remaining
    recent, remaining = sort_recent_styles(all_styles, ["gamma.json", "alpha.json"], 0)
    assert recent == []
    assert remaining == all_styles

    # Empty recent list
    recent, remaining = sort_recent_styles(all_styles, [], 3)
    assert recent == []
    assert remaining == all_styles

    # count larger than number of recent matches
    recent, remaining = sort_recent_styles(all_styles, ["beta.json"], 5)
    assert recent == [b]
    assert remaining == [a, c, d]

    # Recent list contains a filename not in styles (silently ignored)
    recent, remaining = sort_recent_styles(all_styles, ["missing.json", "delta.json"], 3)
    assert recent == [d]
    assert remaining == [a, b, c]

    # All styles in recent list
    filenames = [s.filename for s in all_styles]
    recent, remaining = sort_recent_styles(all_styles, filenames, 10)
    assert recent == all_styles
    assert remaining == []

    # Recency order is preserved (most recent first)
    recent, remaining = sort_recent_styles(all_styles, ["delta.json", "beta.json"], 2)
    assert recent == [d, b]
    assert remaining == [a, c]
