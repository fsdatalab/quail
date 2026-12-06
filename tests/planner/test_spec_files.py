"""The TOML spec files: every built-in loads, and a variant reads its base."""

import re
import tomllib

import pytest

from quail.specs import DEVICES, MODELS
from quail.specs.loading import DATA, read_models

COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def _write(directory, name, text):
    (directory / f"{name}.toml").write_text(text)


SMALL = """\
name = "small"
params = 1e9
layers = 2
hidden = 8
num_q_heads = 1
num_kv_heads = 1
d_head = 8
ffn_width = 16
w_bytes = 1
"""


def test_a_variant_keeps_its_base_fields_and_changes_its_own(tmp_path):
    _write(tmp_path, "small", SMALL)
    _write(tmp_path, "small-bf16", 'base = "small"\nname = "small-bf16"\nw_bytes = 2\n')
    models = read_models(tmp_path)
    assert models["small-bf16"].layers == 2
    assert models["small-bf16"].w_bytes == 2.0
    assert models["small"].w_bytes == 1.0


def test_every_built_in_model_loads_with_its_file_name():
    model_files = {path.stem for path in (DATA / "models").glob("*.toml")}
    device_files = {path.stem for path in (DATA / "devices").glob("*.toml")}
    assert model_files
    assert device_files
    assert set(MODELS) == model_files
    assert set(DEVICES) == device_files
    assert all(name == spec.name for name, spec in MODELS.items())
    assert all(name == spec.name for name, spec in DEVICES.items())


def test_every_built_in_model_pins_a_commit_sha():
    for name, spec in MODELS.items():
        assert spec.hf_name, f"{name}: built-in model spec must set hf_name"
        assert COMMIT_SHA.fullmatch(spec.revision), (
            f"{name}: pin revision to a 40-char commit SHA, got {spec.revision!r}"
        )
        if spec.sae is not None:
            assert spec.sae.hf_name, f"{name}: built-in SAE spec must set hf_name"
            assert COMMIT_SHA.fullmatch(spec.sae.revision), (
                f"{name}: pin sae.revision to a 40-char commit SHA, "
                f"got {spec.sae.revision!r}"
            )
        own = tomllib.loads((DATA / "models" / f"{name}.toml").read_text())
        assert ("hf_name" in own) == ("revision" in own), (
            f"{name}: a spec file sets hf_name and revision together, "
            "never one from its base"
        )


def test_a_misspelled_field_or_a_file_named_for_another_spec_is_refused(tmp_path):
    (tmp_path / "typo").mkdir()
    _write(tmp_path / "typo", "typo", 'name = "typo"\nlayerz = 3\n')
    with pytest.raises(ValueError, match="layerz"):
        read_models(tmp_path / "typo")

    (tmp_path / "renamed").mkdir()
    _write(tmp_path / "renamed", "one", 'name = "two"\n')
    with pytest.raises(ValueError, match="names another spec"):
        read_models(tmp_path / "renamed")
