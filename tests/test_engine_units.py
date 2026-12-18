"""Unit tests for engine helpers and config validation (no model files needed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from facereel.config import FaceReelConfig, load_config
from facereel.errors import ConfigError, ModelError
from facereel.face_engine import OFFICIAL_AUTO_DET_SIZES, EngineInfo, _parse_det_size
from facereel.model_store import _zip_has_required_onxx, insightface_model_ready


class TestDetSizeParsing:
    def test_auto_follows_official_default(self):
        assert OFFICIAL_AUTO_DET_SIZES == ((128, 128), (640, 640))
        for value in ("auto", "AUTO", None):
            prep, display = _parse_det_size(value)
            assert prep is None  # FaceAnalysis.prepare(det_size=None) => official Auto
            assert display == [[128, 128], [640, 640]]

    def test_int_shorthand(self):
        assert _parse_det_size(640) == ((640, 640), [[640, 640]])

    def test_single_pair_and_multi_pair(self):
        assert _parse_det_size([320, 480]) == ((320, 480), [[320, 480]])
        assert _parse_det_size([[128, 128], [640, 640]]) == (
            [(128, 128), (640, 640)], [[128, 128], [640, 640]],
        )

    def test_invalid(self):
        with pytest.raises(ModelError):
            _parse_det_size("huge")
        with pytest.raises(ModelError):
            _parse_det_size([[1, 2, 3]])


class TestConfigValidation:
    def test_default_config_uses_official_auto_det_size(self, tmp_path):
        cfg = load_config(None, base_dir=tmp_path)
        assert cfg.data["models"]["insightface"]["det_size"] == "auto"
        assert cfg.data["runtime"]["providers"] == ["CPUExecutionProvider"]

    @pytest.mark.parametrize("value", ["auto", 640, [640, 640], [[128, 128], [640, 640]]])
    def test_valid_det_sizes(self, tmp_path, value):
        data = load_config(None, base_dir=tmp_path).data
        data["models"]["insightface"]["det_size"] = value
        cfg = FaceReelConfig(data=data, base_dir=tmp_path)
        cfg2 = load_config(None, base_dir=tmp_path)  # defaults still valid
        assert cfg2.backend == "insightface"

    @pytest.mark.parametrize("value", ["big", 10, 5000, [100, 100], [[128, 128], [10, 10]], [1, 2, 3]])
    def test_invalid_det_sizes_rejected(self, tmp_path, value):
        import copy

        from facereel.config import validate_config

        data = copy.deepcopy(load_config(None, base_dir=tmp_path).data)
        data["models"]["insightface"]["det_size"] = value
        with pytest.raises(ConfigError):
            validate_config(data)

    def test_threshold_order_and_providers(self, tmp_path):
        import copy

        from facereel.config import validate_config

        base = load_config(None, base_dir=tmp_path).data
        bad = copy.deepcopy(base)
        bad["thresholds"]["insightface_buffalo_l"]["candidate_threshold"] = 0.9
        with pytest.raises(ConfigError):
            validate_config(bad)
        bad2 = copy.deepcopy(base)
        bad2["runtime"]["providers"] = []
        with pytest.raises(ConfigError):
            validate_config(bad2)


def test_engine_info_to_dict_accepts_both_det_size_shapes():
    flat = EngineInfo("b", "m", "k", 4, [], ["CPU"], [640, 640], None).to_dict()
    nested = EngineInfo("b", "m", "k", 4, [], ["CPU"], [[128, 128], [640, 640]], None).to_dict()
    assert flat["det_size"] == [[640, 640]]
    assert nested["det_size"] == [[128, 128], [640, 640]]


def test_zip_requirement_check(tmp_path):
    import zipfile

    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("det_10g.onnx", b"x" * 2048)
        zf.writestr("w600k_r50.onnx", b"y" * 2048)
    assert _zip_has_required_onxx(good, "buffalo_l")
    partial = tmp_path / "partial.zip"
    with zipfile.ZipFile(partial, "w") as zf:
        zf.writestr("det_10g.onnx", b"x" * 2048)
    assert not _zip_has_required_onxx(partial, "buffalo_l")
    broken = tmp_path / "broken.zip"
    broken.write_bytes(b"not a zip")
    assert not _zip_has_required_onxx(broken, "buffalo_l")
    assert not insightface_model_ready(tmp_path / "root", "buffalo_l")
