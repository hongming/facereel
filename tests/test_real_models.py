"""Real-model tests (InsightFace 2.2 buffalo_l). Skipped automatically if weights are absent.

These load the official ONNX models and run a blank-frame inference; they do not
use any real person's photo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from facereel.config import load_config
from facereel.face_engine import InsightFaceEngine, create_engine, describe_runtime
from facereel.model_store import insightface_model_ready

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"


def _cfg():
    return load_config(CONFIG_PATH, base_dir=ROOT)


def _model_ready() -> bool:
    cfg = _cfg()
    name = cfg.data["models"]["insightface"]["name"]
    return insightface_model_ready(cfg.models_root, name)


pytestmark = [
    pytest.mark.real_models,
    pytest.mark.skipif(not _model_ready(), reason="buffalo_l weights not present under models/insightface"),
]


def test_real_insightface_22_loads_on_cpu_and_runs_blank_inference():
    cfg = _cfg()
    engine = create_engine(cfg)
    info = engine.info
    assert info.backend == "insightface"
    assert info.model_key == "insightface_buffalo_l"
    assert info.embedding_dim == 512
    assert "CPUExecutionProvider" in info.providers_active
    assert info.providers_active == ["CPUExecutionProvider"]
    assert info.providers_requested == ["CPUExecutionProvider"]
    assert info.det_size == [[128, 128], [640, 640]]  # official 2.2 Auto det size
    assert info.load_seconds > 0 and info.warmup_seconds > 0
    assert Path(info.model_dir).is_dir()

    result = engine.analyze(np.zeros((320, 320, 3), dtype=np.uint8))
    assert result.faces == []
    assert result.image_width == 320 and result.image_height == 320
    assert result.timings.detect_seconds > 0
    # Recognition model output dimension was validated by the zero-blob warm-up.
    assert info.to_dict()["embedding_dim"] == 512


def test_runtime_providers_are_reported_and_coreml_is_not_forced(monkeypatch):
    cfg = _cfg()
    runtime = describe_runtime(cfg)
    assert "onnxruntime_available_providers" in runtime
    assert "CPUExecutionProvider" in runtime["onnxruntime_available_providers"]
    assert isinstance(runtime["coreml_available"], bool)
    assert runtime["providers_selected"] == ["CPUExecutionProvider"]
    assert runtime["ort_disable_telemetry"] is True


def test_insightface_engine_with_explicit_640_det_size(tmp_path):
    import yaml

    data = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    data["models"]["root"] = str(_cfg().models_root)
    data["models"]["insightface"]["det_size"] = 640
    data["output"]["dir"] = str(tmp_path / "output")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cfg = load_config(cfg_path, base_dir=tmp_path)
    engine = InsightFaceEngine(cfg)
    engine.load()
    assert engine.info.det_size == [[640, 640]]
    assert engine.info.providers_active == ["CPUExecutionProvider"]
    assert engine.info.embedding_dim == 512
