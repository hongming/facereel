"""Configuration loading, validation and path resolution."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigError

DEFAULT_CONFIG: dict[str, Any] = {
    "models": {
        "root": "models/insightface",
        "backend": "insightface",
        "insightface": {
            "name": "buffalo_l",
            "allowed_modules": ["detection", "recognition"],
            # Official FaceAnalysis 2.2 default: "auto" -> 128x128 + 640x640.
            "det_size": "auto",
            "det_thresh": 0.5,
        },
        "opencv": {
            "yunet_model": "models/opencv/face_detection_yunet_2023mar.onnx",
            "sface_model": "models/opencv/face_recognition_sface_2021dec.onnx",
            "score_threshold": 0.6,
            "nms_threshold": 0.3,
            "top_k": 5000,
        },
    },
    "runtime": {"providers": ["CPUExecutionProvider"]},
    "reference": {
        "max_photos": 10,
        "min_blur_laplacian": 12.0,
        "reject_severely_blurred": True,
    },
    "thresholds": {
        "insightface_buffalo_l": {
            "candidate_threshold": 0.35,
            "strong_match_threshold": 0.50,
        },
        "opencv_sface": {
            "candidate_threshold": 0.30,
            "strong_match_threshold": 0.42,
        },
    },
    "search": {
        "sample_fps": 2,
        "merge_gap_seconds": 2.0,
        "minimum_hits": 2,
        "clip_padding_before": 3.0,
        "clip_padding_after": 3.0,
        "export_clips": False,
        "preview_max_dimension": 1600,
        "thumbnail_width": 640,
    },
    "output": {"dir": "output"},
    # Baidu Netdisk Open Platform (remote media source). Credentials and OAuth
    # tokens are never stored here: app keys come from environment variables and
    # the user token is kept in a 0600 file outside the project.
    "baidu": {
        "scope": "basic,netdisk",
        "redirect_uri": "oob",
        "timeout_seconds": 60,
        "list_limit": 1000,
        "max_files": 1000,
        "max_directories": 200,
        "max_file_gb": 4,
        "max_total_gb": 10,
        "download_workers": 4,
        "keep_cache": False,
    },
}

VALID_BACKENDS = ("insightface", "opencv")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_det_size(value: Any) -> None:
    """Accept official FaceAnalysis det_size forms: 'auto'/null, int, (w,h) or [(w,h), ...]."""
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return

    def _ok_dim(v: Any) -> bool:
        return isinstance(v, int) and not isinstance(v, bool) and 160 <= v <= 2048

    if isinstance(value, int) and not isinstance(value, bool):
        if not _ok_dim(value):
            raise ConfigError("models.insightface.det_size 整数形式需在 160–2048 之间")
        return
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        if not all(_ok_dim(v) for v in value):
            raise ConfigError("models.insightface.det_size 的每个维度需在 160–2048 之间")
        return
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
        for item in value:
            if not all(_ok_dim(v) for v in item):
                raise ConfigError("models.insightface.det_size 的每个维度需在 160–2048 之间")
        return
    raise ConfigError(
        "models.insightface.det_size 需为 \"auto\"、整数（如 640）、[宽, 高]，或 [[宽, 高], ...] 多尺度列表"
    )


def validate_config(data: dict[str, Any]) -> None:
    """Validate the merged configuration and raise ConfigError on problems."""
    try:
        models = data["models"]
        runtime = data["runtime"]
        reference = data["reference"]
        thresholds = data["thresholds"]
        search = data["search"]
        output = data["output"]
    except (KeyError, TypeError) as exc:  # pragma: no cover - defensive
        raise ConfigError(f"配置缺少必要字段: {exc}") from exc

    backend = models.get("backend")
    if backend not in VALID_BACKENDS:
        raise ConfigError(f"models.backend 必须是 {VALID_BACKENDS} 之一，当前为 {backend!r}")

    providers = runtime.get("providers")
    if not isinstance(providers, list) or not providers or not all(isinstance(p, str) and p for p in providers):
        raise ConfigError("runtime.providers 必须是非空的 Execution Provider 名称列表")

    if backend == "insightface":
        ic = models.get("insightface", {})
        _validate_det_size(ic.get("det_size", "auto"))
        if not _is_number(ic.get("det_thresh", 0.5)) or not 0.0 <= float(ic["det_thresh"]) <= 1.0:
            raise ConfigError("models.insightface.det_thresh 需在 0–1 之间")
        if not isinstance(ic.get("name"), str) or not ic["name"]:
            raise ConfigError("models.insightface.name 不能为空")

    if not isinstance(thresholds, dict) or not thresholds:
        raise ConfigError("thresholds 必须按模型分别配置")
    for model_key, cfg in thresholds.items():
        if not isinstance(cfg, dict):
            raise ConfigError(f"thresholds.{model_key} 必须是映射")
        cand = cfg.get("candidate_threshold")
        strong = cfg.get("strong_match_threshold")
        if not _is_number(cand) or not _is_number(strong):
            raise ConfigError(f"thresholds.{model_key} 需要数值型的 candidate_threshold 和 strong_match_threshold")
        if not (-1.0 <= float(cand) <= 1.0 and -1.0 <= float(strong) <= 1.0):
            raise ConfigError(f"thresholds.{model_key} 的阈值必须在 -1 到 1 之间（余弦相似度）")
        if float(cand) > float(strong):
            raise ConfigError(
                f"thresholds.{model_key}: candidate_threshold ({cand}) 不能大于 strong_match_threshold ({strong})"
            )

    try:
        max_photos = int(reference["max_photos"])
    except (TypeError, ValueError) as exc:
        raise ConfigError("reference.max_photos 必须是整数") from exc
    if max_photos < 1:
        raise ConfigError("reference.max_photos 必须 >= 1")
    if not _is_number(reference.get("min_blur_laplacian")) or float(reference["min_blur_laplacian"]) < 0:
        raise ConfigError("reference.min_blur_laplacian 必须是非负数")

    fps = search.get("sample_fps")
    if not _is_number(fps) or not 0.1 <= float(fps) <= 30:
        raise ConfigError("search.sample_fps 需在 0.1–30 之间")
    for key in ("merge_gap_seconds", "clip_padding_before", "clip_padding_after"):
        if not _is_number(search.get(key)) or float(search[key]) < 0:
            raise ConfigError(f"search.{key} 必须是非负数")
    if not isinstance(search.get("minimum_hits"), int) or isinstance(search.get("minimum_hits"), bool) or search["minimum_hits"] < 1:
        raise ConfigError("search.minimum_hits 必须是 >= 1 的整数")
    for key in ("preview_max_dimension", "thumbnail_width"):
        if not isinstance(search.get(key), int) or search[key] < 64:
            raise ConfigError(f"search.{key} 必须是 >= 64 的整数")
    if not isinstance(output.get("dir"), str) or not output["dir"]:
        raise ConfigError("output.dir 不能为空")

    baidu = data.get("baidu", {})
    if not isinstance(baidu, dict):
        raise ConfigError("baidu 配置必须是映射")
    for key in ("max_files", "max_directories", "list_limit"):
        val = baidu.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            raise ConfigError(f"baidu.{key} 必须是 >= 1 的整数")
    if int(baidu["list_limit"]) > 1000:
        raise ConfigError("baidu.list_limit 不能超过 1000（开放平台单页上限）")
    for key in ("max_file_gb", "max_total_gb", "timeout_seconds"):
        val = baidu.get(key)
        if not _is_number(val) or float(val) <= 0:
            raise ConfigError(f"baidu.{key} 必须是正数")
    dw = baidu.get("download_workers")
    if not isinstance(dw, int) or isinstance(dw, bool) or not (1 <= dw <= 8):
        raise ConfigError("baidu.download_workers 必须是 1–8 的整数")
    if not isinstance(baidu.get("keep_cache"), bool):
        raise ConfigError("baidu.keep_cache 必须是 true/false")
    if not isinstance(baidu.get("scope"), str) or not baidu["scope"].strip():
        raise ConfigError("baidu.scope 不能为空")
    if not isinstance(baidu.get("redirect_uri"), str) or not baidu["redirect_uri"].strip():
        raise ConfigError("baidu.redirect_uri 不能为空")


@dataclass
class FaceReelConfig:
    """Loaded configuration with resolved paths."""

    data: dict[str, Any]
    base_dir: Path
    path: Path | None = None
    _warnings: list[str] = field(default_factory=list)

    def section(self, name: str) -> dict[str, Any]:
        return self.data[name]

    def resolve(self, value: str | Path) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    @property
    def models_root(self) -> Path:
        return self.resolve(self.data["models"]["root"])

    @property
    def output_dir(self) -> Path:
        return self.resolve(self.data["output"]["dir"])

    @property
    def backend(self) -> str:
        return self.data["models"]["backend"]

    @property
    def providers(self) -> list[str]:
        return list(self.data["runtime"]["providers"])

    def threshold_entry(self, model_key: str) -> dict[str, Any] | None:
        entry = self.data["thresholds"].get(model_key)
        return copy.deepcopy(entry) if isinstance(entry, dict) else None

    def opencv_paths(self) -> tuple[Path, Path]:
        cfg = self.data["models"]["opencv"]
        return self.resolve(cfg["yunet_model"]), self.resolve(cfg["sface_model"])

    def public_dict(self) -> dict[str, Any]:
        """Config values safe to embed in reports (no machine-specific secrets)."""
        return copy.deepcopy(self.data)


def load_config(config_path: str | Path | None = None, base_dir: str | Path | None = None) -> FaceReelConfig:
    """Load YAML config, merge over defaults and validate.

    ``base_dir`` is the directory relative paths in config resolve against.
    When a config file is given, its parent directory is the default base dir.
    """
    if config_path is not None:
        path = Path(config_path).expanduser()
        if not path.is_absolute():
            path = (Path.cwd() / path).resolve()
        if not path.exists():
            raise ConfigError(f"配置文件不存在: {path}")
        base = Path(base_dir).expanduser().resolve() if base_dir is not None else path.parent
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"配置文件不是有效的 YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError("配置文件顶层必须是映射（key: value）")
        data = deep_merge(DEFAULT_CONFIG, raw)
        validate_config(data)
        return FaceReelConfig(data=data, base_dir=base, path=path)

    base = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd().resolve()
    default_file = base / "config.yaml"
    if default_file.exists():
        return load_config(default_file, base_dir=base)
    data = copy.deepcopy(DEFAULT_CONFIG)
    validate_config(data)
    return FaceReelConfig(data=data, base_dir=base, path=None)
