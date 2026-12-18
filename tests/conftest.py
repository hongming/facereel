"""Shared synthetic fixtures. No real people's photos are downloaded or used."""

from __future__ import annotations

import hashlib
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
from PIL import Image

from facereel.config import FaceReelConfig, load_config
from facereel.face_engine import (
    ALIGNED_SIZE,
    AnalysisResult,
    AnalysisTimings,
    DetectedFace,
    EngineInfo,
    normalize_vector,
)
from facereel.ffmpeg_utils import find_ffmpeg
from facereel.matcher import Thresholds

REFERENCE_SIM_BASE = "insightface_buffalo_l"


def vec_with_similarity(sim: float, dim: int = 4) -> np.ndarray:
    """Unit vector whose cosine similarity to e0 is exactly ``sim``."""
    s = float(np.clip(sim, -1.0, 1.0))
    v = np.zeros(dim, dtype=np.float32)
    v[0] = s
    if dim > 1:
        v[1] = math.sqrt(max(0.0, 1.0 - s * s))
    return normalize_vector(v)


def make_face(
    bbox: tuple[float, float, float, float] = (10.0, 10.0, 110.0, 130.0),
    similarity: float = 0.9,
    det_score: float = 0.99,
    blur: float = 120.0,
    dim: int = 4,
) -> DetectedFace:
    return DetectedFace(
        bbox=tuple(float(v) for v in bbox),  # type: ignore[arg-type]
        det_score=float(det_score),
        landmarks=np.zeros((5, 2), dtype=np.float32),
        embedding=vec_with_similarity(similarity, dim),
        blur_laplacian=float(blur),
    )


def make_thresholds(
    candidate: float = 0.35, strong: float = 0.50, model_key: str = REFERENCE_SIM_BASE
) -> Thresholds:
    return Thresholds(model_key=model_key, candidate_threshold=candidate, strong_match_threshold=strong)


class FakeEngine:
    """Deterministic stand-in for a real face engine (no ONNX, no images needed)."""

    def __init__(
        self,
        faces_for: Callable[[np.ndarray], list[DetectedFace]] | None = None,
        *,
        embedding_dim: int = 4,
        model_key: str = REFERENCE_SIM_BASE,
        backend: str = "insightface",
        model_name: str = "FakeEngine",
        load_seconds: float = 0.01,
    ) -> None:
        self.info = EngineInfo(
            backend=backend,
            model_name=model_name,
            model_key=model_key,
            embedding_dim=embedding_dim,
            providers_requested=["CPUExecutionProvider"],
            providers_active=["CPUExecutionProvider"],
            det_size=[640, 640],
            model_dir="fake-models",
            load_seconds=load_seconds,
            warmup_seconds=0.001,
        )
        self._faces_for = faces_for or (lambda image: [])
        self._loaded = False
        self.analyze_calls = 0

    @property
    def loaded(self) -> bool:
        return self._loaded

    @property
    def model_key(self) -> str:
        return self.info.model_key

    def load(self) -> None:
        self._loaded = True

    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        self.analyze_calls += 1
        faces = list(self._faces_for(image_bgr))
        return AnalysisResult(
            faces=faces,
            timings=AnalysisTimings(detect_seconds=0.0002, extract_seconds=0.0003, quality_seconds=0.0001),
            image_width=int(image_bgr.shape[1]),
            image_height=int(image_bgr.shape[0]),
        )


class BrightnessEngine(FakeEngine):
    """Maps synthetic solid-colour video frames to deterministic faces.

    white  -> one strong face  (cosine 0.90)
    gray   -> one review face  (cosine 0.43)
    black  -> no faces
    """

    def __init__(self, white_similarity: float = 0.90) -> None:
        self.white_similarity = float(white_similarity)
        super().__init__(faces_for=self._from_image)

    def _from_image(self, img: np.ndarray) -> list[DetectedFace]:
        mean = float(img.mean())
        if mean > 180.0:
            # white_similarity=1.0 makes this face exactly the e0 reference vector.
            return [make_face(bbox=(60, 40, 160, 160), similarity=self.white_similarity, det_score=0.98, blur=130.0)]
        if 90.0 < mean < 170.0:
            return [make_face(bbox=(70, 50, 150, 150), similarity=0.43, det_score=0.95, blur=95.0)]
        return []


def save_solid_image(path: Path, size: tuple[int, int] = (320, 240), color: tuple[int, int, int] = (120, 140, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def make_reference(engine: FakeEngine, tmp_path: Path, n_photos: int = 1) -> Path:
    """Create a reference dir whose faces (via engine) have cosine 1.0 to e0."""
    ref_dir = tmp_path / "reference" / "person_test"
    ref_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_photos):
        # Vary the stored size so MapEngine can return the right face.
        save_solid_image(ref_dir / f"ref_{i:02d}.jpg", (200 + i, 200), (200, 200, 200))
    return ref_dir


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_color_video(
    path: Path,
    segments: list[tuple[str, float]],
    *,
    fps: int = 30,
    size: str = "320x240",
    audio: bool = False,
    video_codec: str = "libx264",
    extra_output_args: list[str] | None = None,
) -> Path:
    """Build a synthetic test video from solid-colour segments with local FFmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for color, dur in segments:
        cmd += ["-f", "lavfi", "-i", f"color=c={color}:s={size}:r={fps}:d={dur}"]
    n = len(segments)
    inputs = "".join(f"[{i}:v]" for i in range(n))
    graph = f"{inputs}concat=n={n}:v=1:a=0,format=yuv420p[v]"
    total = sum(d for _, d in segments)
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={total}"]
        cmd += ["-filter_complex", graph, "-map", "[v]", "-map", f"{n}:a", "-c:a", "aac", "-b:a", "128k", "-shortest"]
    else:
        cmd += ["-filter_complex", graph, "-map", "[v]"]
    cmd += ["-c:v", video_codec, "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if extra_output_args:
        cmd += extra_output_args
    cmd += [str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"test video generation failed: {proc.stderr[-500:]}")
    return path


@pytest.fixture
def cfg(tmp_path: Path) -> FaceReelConfig:
    """Default config with all relative dirs rooted in a temp directory."""
    return load_config(None, base_dir=tmp_path)
