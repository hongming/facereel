"""Tests for the live preview prototype (multi-person, no real camera/FFmpeg)."""

from __future__ import annotations

import io
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from facereel import live
from facereel.cli import build_parser
from facereel.config import load_config
from facereel.errors import LiveError
from facereel.face_engine import DetectedFace, normalize_vector
from tests.conftest import BrightnessEngine, FakeEngine, save_solid_image


class FakeProc:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.stdout = io.BytesIO(b"".join(f.tobytes() for f in frames))
        self.stderr = io.BytesIO(b"")
        self.terminated = False

    def poll(self) -> int:
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _solid_bgr(w: int, h: int, value: int) -> np.ndarray:
    return np.full((h, w, 3), value, dtype=np.uint8)


def test_build_capture_command_camera_and_rtsp(monkeypatch):
    monkeypatch.setattr(live, "find_ffmpeg", lambda: "/opt/bin/ffmpeg")
    cam = live.build_capture_command("0", width=1280, height=720, sample_fps=2.0)
    assert cam[0] == "/opt/bin/ffmpeg"
    assert "-f" in cam and "avfoundation" in cam
    assert "nv12" in cam
    assert "1280x720" in cam
    assert "0:none" in cam
    assert any("fps=2.0" in a for a in cam)
    assert "-f" in cam and "rawvideo" in cam
    assert cam[-3:] == ["-pix_fmt", "bgr24", "pipe:1"]

    rtsp = live.build_capture_command(
        "rtsp://user:pass@example.local/stream1", width=640, height=360, sample_fps=1.0
    )
    assert "-rtsp_transport" in rtsp and "tcp" in rtsp
    assert "rtsp://user:pass@example.local/stream1" in rtsp
    assert "fps=1.0" in " ".join(rtsp)


def test_run_live_marks_target_and_saves_snapshot(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(live, "find_ffmpeg", lambda: "/opt/bin/ffmpeg")
    ref_dir = tmp_path / "reference" / "person_test"
    save_solid_image(ref_dir / "ref.jpg", (200, 200), (210, 210, 210))
    engine = BrightnessEngine(white_similarity=1.0)
    w, h = 320, 240
    frames = [
        _solid_bgr(w, h, 255),  # white -> face matches reference (strong)
        _solid_bgr(w, h, 0),    # black -> no face
    ]
    config = load_config(base_dir=Path.cwd())
    stats = live.run_live(
        reference_dir=ref_dir,
        source="0",
        config=config,
        width=w,
        height=h,
        sample_fps=2.0,
        show=False,
        output_dir=tmp_path / "live",
        max_snapshots=2,
        engine=engine,
        popen_factory=lambda *a, **k: FakeProc(frames),
        log=lambda _msg: None,
    )
    assert stats.frames == 2
    assert stats.faces_total == 1
    assert stats.hit_frames == 1
    assert stats.strong_frames == 1
    assert stats.best_similarity is not None and stats.best_similarity > 0.99
    assert (tmp_path / "live" / "latest_hit.jpg").is_file()
    assert len(stats.snapshots) == 1
    assert engine.analyze_calls >= 3  # reference photo + 2 live frames


def test_run_live_raises_on_empty_stream(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(live, "find_ffmpeg", lambda: "/opt/bin/ffmpeg")
    ref_dir = tmp_path / "reference" / "person_test"
    save_solid_image(ref_dir / "ref.jpg", (200, 200), (210, 210, 210))
    config = load_config(base_dir=Path.cwd())
    with pytest.raises(LiveError, match="没有产生任何可用画面"):
        live.run_live(
            reference_dir=ref_dir,
            source="0",
            config=config,
            width=320,
            height=240,
            show=False,
            save_snapshots=False,
            engine=BrightnessEngine(white_similarity=1.0),
            popen_factory=lambda *a, **k: FakeProc([]),
            log=lambda _msg: None,
        )


def _face(bbox: tuple[float, float, float, float], vec: list[float]) -> DetectedFace:
    return DetectedFace(
        bbox=bbox,
        det_score=0.98,
        landmarks=None,
        embedding=normalize_vector(vec),
        blur_laplacian=120.0,
    )


class TwoPersonEngine(FakeEngine):
    """Synthetic 1:N scene driven by solid-colour images.

    - white (mean > 250)       -> person_a reference vector e0
    - light grey (200..250)    -> person_b reference vector (default e1)
    - mid grey (100..180)      -> live frame: e0 (left) and e1 (right); or one face
    - anything else            -> no faces
    """

    def __init__(self, *, second_embedding: list[float] | None = None, single_live: bool = False) -> None:
        second = second_embedding if second_embedding is not None else [0.0, 1.0, 0.0, 0.0]
        self.second_vector = normalize_vector(second)
        self.single_live = single_live
        super().__init__(faces_for=self._from_image, embedding_dim=4)

    def _from_image(self, img: np.ndarray) -> list[DetectedFace]:
        mean = float(img.mean())
        if mean > 250.0:
            return [_face((20, 20, 90, 110), [1.0, 0.0, 0.0, 0.0])]
        if 200.0 < mean <= 250.0:
            return [_face((20, 20, 90, 110), self.second_vector.tolist())]
        if 100.0 < mean < 180.0:
            faces = [_face((40, 80, 120, 180), [1.0, 0.0, 0.0, 0.0])]
            if not self.single_live:
                faces.append(_face((190, 80, 280, 180), [0.0, 1.0, 0.0, 0.0]))
            return faces
        return []


def _pick_green_near(img: np.ndarray, x: int, y: int, radius: int = 3) -> bool:
    patch = img[y - radius:y + radius + 1, x - radius:x + radius + 1].astype(int)
    b, g, r = patch[..., 0], patch[..., 1], patch[..., 2]
    return bool(np.any((g > 140) & (g > r + 40) & (g > b + 40)))


def test_live_parser_accepts_parent_reference_and_margin():
    a = build_parser().parse_args(["live", "--reference", "data/reference", "--match-margin", "0.08"])
    assert a.reference == "data/reference" and a.match_margin == 0.08
    b = build_parser().parse_args(["live", "--reference", "data/reference/person_001"])
    assert b.match_margin == 0.05


def test_run_live_multi_person_draws_two_boxes_and_labels(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(live, "find_ffmpeg", lambda: "/opt/bin/ffmpeg")
    root = tmp_path / "reference"
    save_solid_image(root / "person_a" / "ref.jpg", (200, 200), (255, 255, 255))
    save_solid_image(root / "person_b" / "ref.jpg", (200, 200), (230, 230, 230))
    engine = TwoPersonEngine()
    w, h = 320, 240
    frames = [
        _solid_bgr(w, h, 128),  # both faces: left -> person_a, right -> person_b
        _solid_bgr(w, h, 0),    # black -> no faces
    ]
    config = load_config(base_dir=Path.cwd())
    stats = live.run_live(
        reference_dir=root,
        source="0",
        config=config,
        width=w,
        height=h,
        sample_fps=2.0,
        show=False,
        output_dir=tmp_path / "live",
        max_snapshots=2,
        engine=engine,
        popen_factory=lambda *a, **k: FakeProc(frames),
        log=lambda _msg: None,
    )
    assert stats.person_ids == ["person_a", "person_b"]
    assert stats.frames == 2
    assert stats.faces_total == 2
    assert stats.hit_frames == 1
    assert stats.strong_frames == 1 and stats.review_frames == 0
    assert stats.hit_faces == 2
    assert stats.strong_faces == 2 and stats.review_faces == 0 and stats.ambiguous_faces == 0
    assert stats.best_similarity is not None and stats.best_similarity > 0.99
    pa, pb = stats.per_person["person_a"], stats.per_person["person_b"]
    assert (pa.hit_faces, pa.strong_faces, pa.best_similarity is not None) == (1, 1, True)
    assert (pb.hit_faces, pb.strong_faces, pb.best_similarity is not None) == (1, 1, True)
    assert pa.best_similarity > 0.99 and pb.best_similarity > 0.99
    assert len(stats.snapshots) == 1
    assert engine.analyze_calls == 4  # 2 reference photos + 2 live frames
    assert "person_ids" in stats.to_dict() and "per_person" in stats.to_dict()

    saved = cv2.imread(str(tmp_path / "live" / "latest_hit.jpg"))
    assert saved is not None and saved.shape[:2] == (h, w)
    # Both face boxes were drawn in the strong-match green (near each left border).
    assert _pick_green_near(saved, 40, 130)
    assert _pick_green_near(saved, 190, 130)


@pytest.mark.parametrize(("margin", "ambiguous"), [(0.10, True), (0.01, False)])
def test_run_live_margin_downgrades_close_templates(
    monkeypatch, tmp_path: Path, margin: float, ambiguous: bool
):
    monkeypatch.setattr(live, "find_ffmpeg", lambda: "/opt/bin/ffmpeg")
    root = tmp_path / "reference"
    save_solid_image(root / "person_a" / "ref.jpg", (200, 200), (255, 255, 255))
    save_solid_image(root / "person_b" / "ref.jpg", (200, 200), (230, 230, 230))
    # person_b template is cosine 0.95 to person_a -> live face margin is 0.05.
    second = [0.95, math.sqrt(1.0 - 0.95 ** 2), 0.0, 0.0]
    engine = TwoPersonEngine(second_embedding=second, single_live=True)
    config = load_config(base_dir=Path.cwd())
    stats = live.run_live(
        reference_dir=root,
        source="0",
        config=config,
        width=320,
        height=240,
        show=False,
        save_snapshots=False,
        match_margin=margin,
        engine=engine,
        popen_factory=lambda *a, **k: FakeProc([_solid_bgr(320, 240, 128)]),
        log=lambda _msg: None,
    )
    assert stats.hit_faces == 1
    assert stats.ambiguous_faces == (1 if ambiguous else 0)
    assert stats.review_faces == (1 if ambiguous else 0)
    assert stats.strong_faces == (0 if ambiguous else 1)
    pa = stats.per_person["person_a"]
    assert pa.hit_faces == 1
    assert pa.ambiguous_faces == (1 if ambiguous else 0)
    assert pa.best_similarity is not None and pa.best_similarity > 0.99
    assert stats.per_person["person_b"].hit_faces == 0


def test_run_live_rejects_invalid_match_margin(tmp_path: Path):
    config = load_config(base_dir=Path.cwd())
    with pytest.raises(LiveError, match="match-margin"):
        live.run_live(
            reference_dir=tmp_path,
            config=config,
            show=False,
            save_snapshots=False,
            match_margin=-0.1,
            engine=BrightnessEngine(),
            log=lambda _msg: None,
        )
