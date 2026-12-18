"""Image search tests with synthetic images / fake engine (no real people)."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from facereel.errors import InputDirectoryError, ModelMismatchError
from facereel.face_engine import DetectedFace
from facereel.image_search import search_images
from facereel.matcher import thresholds_for_model
from facereel.quality import QualityAccumulator, size_bucket
from facereel.reference import register_reference
from tests.conftest import FakeEngine, make_face, make_thresholds, save_solid_image, sha256_file


@pytest.fixture
def search_setup(tmp_path):
    """Reference + images with deterministic face layouts selected by image width."""
    ref_dir = tmp_path / "reference" / "person_001"
    save_solid_image(ref_dir / "ref.jpg", (180, 300))
    images_dir = tmp_path / "images"
    photo_specs = {
        "年会 合影_01.jpg": (101, [
            make_face(bbox=(0, 0, 150, 150), similarity=0.05, det_score=0.91),          # largest face, non-match
            make_face(bbox=(20, 20, 70, 85), similarity=0.90, det_score=0.995),         # best: small face
            make_face(bbox=(200, 0, 300, 100), similarity=0.45, det_score=0.90),
        ]),
        "review photo.png": (102, [make_face(bbox=(50, 60, 150, 180), similarity=0.42, det_score=0.97)]),
        "nomatch.JPG": (103, [make_face(bbox=(10, 10, 110, 110), similarity=0.20, det_score=0.93)]),
        "nofaces.jpeg": (104, []),
        "子目录/中文 名称 (2).jpg": (105, [
            make_face(bbox=(10, 10, 70, 70), similarity=0.36, det_score=0.94),          # review (>=0.35)
            make_face(bbox=(100, 10, 220, 130), similarity=0.10, det_score=0.92),
        ]),
    }
    mapping: dict[int, list[DetectedFace]] = {180: [make_face(bbox=(30, 30, 130, 160), similarity=1.0, det_score=0.99)]}
    for rel, (width, faces) in photo_specs.items():
        save_solid_image(images_dir / rel, (width, 300), (90, 110, 130))
        mapping[width] = faces
    broken = images_dir / "broken.jpg"
    broken.write_bytes(b"not-an-image-at-all")
    mapping[106] = []

    def faces_for(img: np.ndarray) -> list[DetectedFace]:
        return mapping.get(int(img.shape[1]), [])

    engine = FakeEngine(faces_for, embedding_dim=4, load_seconds=0.02)
    engine.load()
    config = __import__("facereel.config", fromlist=["load_config"]).load_config(None, base_dir=tmp_path)
    thresholds = thresholds_for_model(config, engine.model_key)
    template = register_reference(
        ref_dir, engine, config, thumbnail_path=tmp_path / "output" / "thumbnails" / "reference.jpg"
    )
    return {
        "tmp": tmp_path, "config": config, "engine": engine, "thresholds": thresholds,
        "template": template, "ref_dir": ref_dir, "images_dir": images_dir, "broken": broken,
        "photo_specs": photo_specs,
    }


def test_search_finds_strong_and_review_and_skips_no_match(search_setup):
    s = search_setup
    out = s["tmp"] / "output"
    originals = {p: sha256_file(p) for p in s["images_dir"].rglob("*") if p.is_file()}
    quality = QualityAccumulator()
    res = search_images(
        s["images_dir"], s["engine"], s["template"], s["thresholds"], s["config"],
        output_dir=out, quality=quality,
    )
    assert res.total_files == 6
    assert res.stats["images_scanned"] == 6
    assert res.stats["images_processed"] == 5
    assert res.stats["images_failed"] == 1
    assert res.stats["images_with_faces"] == 4
    assert res.stats["images_with_hits"] == 3
    assert res.stats["hit_images_strong"] == 1
    assert res.stats["hit_images_review"] == 2
    assert res.stats["faces_detected"] == 7
    assert len(res.hits) == 3
    assert len(res.errors) == 1
    assert res.errors[0]["file"] == "broken.jpg" and res.errors[0]["stage"] == "decode"

    by_file = {h["file"]: h for h in res.hits}
    strong = by_file["年会 合影_01.jpg"]
    assert strong["level"] == "strong" and strong["level_label"] == "Strong Candidate"
    assert strong["similarity"] == pytest.approx(0.90, abs=1e-5)
    assert strong["faces_detected"] == 3
    # Must be the small, highest-similarity face, not the largest face in frame.
    assert strong["bbox"] == [20.0, 20.0, 70.0, 85.0]
    assert strong["face_width"] == 50 and strong["face_height"] == 65
    assert strong["det_score"] == pytest.approx(0.995)
    assert strong["width"] == 101 and strong["height"] == 300
    assert strong["processing_seconds"] > 0
    assert strong["thumbnail"].startswith("thumbnails/images/")
    assert strong["preview"].startswith("images/")
    thumb_path = out / strong["thumbnail"]
    preview_path = out / strong["preview"]
    assert thumb_path.is_file() and preview_path.is_file()
    with Image.open(thumb_path) as im:
        assert im.size == (640, 480)
    with Image.open(preview_path) as im:
        assert im.size == (101, 300)  # below 1600px -> not upscaled

    review = by_file["review photo.png"]
    assert review["level"] == "review" and review["similarity"] == pytest.approx(0.42, abs=1e-5)
    assert review["level_label_zh"] == "待人工复核"

    nested = by_file["子目录/中文 名称 (2).jpg"]
    assert nested["level"] == "review" and nested["faces_detected"] == 2
    assert nested["similarity"] == pytest.approx(0.36, abs=1e-5)
    assert nested["face_width"] == 60
    assert nested["thumbnail"] and (out / nested["thumbnail"]).is_file()

    # Non-matches are not hits but remain in observations for offline threshold sweeps.
    assert "nomatch.JPG" not in by_file and "nofaces.jpeg" not in by_file
    obs = {o["file"]: o for o in res.observations}
    assert len(obs) == 6
    assert obs["nomatch.JPG"]["best"]["similarity"] == pytest.approx(0.20, abs=1e-5)
    assert obs["nomatch.JPG"]["level"] == "no_match"
    assert obs["nofaces.jpeg"]["best"] is None and obs["nofaces.jpeg"]["faces_detected"] == 0
    assert obs["broken.jpg"]["error"] is not None and obs["broken.jpg"]["best"] is None
    assert obs["年会 合影_01.jpg"]["best"]["face_width"] == 50

    # Exactly one preview + one thumbnail per hit; nothing generated for non-hits.
    assert len(list((out / "images").glob("*.jpg"))) == 3
    assert len(list((out / "thumbnails" / "images").glob("*.jpg"))) == 3

    # Originals untouched.
    for p, digest in originals.items():
        assert sha256_file(p) == digest, f"original media modified: {p}"

    # Quality statistics cover every detected face, bucketed by width.
    q = quality.to_dict()
    assert q["total_faces"] == 7
    buckets = {b["label"]: b["count"] for b in q["face_size_buckets"]}
    assert buckets == {"<40px": 0, "40-79px": 2, "80-111px": 3, "112-159px": 2, ">=160px": 0}
    assert q["blur_laplacian"]["median"] == pytest.approx(120.0)
    assert q["det_score"]["count"] == 7

    stats = res.stats
    assert stats["avg_processing_seconds"] > 0
    assert stats["images_per_second"] > 0
    assert stats["detect_seconds"] > 0 and stats["extract_seconds"] > 0 and stats["match_seconds"] >= 0


def test_empty_directory_is_handled(search_setup):
    s = search_setup
    empty = s["tmp"] / "empty_images"
    empty.mkdir()
    res = search_images(empty, s["engine"], s["template"], s["thresholds"], s["config"], output_dir=s["tmp"] / "output2")
    assert res.total_files == 0 and res.hits == [] and res.observations == [] and res.errors == []
    assert res.stats["images_scanned"] == 0 and res.stats["images_per_second"] is None


def test_missing_directory_raises(search_setup):
    s = search_setup
    with pytest.raises(InputDirectoryError):
        search_images(s["tmp"] / "does_not_exist", s["engine"], s["template"], s["thresholds"], s["config"])


def test_threshold_model_must_match_engine(search_setup):
    s = search_setup
    wrong = make_thresholds(model_key="opencv_sface")
    with pytest.raises(ModelMismatchError):
        search_images(s["images_dir"], s["engine"], s["template"], wrong, s["config"])


def test_reference_from_different_model_is_refused(search_setup):
    s = search_setup
    other = SimpleNamespace(engine_backend="opencv", model_key="opencv_sface", embedding_dim=128, vector=np.ones(128))
    with pytest.raises(ModelMismatchError):
        search_images(s["images_dir"], s["engine"], other, s["thresholds"], s["config"])


def test_generate_assets_false_writes_nothing(search_setup):
    s = search_setup
    out = s["tmp"] / "output_no_assets"
    res = search_images(
        s["images_dir"], s["engine"], s["template"], s["thresholds"], s["config"],
        output_dir=out, generate_assets=False,
    )
    assert len(res.hits) == 3
    assert all(h["thumbnail"] is None and h["preview"] is None for h in res.hits)
    assert not (out / "images").exists()


def test_custom_strong_threshold_reclassifies(search_setup):
    s = search_setup
    cfg = search_setup["config"]
    th = make_thresholds(candidate=0.35, strong=0.85)
    res = search_images(s["images_dir"], s["engine"], s["template"], th, cfg, output_dir=s["tmp"] / "o3")
    by_file = {h["file"]: h for h in res.hits}
    assert by_file["年会 合影_01.jpg"]["level"] == "strong"
    assert by_file["review photo.png"]["level"] == "review"
    assert "nomatch.JPG" not in by_file


def test_quality_bucket_boundaries():
    assert size_bucket(39.9) == "<40px"
    assert size_bucket(40) == "40-79px"
    assert size_bucket(79.9) == "40-79px"
    assert size_bucket(80) == "80-111px"
    assert size_bucket(111.9) == "80-111px"
    assert size_bucket(112) == "112-159px"
    assert size_bucket(159.9) == "112-159px"
    assert size_bucket(160) == ">=160px"
    assert size_bucket(1200) == ">=160px"
