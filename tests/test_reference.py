"""Reference registration tests with synthetic images and a fake engine."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from facereel.config import FaceReelConfig, load_config
from facereel.errors import ReferenceBuildError
from facereel.face_engine import DetectedFace, normalize_vector
from facereel.media import init_heic_support, load_image_bgr, scan_media
from facereel.reference import aggregate_embeddings, register_reference, register_references
from tests.conftest import FakeEngine, make_face, save_solid_image


def _engine_for_mapping(mapping: dict[int, list[DetectedFace]], dim: int = 4) -> FakeEngine:
    def faces_for(img: np.ndarray) -> list[DetectedFace]:
        return mapping.get(int(img.shape[1]), [])

    engine = FakeEngine(faces_for, embedding_dim=dim)
    engine.load()
    return engine


def _cfg(tmp_path: Path) -> FaceReelConfig:
    return load_config(None, base_dir=tmp_path)


class TestReferenceRegistration:
    def test_single_face_photo_is_automatically_used(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "one.jpg", (200, 200))
        engine = _engine_for_mapping({200: [make_face(bbox=(10, 20, 110, 150), similarity=1.0, blur=150.0)]})
        thumb = tmp_path / "out" / "ref.jpg"
        tpl = register_reference(ref, engine, _cfg(tmp_path), thumbnail_path=thumb)
        assert tpl.usable_count == 1
        assert tpl.person_id == "person_001"
        assert tpl.vector.shape == (4,)
        assert np.allclose(tpl.vector, normalize_vector([1, 0, 0, 0]), atol=1e-6)
        assert tpl.photos[0]["status"] == "used"
        assert tpl.photos[0]["similarity_to_template"] == pytest.approx(1.0)
        assert tpl.photos[0]["face_width"] == 100 and tpl.photos[0]["face_height"] == 130
        assert tpl.photos[0]["quality"] == "ok"
        assert tpl.thumbnail_source == "one.jpg"
        assert thumb.exists() and thumb.stat().st_size > 500
        assert tpl.warnings == []

    def test_multi_face_photo_is_rejected_not_auto_resolved(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "a_ambiguous.jpg", (300, 200))
        save_solid_image(ref / "b_single.jpg", (200, 200))
        mapping = {
            300: [
                make_face(bbox=(0, 0, 250, 200), similarity=1.0, det_score=0.99),   # largest face
                make_face(bbox=(0, 0, 40, 40), similarity=0.99, det_score=0.95),
            ],
            200: [make_face(bbox=(10, 10, 90, 110), similarity=1.0)],
        }
        tpl = register_reference(ref, _engine_for_mapping(mapping), _cfg(tmp_path))
        assert tpl.usable_count == 1
        by_name = {p["file"]: p for p in tpl.photos}
        amb = by_name["a_ambiguous.jpg"]
        assert amb["status"] == "rejected" and amb["faces_detected"] == 2
        assert "2 张人脸" in amb["reason"]
        assert "不会自动选择最大人脸" in amb["reason"]
        assert amb["similarity_to_template"] is None
        assert by_name["b_single.jpg"]["status"] == "used"
        assert tpl.thumbnail_source == "b_single.jpg"

    def test_only_multi_face_photos_raises_with_details(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "group.jpg", (300, 200))
        engine = _engine_for_mapping({300: [make_face(similarity=1.0), make_face(bbox=(0, 0, 50, 50), similarity=0.9)]})
        with pytest.raises(ReferenceBuildError) as ei:
            register_reference(ref, engine, _cfg(tmp_path))
        assert "没有可用的参考照片" in str(ei.value)
        assert len(ei.value.photos) == 1
        assert ei.value.photos[0]["status"] == "rejected"

    def test_no_face_photo_rejected(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "landscape.jpg", (200, 200))
        engine = _engine_for_mapping({})
        with pytest.raises(ReferenceBuildError) as ei:
            register_reference(ref, engine, _cfg(tmp_path))
        assert ei.value.photos[0]["reason"].startswith("未检测到人脸")

    def test_severely_blurred_photo_rejected_and_can_be_relaxed(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "blurry.jpg", (200, 200))
        engine = _engine_for_mapping({200: [make_face(similarity=1.0, blur=2.5)]})
        cfg = _cfg(tmp_path)
        with pytest.raises(ReferenceBuildError) as ei:
            register_reference(ref, engine, cfg)
        assert "严重模糊" in ei.value.photos[0]["reason"]

        relaxed = copy.deepcopy(cfg.data)
        relaxed["reference"]["reject_severely_blurred"] = False
        tpl = register_reference(ref, engine, FaceReelConfig(data=relaxed, base_dir=tmp_path))
        assert tpl.usable_count == 1
        assert tpl.photos[0]["quality"] == "low"
        assert any("清晰度偏低" in w for w in tpl.warnings)

    def test_abnormal_embedding_rejected(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "bad_vec.jpg", (200, 200))
        bad_face = DetectedFace(bbox=(10, 10, 90, 90), det_score=0.9, landmarks=None,
                                embedding=np.zeros(4, dtype=np.float32), blur_laplacian=100.0)
        engine = _engine_for_mapping({200: [bad_face]})
        with pytest.raises(ReferenceBuildError) as ei:
            register_reference(ref, engine, _cfg(tmp_path))
        assert "特征向量异常" in ei.value.photos[0]["reason"]

    def test_mixed_embedding_dimensions_rejected(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "a.jpg", (200, 200))
        save_solid_image(ref / "b.jpg", (201, 200))
        engine = _engine_for_mapping({200: [make_face(similarity=1.0, dim=4)], 201: [make_face(similarity=1.0, dim=3)]})
        tpl = register_reference(ref, engine, _cfg(tmp_path))
        assert tpl.usable_count == 1
        by_name = {p["file"]: p for p in tpl.photos}
        assert by_name["a.jpg"]["status"] == "used"
        assert by_name["b.jpg"]["status"] == "rejected"
        assert "特征维度异常" in by_name["b.jpg"]["reason"]

    def test_corrupt_photo_does_not_abort_others(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        (ref).mkdir(parents=True)
        (ref / "a_broken.jpg").write_bytes(b"this is not an image")
        save_solid_image(ref / "b_good.jpg", (200, 200))
        engine = _engine_for_mapping({200: [make_face(similarity=1.0)]})
        tpl = register_reference(ref, engine, _cfg(tmp_path))
        by_name = {p["file"]: p for p in tpl.photos}
        assert by_name["a_broken.jpg"]["status"] == "failed"
        assert "无法解码" in by_name["a_broken.jpg"]["reason"]
        assert by_name["b_good.jpg"]["status"] == "used"
        assert tpl.usable_count == 1

    def test_more_than_ten_photos_uses_first_ten_sorted(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        mapping = {}
        for i in range(12):
            w = 200 + i
            save_solid_image(ref / f"p{i:02d}.jpg", (w, 200))
            mapping[w] = [make_face(similarity=1.0)]
        engine = _engine_for_mapping(mapping)
        tpl = register_reference(ref, engine, _cfg(tmp_path))
        assert tpl.usable_count == 10
        assert len(tpl.photos) == 10
        assert tpl.skipped_extra == ["p10.jpg", "p11.jpg"]
        assert any("超过上限 10" in w for w in tpl.warnings)

    def test_empty_or_missing_directory(self, tmp_path):
        empty = tmp_path / "ref" / "empty"
        empty.mkdir(parents=True)
        engine = _engine_for_mapping({})
        with pytest.raises(ReferenceBuildError) as ei:
            register_reference(empty, engine, _cfg(tmp_path))
        assert "没有图片" in str(ei.value)
        with pytest.raises(ReferenceBuildError) as ei2:
            register_reference(tmp_path / "nope", engine, _cfg(tmp_path))
        assert "不存在" in str(ei2.value)

    def test_public_metadata_never_contains_embedding(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "one.jpg", (200, 200))
        engine = _engine_for_mapping({200: [make_face(similarity=1.0, dim=7)]}, dim=7)
        tpl = register_reference(ref, engine, _cfg(tmp_path))
        text = json.dumps(tpl.to_public_dict(), ensure_ascii=False)
        assert "vector" not in tpl.to_public_dict()
        assert "embedding" not in {k for k in tpl.to_public_dict()}
        assert "embedding_dim" in text
        # repr must not leak raw floats either.
        assert "array(" not in repr(tpl)


class TestImageDecoding:
    def test_exif_orientation_is_applied(self, tmp_path):
        # Store an 80x40 image with EXIF Orientation=6 (rotate 90° CW on display).
        p = tmp_path / "oriented.jpg"
        img = Image.new("RGB", (80, 40), (200, 100, 50))
        exif = Image.Exif()
        exif[0x0112] = 6
        img.save(p, exif=exif, quality=95)
        loaded = load_image_bgr(p)
        assert loaded.shape == (80, 40, 3)  # upright: width 40, height 80

    def test_exif_orientation_1_is_unchanged(self, tmp_path):
        p = tmp_path / "normal.jpg"
        img = Image.new("RGB", (80, 40), (10, 20, 30))
        exif = Image.Exif()
        exif[0x0112] = 1
        img.save(p, exif=exif, quality=95)
        assert load_image_bgr(p).shape == (40, 80, 3)

    def test_heic_roundtrip_if_encoder_available(self, tmp_path):
        if not init_heic_support():
            pytest.skip("pillow-heif not available")
        p = tmp_path / "iphone.heic"
        img = Image.new("RGB", (64, 48), (30, 140, 220))
        try:
            img.save(p, format="HEIF")
        except Exception as exc:  # pragma: no cover - encoder support varies
            pytest.skip(f"HEIC encoder unavailable in this pillow-heif build: {exc}")
        loaded = load_image_bgr(p)
        assert loaded.shape == (48, 64, 3)

    def test_scan_media_ignores_hidden_and_unsupported(self, tmp_path):
        save_solid_image(tmp_path / "a.jpg", (20, 20))
        save_solid_image(tmp_path / "sub" / "B.PNG", (20, 20))
        (tmp_path / ".hidden.jpg").write_bytes(b"x")
        (tmp_path / "._resource.jpg").write_bytes(b"x")
        (tmp_path / "notes.txt").write_text("x")
        names = [p.relative_to(tmp_path).as_posix() for p in scan_media(tmp_path, "images")]
        assert names == ["a.jpg", "sub/B.PNG"]


class TestMultiReferenceRegistration:
    def test_parent_directory_loads_each_person_subdir_sorted(self, tmp_path):
        root = tmp_path / "ref"
        save_solid_image(root / "person_b" / "ref.jpg", (210, 200))
        save_solid_image(root / "person_a" / "ref.jpg", (200, 200))
        (root / "empty").mkdir(parents=True)
        (root / "notes.txt").write_text("not a person", encoding="utf-8")
        engine = _engine_for_mapping({
            200: [make_face(similarity=1.0)],
            210: [make_face(similarity=1.0)],
        })
        templates = register_references(root, engine, _cfg(tmp_path))
        assert [t.person_id for t in templates] == ["person_a", "person_b"]
        assert all(t.usable_count == 1 for t in templates)

    def test_single_person_directory_keeps_person_id(self, tmp_path):
        ref = tmp_path / "ref" / "person_001"
        save_solid_image(ref / "one.jpg", (200, 200))
        engine = _engine_for_mapping({200: [make_face(similarity=1.0)]})
        templates = register_references(ref, engine, _cfg(tmp_path))
        assert len(templates) == 1 and templates[0].person_id == "person_001"

    def test_refuses_mixed_direct_images_and_person_subdirs(self, tmp_path):
        root = tmp_path / "ref"
        save_solid_image(root / "loose.jpg", (200, 200))
        save_solid_image(root / "person_a" / "ref.jpg", (201, 200))
        engine = _engine_for_mapping({
            200: [make_face(similarity=1.0)],
            201: [make_face(similarity=1.0)],
        })
        with pytest.raises(ReferenceBuildError, match="同时包含图片和人物子目录"):
            register_references(root, engine, _cfg(tmp_path))

    def test_bad_person_subdir_names_the_failed_person(self, tmp_path):
        root = tmp_path / "ref"
        save_solid_image(root / "person_ok" / "ref.jpg", (200, 200))
        save_solid_image(root / "person_bad" / "group.jpg", (300, 200))
        engine = _engine_for_mapping({
            200: [make_face(similarity=1.0)],
            300: [make_face(similarity=1.0), make_face(bbox=(0, 0, 50, 50), similarity=0.9)],
        })
        with pytest.raises(ReferenceBuildError, match="person_bad.*注册失败"):
            register_references(root, engine, _cfg(tmp_path))
