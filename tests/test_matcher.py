"""Unit tests: normalization, cosine similarity, threshold isolation, aggregation."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from facereel.config import load_config
from facereel.errors import ConfigError, ModelMismatchError
from facereel.face_engine import EngineInfo, normalize_vector
from facereel.matcher import (
    LEVEL_NO_MATCH,
    LEVEL_REVIEW,
    LEVEL_STRONG,
    Thresholds,
    classify_similarity,
    cosine_similarity,
    ensure_compatible,
    match_faces,
    match_faces_to_templates,
    thresholds_for_model,
    validate_thresholds,
)
from facereel.reference import aggregate_embeddings, register_reference
from tests.conftest import FakeEngine, make_face, make_reference, make_thresholds, vec_with_similarity


class TestNormalization:
    def test_unit_norm_and_dtype(self):
        v = normalize_vector([3.0, 4.0])
        assert v.dtype == np.float32
        assert math.isclose(float(np.linalg.norm(v)), 1.0, rel_tol=1e-6)
        assert np.allclose(v, [0.6, 0.8], atol=1e-6)

    def test_does_not_mutate_input(self):
        src = np.array([3.0, 4.0], dtype=np.float64)
        _ = normalize_vector(src)
        assert np.allclose(src, [3.0, 4.0])

    @pytest.mark.parametrize("bad", [[0.0, 0.0], [float("nan"), 1.0], [float("inf"), 1.0], []])
    def test_rejects_zero_nan_inf_empty(self, bad):
        with pytest.raises(ValueError):
            normalize_vector(bad)


class TestCosineSimilarity:
    def test_known_values(self):
        assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert cosine_similarity([1, 0], [-1, 0]) == pytest.approx(-1.0)
        assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert cosine_similarity([1, 1], [1, 0]) == pytest.approx(math.sqrt(0.5))

    def test_scale_invariant(self):
        assert cosine_similarity([2, 0], [5, 0]) == pytest.approx(1.0)

    def test_mismatch_and_zero(self):
        with pytest.raises(ValueError):
            cosine_similarity([1, 0], [1, 0, 0])
        with pytest.raises(ValueError):
            cosine_similarity([0, 0], [1, 0])


class TestThresholds:
    def test_classification_boundaries(self):
        th = Thresholds("m", 0.35, 0.50)
        assert classify_similarity(0.50, th) == LEVEL_STRONG
        assert classify_similarity(0.4999, th) == LEVEL_REVIEW
        assert classify_similarity(0.35, th) == LEVEL_REVIEW
        assert classify_similarity(0.3499, th) == LEVEL_NO_MATCH
        assert classify_similarity(-0.2, th) == LEVEL_NO_MATCH

    def test_invalid_order_rejected(self):
        with pytest.raises(ConfigError):
            validate_thresholds(0.6, 0.5)
        with pytest.raises(ConfigError):
            Thresholds("m", 0.6, 0.5)
        with pytest.raises(ConfigError):
            validate_thresholds(-1.5, 0.5)

    def test_thresholds_are_isolated_per_model(self, tmp_path):
        cfg = load_config(None, base_dir=tmp_path)
        ic = thresholds_for_model(cfg, "insightface_buffalo_l")
        sf = thresholds_for_model(cfg, "opencv_sface")
        assert (ic.candidate_threshold, ic.strong_match_threshold) == (0.35, 0.50)
        assert (sf.candidate_threshold, sf.strong_match_threshold) == (0.30, 0.42)
        assert ic.model_key != sf.model_key and ic.model_key == "insightface_buffalo_l"

    def test_unknown_model_never_borrows_other_thresholds(self, tmp_path):
        cfg = load_config(None, base_dir=tmp_path)
        with pytest.raises(ConfigError):
            thresholds_for_model(cfg, "some_future_model")
        # Both overrides make it explicit and allowed.
        th = thresholds_for_model(cfg, "some_future_model", candidate_override=0.2, strong_override=0.4)
        assert th.source == "cli" and th.model_key == "some_future_model"
        # Only one override is not enough for an unconfigured model.
        with pytest.raises(ConfigError):
            thresholds_for_model(cfg, "some_future_model", candidate_override=0.2)

    def test_cli_override(self, tmp_path):
        cfg = load_config(None, base_dir=tmp_path)
        th = thresholds_for_model(cfg, "insightface_buffalo_l", candidate_override=0.4, strong_override=0.6)
        assert (th.candidate_threshold, th.strong_match_threshold, th.source) == (0.4, 0.6, "cli")

    def test_compatibility_check(self):
        ref = SimpleNamespace(engine_backend="insightface", model_key="insightface_buffalo_l", embedding_dim=512)
        info = EngineInfo("insightface", "buffalo_l", "insightface_buffalo_l", 512, [], [], [640, 640], None)
        ensure_compatible(ref, info)
        bad = EngineInfo("opencv", "SFace", "opencv_sface", 128, [], [], [640, 640], None)
        with pytest.raises(ModelMismatchError):
            ensure_compatible(ref, bad)
        bad_dim = EngineInfo("insightface", "buffalo_l", "insightface_buffalo_l", 256, [], [], [640, 640], None)
        with pytest.raises(ModelMismatchError):
            ensure_compatible(ref, bad_dim)


class TestFaceMatching:
    def test_every_face_compared_and_best_selected_not_largest(self):
        template = vec_with_similarity(1.0)  # e0
        # Big face is a non-match, small faces include the true best candidate.
        faces = [
            make_face(bbox=(0, 0, 400, 400), similarity=0.05),   # largest area
            make_face(bbox=(0, 0, 30, 30), similarity=0.91),     # small strong
            make_face(bbox=(0, 0, 200, 200), similarity=0.42),   # review
        ]
        m = match_faces(faces, template)
        assert len(m.similarities) == 3
        assert m.best_index == 1
        assert m.best_similarity == pytest.approx(0.91, abs=1e-6)
        assert classify_similarity(m.best_similarity, make_thresholds()) == LEVEL_STRONG

    def test_no_faces(self):
        m = match_faces([], vec_with_similarity(1.0))
        assert m.best_index is None and m.best_similarity is None
        assert m.level(make_thresholds()) == LEVEL_NO_MATCH


class TestAggregation:
    def test_mean_then_l2_normalize(self):
        v1 = normalize_vector([1.0, 0.0])
        v2 = normalize_vector([0.0, 1.0])
        agg = aggregate_embeddings([v1, v2])
        assert np.allclose(agg, normalize_vector([1.0, 1.0]), atol=1e-6)
        assert np.linalg.norm(agg) == pytest.approx(1.0, rel=1e-6)

    def test_scale_before_average_does_not_matter(self):
        a = aggregate_embeddings([np.array([10.0, 0.0]), np.array([0.0, 2.0])])
        b = aggregate_embeddings([np.array([1.0, 0.0]), np.array([0.0, 1.0])])
        assert np.allclose(a, b, atol=1e-6)

    def test_mixed_dimensions_rejected(self):
        with pytest.raises(ValueError):
            aggregate_embeddings([np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0])])

    def test_multiple_reference_photos_template_and_scores(self, tmp_path):
        # Two single-face photos whose embeddings have cosine ~0.8 with each other.
        ref_dir = tmp_path / "ref" / "person_001"
        from tests.conftest import save_solid_image

        save_solid_image(ref_dir / "a.jpg", (210, 200))
        save_solid_image(ref_dir / "b.jpg", (220, 200))
        vec_a = normalize_vector([1.0, 0.0, 0.0])
        vec_b = normalize_vector([0.8, 0.6, 0.0])

        def faces_for(img):
            w = img.shape[1]
            emb = vec_a if w == 210 else vec_b
            from facereel.face_engine import DetectedFace

            return [DetectedFace(bbox=(10, 10, 110, 130), det_score=0.99, landmarks=None, embedding=emb, blur_laplacian=99.0)]

        engine = FakeEngine(faces_for, embedding_dim=3)
        engine.load()
        thumb = tmp_path / "out" / "ref.jpg"
        tpl = register_reference(ref_dir, engine, load_config(None, base_dir=tmp_path), thumbnail_path=thumb)
        expected = aggregate_embeddings([vec_a, vec_b])
        assert tpl.usable_count == 2
        assert tpl.aggregation == "mean_l2"
        assert np.allclose(tpl.vector, expected, atol=1e-6)
        assert tpl.embedding_dim == 3
        sims = [p["similarity_to_template"] for p in tpl.photos]
        assert all(0.9 < s <= 1.0 for s in sims)
        pub = tpl.to_public_dict()
        assert "vector" not in pub
        assert "vector" not in repr(tpl)
        assert thumb.exists()


class TestMultiTemplateMatching:
    def test_ranks_all_templates_and_reports_margin(self):
        b_vec = normalize_vector([0.5, math.sqrt(0.75), 0.0, 0.0])
        templates = [
            SimpleNamespace(person_id="alice", vector=vec_with_similarity(1.0)),
            SimpleNamespace(person_id="bob", vector=b_vec),
        ]
        face_a = make_face(bbox=(0, 0, 50, 50), similarity=1.0)
        face_b = make_face(bbox=(60, 0, 110, 50), similarity=0.2)
        matches = match_faces_to_templates([face_a, face_b], templates)
        assert [m.person_id for m in matches] == ["alice", "bob"]
        assert [m.face_index for m in matches] == [0, 1]
        assert matches[0].similarity == pytest.approx(1.0)
        assert matches[0].runner_up_person_id == "bob"
        assert matches[0].runner_up_similarity == pytest.approx(0.5)
        assert matches[0].margin == pytest.approx(0.5)
        expected_b = 0.5 * 0.2 + math.sqrt(0.75) * math.sqrt(1.0 - 0.04)
        assert matches[1].similarity == pytest.approx(expected_b)
        assert matches[1].runner_up_person_id == "alice"
        assert matches[1].margin == pytest.approx(expected_b - 0.2)

    def test_single_template_has_no_margin_and_empty_is_rejected(self):
        tpl = SimpleNamespace(person_id="only", vector=vec_with_similarity(1.0))
        match = match_faces_to_templates([make_face(similarity=0.8)], [tpl])[0]
        assert match.person_id == "only"
        assert match.margin is None and match.runner_up_similarity is None
        assert match_faces_to_templates([], [tpl]) == []
        with pytest.raises(ValueError):
            match_faces_to_templates([make_face()], [])
