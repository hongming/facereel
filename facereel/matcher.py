"""Cosine similarity matching, threshold isolation and candidate classification."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .config import FaceReelConfig
from .errors import ConfigError, ModelMismatchError

LEVEL_STRONG = "strong"
LEVEL_REVIEW = "review"
LEVEL_NO_MATCH = "no_match"
LEVEL_LABELS = {
    LEVEL_STRONG: "Strong Candidate",
    LEVEL_REVIEW: "Review",
    LEVEL_NO_MATCH: "No Match",
}
LEVEL_LABELS_ZH = {
    LEVEL_STRONG: "高相似度候选",
    LEVEL_REVIEW: "待人工复核",
    LEVEL_NO_MATCH: "未匹配",
}


def cosine_similarity(a: np.ndarray | Iterable[float], b: np.ndarray | Iterable[float]) -> float:
    """Cosine similarity in [-1, 1]. Raises ValueError on dimension mismatch or zero vectors."""
    va = np.asarray(a, dtype=np.float64).reshape(-1)
    vb = np.asarray(b, dtype=np.float64).reshape(-1)
    if va.size == 0 or va.shape != vb.shape:
        raise ValueError(f"vector dimension mismatch: {va.shape} vs {vb.shape}")
    if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb))):
        raise ValueError("vector contains NaN/Inf")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom < 1e-12:
        raise ValueError("cannot compute cosine similarity with a zero vector")
    sim = float(np.dot(va, vb) / denom)
    return float(max(-1.0, min(1.0, sim)))


def validate_thresholds(candidate: float, strong: float, model_key: str = "") -> None:
    prefix = f"[{model_key}] " if model_key else ""
    if not (-1.0 <= candidate <= 1.0 and -1.0 <= strong <= 1.0):
        raise ConfigError(f"{prefix}余弦相似度阈值必须在 -1 到 1 之间")
    if candidate > strong:
        raise ConfigError(
            f"{prefix}candidate_threshold ({candidate}) 不能大于 strong_match_threshold ({strong})"
        )


@dataclass(frozen=True)
class Thresholds:
    """Thresholds bound to one model key; never shared across models."""

    model_key: str
    candidate_threshold: float
    strong_match_threshold: float
    source: str = "config"

    def __post_init__(self) -> None:
        validate_thresholds(self.candidate_threshold, self.strong_match_threshold, self.model_key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "candidate_threshold": self.candidate_threshold,
            "strong_match_threshold": self.strong_match_threshold,
            "source": self.source,
            "note": "Experimental cosine-similarity thresholds; not identity probabilities.",
        }


def thresholds_for_model(
    config: FaceReelConfig,
    model_key: str,
    *,
    candidate_override: float | None = None,
    strong_override: float | None = None,
) -> Thresholds:
    """Resolve thresholds for exactly one model, applying optional CLI overrides."""
    entry = config.threshold_entry(model_key)
    if entry is None and (candidate_override is None or strong_override is None):
        # Never fall back to another model's thresholds; that would silently mix scales.
        known = ", ".join(sorted(config.data["thresholds"].keys()))
        raise ConfigError(
            f"config.yaml 中没有模型 {model_key!r} 的阈值配置（已有: {known}）。"
            "请单独为该模型配置 candidate_threshold 与 strong_match_threshold，"
            "或同时通过 --candidate-threshold 与 --strong-match-threshold 显式指定。"
        )
    cand = float(candidate_override) if candidate_override is not None else float(entry["candidate_threshold"])  # type: ignore[index]
    strong = float(strong_override) if strong_override is not None else float(entry["strong_match_threshold"])  # type: ignore[index]
    validate_thresholds(cand, strong, model_key)
    source = "cli" if (candidate_override is not None or strong_override is not None) else "config"
    return Thresholds(model_key=model_key, candidate_threshold=cand, strong_match_threshold=strong, source=source)


def classify_similarity(similarity: float, thresholds: Thresholds) -> str:
    """Strong Candidate / Review / No Match for a single face or image."""
    if similarity >= thresholds.strong_match_threshold:
        return LEVEL_STRONG
    if similarity >= thresholds.candidate_threshold:
        return LEVEL_REVIEW
    return LEVEL_NO_MATCH


def ensure_compatible(reference: Any, engine_info: Any) -> None:
    """Refuse to compare a template built with a different model/vector space."""
    ref_backend = getattr(reference, "engine_backend", getattr(reference, "backend", None))
    ref_key = getattr(reference, "model_key", None)
    ref_dim = getattr(reference, "embedding_dim", None)
    if ref_backend != engine_info.backend or ref_key != engine_info.model_key:
        raise ModelMismatchError(
            "参考模板与当前检索引擎使用了不同的人脸模型，已拒绝比较："
            f"模板={ref_backend}/{ref_key}，引擎={engine_info.backend}/{engine_info.model_key}。"
        )
    if int(ref_dim) != int(engine_info.embedding_dim):
        raise ModelMismatchError(
            f"参考模板特征维度 ({ref_dim}) 与当前模型 ({engine_info.embedding_dim}) 不一致，已拒绝比较。"
        )


@dataclass
class FaceMatch:
    similarities: list[float]
    best_index: int | None
    best_similarity: float | None
    match_seconds: float

    def level(self, thresholds: Thresholds) -> str:
        if self.best_similarity is None:
            return LEVEL_NO_MATCH
        return classify_similarity(self.best_similarity, thresholds)


@dataclass
class TemplateFaceMatch:
    """Best reference template for one detected face, plus the runner-up margin.

    ``margin`` is ``None`` when only one reference person is registered. With
    multiple people, a small margin means the face is close to more than one
    template and should not be labelled as a strong identity match.
    """

    face_index: int
    template_index: int
    person_id: str
    similarity: float
    runner_up_index: int | None = None
    runner_up_person_id: str | None = None
    runner_up_similarity: float | None = None
    margin: float | None = None


def match_faces(faces: list[Any], template_vector: np.ndarray, thresholds: Thresholds | None = None) -> FaceMatch:
    """Compute cosine similarity for *every* detected face; select the highest for reporting.

    ``thresholds`` is accepted only to assert the model key matches the caller's
    thresholds when provided; no threshold is applied here, so observations stay
    reusable for offline threshold comparisons.
    """
    t0 = time.perf_counter()
    sims: list[float] = []
    template = np.asarray(template_vector, dtype=np.float64).reshape(-1)
    for face in faces:
        emb = np.asarray(face.embedding, dtype=np.float64).reshape(-1)
        if emb.shape != template.shape:
            raise ValueError(
                f"face embedding dim {emb.shape[0]} does not match template dim {template.shape[0]}"
            )
        sims.append(cosine_similarity(emb, template))
    match_seconds = time.perf_counter() - t0
    if not sims:
        return FaceMatch(similarities=[], best_index=None, best_similarity=None, match_seconds=match_seconds)
    best_index = int(np.argmax(np.asarray(sims)))
    return FaceMatch(
        similarities=sims, best_index=best_index, best_similarity=float(sims[best_index]),
        match_seconds=match_seconds,
    )


def match_faces_to_templates(faces: list[Any], templates: list[Any]) -> list[TemplateFaceMatch]:
    """Match every detected face against every reference template (1:N cosine).

    Each template must expose ``person_id`` and ``vector``. Returns one result
    per face (in face order) with the best template and, when more than one
    template is registered, the runner-up and ``top1 - top2`` margin. Thresholds
    and ambiguity decisions are left to the caller so the raw scores stay
    reusable.
    """
    if not templates:
        raise ValueError("at least one reference template is required")
    template_vectors: list[np.ndarray] = []
    dim: int | None = None
    for tpl in templates:
        vec = np.asarray(tpl.vector, dtype=np.float64).reshape(-1)
        if vec.size == 0 or not np.all(np.isfinite(vec)):
            raise ValueError("template contains NaN/Inf or is empty")
        if dim is None:
            dim = int(vec.shape[0])
        elif vec.shape[0] != dim:
            raise ValueError(f"template embedding dim {vec.shape[0]} does not match {dim}")
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            raise ValueError("cannot match a zero template vector")
        template_vectors.append(vec / norm)
    matrix = np.stack(template_vectors, axis=0)

    results: list[TemplateFaceMatch] = []
    for face_index, face in enumerate(faces):
        emb = np.asarray(face.embedding, dtype=np.float64).reshape(-1)
        if emb.size == 0 or not np.all(np.isfinite(emb)):
            raise ValueError("face embedding contains NaN/Inf or is empty")
        if emb.shape[0] != dim:
            raise ValueError(
                f"face embedding dim {emb.shape[0]} does not match template dim {dim}"
            )
        norm = float(np.linalg.norm(emb))
        if norm < 1e-12:
            raise ValueError("cannot match a zero face vector")
        scores = np.clip(matrix @ (emb / norm), -1.0, 1.0)
        order = np.argsort(-scores, kind="stable")
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else None
        best_sim = float(scores[best_idx])
        second_sim = float(scores[second_idx]) if second_idx is not None else None
        results.append(
            TemplateFaceMatch(
                face_index=face_index,
                template_index=best_idx,
                person_id=str(templates[best_idx].person_id),
                similarity=best_sim,
                runner_up_index=second_idx,
                runner_up_person_id=(
                    str(templates[second_idx].person_id) if second_idx is not None else None
                ),
                runner_up_similarity=second_sim,
                margin=(best_sim - second_sim) if second_sim is not None else None,
            )
        )
    return results
