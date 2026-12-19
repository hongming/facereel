"""Reference person registration: build an in-memory template from 1–10 photos."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import FaceReelConfig
from .errors import InputDirectoryError, MediaDecodeError, ReferenceBuildError
from .face_engine import FaceEngine, normalize_vector
from .matcher import cosine_similarity
from .media import IMAGE_EXTENSIONS, crop_thumbnail_around_face, load_image_bgr, save_jpeg, scan_media
from .progress import NullProgress

MAX_REFERENCE_PHOTOS = 10  # hard MVP cap, independent of the configurable soft limit


@dataclass
class ReferenceTemplate:
    """In-memory reference template. The embedding never appears in logs or reports."""

    person_id: str
    vector: np.ndarray = field(repr=False)
    embedding_dim: int
    engine_backend: str
    engine_model_name: str
    model_key: str
    aggregation: str
    photos: list[dict[str, Any]]
    usable_count: int
    photos_dir: str
    thumbnail: str | None = None
    thumbnail_source: str | None = None
    skipped_extra: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_public_dict(self) -> dict[str, Any]:
        """Report-safe description: metadata and scores only, never the vector."""
        sims = [
            float(p["similarity_to_template"])
            for p in self.photos
            if p.get("status") == "used" and p.get("similarity_to_template") is not None
        ]
        return {
            "person_id": self.person_id,
            "photos_dir": self.photos_dir,
            "aggregation": self.aggregation,
            "usable_photos": self.usable_count,
            "embedding_dim": self.embedding_dim,
            "engine": {
                "backend": self.engine_backend,
                "model_name": self.engine_model_name,
                "model_key": self.model_key,
            },
            "thumbnail": self.thumbnail,
            "thumbnail_source": self.thumbnail_source,
            "self_similarity": {
                "per_photo": [round(s, 4) for s in sims],
                "min": round(min(sims), 4) if sims else None,
                "mean": round(float(np.mean(sims)), 4) if sims else None,
                "max": round(max(sims), 4) if sims else None,
                "note": "Cosine similarity of each accepted reference vector with the mean-L2 template.",
            },
            "photos": self.photos,
            "skipped_extra_photos": self.skipped_extra,
            "warnings": self.warnings,
        }


def aggregate_embeddings(vectors: list[np.ndarray]) -> np.ndarray:
    """Mean of L2-normalized vectors, then L2-normalized again."""
    if not vectors:
        raise ValueError("no vectors to aggregate")
    normalized = [normalize_vector(v) for v in vectors]
    dims = {v.shape[0] for v in normalized}
    if len(dims) != 1:
        raise ValueError(f"embedding dimensions differ: {sorted(dims)}")
    mean = np.mean(np.stack(normalized, axis=0).astype(np.float64), axis=0)
    return normalize_vector(mean)


def _photo_record(path: Path, rel_name: str) -> dict[str, Any]:
    return {
        "file": rel_name,
        "status": "pending",
        "reason": None,
        "width": None,
        "height": None,
        "faces_detected": 0,
        "bbox": None,
        "face_width": None,
        "face_height": None,
        "det_score": None,
        "blur_laplacian": None,
        "quality": None,
        "similarity_to_template": None,
    }


def register_reference(
    reference_dir: str | Path,
    engine: FaceEngine,
    config: FaceReelConfig,
    *,
    person_id: str | None = None,
    thumbnail_path: str | Path | None = None,
    progress: NullProgress | None = None,
) -> ReferenceTemplate:
    """Register a person from reference photos and return an in-memory template.

    Rules:
    - 1–10 photos (JPG/JPEG/PNG/HEIC), EXIF orientation honoured.
    - Exactly one face per photo is required; multi-face photos are never
      auto-resolved by picking the largest face.
    - Severely blurred or abnormal embeddings are reported and skipped.
    - Multiple usable vectors are averaged, then L2-normalized again.
    """
    progress = progress or NullProgress()
    ref_dir = Path(reference_dir)
    person = person_id or ref_dir.name or "person"
    if not engine.loaded:
        engine.load()
    if not ref_dir.exists() or not ref_dir.is_dir():
        raise ReferenceBuildError(f"参考照片目录不存在或不是文件夹: {ref_dir}")

    try:
        files = scan_media(ref_dir, "images")
    except InputDirectoryError as exc:
        raise ReferenceBuildError(str(exc)) from exc
    if not files:
        raise ReferenceBuildError(
            f"参考照片目录中没有图片: {ref_dir}\n"
            "请放入 1–10 张仅含目标人物的 JPG / JPEG / PNG / HEIC 照片。"
        )

    cfg = config.section("reference")
    max_photos = min(int(cfg.get("max_photos", MAX_REFERENCE_PHOTOS)), MAX_REFERENCE_PHOTOS)
    skipped_extra: list[str] = []
    warnings: list[str] = []
    if len(files) > max_photos:
        skipped_extra = [p.relative_to(ref_dir).as_posix() for p in files[max_photos:]]
        warnings.append(
            f"参考照片共 {len(files)} 张，超过上限 {max_photos} 张；仅使用按文件名排序的前 {max_photos} 张。"
        )
        files = files[:max_photos]

    progress.stage_start("参考人物注册", len(files), unit="photos")
    min_blur = float(cfg.get("min_blur_laplacian", 12.0))
    reject_blur = bool(cfg.get("reject_severely_blurred", True))

    photos: list[dict[str, Any]] = []
    vectors: list[np.ndarray] = []
    bboxes: list[tuple[float, float, float, float]] = []
    total = len(files)
    for idx, path in enumerate(files):
        rel_name = path.relative_to(ref_dir).as_posix()
        progress.file_start(idx, total, rel_name)
        rec = _photo_record(path, rel_name)
        photos.append(rec)
        try:
            image = load_image_bgr(path)
        except MediaDecodeError as exc:
            rec.update(status="failed", reason=f"无法解码: {exc}")
            progress.file_done(idx, total, rel_name, 0.0)
            continue
        rec["width"], rec["height"] = int(image.shape[1]), int(image.shape[0])
        t0 = time.perf_counter()
        try:
            analysis = engine.analyze(image)
        except Exception as exc:  # noqa: BLE001 - one bad photo must not abort the run
            rec.update(status="failed", reason=f"人脸分析失败: {exc}")
            progress.file_done(idx, total, rel_name, time.perf_counter() - t0)
            continue
        elapsed = time.perf_counter() - t0
        faces = analysis.faces
        rec["faces_detected"] = len(faces)
        if len(faces) == 0:
            rec.update(
                status="rejected",
                reason="未检测到人脸（照片可能没有人、人脸过小、侧脸或曝光异常）。",
            )
            progress.file_done(idx, total, rel_name, elapsed)
            continue
        if len(faces) > 1:
            rec.update(
                status="rejected",
                reason=(
                    f"检测到 {len(faces)} 张人脸，无法确定哪一张是目标人物；"
                    "请手动裁剪为仅含目标人物的单人照片后重试（不会自动选择最大人脸）。"
                ),
            )
            progress.file_done(idx, total, rel_name, elapsed)
            continue

        face = faces[0]
        bbox = tuple(float(v) for v in face.bbox)
        rec.update(
            bbox=[round(v, 2) for v in bbox],
            face_width=int(round(face.width)),
            face_height=int(round(face.height)),
            det_score=round(float(face.det_score), 5),
            blur_laplacian=round(float(face.blur_laplacian), 3),
        )
        # Embedding sanity checks (abnormal vectors are reported, never used).
        try:
            vec = normalize_vector(face.embedding)
        except ValueError as exc:
            rec.update(status="rejected", reason=f"特征向量异常: {exc}")
            progress.file_done(idx, total, rel_name, elapsed)
            continue
        if vectors and vec.shape[0] != vectors[0].shape[0]:
            rec.update(
                status="rejected",
                reason=f"特征维度异常: {vec.shape[0]} 与首张参考照片的 {vectors[0].shape[0]} 不一致。",
            )
            progress.file_done(idx, total, rel_name, elapsed)
            continue
        if face.blur_laplacian < min_blur:
            if reject_blur:
                rec.update(
                    status="rejected",
                    reason=(
                        f"人脸严重模糊（Laplacian variance={face.blur_laplacian:.2f} < "
                        f"{min_blur:.2f}），请更换更清晰的正脸照片。"
                    ),
                )
                progress.file_done(idx, total, rel_name, elapsed)
                continue
            rec["quality"] = "low"
            warnings.append(f"{rel_name}: 清晰度偏低 (Laplacian variance={face.blur_laplacian:.2f})。")
        else:
            rec["quality"] = "ok"
        rec["status"] = "used"
        vectors.append(vec)
        bboxes.append(bbox)  # type: ignore[arg-type]
        progress.file_done(idx, total, rel_name, elapsed)

    if not vectors:
        progress.stage_end()
        summary = "；".join(f"{p['file']}: {p['reason']}" for p in photos)
        raise ReferenceBuildError(
            "没有可用的参考照片，无法建立参考模板。\n"
            f"目录: {ref_dir}\n原因: {summary}\n"
            "建议：使用清晰、正脸、单人、光线均匀的 JPG/PNG/HEIC 照片，必要时手动裁剪。",
            photos=photos,
        )

    try:
        template_vector = aggregate_embeddings(vectors)
    except ValueError as exc:
        raise ReferenceBuildError(f"参考特征聚合失败: {exc}", photos=photos) from exc

    # Keep each accepted photo's cosine similarity to the final template.
    used_indices: list[int] = []
    for rec, vec in zip([p for p in photos if p["status"] == "used"], vectors):
        rec["similarity_to_template"] = round(
            cosine_similarity(vec, template_vector), 4
        )
    used_indices = [i for i, p in enumerate(photos) if p["status"] == "used"]

    # Choose the most representative accepted photo (highest template similarity,
    # then detector confidence) as the source of the report thumbnail.
    best_used = max(used_indices, key=lambda i: (photos[i]["similarity_to_template"], photos[i]["det_score"]))
    source_photo = photos[best_used]
    source_path = ref_dir / source_photo["file"]
    thumb_str: str | None = None
    if thumbnail_path is not None:
        try:
            src_img = load_image_bgr(source_path)
            thumb, _ = crop_thumbnail_around_face(
                src_img, source_photo["bbox"], target_width=480, aspect=1.0
            )
            save_jpeg(thumbnail_path, thumb, quality=90)
            thumb_str = str(thumbnail_path)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"参考人物缩略图生成失败: {exc}")

    progress.stage_end()
    info = engine.info
    return ReferenceTemplate(
        person_id=person,
        vector=template_vector,
        embedding_dim=int(template_vector.shape[0]),
        engine_backend=info.backend,
        engine_model_name=info.model_name,
        model_key=info.model_key,
        aggregation="mean_l2",
        photos=photos,
        usable_count=len(vectors),
        photos_dir=str(ref_dir),
        thumbnail=thumb_str,
        thumbnail_source=source_photo["file"],
        skipped_extra=skipped_extra,
        warnings=warnings,
    )


def _has_direct_images(directory: Path) -> bool:
    try:
        return any(
            path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in IMAGE_EXTENSIONS
            for path in directory.iterdir()
        )
    except OSError:
        return False


def _has_any_images(directory: Path) -> bool:
    try:
        return bool(scan_media(directory, "images"))
    except InputDirectoryError:
        return False


def register_references(
    reference_path: str | Path,
    engine: FaceEngine,
    config: FaceReelConfig,
    *,
    progress: NullProgress | None = None,
) -> list[ReferenceTemplate]:
    """Register one person from a person directory, or many from a parent directory.

    Two layouts are accepted:

    - ``reference_path`` directly contains images: one person, using the folder
      name as ``person_id`` (the original single-person behaviour).
    - ``reference_path`` contains no direct images, but immediate non-hidden
      subfolders do: each subfolder is registered as one person, with the
      subfolder name as ``person_id`` (e.g. ``data/reference/person_001`` and
      ``data/reference/person_002``). Subfolders without images are skipped.

    A folder that has both direct images and image-bearing subfolders is
    rejected as ambiguous, so different people's photos are never silently
    merged into one template.
    """
    root = Path(reference_path)
    if not root.exists() or not root.is_dir():
        raise ReferenceBuildError(f"参考照片目录不存在或不是文件夹: {root}")
    has_direct = _has_direct_images(root)
    try:
        children = sorted(
            (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
            key=lambda p: p.name.lower(),
        )
    except OSError as exc:
        raise ReferenceBuildError(f"无法读取参考照片目录: {root} ({exc})") from exc
    person_dirs = [p for p in children if _has_any_images(p)]

    if has_direct and person_dirs:
        names = ", ".join(p.name for p in person_dirs)
        raise ReferenceBuildError(
            f"参考目录 {root} 同时包含图片和人物子目录（{names}），无法确定参考结构。\n"
            "请只保留一种布局：单人照片直接放入该目录；多人时请把每个人的照片分别放入 "
            "person_001、person_002 等独立子目录，不要把图片直接放在父目录。"
        )
    if has_direct:
        return [register_reference(root, engine, config, progress=progress)]
    if not person_dirs:
        # Preserve the established single-person error message and guidance.
        return [register_reference(root, engine, config, progress=progress)]

    templates: list[ReferenceTemplate] = []
    for person_dir in person_dirs:
        try:
            templates.append(register_reference(person_dir, engine, config, progress=progress))
        except ReferenceBuildError as exc:
            raise ReferenceBuildError(
                f"参考人物子目录 {person_dir.name} 注册失败: {exc}",
                photos=exc.photos,
            ) from exc
    return templates
