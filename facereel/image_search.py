"""Image search: recursive scan, all-face comparison, annotated previews."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import FaceReelConfig
from .errors import MediaDecodeError, ModelMismatchError
from .matcher import (
    LEVEL_LABELS,
    LEVEL_LABELS_ZH,
    LEVEL_NO_MATCH,
    Thresholds,
    classify_similarity,
    ensure_compatible,
    match_faces,
)
from .media import (
    annotate_face,
    crop_thumbnail_around_face,
    load_image_bgr,
    resize_max_dimension,
    safe_slug,
    save_jpeg,
    scan_media,
)
from .progress import NullProgress
from .quality import QualityAccumulator


@dataclass
class ImageSearchResult:
    directory: str
    total_files: int
    observations: list[dict[str, Any]]
    hits: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    stats: dict[str, Any]
    quality: QualityAccumulator
    output_dir: str

    def observations_payload(self) -> dict[str, Any]:
        return {"directory": self.directory, "images": self.observations}


def _bbox_list(face: Any) -> list[float]:
    return [round(float(v), 2) for v in face.bbox]


def _face_summary(face: Any) -> dict[str, Any]:
    return {
        "bbox": _bbox_list(face),
        "face_width": int(round(face.width)),
        "face_height": int(round(face.height)),
        "det_score": round(float(face.det_score), 5),
        "blur_laplacian": round(float(face.blur_laplacian), 3),
    }


def _draw_and_save_assets(
    image_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    similarity: float,
    level: str,
    preview_path: Path,
    thumb_path: Path,
    *,
    preview_max_dimension: int,
    thumbnail_width: int,
) -> None:
    label = f"{'Strong Candidate' if level == 'strong' else 'Review'}  |  sim {similarity:.3f}"
    short_label = f"{'STRONG' if level == 'strong' else 'REVIEW'}  {similarity:.3f}"
    h, w = image_bgr.shape[:2]

    # Full-frame annotated preview (downscaled to keep reports light).
    preview_img = resize_max_dimension(image_bgr, preview_max_dimension)
    ph, pw = preview_img.shape[:2]
    sx, sy = pw / float(w), ph / float(h)
    preview_bbox = (bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy)
    preview_annotated = annotate_face(preview_img, preview_bbox, label, level)
    save_jpeg(preview_path, preview_annotated, quality=90)

    # 4:3 grid thumbnail cropped around the target face (marked box kept visible).
    thumb, mapped_bbox = crop_thumbnail_around_face(image_bgr, bbox, target_width=thumbnail_width, aspect=4.0 / 3.0)
    thumb_annotated = annotate_face(thumb, mapped_bbox, short_label, level)
    save_jpeg(thumb_path, thumb_annotated, quality=88)


def search_images(
    images_dir: str | Path,
    engine: Any,
    reference: Any,
    thresholds: Thresholds,
    config: FaceReelConfig,
    *,
    output_dir: str | Path | None = None,
    progress: NullProgress | None = None,
    quality: QualityAccumulator | None = None,
    generate_assets: bool = True,
) -> ImageSearchResult:
    """Search all supported images under ``images_dir`` for the reference person.

    Every detected face is compared; the highest cosine similarity per image is
    recorded. Observations are kept for images below threshold as well, so
    thresholds can be re-evaluated offline without re-running inference.
    """
    progress = progress or NullProgress()
    if not engine.loaded:
        engine.load()
    ensure_compatible(reference, engine.info)
    if thresholds.model_key != engine.model_key:
        raise ModelMismatchError(
            f"阈值所属模型 ({thresholds.model_key}) 与当前引擎 ({engine.model_key}) 不一致，已拒绝运行。"
        )

    images_path = Path(images_dir)
    files = scan_media(images_path, "images")  # raises InputDirectoryError
    out_dir = Path(output_dir) if output_dir is not None else config.output_dir
    cfg = config.section("search")
    preview_max = int(cfg.get("preview_max_dimension", 1600))
    thumb_w = int(cfg.get("thumbnail_width", 640))
    quality = quality if quality is not None else QualityAccumulator()

    total = len(files)
    progress.stage_start("图片检索", total, unit="images")
    t_stage = time.perf_counter()

    observations: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    sums = {
        "decode_seconds": 0.0, "detect_seconds": 0.0, "extract_seconds": 0.0,
        "quality_seconds": 0.0, "match_seconds": 0.0, "asset_seconds": 0.0,
        "total_processing_seconds": 0.0,
    }
    processed_ok = 0
    with_faces = 0
    total_faces = 0

    for idx, path in enumerate(files):
        rel = path.relative_to(images_path).as_posix()
        progress.file_start(idx, total, rel)
        t_file = time.perf_counter()
        hit_for_file: dict[str, Any] | None = None
        obs: dict[str, Any] = {
            "file": rel,
            "abs_path": str(path.resolve()),
            "width": None,
            "height": None,
            "faces_detected": 0,
            "processing_seconds": None,
            "best": None,
            "level": None,
            "asset_error": None,
            "error": None,
        }
        try:
            # --- Decode ---
            t0 = time.perf_counter()
            try:
                image = load_image_bgr(path)
            except MediaDecodeError as exc:
                obs["error"] = str(exc)
                errors.append({"media_type": "image", "file": rel, "stage": "decode", "error": str(exc)})
                obs["processing_seconds"] = round(time.perf_counter() - t_file, 4)
                continue
            sums["decode_seconds"] += time.perf_counter() - t0
            h_img, w_img = image.shape[:2]
            obs["width"], obs["height"] = int(w_img), int(h_img)

            # --- Detect + embed (all faces) ---
            try:
                analysis = engine.analyze(image)
            except Exception as exc:  # noqa: BLE001 - keep going on per-file failures
                msg = f"人脸分析失败: {exc}"
                obs["error"] = msg
                errors.append({"media_type": "image", "file": rel, "stage": "analyze", "error": msg})
                obs["processing_seconds"] = round(time.perf_counter() - t_file, 4)
                continue
            sums["detect_seconds"] += analysis.timings.detect_seconds
            sums["extract_seconds"] += analysis.timings.extract_seconds
            sums["quality_seconds"] += analysis.timings.quality_seconds
            faces = analysis.faces
            obs["faces_detected"] = len(faces)
            total_faces += len(faces)
            if faces:
                with_faces += 1
            for face in faces:
                quality.add(face.width, face.height, face.blur_laplacian, face.det_score)

            # --- Match every face against the reference template ---
            match = match_faces(faces, reference.vector, thresholds)
            sums["match_seconds"] += match.match_seconds
            if match.best_index is None or match.best_similarity is None:
                obs["level"] = LEVEL_NO_MATCH
            else:
                best_face = faces[match.best_index]
                sim = float(match.best_similarity)
                level = classify_similarity(sim, thresholds)
                best = {"similarity": round(sim, 6), **_face_summary(best_face)}
                obs["best"] = best
                obs["level"] = level

                if level != LEVEL_NO_MATCH:
                    new_hit: dict[str, Any] | None = None
                    slug = safe_slug(Path(rel).stem + "|" + rel)
                    name = f"img_{idx + 1:04d}_{slug}.jpg"
                    preview_path = out_dir / "images" / name
                    thumb_path = out_dir / "thumbnails" / "images" / name
                    thumbnail_rel: str | None = f"thumbnails/images/{name}"
                    preview_rel: str | None = f"images/{name}"
                    if generate_assets:
                        t_asset = time.perf_counter()
                        try:
                            _draw_and_save_assets(
                                image, best_face.bbox, sim, level, preview_path, thumb_path,
                                preview_max_dimension=preview_max, thumbnail_width=thumb_w,
                            )
                        except Exception as exc:  # noqa: BLE001
                            msg = f"预览图生成失败: {exc}"
                            obs["asset_error"] = msg
                            errors.append({"media_type": "image", "file": rel, "stage": "assets", "error": msg})
                            thumbnail_rel, preview_rel = None, None
                        sums["asset_seconds"] += time.perf_counter() - t_asset
                    else:
                        thumbnail_rel, preview_rel = None, None

                    new_hit = {
                        "file": rel,
                        "abs_path": str(path.resolve()),
                        "width": int(w_img),
                        "height": int(h_img),
                        "faces_detected": len(faces),
                        "similarity": round(sim, 6),
                        "level": level,
                        "level_label": LEVEL_LABELS[level],
                        "level_label_zh": LEVEL_LABELS_ZH[level],
                        "bbox": _bbox_list(best_face),
                        "face_width": int(round(best_face.width)),
                        "face_height": int(round(best_face.height)),
                        "det_score": round(float(best_face.det_score), 5),
                        "blur_laplacian": round(float(best_face.blur_laplacian), 3),
                        "processing_seconds": None,  # filled below
                        "thumbnail": thumbnail_rel,
                        "preview": preview_rel,
                    }
                    hits.append(new_hit)
                    hit_for_file = new_hit
            processed_ok += 1
        except Exception as exc:  # noqa: BLE001 - last-resort guard, never abort the batch
            msg = f"处理失败: {type(exc).__name__}: {exc}"
            obs["error"] = msg
            errors.append({"media_type": "image", "file": rel, "stage": "unknown", "error": msg})
        finally:
            proc_s = time.perf_counter() - t_file
            if obs["processing_seconds"] is None:
                obs["processing_seconds"] = round(proc_s, 4)
                sums["total_processing_seconds"] += proc_s
            else:
                sums["total_processing_seconds"] += float(obs["processing_seconds"])
            observations.append(obs)
            if hit_for_file is not None:
                hit_for_file["processing_seconds"] = round(proc_s, 4)
            progress.file_done(idx, total, rel, proc_s)

    elapsed = time.perf_counter() - t_stage
    progress.stage_end()
    stats: dict[str, Any] = {
        "images_scanned": total,
        "images_processed": processed_ok,
        "images_failed": sum(1 for o in observations if o.get("error")),
        "images_with_faces": with_faces,
        "images_with_hits": len(hits),
        "hit_images_strong": sum(1 for h in hits if h["level"] == "strong"),
        "hit_images_review": sum(1 for h in hits if h["level"] == "review"),
        "faces_detected": total_faces,
        "elapsed_seconds": round(elapsed, 4),
        "avg_processing_seconds": round(sums["total_processing_seconds"] / processed_ok, 5) if processed_ok else None,
        "images_per_second": round(processed_ok / elapsed, 3) if elapsed > 0 and processed_ok else None,
        "faces_per_second": round(total_faces / elapsed, 3) if elapsed > 0 else None,
    }
    for key, value in sums.items():
        stats[key] = round(value, 5)
    return ImageSearchResult(
        directory=str(images_path),
        total_files=total,
        observations=observations,
        hits=hits,
        errors=errors,
        stats=stats,
        quality=quality,
        output_dir=str(out_dir),
    )
