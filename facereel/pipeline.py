"""Search orchestration: engine -> reference -> images -> videos -> reports."""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import baidu_pan, benchmark
from .config import FaceReelConfig, load_config
from .errors import BaiduError, ConfigError, FFmpegMissingError, InputDirectoryError
from .face_engine import create_engine
from .ffmpeg_utils import find_ffmpeg, find_ffprobe
from .image_search import ImageSearchResult, search_images
from .matcher import Thresholds, thresholds_for_model
from .media import scan_media
from .progress import NullProgress
from .quality import QualityAccumulator
from .reference import ReferenceTemplate, register_reference
from .report import now_iso, write_reports
from .video_search import VideoSearchResult, resolve_search_settings, search_videos


@dataclass
class RunOutcome:
    data: dict[str, Any]
    written: dict[str, str]
    reference: ReferenceTemplate
    thresholds: Thresholds
    engine_info: dict[str, Any]


def _empty_image_stats() -> dict[str, Any]:
    return {
        "images_scanned": 0, "images_processed": 0, "images_failed": 0, "images_with_faces": 0,
        "images_with_hits": 0, "hit_images_strong": 0, "hit_images_review": 0, "faces_detected": 0,
        "elapsed_seconds": 0.0, "avg_processing_seconds": None, "images_per_second": None,
        "faces_per_second": None, "decode_seconds": 0.0, "detect_seconds": 0.0, "extract_seconds": 0.0,
        "quality_seconds": 0.0, "match_seconds": 0.0, "asset_seconds": 0.0,
        "total_processing_seconds": 0.0,
    }


def _empty_video_stats() -> dict[str, Any]:
    return {
        "videos_scanned": 0, "videos_processed": 0, "videos_failed": 0, "videos_with_segments": 0,
        "sampled_frames": 0, "frames_with_faces": 0, "faces_detected": 0, "hit_frames": 0,
        "segments_total": 0, "segments_strong": 0, "segments_review": 0, "clips_exported": 0,
        "video_seconds_processed": 0.0, "realtime_factor": None, "elapsed_seconds": 0.0,
        "analysis_elapsed_seconds": 0.0, "decode_wait_seconds": 0.0, "detect_seconds": 0.0,
        "extract_seconds": 0.0, "quality_seconds": 0.0, "match_seconds": 0.0, "asset_seconds": 0.0,
        "clip_export_seconds": 0.0,
    }


def run_search(
    reference_dir: str | Path,
    *,
    images_dir: str | Path | None = None,
    videos_dir: str | Path | None = None,
    baidu_dir: str | None = None,
    baidu_kind: str = "all",
    config: FaceReelConfig | None = None,
    sample_fps: float | None = None,
    merge_gap_seconds: float | None = None,
    minimum_hits: int | None = None,
    clip_padding_before: float | None = None,
    clip_padding_after: float | None = None,
    export_clips: bool = False,
    candidate_threshold: float | None = None,
    strong_match_threshold: float | None = None,
    output_dir: str | Path | None = None,
    progress: Any | None = None,
    baidu_client: Any | None = None,
) -> RunOutcome:
    """Run one complete search and write the static report bundle.

    Fatal conditions (bad config, engine/model failure, unusable reference) raise
    typed FaceReelError subclasses. Individual media/FFmpeg failures are recorded
    in ``errors`` and never abort the whole run.
    """
    progress = progress or NullProgress()
    config = config or load_config()
    if baidu_kind not in ("all", "images", "videos"):
        raise ConfigError("baidu_kind 必须是 all / images / videos 之一。")
    if baidu_dir is not None and (images_dir is not None or videos_dir is not None):
        raise ConfigError("--baidu-dir 目前不能与 --images/--videos 同时使用；请在一次运行中只选择一种媒体来源。")
    if images_dir is None and videos_dir is None and baidu_dir is None:
        raise ConfigError("至少需要指定 --images、--videos 或 --baidu-dir 之一。")
    try:
        settings = resolve_search_settings(
            config, sample_fps=sample_fps, merge_gap_seconds=merge_gap_seconds, minimum_hits=minimum_hits,
            clip_padding_before=clip_padding_before, clip_padding_after=clip_padding_after,
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    ref_path = Path(reference_dir).expanduser()
    if not ref_path.exists() or not ref_path.is_dir():
        # Fail fast before spending time loading models.
        from .errors import ReferenceBuildError

        raise ReferenceBuildError(f"参考照片目录不存在或不是文件夹: {ref_path}")

    # ---- Baidu Netdisk listing (validates OAuth & authorization before model load) ----
    baidu_cfg = config.section("baidu")
    baidu_ctx: dict[str, Any] | None = None
    baidu_errors_early: list[dict[str, Any]] = []
    if baidu_dir is not None:
        progress.log(f"正在连接百度网盘并列举目录: {baidu_dir}")
        bclient = baidu_client if baidu_client is not None else baidu_pan.create_baidu_client(config)
        kinds = ("image", "video") if baidu_kind == "all" else (("image",) if baidu_kind == "images" else ("video",))
        listing = bclient.walk_media(
            baidu_dir,
            kinds=kinds,
            max_files=int(baidu_cfg["max_files"]),
            max_directories=int(baidu_cfg["max_directories"]),
        )
        baidu_ctx = {
            "client": bclient,
            "listing": listing,
            "kind": baidu_kind,
            "uri": "baidu://" + listing.remote_dir,
        }
        for entry in listing.errors:
            err = {
                "media_type": "directory",
                "file": str(entry.get("path", "")),
                "stage": str(entry.get("stage", "list")),
                "error": str(entry.get("error", "")),
            }
            baidu_errors_early.append(err)
            progress.log(f"百度网盘子目录列举失败: {err['file']}: {err['error']}", "warn")
        n_img = sum(1 for f in listing.files if f.kind == "image")
        n_vid = sum(1 for f in listing.files if f.kind == "video")
        progress.log(
            f"百度网盘目录列举完成: {listing.remote_dir} · 图片 {n_img} 张 · 视频 {n_vid} 个 · "
            f"遍历 {listing.directories_scanned} 个目录（跳过不支持的文件 {listing.skipped_unsupported} 个）",
            "ok",
        )
        if not listing.files:
            progress.log("百度网盘中未找到支持的媒体文件（图片 JPG/JPEG/PNG/HEIC/HEIF 或视频 MP4/MOV/M4V）。", "warn")

    out_dir = Path(output_dir) if output_dir is not None else config.output_dir
    out_dir = out_dir.expanduser().resolve()
    subs = ["images", "videos", "clips", "thumbnails/images", "thumbnails/videos", "reports"]
    if baidu_ctx is not None:
        subs.append("cache")
    for sub in subs:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    # Marker used by `clean` as a safety guard so it only deletes FaceReel outputs.
    marker = out_dir / ".facereel_output"
    if not marker.exists():
        marker.write_text(
            "FaceReel generated output directory; safe to clean via `main.py clean`.\n",
            encoding="utf-8",
        )
    t_run_start = time.perf_counter()
    started_at = now_iso()

    # ---- Engine (model download only if absent; fully offline afterwards) ----
    progress.log("正在加载人脸模型 …（首次运行会自动下载权重，之后可完全离线运行）")
    engine = create_engine(config, load=False)
    engine.load()
    engine_info = engine.info.to_dict()
    progress.log(
        f"模型就绪: {engine.info.model_name} · 后端 {', '.join(engine.info.providers_active) or '—'} · "
        f"加载 {engine.info.load_seconds:.2f}s",
        "ok",
    )
    thresholds = thresholds_for_model(
        config, engine.info.model_key,
        candidate_override=candidate_threshold, strong_override=strong_match_threshold,
    )

    # ---- Reference template (in-memory only) ----
    t_ref = time.perf_counter()
    reference_thumb = out_dir / "thumbnails" / "reference.jpg"
    progress.log(f"注册参考人物: {reference_dir}")
    reference = register_reference(
        reference_dir, engine, config,
        thumbnail_path=reference_thumb, progress=progress,
    )
    ref_seconds = time.perf_counter() - t_ref
    for warning in reference.warnings:
        progress.log(f"参考照片提示: {warning}", "warn")

    quality = QualityAccumulator()
    errors: list[dict[str, Any]] = list(baidu_errors_early)
    input_dirs: dict[str, str] = {"reference": str(Path(reference_dir))}

    # ---- Baidu Netdisk materialization into a run-local cache ----
    baidu_summary: dict[str, Any] | None = None
    baidu_remote_map: dict[str, str] = {}
    baidu_logical_images = False
    baidu_logical_videos = False
    cache_baidu_root: Path | None = None
    if baidu_ctx is not None:
        listing = baidu_ctx["listing"]
        bclient = baidu_ctx["client"]
        cache_baidu_root = out_dir / "cache" / "baidu"
        if cache_baidu_root.exists():
            shutil.rmtree(cache_baidu_root)
        cache_images = cache_baidu_root / "images"
        cache_videos = cache_baidu_root / "videos"
        cache_images.mkdir(parents=True, exist_ok=True)
        cache_videos.mkdir(parents=True, exist_ok=True)
        baidu_remote_map = {f.rel_path: f.remote_path for f in listing.files}
        progress.log(f"开始下载百度网盘文件到临时缓存: {len(listing.files)} 个（缓存将在报告生成后清理，除非 baidu.keep_cache=true）")
        fetch = bclient.materialize(
            listing.files,
            images_root=cache_images,
            videos_root=cache_videos,
            progress=progress,
            max_file_bytes=int(float(baidu_cfg["max_file_gb"]) * 1024 ** 3),
            max_total_bytes=int(float(baidu_cfg["max_total_gb"]) * 1024 ** 3),
            workers=int(baidu_cfg.get("download_workers", 4)),
        )
        for failure in fetch.failures:
            errors.append({
                "media_type": failure.get("media_type", "image"),
                "file": failure.get("file", ""),
                "stage": failure.get("stage", "fetch"),
                "error": failure.get("error", ""),
            })
        n_img = sum(1 for f in listing.files if f.kind == "image")
        n_vid = sum(1 for f in listing.files if f.kind == "video")
        baidu_summary = {
            "remote_dir": listing.remote_dir,
            "kind": baidu_ctx["kind"],
            "directories_scanned": listing.directories_scanned,
            "files_found": len(listing.files),
            "images_found": n_img,
            "videos_found": n_vid,
            "skipped_unsupported": listing.skipped_unsupported,
            "downloaded": len(fetch.downloaded_files),
            "download_failed": len(fetch.failures),
            "downloaded_bytes": int(fetch.bytes_downloaded),
            "fetch_seconds": round(float(fetch.seconds), 3),
            "cache_removed": False,
        }
        progress.log(
            f"百度网盘下载完成: 成功 {len(fetch.downloaded_files)}/{len(listing.files)} · "
            f"{fetch.bytes_downloaded / 1e6:.1f} MB · {fetch.seconds:.2f}s"
            + (f" · 失败 {len(fetch.failures)}（见 errors）" if fetch.failures else ""),
            "ok",
        )
        if baidu_ctx["kind"] in ("all", "images"):
            images_dir = cache_images
            input_dirs["images"] = baidu_ctx["uri"]
            baidu_logical_images = True
        if baidu_ctx["kind"] in ("all", "videos"):
            videos_dir = cache_videos
            input_dirs["videos"] = baidu_ctx["uri"]
            baidu_logical_videos = True

    image_result: ImageSearchResult | None = None
    video_result: VideoSearchResult | None = None
    images_hits: list[dict[str, Any]] = []
    videos_public: list[dict[str, Any]] = []
    observations_images: list[dict[str, Any]] = []
    observations_videos: list[dict[str, Any]] = []

    # ---- Images ----
    if images_dir is not None:
        img_path = Path(images_dir)
        if not baidu_logical_images:
            input_dirs["images"] = str(img_path.resolve()) if img_path.exists() else str(img_path)
        if not img_path.exists() or not img_path.is_dir():
            msg = f"图片目录不存在或不是文件夹: {img_path}"
            errors.append({"media_type": "image", "file": str(img_path), "stage": "input", "error": msg})
            progress.log(msg, "warn")
        else:
            try:
                image_result = search_images(
                    img_path, engine, reference, thresholds, config,
                    output_dir=out_dir, progress=progress, quality=quality,
                )
                images_hits = image_result.hits
                observations_images = image_result.observations
                errors.extend(image_result.errors)
                st = image_result.stats
                progress.log(
                    f"图片检索完成: 扫描 {st['images_scanned']} 张 · 检测人脸 {st['faces_detected']} · "
                    f"命中 {len(images_hits)} 张（高相似 {st['hit_images_strong']} · 待复核 {st['hit_images_review']}） · "
                    f"{st['elapsed_seconds']:.2f}s",
                    "ok",
                )
                if image_result.total_files == 0:
                    progress.log("图片目录为空：未找到支持的图片文件（JPG/JPEG/PNG/HEIC）。", "warn")
            except InputDirectoryError as exc:
                errors.append({"media_type": "image", "file": str(img_path), "stage": "input", "error": str(exc)})
                progress.log(str(exc), "warn")
    else:
        progress.log("未指定 --images，跳过图片检索。")

    # ---- Videos ----
    if videos_dir is not None:
        vid_path = Path(videos_dir)
        if not baidu_logical_videos:
            input_dirs["videos"] = str(vid_path.resolve()) if vid_path.exists() else str(vid_path)
        if not vid_path.exists() or not vid_path.is_dir():
            msg = f"视频目录不存在或不是文件夹: {vid_path}"
            errors.append({"media_type": "video", "file": str(vid_path), "stage": "input", "error": msg})
            progress.log(msg, "warn")
        else:
            ffmpeg_ok = True
            try:
                find_ffmpeg()
                find_ffprobe()
            except FFmpegMissingError as exc:
                ffmpeg_ok = False
                errors.append({"media_type": "video", "file": str(vid_path), "stage": "ffmpeg", "error": str(exc)})
                progress.log(str(exc), "error")
            if ffmpeg_ok:
                try:
                    video_result = search_videos(
                        vid_path, engine, reference, thresholds, config,
                        output_dir=out_dir, progress=progress, quality=quality,
                        export_clips=bool(export_clips),
                        sample_fps=settings["sample_fps"],
                        merge_gap_seconds=settings["merge_gap_seconds"],
                        minimum_hits=settings["minimum_hits"],
                        clip_padding_before=settings["clip_padding_before"],
                        clip_padding_after=settings["clip_padding_after"],
                    )
                    videos_public = video_result.matched_videos
                    observations_videos = video_result.observations
                    errors.extend(video_result.errors)
                    st = video_result.stats
                    speed = f"{st['realtime_factor']:.2f}x 实时" if st.get("realtime_factor") else "—"
                    progress.log(
                        f"视频检索完成: 扫描 {st['videos_scanned']} 个 · 采样 {st['sampled_frames']} 帧 · "
                        f"命中 {st['videos_with_segments']} 个视频 / {st['segments_total']} 个片段 · "
                        f"速度 {speed} · {st['elapsed_seconds']:.2f}s",
                        "ok",
                    )
                    if st.get("clips_exported"):
                        progress.log(f"已导出 {st['clips_exported']} 个视频片段到 {out_dir / 'clips'}", "ok")
                    if video_result.total_files == 0:
                        progress.log("视频目录为空：未找到支持的视频文件（MP4/MOV/M4V）。", "warn")
                    if not export_clips:
                        progress.log("未启用自动片段导出（添加 --export-clips 可启用）。")
                except FFmpegMissingError as exc:
                    errors.append({"media_type": "video", "file": str(vid_path), "stage": "ffmpeg", "error": str(exc)})
                    progress.log(str(exc), "error")
                except InputDirectoryError as exc:
                    errors.append({"media_type": "video", "file": str(vid_path), "stage": "input", "error": str(exc)})
                    progress.log(str(exc), "warn")
    else:
        progress.log("未指定 --videos，跳过视频检索。")

    # ---- Baidu: rewrite local cache paths to logical remote URIs, then remove cache ----
    if baidu_ctx is not None and baidu_summary is not None:
        def _logical_uri(rel: str) -> str:
            remote = baidu_remote_map.get(rel)
            return ("baidu://" + remote) if remote else ("baidu://" + baidu_ctx["listing"].remote_dir)

        for item in list(images_hits) + list(observations_images):
            if isinstance(item, dict) and "abs_path" in item:
                item["abs_path"] = _logical_uri(str(item.get("file", "")))
        for item in list(videos_public) + list(observations_videos):
            if isinstance(item, dict) and "abs_path" in item:
                item["abs_path"] = _logical_uri(str(item.get("file", "")))

        # Replace cache paths in messages/observations with logical remote URIs.
        if cache_baidu_root is not None:
            uri = str(baidu_ctx["uri"])
            prefixes = [
                (str(cache_baidu_root / "images"), uri),
                (str(cache_baidu_root / "videos"), uri),
                (str(cache_baidu_root), uri),
            ]

            def _scrub(value: Any) -> Any:
                if isinstance(value, str):
                    if "cache" in value or "baidu" in value:
                        for old_prefix, new_prefix in prefixes:
                            if old_prefix in value:
                                value = value.replace(old_prefix, new_prefix)
                    return value
                if isinstance(value, list):
                    return [_scrub(v) for v in value]
                if isinstance(value, dict):
                    return {k: _scrub(v) for k, v in value.items()}
                return value

            errors = _scrub(errors)
            images_hits = _scrub(images_hits)
            videos_public = _scrub(videos_public)
            observations_images = _scrub(observations_images)
            observations_videos = _scrub(observations_videos)

            if not bool(baidu_cfg.get("keep_cache", False)):
                shutil.rmtree(cache_baidu_root, ignore_errors=True)
                try:
                    cache_baidu_root.parent.rmdir()
                except OSError:
                    pass
            baidu_summary["cache_removed"] = not cache_baidu_root.exists()
            baidu_summary["cache_kept"] = cache_baidu_root.exists()

    # ---- Aggregate stats ----
    img_stats = image_result.stats if image_result is not None else _empty_image_stats()
    vid_stats = video_result.stats if video_result is not None else _empty_video_stats()
    all_segments = [seg for v in videos_public for seg in (v.get("segments") or [])]
    total_elapsed = time.perf_counter() - t_run_start

    stats: dict[str, Any] = {
        "total_images": int(img_stats.get("images_scanned", 0)),
        "images_processed": int(img_stats.get("images_processed", 0)),
        "images_failed": int(img_stats.get("images_failed", 0)),
        "total_videos": int(vid_stats.get("videos_scanned", 0)),
        "videos_processed": int(vid_stats.get("videos_processed", 0)),
        "videos_failed": int(vid_stats.get("videos_failed", 0)),
        "images_faces_detected": int(img_stats.get("faces_detected", 0)),
        "video_faces_detected": int(vid_stats.get("faces_detected", 0)),
        "total_faces_detected": int(img_stats.get("faces_detected", 0)) + int(vid_stats.get("faces_detected", 0)),
        "hit_images": len(images_hits),
        "strong_images": sum(1 for h in images_hits if h.get("level") == "strong"),
        "review_images": sum(1 for h in images_hits if h.get("level") == "review"),
        "hit_videos": len(videos_public),
        "candidate_segments": len(all_segments),
        "strong_segments": sum(1 for s in all_segments if s.get("level") == "strong"),
        "review_segments": sum(1 for s in all_segments if s.get("level") == "review"),
        "clips_exported": int(vid_stats.get("clips_exported", 0)),
        "sampled_frames": int(vid_stats.get("sampled_frames", 0)),
        "frames_with_faces": int(vid_stats.get("frames_with_faces", 0)),
        "hit_frames": int(vid_stats.get("hit_frames", 0)),
        "video_seconds_processed": float(vid_stats.get("video_seconds_processed", 0.0)),
        "realtime_factor": vid_stats.get("realtime_factor"),
        "model_load_seconds": round(float(engine.info.load_seconds), 4),
        "reference_registration_seconds": round(ref_seconds, 4),
        "image_stage_seconds": round(float(img_stats.get("elapsed_seconds", 0.0)), 4),
        "video_stage_seconds": round(float(vid_stats.get("elapsed_seconds", 0.0)), 4),
        "total_processing_seconds": round(total_elapsed, 3),
        "error_count": len(errors),
        "remote_source": "baidu" if baidu_summary is not None else "local",
        "baidu_files_downloaded": int((baidu_summary or {}).get("downloaded", 0)),
        "baidu_files_failed": int((baidu_summary or {}).get("download_failed", 0)),
        "baidu_bytes_downloaded": int((baidu_summary or {}).get("downloaded_bytes", 0)),
        "baidu_fetch_seconds": float((baidu_summary or {}).get("fetch_seconds", 0.0)),
    }

    # ---- Run metadata and reference summary (no embeddings) ----
    ref_public = reference.to_public_dict()
    thumb_rel: str | None = None
    if reference.thumbnail:
        try:
            thumb_rel = Path(reference.thumbnail).resolve().relative_to(out_dir).as_posix()
        except ValueError:
            thumb_rel = None
    ref_public["thumbnail"] = thumb_rel
    ref_summary = {
        "person_id": reference.person_id,
        "usable_photos": reference.usable_count,
        "embedding_dim": reference.embedding_dim,
        "model_key": reference.model_key,
        "aggregation": reference.aggregation,
    }
    settings_block: dict[str, Any] = {
        **settings,
        "export_clips": bool(export_clips),
        "preview_max_dimension": int(config.section("search").get("preview_max_dimension", 1600)),
        "thumbnail_width": int(config.section("search").get("thumbnail_width", 640)),
        "duration_limit_seconds": None,
        "max_seconds_per_video": None,
    }
    run_block: dict[str, Any] = {
        "mode": "search",
        "person_id": reference.person_id,
        "started_at": started_at,
        "finished_at": now_iso(),
        "reference": ref_public,
        "reference_summary": ref_summary,
        "engine": engine_info,
        "thresholds": thresholds.to_dict(),
        "settings": settings_block,
        "input_dirs": input_dirs,
        "baidu": baidu_summary,
        "config": config.public_dict(),
    }

    env = benchmark.collect_environment()
    memory = benchmark.memory_snapshot()
    per_video = [
        {
            "file": v["file"],
            "duration_seconds": (v.get("probe") or {}).get("duration_seconds"),
            "processed_seconds": (v.get("stats") or {}).get("processed_seconds"),
            "realtime_factor": (v.get("stats") or {}).get("realtime_factor"),
            "sampled_frames": (v.get("stats") or {}).get("sampled_frames"),
            "error": v.get("error"),
        }
        for v in videos_public
    ]
    benchmark_payload = benchmark.build_benchmark_payload(
        mode="search",
        engine_info=engine_info,
        quality_dict=quality.to_dict(),
        image_stats=image_result.stats if image_result is not None else None,
        video_stats=video_result.stats if video_result is not None else None,
        image_observations=observations_images if image_result is not None else None,
        video_observations=observations_videos if video_result is not None else None,
        environment=env,
        memory=memory,
        thresholds=thresholds.to_dict(),
        settings=settings_block,
        per_video=per_video,
        reference=ref_summary,
        errors=errors,
        extra={"total_run_seconds_before_report_write": round(total_elapsed, 4)},
    )

    data: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "run": run_block,
        "stats": stats,
        "images": images_hits,
        "videos": videos_public,
        "errors": errors,
        "quality": quality.to_dict(),
        "performance": benchmark_payload["performance"],
        "benchmark": benchmark_payload,
        "observations": {"images": observations_images, "videos": observations_videos},
    }

    progress.log("正在生成静态 HTML 报告与数据文件 …")
    written = write_reports(data, out_dir)
    return RunOutcome(
        data=data, written=written, reference=reference, thresholds=thresholds, engine_info=engine_info,
    )
