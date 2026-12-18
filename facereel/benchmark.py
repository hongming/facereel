"""Performance measurement and benchmark.json payloads (real measured values only)."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import re
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .config import FaceReelConfig
from .errors import InputDirectoryError
from .face_engine import create_engine, normalize_vector, runtime_environment
from .ffmpeg_utils import find_ffmpeg
from .matcher import thresholds_for_model
from .quality import QualityAccumulator
from .report import now_iso
from .video_search import search_videos, resolve_search_settings

PACKAGE_NAMES = [
    "insightface", "onnxruntime", "onnx", "numpy", "opencv-python",
    "pillow", "pillow-heif", "scikit-image", "scipy", "pyyaml", "rich", "psutil",
    "pytest",
]


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _ffmpeg_version() -> dict[str, Any]:
    try:
        exe = find_ffmpeg()
        proc = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=15)
        first = (proc.stdout or "").splitlines()[0].strip() if proc.stdout else ""
        enc = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=15)
        encoders = enc.stdout or ""
        return {
            "path": exe,
            "version": first,
            "libx264": bool(re.search(r"\blibx264\b", encoders)),
            "aac": bool(re.search(r"\baac\b", encoders)),
        }
    except Exception as exc:  # noqa: BLE001
        return {"path": None, "version": None, "error": f"{type(exc).__name__}: {exc}"}


def collect_environment() -> dict[str, Any]:
    """Machine/software details for benchmark.json (no personal data)."""
    mem_gb = None
    try:
        import psutil

        mem_gb = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    except Exception:  # noqa: BLE001
        pass
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": _cpu_count(),
        "memory_gb": mem_gb,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "packages": package_versions(),
        "ffmpeg": _ffmpeg_version(),
        "onnxruntime": runtime_environment(),
        "opencv_version": _safe_cv2_version(),
        "timestamp": now_iso(),
    }


def _safe_cv2_version() -> str | None:
    try:
        import cv2

        return str(cv2.__version__)
    except Exception:  # noqa: BLE001
        return None


def memory_snapshot() -> dict[str, float | None]:
    """Current RSS and process-lifetime peak RSS in MiB."""
    rss_mb: float | None = None
    try:
        import psutil

        rss_mb = round(psutil.Process().memory_info().rss / (1024 ** 2), 1)
    except Exception:  # noqa: BLE001
        pass
    peak_mb: float | None = None
    try:
        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux reports KiB.
        peak_mb = round(peak / (1024 ** 2) if sys.platform == "darwin" else peak / 1024.0, 1)
    except Exception:  # noqa: BLE001
        pass
    if rss_mb is not None and peak_mb is not None:
        peak_mb = max(peak_mb, rss_mb)
    return {"rss_mb": rss_mb, "peak_rss_mb": peak_mb}


def summarize_resolutions(pairs: list[tuple[int, int]]) -> list[dict[str, int]]:
    counts: dict[tuple[int, int], int] = {}
    for w, h in pairs:
        try:
            key = (int(w), int(h))
        except (TypeError, ValueError):
            continue
        if key[0] > 0 and key[1] > 0:
            counts[key] = counts.get(key, 0) + 1
    return [
        {"width": w, "height": h, "count": c}
        for (w, h), c in sorted(counts.items(), key=lambda kv: (-kv[1], -kv[0][0] * kv[0][1]))
    ]


def _image_resolution_pairs(image_observations: list[dict[str, Any]] | None) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for obs in image_observations or []:
        if obs.get("error") is None and obs.get("width") and obs.get("height"):
            pairs.append((obs["width"], obs["height"]))
    return pairs


def _video_resolution_pairs(video_observations: list[dict[str, Any]] | None) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for obs in video_observations or []:
        probe = obs.get("probe") or {}
        if probe.get("width") and probe.get("height"):
            pairs.append((probe["width"], probe["height"]))
    return pairs


def build_benchmark_payload(
    *,
    mode: str,
    engine_info: dict[str, Any],
    quality_dict: dict[str, Any],
    image_stats: dict[str, Any] | None = None,
    video_stats: dict[str, Any] | None = None,
    image_observations: list[dict[str, Any]] | None = None,
    video_observations: list[dict[str, Any]] | None = None,
    environment: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
    thresholds: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    decode_only: dict[str, Any] | None = None,
    per_video: list[dict[str, Any]] | None = None,
    reference: dict[str, Any] | None = None,
    errors: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble benchmark.json. Every number comes from this actual run."""
    img = image_stats or {}
    vid = video_stats or {}
    env = environment or collect_environment()
    mem = memory or memory_snapshot()

    def _sum(a_key: str, b_key: str | None = None) -> float | None:
        a = img.get(a_key)
        b = vid.get(b_key or a_key)
        if a is None and b is None:
            return None
        return round(float(a or 0.0) + float(b or 0.0), 5)

    performance: dict[str, Any] = {
        "model_load_seconds": engine_info.get("load_seconds"),
        "model_warmup_seconds": engine_info.get("warmup_seconds"),
        "backend": engine_info.get("backend"),
        "model_key": engine_info.get("model_key"),
        "providers_requested": engine_info.get("providers_requested"),
        "providers_active": engine_info.get("providers_active"),
        "image_stage_seconds": img.get("elapsed_seconds"),
        "image_avg_processing_seconds": img.get("avg_processing_seconds"),
        "images_per_second": img.get("images_per_second"),
        "faces_per_second_images": img.get("faces_per_second"),
        "image_decode_seconds": img.get("decode_seconds"),
        "image_detect_seconds": img.get("detect_seconds"),
        "image_extract_seconds": img.get("extract_seconds"),
        "image_quality_seconds": img.get("quality_seconds"),
        "image_match_seconds": img.get("match_seconds"),
        "image_asset_seconds": img.get("asset_seconds"),
        "video_stage_seconds": vid.get("elapsed_seconds"),
        "video_analysis_seconds": vid.get("analysis_elapsed_seconds"),
        "video_realtime_factor": vid.get("realtime_factor"),
        "video_seconds_processed": vid.get("video_seconds_processed"),
        "video_decode_wait_seconds": vid.get("decode_wait_seconds"),
        "video_detect_seconds": vid.get("detect_seconds"),
        "video_extract_seconds": vid.get("extract_seconds"),
        "video_quality_seconds": vid.get("quality_seconds"),
        "video_match_seconds": vid.get("match_seconds"),
        "video_asset_seconds": vid.get("asset_seconds"),
        "clip_export_seconds": vid.get("clip_export_seconds"),
        "decode_wait_seconds": vid.get("decode_wait_seconds"),
        "detect_seconds": _sum("detect_seconds"),
        "extract_seconds": _sum("extract_seconds"),
        "match_seconds": _sum("match_seconds"),
        "quality_seconds": _sum("quality_seconds"),
        "asset_seconds": _sum("asset_seconds"),
        "peak_memory_mb": mem.get("peak_rss_mb"),
        "rss_mb": mem.get("rss_mb"),
        "sampled_frames": vid.get("sampled_frames"),
        "decode_only": decode_only,
        "notes": [
            "All values are measured on this machine during this run; nothing is estimated or fabricated.",
            "video_realtime_factor = processed video seconds / analysis wall seconds (higher is faster; 4.0x means 60s of video processed in 15s).",
            "decode_wait_seconds is time the main thread waited on FFmpeg's raw-frame pipe; it overlaps AI inference and is not a standalone decode cost.",
            "decode_only (benchmark command only) is a separate FFmpeg pass decoding the first N seconds to null with no AI inference.",
        ],
    }

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": now_iso(),
        "mode": mode,
        "environment": env,
        "model": engine_info,
        "thresholds": thresholds,
        "settings": settings,
        "reference": reference,
        "performance": performance,
        "input_resolutions": {
            "images": summarize_resolutions(_image_resolution_pairs(image_observations)),
            "videos": summarize_resolutions(_video_resolution_pairs(video_observations)),
        },
        "face_size_distribution": {
            "buckets": quality_dict.get("face_size_buckets", []),
            "blur_laplacian": quality_dict.get("blur_laplacian"),
            "det_score": quality_dict.get("det_score"),
            "total_faces": quality_dict.get("total_faces", 0),
        },
        "image_stats": img or None,
        "video_stats": vid or None,
        "per_video": per_video or [],
        "errors": errors or [],
        "accuracy_note": (
            "No ground-truth annotations were used for this benchmark. Performance numbers only; "
            "accuracy is not verified unless `evaluate` is run with your own labeled data."
        ),
    }
    if extra:
        payload.update(extra)
    return payload


# --------------------------------------------------------------------------- #
# Decode-only FFmpeg pass and the `benchmark` command implementation
# --------------------------------------------------------------------------- #
_BENCH_RTIME_RE = re.compile(r"bench:\s*utime=([0-9.]+)s\s+stime=([0-9.]+)s\s+rtime=([0-9.]+)s")
_FRAME_RE = re.compile(r"frame=\s*(\d+)")


def measure_decode_only(
    video_path: str | Path,
    *,
    media_seconds: float,
    limit_seconds: float | None = None,
    ffmpeg_bin: str | None = None,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """Decode video to null with FFmpeg's -benchmark (no AI) for a decode-only cost."""
    exe = ffmpeg_bin or find_ffmpeg()
    cmd = [exe, "-hide_banner", "-nostdin", "-nostats", "-benchmark"]
    if limit_seconds is not None and limit_seconds > 0:
        cmd += ["-t", f"{limit_seconds:.3f}"]
    cmd += ["-i", str(video_path), "-map", "0:v:0", "-an", "-sn", "-dn", "-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"decode-only ffmpeg 超时 ({timeout:.0f}s)"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"decode-only ffmpeg 失败: {type(exc).__name__}: {exc}"}
    stderr = proc.stderr or ""
    m = _BENCH_RTIME_RE.search(stderr)
    frames_m = _FRAME_RE.findall(stderr)
    frames = int(frames_m[-1]) if frames_m else None
    if proc.returncode != 0 or not m:
        tail = " | ".join(stderr.strip().splitlines()[-2:])
        return {"ok": False, "error": f"decode-only 无法解析 (exit {proc.returncode}): {tail}"}
    rtime = float(m.group(3))
    return {
        "ok": True,
        "decode_seconds": round(rtime, 4),
        "utime_seconds": float(m.group(1)),
        "stime_seconds": float(m.group(2)),
        "frames": frames,
        "media_seconds": round(media_seconds, 3),
        "realtime_factor": round(media_seconds / rtime, 2) if rtime > 0 else None,
    }


def _clip_per_video(video_obs: dict[str, Any], duration_limit: float | None) -> dict[str, Any]:
    probe = video_obs.get("probe") or {}
    dur = float(probe.get("duration_seconds") or 0.0)
    processed = min(dur, duration_limit) if duration_limit else dur
    return {"file": video_obs.get("file"), "processed_seconds": processed, "duration_seconds": dur}


def run_benchmark(
    videos_dir: str | Path,
    config: FaceReelConfig,
    *,
    duration: float | None = 60.0,
    sample_fps: float | None = None,
    reference_dir: str | Path | None = None,
    images_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    progress: Any | None = None,
) -> dict[str, Any]:
    """Benchmark video processing on the first ``duration`` seconds of each video.

    Uses a synthetic, non-identity vector for matching when no ``reference_dir``
    is given: detection, alignment, embedding and matching still execute on every
    sampled frame, so timings are real. Returns the benchmark payload (also
    written to ``<output>/reports/benchmark.json`` by the CLI).
    """
    vdir = Path(videos_dir)
    if not vdir.exists() or not vdir.is_dir():
        raise InputDirectoryError(f"视频目录不存在或不是文件夹: {vdir}")
    if images_dir is not None:
        ipath = Path(images_dir)
        if not ipath.exists() or not ipath.is_dir():
            raise InputDirectoryError(f"图片目录不存在或不是文件夹: {ipath}")
    if duration is not None and duration <= 0:
        raise ValueError("duration 必须大于 0")
    out_dir = Path(output_dir) if output_dir is not None else config.output_dir
    progress = progress
    started = time.perf_counter()
    env_before = collect_environment()
    env_before["memory_at_start_mb"] = memory_snapshot().get("rss_mb")

    engine = create_engine(config, load=False)
    engine.load()
    model_load_seconds = float(engine.info.load_seconds)
    thresholds = thresholds_for_model(config, engine.info.model_key)
    settings = resolve_search_settings(config, sample_fps=sample_fps if sample_fps is not None else config.section("search").get("sample_fps", 2))

    if reference_dir is not None:
        from .reference import register_reference

        template = register_reference(reference_dir, engine, config, progress=None)
        ref_info = {
            "source": "reference_dir",
            "person_id": template.person_id,
            "usable_photos": template.usable_count,
            "note": "Matching uses the real reference template; benchmark measures speed, not accuracy.",
        }
    else:
        dim = int(engine.info.embedding_dim)
        vec = normalize_vector(np.ones(dim, dtype=np.float32))
        template = SimpleNamespace(
            vector=vec, engine_backend=engine.info.backend, model_key=engine.info.model_key,
            embedding_dim=dim, person_id="benchmark_synthetic",
        )
        ref_info = {
            "source": "synthetic_non_identity_vector",
            "person_id": "benchmark_synthetic",
            "embedding_dim": dim,
            "note": "A synthetic constant vector is used only to exercise matching; it represents no person.",
        }

    quality = QualityAccumulator()
    image_result = None
    if images_dir is not None:
        from .image_search import search_images

        image_result = search_images(
            Path(images_dir), engine, template, thresholds, config,
            output_dir=out_dir, progress=progress, quality=quality, generate_assets=False,
        )
    result = search_videos(
        vdir, engine, template, thresholds, config,
        output_dir=out_dir, progress=progress, quality=quality,
        export_clips=False,
        sample_fps=settings["sample_fps"],
        max_seconds_per_video=duration,
        write_assets=False, build_segments=False,
    )
    errors = list(image_result.errors if image_result is not None else []) + list(result.errors)

    # Decode-only pass (separate, no AI) for each probed video.
    decode_per_video: list[dict[str, Any]] = []
    for obs in result.observations:
        probe = obs.get("probe")
        if not probe:
            continue
        info = _clip_per_video(obs, duration)
        try:
            limit = duration if duration is not None else None
            measured = measure_decode_only(
                obs["abs_path"], media_seconds=info["processed_seconds"], limit_seconds=limit
            )
        except Exception as exc:  # noqa: BLE001
            measured = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        measured["file"] = obs["file"]
        decode_per_video.append(measured)
    ok_dec = [d for d in decode_per_video if d.get("ok")]
    decode_only: dict[str, Any] | None = None
    if decode_per_video:
        dec_s = sum(float(d["decode_seconds"]) for d in ok_dec)
        dec_media = sum(float(d["media_seconds"]) for d in ok_dec)
        decode_only = {
            "ok": len(ok_dec) == len(decode_per_video) and bool(ok_dec),
            "decode_seconds": round(dec_s, 4),
            "frames": sum(int(d.get("frames") or 0) for d in ok_dec),
            "media_seconds": round(dec_media, 3),
            "realtime_factor": round(dec_media / dec_s, 2) if dec_s > 0 else None,
            "per_video": decode_per_video,
            "note": "Separate FFmpeg pass with -benchmark, decoding the first N seconds to null (no AI).",
        }

    per_video: list[dict[str, Any]] = []
    for v in result.videos:
        p = v.get("probe") or {}
        st = v.get("stats") or {}
        per_video.append({
            "file": v["file"],
            "duration_seconds": p.get("duration_seconds"),
            "width": p.get("width"), "height": p.get("height"), "rotation": p.get("rotation"),
            "fps": p.get("fps"), "codec": p.get("codec"), "audio_present": p.get("audio_present"),
            "is_vfr": p.get("is_vfr"),
            "processed_seconds": st.get("processed_seconds"),
            "realtime_factor": st.get("realtime_factor"),
            "sampled_frames": st.get("sampled_frames"),
            "frames_with_faces": st.get("frames_with_faces"),
            "faces_detected": st.get("faces_detected"),
            "analysis_seconds": st.get("analysis_seconds"),
            "decode_wait_seconds": st.get("decode_wait_seconds"),
            "detect_seconds": st.get("detect_seconds"),
            "extract_seconds": st.get("extract_seconds"),
            "match_seconds": st.get("match_seconds"),
            "quality_seconds": st.get("quality_seconds"),
            "error": v.get("error"),
        })

    memory_after = memory_snapshot()
    env = collect_environment()
    env["memory_at_start_mb"] = env_before.get("memory_at_start_mb")
    env["memory_after_mb"] = memory_after.get("rss_mb")
    env["cpu_count"] = _cpu_count()

    settings_out = {
        "sample_fps": settings["sample_fps"],
        "duration_limit_seconds": duration,
        "duration_rule": "Process the first N seconds of each video (N = duration_limit_seconds); all videos are benchmarked.",
        "export_clips": False,
        "write_assets": False,
        "images_benchmarked": image_result is not None,
        "engine_load_seconds_external": round(model_load_seconds, 4),
    }
    payload = build_benchmark_payload(
        mode="benchmark",
        engine_info=engine.info.to_dict(),
        quality_dict=quality.to_dict(),
        image_stats=image_result.stats if image_result is not None else None,
        video_stats=result.stats,
        image_observations=image_result.observations if image_result is not None else None,
        video_observations=result.observations,
        environment=env,
        memory=memory_after,
        thresholds=thresholds.to_dict(),
        settings=settings_out,
        decode_only=decode_only,
        per_video=per_video,
        reference=ref_info,
        errors=errors,
        extra={
            "total_benchmark_seconds": round(time.perf_counter() - started, 4),
            "videos_found": result.total_files,
            "images_found": image_result.total_files if image_result is not None else 0,
        },
    )
    return payload


def _cpu_count() -> int | None:
    try:
        import psutil

        return int(psutil.cpu_count(logical=True) or 0) or None
    except Exception:  # noqa: BLE001
        return None
