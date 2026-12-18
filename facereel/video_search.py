"""Video search: real-timestamp frame sampling, all-face matching, segment merging.

Decoding uses a local FFmpeg subprocess with a timestamp-based ``select`` filter,
so only ~``sample_fps`` frames per second are sent to the face engine while the
timestamps come from the real decoded frames (VFR-safe). FFmpeg auto-rotates
display-matrix metadata, and every sampled frame runs detection on *all* faces.
"""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .clip_exporter import export_clip, merge_export_ranges
from .config import FaceReelConfig
from .errors import FFmpegMissingError, MediaDecodeError, ModelMismatchError
from .ffmpeg_utils import find_ffmpeg, find_ffprobe
from .matcher import (
    LEVEL_LABELS,
    LEVEL_LABELS_ZH,
    LEVEL_NO_MATCH,
    LEVEL_REVIEW,
    LEVEL_STRONG,
    Thresholds,
    ensure_compatible,
    match_faces,
)
from .media import (
    annotate_face,
    crop_thumbnail_around_face,
    format_timestamp,
    resize_max_dimension,
    safe_slug,
    save_jpeg,
    scan_media,
)
from .progress import NullProgress
from .quality import QualityAccumulator

SHOWINFO_RE = re.compile(
    r"pts_time:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?).*?\bs:(\d+)x(\d+)"
)

DEFAULT_SETTINGS = {
    "sample_fps": 2.0,
    "merge_gap_seconds": 2.0,
    "minimum_hits": 2,
    "clip_padding_before": 3.0,
    "clip_padding_after": 3.0,
}


# --------------------------------------------------------------------------- #
# Probing
# --------------------------------------------------------------------------- #
@dataclass
class VideoProbe:
    path: str
    duration_seconds: float
    fps: float
    avg_fps: float
    r_fps: float
    width: int              # display width after rotation
    height: int             # display height after rotation
    coded_width: int
    coded_height: int
    rotation: int
    codec: str
    pix_fmt: str | None
    audio_present: bool
    is_vfr: bool
    nb_frames: int | None
    start_time: float
    container: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_seconds": round(self.duration_seconds, 4),
            "fps": self.fps,
            "avg_fps": self.avg_fps,
            "r_fps": self.r_fps,
            "width": self.width,
            "height": self.height,
            "coded_width": self.coded_width,
            "coded_height": self.coded_height,
            "rotation": self.rotation,
            "codec": self.codec,
            "pix_fmt": self.pix_fmt,
            "audio_present": self.audio_present,
            "is_vfr": self.is_vfr,
            "nb_frames": self.nb_frames,
            "start_time": round(self.start_time, 4),
            "container": self.container,
        }


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        f = float(value)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_rate(value: Any) -> float:
    if not value or value in ("0/0", "N/A"):
        return 0.0
    text = str(value)
    if "/" in text:
        num, den = text.split("/", 1)
        d = _to_float(den, 0.0)
        return _to_float(num, 0.0) / d if d else 0.0
    return _to_float(text, 0.0)


def _parse_clock(value: Any) -> float:
    """Parse 'HH:MM:SS.xxx' -> seconds (used for some container duration tags)."""
    if not value or not isinstance(value, str) or ":" not in value:
        return 0.0
    try:
        parts = value.split(":")
        h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
        return h * 3600 + m * 60 + s
    except (ValueError, IndexError):
        return 0.0


def probe_video(path: str | Path, ffprobe_bin: str | None = None, timeout: float = 60.0) -> VideoProbe:
    """Inspect a video with ffprobe (rotation, VFR, audio presence, duration)."""
    p = Path(path)
    exe = ffprobe_bin or find_ffprobe()
    cmd = [
        exe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(p),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as exc:
        raise FFmpegMissingError(f"无法执行 ffprobe: {exe}") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaDecodeError(f"ffprobe 超时 ({timeout:.0f}s)") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or "").strip().splitlines()[-2:]
        raise MediaDecodeError(f"ffprobe 无法读取视频: {' | '.join(detail) or '未知错误'}")
    try:
        meta = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise MediaDecodeError(f"ffprobe 输出无法解析: {exc}") from exc

    streams = meta.get("streams") or []
    fmt = meta.get("format") or {}
    video_streams = [
        s for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not video_streams:
        raise MediaDecodeError("文件中没有可用的视频流")
    vs = video_streams[0]

    coded_w = int(vs.get("width") or 0)
    coded_h = int(vs.get("height") or 0)
    if coded_w <= 0 or coded_h <= 0:
        raise MediaDecodeError("视频流缺少有效的宽高信息")

    # Rotation: prefer side_data_list (display matrix), fall back to tags.rotate.
    rotation_raw: Any = 0
    for sd in vs.get("side_data_list") or []:
        if isinstance(sd, dict) and sd.get("rotation") is not None:
            rotation_raw = sd.get("rotation")
            break
    else:
        tags = vs.get("tags") or {}
        rotation_raw = tags.get("rotate", 0)
    rotation = int(round(_to_float(rotation_raw, 0.0)))
    rotation = ((rotation + 180) % 360) - 180
    swap = abs(rotation) % 180 == 90
    width, height = (coded_h, coded_w) if swap else (coded_w, coded_h)

    avg_fps = _parse_rate(vs.get("avg_frame_rate"))
    r_fps = _parse_rate(vs.get("r_frame_rate"))
    fps = avg_fps or r_fps
    nb_frames_raw = vs.get("nb_frames")
    try:
        nb_frames = int(nb_frames_raw) if nb_frames_raw not in (None, "N/A", "") else None
    except (TypeError, ValueError):
        nb_frames = None

    duration = _to_float(fmt.get("duration"), 0.0)
    if duration <= 0:
        duration = _to_float(vs.get("duration"), 0.0)
    if duration <= 0:
        duration = _parse_clock((fmt.get("tags") or {}).get("DURATION")) or _parse_clock((vs.get("tags") or {}).get("DURATION"))
    if duration <= 0 and nb_frames and fps > 0:
        duration = nb_frames / fps

    is_vfr = bool(avg_fps > 0 and r_fps > 0 and abs(avg_fps - r_fps) / max(avg_fps, r_fps) > 0.02)
    audio_present = any(s.get("codec_type") == "audio" for s in streams)
    return VideoProbe(
        path=str(p),
        duration_seconds=float(duration),
        fps=round(float(fps), 4),
        avg_fps=round(float(avg_fps), 4),
        r_fps=round(float(r_fps), 4),
        width=width,
        height=height,
        coded_width=coded_w,
        coded_height=coded_h,
        rotation=rotation,
        codec=str(vs.get("codec_name") or "unknown"),
        pix_fmt=vs.get("pix_fmt"),
        audio_present=audio_present,
        is_vfr=is_vfr,
        nb_frames=nb_frames,
        start_time=_to_float(fmt.get("start_time", vs.get("start_time")), 0.0),
        container=str(fmt.get("format_name") or ""),
    )


# --------------------------------------------------------------------------- #
# Sampled frame decoding
# --------------------------------------------------------------------------- #
class _StderrCollector(threading.Thread):
    """Drain ffmpeg stderr; collect showinfo frame timestamps and error tail."""

    def __init__(self, stream: Any) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.cond = threading.Condition()
        self.infos: deque[tuple[float, int, int]] = deque()
        self.eof = False
        self.tail: deque[str] = deque(maxlen=8)

    def run(self) -> None:
        try:
            for raw in iter(self.stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                m = SHOWINFO_RE.search(line)
                if m:
                    try:
                        ts, w, h = float(m.group(1)), int(m.group(2)), int(m.group(3))
                    except ValueError:
                        continue
                    with self.cond:
                        self.infos.append((ts, w, h))
                        self.cond.notify_all()
                elif not line.startswith(("frame=", "size=")):
                    self.tail.append(line)
        finally:
            with self.cond:
                self.eof = True
                self.cond.notify_all()


def _wait_for_info(collector: _StderrCollector, count: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    with collector.cond:
        while len(collector.infos) < count and not collector.eof:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MediaDecodeError(f"等待 ffmpeg 解码超时 ({timeout:.0f}s)")
            collector.cond.wait(remaining)
        return len(collector.infos) >= count


def _read_exact(stream: Any, size: int) -> tuple[bytearray, int]:
    buf = bytearray(size)
    view = memoryview(buf)
    got = 0
    while got < size:
        try:
            n = stream.readinto(view[got:])
        except AttributeError:  # pragma: no cover - non-buffered fallback
            chunk = stream.read(size - got)
            if not chunk:
                break
            buf[got:got + len(chunk)] = chunk
            n = len(chunk)
        if not n:
            break
        got += n
    return buf, got


def _build_ffmpeg_command(
    ffmpeg_bin: str, path: Path, sample_fps: float, max_seconds: float | None
) -> list[str]:
    interval = 1.0 / float(sample_fps)
    expr = f"isnan(prev_selected_t)+gte(t-prev_selected_t,{interval:.6f})"
    if max_seconds is not None and max_seconds > 0:
        expr = f"({expr})*lt(t,{max_seconds:.6f})"
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
        "-i", str(path),
        "-map", "0:v:0", "-an", "-sn", "-dn",
        "-vf", f"select='{expr}',showinfo",
        "-fps_mode", "passthrough",
    ]
    if max_seconds is not None and max_seconds > 0:
        cmd += ["-t", f"{max_seconds:.6f}"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    return cmd


def sample_video_frames(
    path: str | Path,
    sample_fps: float,
    *,
    max_seconds: float | None = None,
    ffmpeg_bin: str | None = None,
    startup_timeout: float = 90.0,
    frame_timeout: float = 90.0,
) -> Iterator[tuple[int, float, np.ndarray, float]]:
    """Yield ``(index, timestamp_seconds, bgr_frame, decode_wait_seconds)``.

    Only frames chosen by the timestamp-based select filter are decoded to raw
    BGR and sent through the pipe. Timestamps come from showinfo's real PTS.
    The ffmpeg process is always terminated/cleaned up when iteration stops.
    """
    p = Path(path)
    exe = ffmpeg_bin or find_ffmpeg()
    cmd = _build_ffmpeg_command(exe, p, sample_fps, max_seconds)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise FFmpegMissingError(f"无法执行 ffmpeg: {exe}") from exc

    collector = _StderrCollector(proc.stderr)
    collector.start()
    finished_ok = False
    try:
        try:
            has_first = _wait_for_info(collector, 1, startup_timeout)
        except MediaDecodeError:
            has_first = False
        if not has_first:
            # Give the process a moment to exit, then surface its stderr.
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                rc = -1
            collector.join(timeout=3)
            if rc not in (0, None) and not collector.eof:
                pass
            tail = " | ".join(list(collector.tail)[-3:])
            if rc not in (0,):
                raise MediaDecodeError(f"ffmpeg 解码失败 (exit {rc}): {tail or '未知错误'}")
            if not collector.eof:
                raise MediaDecodeError("等待 ffmpeg 解码超时且未获得任何帧")
            return  # valid but no decodable frames

        first_ts, frame_w, frame_h = collector.infos[0]
        if frame_w <= 0 or frame_h <= 0:
            raise MediaDecodeError(f"ffmpeg 返回了无效帧尺寸: {frame_w}x{frame_h}")
        frame_size = frame_w * frame_h * 3
        index = 0
        while True:
            t_wait = time.perf_counter()
            if not _wait_for_info(collector, index + 1, frame_timeout):
                break  # EOF before another frame
            _, w_i, h_i = collector.infos[index]
            if (w_i, h_i) != (frame_w, frame_h):
                raise MediaDecodeError(f"视频帧尺寸发生变化: {frame_w}x{frame_h} -> {w_i}x{h_i}")
            buf, got = _read_exact(proc.stdout, frame_size)
            wait_s = time.perf_counter() - t_wait
            if got == 0:
                break
            if got < frame_size:
                raise MediaDecodeError(f"视频帧数据不完整: 期望 {frame_size} 字节，实际 {got} 字节")
            raw_ts = collector.infos[index][0]
            ts = raw_ts - first_ts
            if not np.isfinite(ts) or ts < 0:
                ts = 0.0
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(frame_h, frame_w, 3).copy()
            yield index, float(ts), frame, wait_s
            index += 1

        # Normal termination: wait for ffmpeg to exit and check status.
        collector.join(timeout=5)
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                rc = proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = -9
        finished_ok = True
        if rc != 0:
            tail = " | ".join(list(collector.tail)[-3:])
            raise MediaDecodeError(f"ffmpeg 解码异常退出 (exit {rc}): {tail or '未知错误'}")
    finally:
        if not finished_ok and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        if collector.is_alive():
            collector.join(timeout=2)
        try:
            if proc.stderr:
                proc.stderr.close()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Segment merging / classification
# --------------------------------------------------------------------------- #
def classify_segment(
    hit_count: int,
    max_similarity: float,
    thresholds: Thresholds,
    minimum_hits: int,
) -> tuple[str, str | None]:
    """Candidate level for a merged segment.

    Single-frame / below-``minimum_hits`` hits are never dropped: they are kept
    as Review items for manual review (even if a single frame scored high).
    """
    if hit_count < int(minimum_hits):
        reason = "single_frame_hit" if hit_count == 1 else "insufficient_hits"
        return LEVEL_REVIEW, reason
    if max_similarity >= thresholds.strong_match_threshold:
        return LEVEL_STRONG, None
    return LEVEL_REVIEW, None


def hits_to_ranges(timestamps: list[float], merge_gap_seconds: float) -> list[tuple[float, float]]:
    """Merge sorted hit timestamps whose consecutive gap is <= merge_gap_seconds."""
    ranges: list[list[float]] = []
    for ts in sorted(float(t) for t in timestamps):
        if ranges and ts - ranges[-1][1] <= float(merge_gap_seconds) + 1e-9:
            ranges[-1][1] = ts
        else:
            ranges.append([ts, ts])
    return [(a, b) for a, b in ranges]


def segment_from_hits(hits: list[dict[str, Any]], thresholds: Thresholds, minimum_hits: int) -> dict[str, Any]:
    """Build one segment dict (without index or screenshot) from frame hits."""
    ordered = sorted(hits, key=lambda h: float(h["timestamp"]))
    first, last = ordered[0], ordered[-1]
    sims = [float(h["similarity"]) for h in ordered]
    best = ordered[0]
    for h in ordered[1:]:
        if float(h["similarity"]) > float(best["similarity"]):
            best = h
    max_sim, avg_sim = max(sims), sum(sims) / len(sims)
    level, reason = classify_segment(len(ordered), max_sim, thresholds, minimum_hits)
    return {
        "index": 0,
        "start_seconds": round(float(first["timestamp"]), 3),
        "end_seconds": round(float(last["timestamp"]), 3),
        "duration_seconds": round(float(last["timestamp"]) - float(first["timestamp"]), 3),
        "hit_count": len(ordered),
        "max_similarity": round(max_sim, 6),
        "avg_similarity": round(avg_sim, 6),
        "level": level,
        "level_label": LEVEL_LABELS[level],
        "level_label_zh": LEVEL_LABELS_ZH[level],
        "review_reason": reason,
        "best": {
            "timestamp": round(float(best["timestamp"]), 3),
            "similarity": round(float(best["similarity"]), 6),
            "bbox": list(best["bbox"]),
            "face_width": int(best["face_width"]),
            "face_height": int(best["face_height"]),
            "det_score": float(best["det_score"]),
            "blur_laplacian": float(best["blur_laplacian"]),
        },
        "screenshot": None,
        "thumbnail": None,
        "clip": None,
    }


@dataclass
class _OpenSegment:
    hits: list[dict[str, Any]] = field(default_factory=list)
    best_hit: dict[str, Any] | None = None
    best_image: Any = None
    last_ts: float = 0.0


class SegmentAccumulator:
    """Streaming merger: consecutive hit frames with gap <= merge_gap form a segment."""

    def __init__(self, merge_gap_seconds: float, minimum_hits: int, thresholds: Thresholds) -> None:
        self.merge_gap_seconds = float(merge_gap_seconds)
        self.minimum_hits = int(minimum_hits)
        self.thresholds = thresholds
        self.finalized_count = 0
        self._open: _OpenSegment | None = None

    def add(self, hit: dict[str, Any], image: np.ndarray | None = None) -> list[dict[str, Any]]:
        """Add one hit frame. Returns any previously open segment finalized by a gap."""
        out: list[dict[str, Any]] = []
        ts = float(hit["timestamp"])
        if self._open is not None and ts - self._open.last_ts > self.merge_gap_seconds + 1e-9:
            out.append(self._finalize())
        if self._open is None:
            self._open = _OpenSegment(hits=[hit], best_hit=hit, best_image=image, last_ts=ts)
        else:
            self._open.hits.append(hit)
            self._open.last_ts = ts
            if float(hit["similarity"]) > float(self._open.best_hit["similarity"]):  # type: ignore[index]
                self._open.best_hit = hit
                if image is not None:
                    self._open.best_image = image
        return out

    def finish(self) -> list[dict[str, Any]]:
        return [self._finalize()] if self._open is not None else []

    def _finalize(self) -> dict[str, Any]:
        assert self._open is not None
        seg = segment_from_hits(self._open.hits, self.thresholds, self.minimum_hits)
        self.finalized_count += 1
        seg["index"] = self.finalized_count
        seg["_best_image"] = self._open.best_image
        self._open = None
        return seg


# --------------------------------------------------------------------------- #
# Search
# --------------------------------------------------------------------------- #
@dataclass
class VideoSearchResult:
    directory: str
    total_files: int
    observations: list[dict[str, Any]]   # every video: probe + sampled frame observations
    videos: list[dict[str, Any]]         # every video: probe + segments + clip ranges (no frames)
    errors: list[dict[str, Any]]
    stats: dict[str, Any]
    settings: dict[str, Any]
    quality: QualityAccumulator
    output_dir: str

    @property
    def matched_videos(self) -> list[dict[str, Any]]:
        return [v for v in self.videos if v.get("segments")]

    def observations_payload(self) -> dict[str, Any]:
        return {"directory": self.directory, "videos": self.observations}


def _face_summary(face: Any) -> dict[str, Any]:
    return {
        "bbox": [round(float(v), 2) for v in face.bbox],
        "face_width": int(round(face.width)),
        "face_height": int(round(face.height)),
        "det_score": round(float(face.det_score), 5),
        "blur_laplacian": round(float(face.blur_laplacian), 3),
    }


def _save_segment_assets(
    image_bgr: np.ndarray,
    segment: dict[str, Any],
    output_dir: Path,
    video_index: int,
    preview_max_dimension: int,
    thumbnail_width: int,
) -> tuple[str, str]:
    """Save exactly one annotated best screenshot + thumbnail for a segment."""
    seg_idx = int(segment["index"])
    name = f"vid_{video_index:04d}_seg_{seg_idx:02d}.jpg"
    best = segment["best"]
    level = segment["level"]
    sim = float(best["similarity"])
    ts = float(best["timestamp"])
    bbox = tuple(float(v) for v in best["bbox"])
    h, w = image_bgr.shape[:2]

    label = f"{'Strong Candidate' if level == 'strong' else 'Review'}  |  sim {sim:.3f}  |  t={ts:.1f}s"
    short_label = f"{'STRONG' if level == 'strong' else 'REVIEW'}  {sim:.3f}  t={ts:.1f}s"
    preview_img = resize_max_dimension(image_bgr, preview_max_dimension)
    ph, pw = preview_img.shape[:2]
    sx, sy = pw / float(w), ph / float(h)
    preview_bbox = (bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy)
    preview_path = output_dir / "videos" / name
    save_jpeg(preview_path, annotate_face(preview_img, preview_bbox, label, level), quality=90)

    thumb, mapped = crop_thumbnail_around_face(image_bgr, bbox, target_width=thumbnail_width, aspect=4.0 / 3.0)
    thumb_path = output_dir / "thumbnails" / "videos" / name
    save_jpeg(thumb_path, annotate_face(thumb, mapped, short_label, level), quality=88)
    return f"videos/{name}", f"thumbnails/videos/{name}"


def resolve_search_settings(
    config: FaceReelConfig,
    *,
    sample_fps: float | None = None,
    merge_gap_seconds: float | None = None,
    minimum_hits: int | None = None,
    clip_padding_before: float | None = None,
    clip_padding_after: float | None = None,
) -> dict[str, Any]:
    base = config.section("search")
    settings = {
        "sample_fps": float(sample_fps if sample_fps is not None else base.get("sample_fps", 2)),
        "merge_gap_seconds": float(merge_gap_seconds if merge_gap_seconds is not None else base.get("merge_gap_seconds", 2.0)),
        "minimum_hits": int(minimum_hits if minimum_hits is not None else base.get("minimum_hits", 2)),
        "clip_padding_before": float(clip_padding_before if clip_padding_before is not None else base.get("clip_padding_before", 3.0)),
        "clip_padding_after": float(clip_padding_after if clip_padding_after is not None else base.get("clip_padding_after", 3.0)),
    }
    if not (0.1 <= settings["sample_fps"] <= 30):
        raise ValueError("sample_fps 需在 0.1–30 之间")
    for key in ("merge_gap_seconds", "clip_padding_before", "clip_padding_after"):
        if settings[key] < 0:
            raise ValueError(f"{key} 必须是非负数")
    if settings["minimum_hits"] < 1:
        raise ValueError("minimum_hits 必须是 >= 1 的整数")
    return settings


def search_videos(
    videos_dir: str | Path,
    engine: Any,
    reference: Any,
    thresholds: Thresholds,
    config: FaceReelConfig,
    *,
    output_dir: str | Path | None = None,
    progress: NullProgress | None = None,
    quality: QualityAccumulator | None = None,
    export_clips: bool = False,
    sample_fps: float | None = None,
    merge_gap_seconds: float | None = None,
    minimum_hits: int | None = None,
    clip_padding_before: float | None = None,
    clip_padding_after: float | None = None,
    max_seconds_per_video: float | None = None,
    write_assets: bool = True,
    build_segments: bool = True,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> VideoSearchResult:
    """Search all supported videos under ``videos_dir`` for the reference person."""
    progress = progress or NullProgress()
    if not engine.loaded:
        engine.load()
    ensure_compatible(reference, engine.info)
    if thresholds.model_key != engine.model_key:
        raise ModelMismatchError(
            f"阈值所属模型 ({thresholds.model_key}) 与当前引擎 ({engine.model_key}) 不一致，已拒绝运行。"
        )
    settings = resolve_search_settings(
        config, sample_fps=sample_fps, merge_gap_seconds=merge_gap_seconds, minimum_hits=minimum_hits,
        clip_padding_before=clip_padding_before, clip_padding_after=clip_padding_after,
    )
    fps = settings["sample_fps"]
    interval = 1.0 / fps
    ffmpeg_bin = ffmpeg_bin or find_ffmpeg()
    ffprobe_bin = ffprobe_bin or find_ffprobe()
    if max_seconds_per_video is not None and max_seconds_per_video <= 0:
        raise ValueError("max_seconds_per_video 必须大于 0")

    videos_path = Path(videos_dir)
    files = scan_media(videos_path, "videos")  # raises InputDirectoryError
    out_dir = Path(output_dir) if output_dir is not None else config.output_dir
    search_cfg = config.section("search")
    preview_max = int(search_cfg.get("preview_max_dimension", 1600))
    thumb_w = int(search_cfg.get("thumbnail_width", 640))
    quality = quality if quality is not None else QualityAccumulator()

    total = len(files)
    progress.stage_start("视频检索", total, unit="videos")
    t_stage = time.perf_counter()

    observations: list[dict[str, Any]] = []
    videos_public: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    agg: dict[str, float] = {
        "sampled_frames": 0, "frames_with_faces": 0, "faces_detected": 0, "hit_frames": 0,
        "videos_processed": 0, "videos_failed": 0,
        "segments_total": 0, "segments_strong": 0, "segments_review": 0, "clip_count": 0,
        "decode_wait_seconds": 0.0, "detect_seconds": 0.0, "extract_seconds": 0.0,
        "quality_seconds": 0.0, "match_seconds": 0.0, "asset_seconds": 0.0,
        "clip_export_seconds": 0.0, "analysis_elapsed_seconds": 0.0, "video_seconds_processed": 0.0,
    }

    for vid_index, path in enumerate(files, start=1):
        rel = path.relative_to(videos_path).as_posix()
        progress.file_start(vid_index - 1, total, rel)
        t_video = time.perf_counter()
        v_stats: dict[str, Any] = {
            "sampled_frames": 0, "frames_with_faces": 0, "faces_detected": 0, "hit_frames": 0,
            "decode_wait_seconds": 0.0, "detect_seconds": 0.0, "extract_seconds": 0.0,
            "quality_seconds": 0.0, "match_seconds": 0.0, "asset_seconds": 0.0,
            "analysis_seconds": None, "processed_seconds": 0.0, "realtime_factor": None,
            "clip_export_seconds": 0.0,
        }
        frames_obs: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        clip_ranges: list[dict[str, Any]] = []
        probe_dict: dict[str, Any] | None = None
        video_error: str | None = None
        duration = 0.0

        # ---- Probe ----
        try:
            probe = probe_video(path, ffprobe_bin=ffprobe_bin)
            probe_dict = probe.to_dict()
            duration = float(probe.duration_seconds)
        except Exception as exc:  # noqa: BLE001
            video_error = f"无法读取视频信息: {exc}"
            errors.append({"media_type": "video", "file": rel, "stage": "probe", "error": str(exc)})

        if probe_dict is not None:
            keep_images = bool(write_assets and build_segments)
            acc = SegmentAccumulator(settings["merge_gap_seconds"], settings["minimum_hits"], thresholds)

            def _finalize_segment(seg: dict[str, Any]) -> None:
                img = seg.pop("_best_image", None)
                if keep_images and img is not None:
                    t_asset = time.perf_counter()
                    try:
                        shot_rel, thumb_rel = _save_segment_assets(
                            img, seg, out_dir, vid_index, preview_max, thumb_w
                        )
                        seg["screenshot"], seg["thumbnail"] = shot_rel, thumb_rel
                    except Exception as exc:  # noqa: BLE001
                        msg = f"最佳匹配截图生成失败: {exc}"
                        seg["asset_error"] = msg
                        errors.append({
                            "media_type": "video", "file": rel, "stage": "assets",
                            "segment": seg["index"], "error": msg,
                        })
                    v_stats["asset_seconds"] += time.perf_counter() - t_asset
                segments.append(seg)

            stream = sample_video_frames(
                path, fps, max_seconds=max_seconds_per_video, ffmpeg_bin=ffmpeg_bin
            )
            last_ts = 0.0
            try:
                for fidx, ts, frame, wait_s in stream:
                    last_ts = ts
                    v_stats["sampled_frames"] += 1
                    v_stats["decode_wait_seconds"] += wait_s
                    dur_text = format_timestamp(duration) if duration > 0 else "--:--"
                    span = duration if duration > 0 else max(last_ts + interval, 1e-6)
                    progress.file_progress(
                        min(1.0, ts / span) if span > 0 else 0.0,
                        detail=f"{format_timestamp(ts)} / {dur_text} · 命中帧 {v_stats['hit_frames']}",
                    )

                    try:
                        analysis = engine.analyze(frame)
                    except Exception as exc:  # noqa: BLE001
                        video_error = f"第 {fidx} 个采样帧分析失败 (t={ts:.2f}s): {exc}"
                        break
                    v_stats["detect_seconds"] += analysis.timings.detect_seconds
                    v_stats["extract_seconds"] += analysis.timings.extract_seconds
                    v_stats["quality_seconds"] += analysis.timings.quality_seconds
                    faces = analysis.faces
                    frame_obs: dict[str, Any] = {
                        "frame_index": fidx,
                        "timestamp": round(ts, 4),
                        "faces_detected": len(faces),
                        "best": None,
                    }
                    if faces:
                        v_stats["frames_with_faces"] += 1
                        v_stats["faces_detected"] += len(faces)
                        for face in faces:
                            quality.add(face.width, face.height, face.blur_laplacian, face.det_score)

                    match = match_faces(faces, reference.vector, thresholds)
                    v_stats["match_seconds"] += match.match_seconds
                    if faces and match.best_index is not None and match.best_similarity is not None:
                        best_face = faces[match.best_index]
                        sim = float(match.best_similarity)
                        best_summary = {"similarity": round(sim, 6), **_face_summary(best_face)}
                        frame_obs["best"] = best_summary
                        if build_segments and sim >= thresholds.candidate_threshold:
                            v_stats["hit_frames"] += 1
                            hit = {"timestamp": float(ts), "similarity": sim, **{k: v for k, v in best_summary.items() if k != "similarity"}}
                            for seg in acc.add(hit, frame if keep_images else None):
                                _finalize_segment(seg)
                    frames_obs.append(frame_obs)
            except MediaDecodeError as exc:
                video_error = f"视频解码中断: {exc}"
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # noqa: BLE001
                video_error = f"视频处理异常: {type(exc).__name__}: {exc}"
            finally:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

            if video_error:
                errors.append({"media_type": "video", "file": rel, "stage": "decode", "error": video_error})
            if v_stats["sampled_frames"] == 0 and not video_error:
                video_error = "未解码出任何采样帧（视频可能损坏、时长过短或编码不受支持）"
                errors.append({"media_type": "video", "file": rel, "stage": "decode", "error": video_error})

            if build_segments:
                for seg in acc.finish():
                    _finalize_segment(seg)
                clip_ranges = merge_export_ranges(
                    segments, duration, settings["clip_padding_before"], settings["clip_padding_after"]
                )
                # Export clips only for cleanly decoded videos when requested.
                if export_clips and write_assets and video_error is None and clip_ranges and duration > 0:
                    slug = safe_slug(Path(rel).stem + "|" + rel)
                    for rng in clip_ranges:
                        clip_name = f"vid_{vid_index:04d}_{slug}_clip_{rng['clip_index']:02d}.mp4"
                        t_clip = time.perf_counter()
                        res = export_clip(
                            path, out_dir / "clips" / clip_name,
                            rng["start_seconds"], rng["end_seconds"],
                            source_duration=duration, ffmpeg_bin=ffmpeg_bin,
                        )
                        clip_s = time.perf_counter() - t_clip
                        v_stats["clip_export_seconds"] += clip_s
                        rng["export_seconds"] = round(clip_s, 3)
                        if res.get("ok"):
                            clip_rel = f"clips/{clip_name}"
                            rng["file"] = clip_rel
                            rng["error"] = None
                            agg["clip_count"] += 1
                            for seg in segments:
                                if seg["index"] in rng["segment_indices"]:
                                    seg["clip"] = {
                                        "file": clip_rel,
                                        "clip_start_seconds": rng["start_seconds"],
                                        "clip_end_seconds": rng["end_seconds"],
                                        "clip_duration_seconds": rng["duration_seconds"],
                                        "source_start_seconds": seg["start_seconds"],
                                        "source_end_seconds": seg["end_seconds"],
                                        "merged_segments": list(rng["segment_indices"]),
                                    }
                        else:
                            rng["file"] = None
                            rng["error"] = str(res.get("error") or "导出失败")
                            errors.append({
                                "media_type": "video", "file": rel, "stage": "clip_export",
                                "clip": clip_name, "error": rng["error"],
                            })
                for rng in clip_ranges:
                    rng.setdefault("file", None)
                    rng.setdefault("error", None)

            # ---- Per-video timings ----
            analysis_seconds = time.perf_counter() - t_video
            if max_seconds_per_video is not None:
                processed_seconds = min(duration, max_seconds_per_video) if duration > 0 else min(last_ts + interval, max_seconds_per_video)
            elif duration > 0:
                processed_seconds = duration
            else:
                processed_seconds = last_ts + interval if v_stats["sampled_frames"] else 0.0
            v_stats["analysis_seconds"] = round(analysis_seconds, 4)
            v_stats["processed_seconds"] = round(processed_seconds, 4)
            v_stats["realtime_factor"] = (
                round(processed_seconds / analysis_seconds, 3) if analysis_seconds > 0 and processed_seconds > 0 else None
            )
            v_stats["processing_seconds"] = round(analysis_seconds, 4)
            for k in ("decode_wait_seconds", "detect_seconds", "extract_seconds", "quality_seconds", "match_seconds", "asset_seconds"):
                v_stats[k] = round(float(v_stats[k]), 5)
            v_stats["clip_export_seconds"] = round(float(v_stats["clip_export_seconds"]), 4)

            # ---- Aggregate stage counters ----
            for k in ("sampled_frames", "frames_with_faces", "faces_detected", "hit_frames"):
                agg[k] += int(v_stats[k])
            for k in ("decode_wait_seconds", "detect_seconds", "extract_seconds", "quality_seconds", "match_seconds", "asset_seconds", "clip_export_seconds"):
                agg[k] += float(v_stats[k])
            agg["analysis_elapsed_seconds"] += analysis_seconds
            agg["video_seconds_processed"] += processed_seconds
            if video_error is None and v_stats["sampled_frames"] > 0:
                agg["videos_processed"] += 1
            else:
                agg["videos_failed"] += 1
            for seg in segments:
                agg["segments_total"] += 1
                if seg["level"] == LEVEL_STRONG:
                    agg["segments_strong"] += 1
                else:
                    agg["segments_review"] += 1

        else:
            # Probe failed before any timing stats were possible.
            agg["videos_failed"] += 1
            v_stats["analysis_seconds"] = round(time.perf_counter() - t_video, 4)

        observations.append({
            "file": rel,
            "abs_path": str(path.resolve()),
            "probe": probe_dict,
            "frames": frames_obs,
            "error": video_error,
        })
        videos_public.append({
            "file": rel,
            "abs_path": str(path.resolve()),
            "probe": probe_dict,
            "segments": segments,
            "clip_ranges": clip_ranges,
            "error": video_error,
            "stats": v_stats,
        })
        progress.file_done(vid_index - 1, total, rel, time.perf_counter() - t_video)

    elapsed_stage = time.perf_counter() - t_stage
    progress.stage_end()
    overall_factor = (
        round(agg["video_seconds_processed"] / agg["analysis_elapsed_seconds"], 3)
        if agg["analysis_elapsed_seconds"] > 0 and agg["video_seconds_processed"] > 0 else None
    )
    stats: dict[str, Any] = {
        "videos_scanned": total,
        "videos_processed": int(agg["videos_processed"]),
        "videos_failed": int(agg["videos_failed"]),
        "videos_with_segments": sum(1 for v in videos_public if v["segments"]),
        "sampled_frames": int(agg["sampled_frames"]),
        "frames_with_faces": int(agg["frames_with_faces"]),
        "faces_detected": int(agg["faces_detected"]),
        "hit_frames": int(agg["hit_frames"]),
        "segments_total": int(agg["segments_total"]),
        "segments_strong": int(agg["segments_strong"]),
        "segments_review": int(agg["segments_review"]),
        "clips_exported": int(agg["clip_count"]),
        "video_seconds_processed": round(float(agg["video_seconds_processed"]), 3),
        "realtime_factor": overall_factor,
        "elapsed_seconds": round(elapsed_stage, 4),
        "analysis_elapsed_seconds": round(float(agg["analysis_elapsed_seconds"]), 4),
        "decode_wait_seconds": round(float(agg["decode_wait_seconds"]), 5),
        "detect_seconds": round(float(agg["detect_seconds"]), 5),
        "extract_seconds": round(float(agg["extract_seconds"]), 5),
        "quality_seconds": round(float(agg["quality_seconds"]), 5),
        "match_seconds": round(float(agg["match_seconds"]), 5),
        "asset_seconds": round(float(agg["asset_seconds"]), 5),
        "clip_export_seconds": round(float(agg["clip_export_seconds"]), 4),
        "timing_notes": (
            "decode_wait_seconds is the main thread's wait on FFmpeg's decoded-frame pipe; "
            "it overlaps AI inference and is not a standalone decode cost."
        ),
    }
    settings_out = dict(settings)
    settings_out["export_clips"] = bool(export_clips)
    settings_out["max_seconds_per_video"] = max_seconds_per_video
    return VideoSearchResult(
        directory=str(videos_path),
        total_files=total,
        observations=observations,
        videos=videos_public,
        errors=errors,
        stats=stats,
        settings=settings_out,
        quality=quality,
        output_dir=str(out_dir),
    )
