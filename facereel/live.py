"""Single-channel live camera / RTSP preview with target marking.

Prototype for local live streams: FFmpeg decodes the source (built-in camera
via AVFoundation or an RTSP/URL), frames are sampled at a limited rate, run
through the same local InsightFace engine and reference templates as ``search``,
and target matches are boxed and labelled. All processing stays on this Mac.

``--reference`` may point to one person's directory or to a parent directory
with per-person subfolders (``person_001``, ``person_002``, ...). Each face is
matched against all templates (1:N) and labelled with its best person; faces
that are too close between two people are downgraded to review rather than
given a confident identity. Multiple matched faces in one frame are drawn as
multiple boxes.

Only matched target faces are drawn and (optionally) saved; unrelated faces
are never cropped or persisted.
"""

from __future__ import annotations

import re
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import FaceReelConfig
from .errors import LiveError
from .face_engine import FaceEngine, create_engine
from .ffmpeg_utils import find_ffmpeg
from .matcher import (
    LEVEL_NO_MATCH,
    LEVEL_REVIEW,
    LEVEL_STRONG,
    TemplateFaceMatch,
    classify_similarity,
    ensure_compatible,
    match_faces_to_templates,
    thresholds_for_model,
)
from .media import annotate_face, save_jpeg
from .reference import ReferenceTemplate, register_references

DEFAULT_MATCH_MARGIN = 0.05


def _camera_index(source: str) -> str | None:
    s = source.strip()
    if re.fullmatch(r"\d+", s):
        return s
    m = re.fullmatch(r"avfoundation:(\d+)", s)
    if m:
        return m.group(1)
    m = re.fullmatch(r"(\d+):none", s)
    if m:
        return m.group(1)
    return None


def build_capture_command(
    source: str,
    *,
    width: int = 1280,
    height: int = 720,
    sample_fps: float = 2.0,
    camera_fps: float = 30.0,
    ffmpeg_bin: str | None = None,
) -> list[str]:
    """Build the FFmpeg command that emits raw BGR24 frames at ``sample_fps``.

    ``source`` may be a macOS AVFoundation camera index ("0"), or an RTSP /
    other FFmpeg-supported URL or stream.
    """
    ffmpeg = ffmpeg_bin or find_ffmpeg()
    if width <= 0 or height <= 0:
        raise LiveError("画面宽高必须是正整数。")
    if sample_fps <= 0 or sample_fps > 60:
        raise LiveError("--sample-fps 必须在 (0, 60] 之间。")
    idx = _camera_index(source)
    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if idx is not None:
        # AVFoundation camera capture; yuv420p is not accepted by this device,
        # nv12 is supported and converted to BGR by FFmpeg below.
        cmd += [
            "-f", "avfoundation",
            "-pixel_format", "nv12",
            "-framerate", str(camera_fps),
            "-video_size", f"{width}x{height}",
            "-i", f"{idx}:none",
        ]
    else:
        lowered = source.lower()
        if lowered.startswith("rtsp://") or lowered.startswith("rtsps://"):
            cmd += ["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay"]
        cmd += ["-i", source]
    vf = (
        f"fps={sample_fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )
    cmd += [
        "-an", "-sn", "-dn",
        "-vf", vf,
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "pipe:1",
    ]
    return cmd


def _read_exact(stream: Any, n: int) -> bytes | None:
    """Read exactly n bytes from a pipe; return None on clean EOF."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining) if hasattr(stream, "read") else b""
        if not chunk:
            if not chunks:
                return None
            # Partial final frame: treat as EOF.
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _hud_height(height: int) -> int:
    return max(30, min(46, int(round(height * 0.055))))


def _hud(frame: np.ndarray, text: str) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_h = _hud_height(h)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    out = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
    scale = max(0.45, min(0.72, w / 1800.0))
    cv2.putText(
        out, text, (12, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
        scale, (240, 246, 252), 1, cv2.LINE_AA,
    )
    return out


def _format_counts(counts: dict[str, int], max_items: int = 4) -> str:
    """Short ASCII person:count summary for HUD / log lines."""
    if not counts:
        return ""
    items = list(counts.items())
    shown = " ".join(f"{pid}:{n}" for pid, n in items[:max_items])
    if len(items) > max_items:
        shown += f" +{len(items) - max_items}"
    return shown


@dataclass
class LivePersonStats:
    """Per-person counts for the live preview (face boxes, not frames)."""

    person_id: str
    hit_faces: int = 0
    strong_faces: int = 0
    review_faces: int = 0
    ambiguous_faces: int = 0
    best_similarity: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "hit_faces": self.hit_faces,
            "strong_faces": self.strong_faces,
            "review_faces": self.review_faces,
            "ambiguous_faces": self.ambiguous_faces,
            "best_similarity": (
                None if self.best_similarity is None else round(self.best_similarity, 4)
            ),
        }


@dataclass
class LiveStats:
    frames: int = 0
    faces_total: int = 0
    hit_frames: int = 0
    strong_frames: int = 0
    review_frames: int = 0
    hit_faces: int = 0
    strong_faces: int = 0
    review_faces: int = 0
    ambiguous_faces: int = 0
    best_similarity: float | None = None
    snapshots: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    fps: float = 0.0
    person_id: str = ""
    person_ids: list[str] = field(default_factory=list)
    per_person: dict[str, LivePersonStats] = field(default_factory=dict)
    model_name: str = ""
    provider: str = ""
    thresholds: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "faces_total": self.faces_total,
            "hit_frames": self.hit_frames,
            "strong_frames": self.strong_frames,
            "review_frames": self.review_frames,
            "hit_faces": self.hit_faces,
            "strong_faces": self.strong_faces,
            "review_faces": self.review_faces,
            "ambiguous_faces": self.ambiguous_faces,
            "best_similarity": None if self.best_similarity is None else round(self.best_similarity, 4),
            "snapshots": list(self.snapshots),
            "duration_seconds": round(self.duration_seconds, 2),
            "fps": round(self.fps, 2),
            "person_id": self.person_id,
            "person_ids": list(self.person_ids),
            "per_person": {pid: ps.to_dict() for pid, ps in self.per_person.items()},
            "model_name": self.model_name,
            "provider": self.provider,
            "thresholds": dict(self.thresholds),
        }


def run_live(
    *,
    reference_dir: str | Path,
    source: str = "0",
    config: FaceReelConfig,
    width: int = 1280,
    height: int = 720,
    sample_fps: float = 2.0,
    camera_fps: float = 30.0,
    duration: float | None = None,
    show: bool = True,
    output_dir: str | Path | None = None,
    save_snapshots: bool = True,
    max_snapshots: int = 5,
    candidate_threshold: float | None = None,
    strong_match_threshold: float | None = None,
    match_margin: float = DEFAULT_MATCH_MARGIN,
    log: Callable[[str], None] | None = None,
    engine: FaceEngine | None = None,
    popen_factory: Callable[..., Any] | None = None,
) -> LiveStats:
    """Run one live stream with target boxes drawn on screen (and snapshots)."""
    emit = log or (lambda msg: print(msg, flush=True))
    if not (0.0 <= float(match_margin) <= 2.0):
        raise LiveError("--match-margin 必须在 0 到 2 之间（余弦相似度差值）。")
    match_margin = float(match_margin)
    if not (engine is not None):
        engine = create_engine(config, load=False)
    if not engine.loaded:
        emit("正在加载人脸模型 …")
        engine.load()
    thresholds = thresholds_for_model(
        config, engine.info.model_key,
        candidate_override=candidate_threshold, strong_override=strong_match_threshold,
    )
    emit(f"模型就绪: {engine.info.model_name} · {', '.join(engine.info.providers_active) or '—'}")
    emit(f"注册参考人物: {reference_dir}")
    references: list[ReferenceTemplate] = register_references(reference_dir, engine, config)
    for reference in references:
        ensure_compatible(reference, engine.info)
    person_ids = [r.person_id for r in references]
    person_summary = ", ".join(f"{r.person_id}({r.usable_count}张)" for r in references)
    emit(
        f"参考人物就绪（{len(references)} 人）: {person_summary} · "
        f"阈值 candidate={thresholds.candidate_threshold:.2f} / strong={thresholds.strong_match_threshold:.2f} / "
        f"margin={match_margin:.2f}"
    )

    out_dir: Path | None = None
    if save_snapshots:
        out_dir = Path(output_dir) if output_dir is not None else (config.output_dir / "live")
        out_dir = out_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_capture_command(
        source, width=width, height=height, sample_fps=sample_fps, camera_fps=camera_fps,
    )
    emit(f"打开视频流: {source} · {width}x{height} · 采样 {sample_fps} fps（按 q 或 Ctrl+C 结束）")
    popen = popen_factory or subprocess.Popen
    proc = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    stats = LiveStats(
        person_id=person_ids[0] if len(person_ids) == 1 else ", ".join(person_ids),
        person_ids=person_ids,
        per_person={pid: LivePersonStats(person_id=pid) for pid in person_ids},
        model_name=engine.info.model_name,
        provider=", ".join(engine.info.providers_active) or "—",
        thresholds={
            "candidate_threshold": thresholds.candidate_threshold,
            "strong_match_threshold": thresholds.strong_match_threshold,
            "match_margin": match_margin,
            "source": thresholds.source,
        },
    )
    frame_bytes = int(width) * int(height) * 3
    started = time.monotonic()
    last_ui = 0.0
    last_snapshot = 0.0
    last_hit_state = False
    window = "FaceReel Live (press q to quit)"
    show_ok = bool(show)
    if show_ok:
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 960, 540)
        except cv2.error as exc:
            emit(f"无法打开预览窗口（{exc}），改为无窗口模式。")
            show_ok = False

    stopped_by_user = False
    stderr_text = ""
    try:
        while True:
            if duration is not None and duration > 0 and (time.monotonic() - started) >= duration:
                break
            buf = _read_exact(proc.stdout, frame_bytes)
            if buf is None:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((int(height), int(width), 3)).copy()
            t_frame = time.perf_counter()
            analysis = engine.analyze(frame)
            matches: list[TemplateFaceMatch] = match_faces_to_templates(
                analysis.faces, references
            )
            stats.frames += 1
            stats.faces_total += len(analysis.faces)
            raw_best: float | None = max((m.similarity for m in matches), default=None)
            if raw_best is not None:
                if stats.best_similarity is None or raw_best > stats.best_similarity:
                    stats.best_similarity = raw_best
            pending_draws: list[tuple[tuple[float, float, float, float], str, str]] = []
            hit_this_frame = False
            strong_this_frame = False
            review_this_frame = False
            frame_counts: dict[str, int] = {}
            for m in matches:
                level = classify_similarity(m.similarity, thresholds)
                if level == LEVEL_NO_MATCH:
                    continue
                ambiguous = (
                    m.margin is not None and match_margin > 0.0 and m.margin < match_margin
                )
                if ambiguous:
                    level = LEVEL_REVIEW
                face = analysis.faces[m.face_index]
                if ambiguous:
                    label = f"{m.person_id}? {m.similarity:.2f} REVIEW"
                else:
                    label = (
                        f"{m.person_id} {m.similarity:.2f} "
                        + ("STRONG" if level == LEVEL_STRONG else "REVIEW")
                    )
                pending_draws.append((face.bbox, label, level))
                hit_this_frame = True
                frame_counts[m.person_id] = frame_counts.get(m.person_id, 0) + 1
                stats.hit_faces += 1
                person_stats = stats.per_person[m.person_id]
                person_stats.hit_faces += 1
                if (
                    person_stats.best_similarity is None
                    or m.similarity > person_stats.best_similarity
                ):
                    person_stats.best_similarity = m.similarity
                if level == LEVEL_STRONG:
                    strong_this_frame = True
                    stats.strong_faces += 1
                    person_stats.strong_faces += 1
                else:
                    review_this_frame = True
                    stats.review_faces += 1
                    person_stats.review_faces += 1
                    if ambiguous:
                        stats.ambiguous_faces += 1
                        person_stats.ambiguous_faces += 1
            if hit_this_frame:
                stats.hit_frames += 1
                stats.strong_frames += 1 if strong_this_frame else 0
                stats.review_frames += 1 if review_this_frame else 0
            best_val = raw_best
            best_txt = "--" if best_val is None else f"{best_val:.2f}"
            analyze_fps = 1.0 / max(time.perf_counter() - t_frame, 1e-6)
            if len(references) == 1:
                hud_hit = "1" if hit_this_frame else "0"
                hud_people = person_ids[0]
            else:
                hud_hit = str(sum(frame_counts.values()))
                if frame_counts:
                    hud_hit += f" ({len(frame_counts)} ids)"
                hud_people = f"persons {len(references)}"
            hud_text = (
                f"FaceReel LIVE | {hud_people} | faces {len(analysis.faces)} | "
                f"hit {hud_hit} | best {best_txt} | {sample_fps:g} fps | infer {analyze_fps:.1f}/s"
            )
            # Draw the HUD first so an identity label on a face near the top
            # edge stays visible on top of the HUD instead of being hidden.
            annotated = _hud(frame, hud_text)
            label_top = _hud_height(int(height)) + 2
            for bbox, label, level in pending_draws:
                annotated = annotate_face(
                    annotated, bbox, label, level, label_top_margin=label_top
                )
            if out_dir is not None and hit_this_frame:
                now_mono = time.monotonic()
                if now_mono - last_snapshot >= 1.5:
                    last_snapshot = now_mono
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    latest = out_dir / "latest_hit.jpg"
                    save_jpeg(latest, annotated, quality=90)
                    if len(stats.snapshots) < max_snapshots:
                        snap = out_dir / f"hit_{stamp}_{stats.frames:04d}.jpg"
                        save_jpeg(snap, annotated, quality=90)
                        stats.snapshots.append(str(snap))
            now = time.monotonic()
            if hit_this_frame != last_hit_state or (now - last_ui >= 1.0):
                last_ui = now
                last_hit_state = hit_this_frame
                hit_log = "YES" if hit_this_frame else "no"
                if hit_this_frame:
                    counts_log = _format_counts(frame_counts)
                    if counts_log:
                        hit_log += f" ({counts_log})"
                emit(
                    f"[live] t={now - started:5.1f}s | frames={stats.frames} | faces={len(analysis.faces)} | "
                    f"best={best_txt} | hit={hit_log} | "
                    f"infer={analyze_fps:.1f} 帧/s"
                )
            if show_ok:
                try:
                    cv2.imshow(window, annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        stopped_by_user = True
                        break
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        stopped_by_user = True
                        break
                except cv2.error as exc:
                    emit(f"预览窗口不可用（{exc}），继续以无窗口模式运行。")
                    show_ok = False
    finally:
        with _terminate(proc) as get_stderr:
            pass
        # Read any stderr after the process has exited.
        try:
            if proc.stderr is not None:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
        except Exception:
            stderr_text = ""
        if show_ok:
            try:
                cv2.destroyWindow(window)
                cv2.waitKey(1)
            except cv2.error:
                pass
    stats.duration_seconds = time.monotonic() - started
    stats.fps = (stats.frames / stats.duration_seconds) if stats.duration_seconds > 0 else 0.0
    if stats.frames == 0 and not stopped_by_user:
        hint = ""
        if _camera_index(source) is not None:
            hint = (
                "\n本机摄像头无法读取。请确认：系统设置 → 隐私与安全性 → 摄像头 中已允许运行本程序的终端/应用；"
                "或检查摄像头编号（内置摄像头通常为 0，可在终端运行 "
                "`ffmpeg -f avfoundation -list_devices true -i \"\"` 查看）。"
            )
        detail = f"\nFFmpeg 输出: {stderr_text[-600:]}" if stderr_text else ""
        raise LiveError(f"视频流没有产生任何可用画面（源: {source}）。{hint}{detail}")
    if stderr_text:
        emit(f"[live] FFmpeg 提示: {stderr_text[-400:]}")
    person_parts = []
    for pid in person_ids:
        ps = stats.per_person[pid]
        p_best = "—" if ps.best_similarity is None else f"{ps.best_similarity:.3f}"
        person_parts.append(
            f"{pid}: 框 {ps.hit_faces}（高 {ps.strong_faces} / 复核 {ps.review_faces} / "
            f"歧义 {ps.ambiguous_faces}）最高 {p_best}"
        )
    emit(
        f"[live] 结束: 处理 {stats.frames} 帧 · 检出人脸 {stats.faces_total} · 命中帧 {stats.hit_frames} "
        f"（高相似 {stats.strong_frames} / 待复核 {stats.review_frames}）· 命中框 {stats.hit_faces} "
        f"· 平均 {stats.fps:.2f} 帧/s"
        + (f" · 截图 {len(stats.snapshots)} 张" if stats.snapshots else "")
    )
    emit("[live] 分人统计: " + "；".join(person_parts))
    return stats


class _terminate:
    """Context helper: terminate a subprocess and always wait for it."""

    def __init__(self, proc: Any) -> None:
        self.proc = proc

    def __enter__(self) -> Any:
        return self.proc

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
        except Exception:
            pass
        return False
