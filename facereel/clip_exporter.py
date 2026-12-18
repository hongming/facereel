"""FFmpeg clip export: accurate re-encode, padding, range merging."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .errors import FFmpegMissingError
from .ffmpeg_utils import find_ffmpeg


def merge_export_ranges(
    segments: list[dict[str, Any]],
    duration: float,
    padding_before: float,
    padding_after: float,
) -> list[dict[str, Any]]:
    """Pad every segment, clamp to [0, duration], then merge overlapping ranges.

    Returns ranges with ``clip_index``, ``start_seconds``, ``end_seconds``,
    ``duration_seconds`` and ``segment_indices`` (1-based segment indexes).
    """
    if duration is None or duration <= 0:
        return []
    pad_before = max(0.0, float(padding_before))
    pad_after = max(0.0, float(padding_after))
    duration = float(duration)

    padded: list[dict[str, Any]] = []
    for seg in sorted(segments, key=lambda s: (float(s["start_seconds"]), float(s["end_seconds"]))):
        start = max(0.0, float(seg["start_seconds"]) - pad_before)
        end = min(duration, float(seg["end_seconds"]) + pad_after)
        if end - start < 1e-3:
            continue
        padded.append({
            "start_seconds": start,
            "end_seconds": end,
            "segment_indices": [int(seg["index"])],
        })

    merged: list[dict[str, Any]] = []
    for item in padded:
        if merged and item["start_seconds"] <= merged[-1]["end_seconds"] + 1e-9:
            last = merged[-1]
            last["end_seconds"] = max(last["end_seconds"], item["end_seconds"])
            last["segment_indices"].extend(item["segment_indices"])
        else:
            merged.append(item)

    result: list[dict[str, Any]] = []
    for k, item in enumerate(merged, start=1):
        start_r = round(float(item["start_seconds"]), 3)
        end_r = round(float(item["end_seconds"]), 3)
        result.append({
            "clip_index": k,
            "start_seconds": start_r,
            "end_seconds": end_r,
            "duration_seconds": round(end_r - start_r, 3),
            "segment_indices": sorted(set(item["segment_indices"])),
        })
    return result


def export_clip(
    source: str | Path,
    output: str | Path,
    start_seconds: float,
    end_seconds: float,
    *,
    source_duration: float | None = None,
    ffmpeg_bin: str | None = None,
    timeout: float = 1800.0,
    crf: int = 21,
    preset: str = "veryfast",
) -> dict[str, Any]:
    """Export ``[start_seconds, end_seconds]`` as a browser-friendly H.264/AAC MP4.

    - Accurate trimming: seek before input + re-encode (not stream copy), so the
      cut is not snapped to a keyframe.
    - Audio is kept when present (``-map 0:a:0?``); silent videos export fine.
    - Auto-rotation is applied by FFmpeg during re-encode (upright output).
    - The source file is only read. A ``.part.mp4`` temp file is atomically
      renamed after a successful encode, so failed exports never look complete.
    """
    t0 = time.perf_counter()
    try:
        ffmpeg = ffmpeg_bin or find_ffmpeg()
    except FFmpegMissingError as exc:
        return {"ok": False, "error": str(exc), "seconds": 0.0}

    try:
        start = max(0.0, float(start_seconds))
        end = float(end_seconds)
        if source_duration is not None and source_duration > 0:
            end = min(end, float(source_duration))
        if end - start < 0.05:
            return {"ok": False, "error": f"无效的导出区间: {start:.3f}–{end:.3f}s", "seconds": 0.0}
        duration = end - start
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = out_path.with_name(out_path.stem + ".part" + out_path.suffix)

        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}",
            "-i", str(source),
            "-t", f"{duration:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-sn", "-dn",
            "-c:v", "libx264", "-preset", preset, "-crf", str(int(crf)),
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart",
            "-avoid_negative_ts", "make_zero",
            str(part_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not part_path.is_file() or part_path.stat().st_size < 1024:
            part_path.unlink(missing_ok=True)
            detail = (proc.stderr or "").strip().splitlines()[-3:]
            return {
                "ok": False,
                "error": f"ffmpeg 导出失败 (exit {proc.returncode}): {' | '.join(detail) or '无错误输出'}",
                "seconds": round(time.perf_counter() - t0, 4),
            }
        os.replace(part_path, out_path)
        return {
            "ok": True,
            "file": str(out_path),
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(duration, 3),
            "seconds": round(time.perf_counter() - t0, 4),
        }
    except subprocess.TimeoutExpired:
        try:
            part_path.unlink(missing_ok=True)  # type: ignore[possibly-undefined]
        except Exception:  # noqa: BLE001
            pass
        return {"ok": False, "error": f"ffmpeg 导出超时 ({timeout:.0f}s)", "seconds": round(time.perf_counter() - t0, 4)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"导出异常: {type(exc).__name__}: {exc}", "seconds": round(time.perf_counter() - t0, 4)}
