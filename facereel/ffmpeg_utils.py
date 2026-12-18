"""Locate local FFmpeg binaries (no downloads, no cloud)."""

from __future__ import annotations

import os
import shutil

from .errors import FFmpegMissingError


def _which(name: str, env_var: str) -> str | None:
    candidate = os.environ.get(env_var) or name
    if os.path.sep in candidate:
        return candidate if os.path.isfile(candidate) and os.access(candidate, os.X_OK) else None
    return shutil.which(candidate)


def find_ffmpeg() -> str:
    path = _which("ffmpeg", "FFMPEG_BIN")
    if not path:
        raise FFmpegMissingError(
            "未找到 ffmpeg。请先安装（macOS: brew install ffmpeg），"
            "或通过环境变量 FFMPEG_BIN 指定可执行文件路径。"
        )
    return path


def find_ffprobe() -> str:
    path = _which("ffprobe", "FFPROBE_BIN")
    if not path:
        raise FFmpegMissingError(
            "未找到 ffprobe。请先安装（macOS: brew install ffmpeg），"
            "或通过环境变量 FFPROBE_BIN 指定可执行文件路径。"
        )
    return path


def ffmpeg_status() -> dict[str, object]:
    ffmpeg = _which("ffmpeg", "FFMPEG_BIN")
    ffprobe = _which("ffprobe", "FFPROBE_BIN")
    return {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "available": bool(ffmpeg and ffprobe)}
