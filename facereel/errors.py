"""Domain-specific exceptions for FaceReel."""

from __future__ import annotations


class FaceReelError(Exception):
    """Base class for all expected FaceReel errors."""


class ConfigError(FaceReelError):
    """Invalid or missing configuration."""


class ModelError(FaceReelError):
    """Face engine / model could not be prepared or executed."""


class ModelDownloadError(ModelError):
    """Model weights could not be downloaded or extracted."""


class ModelMismatchError(FaceReelError):
    """Reference template and search engine use different models."""


class ReferenceBuildError(FaceReelError):
    """No usable reference template could be built."""

    def __init__(self, message: str, photos: list[dict] | None = None) -> None:
        super().__init__(message)
        self.photos = photos or []


class MediaDecodeError(FaceReelError):
    """An image or video could not be decoded."""


class FFmpegMissingError(FaceReelError):
    """ffmpeg / ffprobe is not installed or not on PATH."""


class LiveError(FaceReelError):
    """A live video source could not be opened or produced no usable frames."""


class InputDirectoryError(FaceReelError):
    """A required input directory is missing or not a directory."""


class GroundTruthError(FaceReelError):
    """Ground-truth CSV is missing or malformed."""


class EvaluationError(FaceReelError):
    """Offline evaluation could not be performed."""


class BaiduError(FaceReelError):
    """Base class for Baidu Netdisk Open Platform errors."""


class BaiduAuthError(BaiduError):
    """Baidu Netdisk OAuth is missing, expired, revoked, or lacks permission."""


class BaiduApiError(BaiduError):
    """A Baidu Netdisk API request or file download failed."""
