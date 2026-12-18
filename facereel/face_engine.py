"""Face detection, alignment and embedding engines.

Primary backend: InsightFace ``FaceAnalysis`` (buffalo_l, ArcFace 512-d).
Fallback backend: OpenCV YuNet detector + SFace recognizer (128-d).
Each backend exposes its own ``model_key`` so vectors and thresholds never mix.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import FaceReelConfig
from .errors import ModelError
from .model_store import (
    ensure_insightface_model,
    ensure_opencv_models,
    insightface_model_ready,
    opencv_model_ready,
    stderr_download_progress,
)

ALIGNED_SIZE = 112

# Official FaceAnalysis 2.2 default when det_size is None / auto:
# insightface.app.face_analysis.DEFAULT_DET_SIZES = [(128, 128), (640, 640)].
OFFICIAL_AUTO_DET_SIZES: tuple[tuple[int, int], ...] = ((128, 128), (640, 640))


def _parse_det_size(value: Any) -> tuple[Any, list[list[int]]]:
    """Translate config det_size into FaceAnalysis.prepare(input_size=...) plus a display value.

    Official 2.2 forms: None/"auto" -> (128,128)+(640,640); pair (w,h); list of pairs.
    An integer N is accepted as shorthand for (N, N).
    """
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return None, [[w, h] for w, h in OFFICIAL_AUTO_DET_SIZES]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        n = int(value)
        return (n, n), [[n, n]]
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            pair = (int(value[0]), int(value[1]))
            return pair, [[pair[0], pair[1]]]
        pairs: list[tuple[int, int]] = []
        for item in value:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ModelError(f"无效的 det_size 配置: {value!r}")
            pairs.append((int(item[0]), int(item[1])))
        if pairs:
            return pairs, [[w, h] for w, h in pairs]
    raise ModelError(f"无效的 det_size 配置: {value!r}")


def normalize_vector(vector: np.ndarray | list[float]) -> np.ndarray:
    """Return an L2-normalized float32 copy. Raises ValueError on bad vectors."""
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("embedding is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("embedding contains NaN/Inf")
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("embedding has zero norm")
    return (arr / norm).astype(np.float32)


def compute_blur_laplacian(aligned_bgr: np.ndarray) -> float:
    """Variance of the Laplacian on a 112x112 grayscale aligned face crop."""
    gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
    if gray.shape[:2] != (ALIGNED_SIZE, ALIGNED_SIZE):
        gray = cv2.resize(gray, (ALIGNED_SIZE, ALIGNED_SIZE), interpolation=cv2.INTER_AREA)
    value = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return value if np.isfinite(value) else 0.0


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]  # clipped x1, y1, x2, y2 in source pixels
    det_score: float
    landmarks: np.ndarray | None
    embedding: np.ndarray = field(repr=False)  # L2-normalized float32
    blur_laplacian: float = 0.0

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class AnalysisTimings:
    detect_seconds: float = 0.0
    extract_seconds: float = 0.0
    quality_seconds: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "detect_seconds": self.detect_seconds,
            "extract_seconds": self.extract_seconds,
            "quality_seconds": self.quality_seconds,
        }


@dataclass
class AnalysisResult:
    faces: list[DetectedFace]
    timings: AnalysisTimings
    image_width: int
    image_height: int


@dataclass
class EngineInfo:
    backend: str
    model_name: str
    model_key: str
    embedding_dim: int
    providers_requested: list[str]
    providers_active: list[str]
    det_size: list[list[int]]
    model_dir: str | None
    load_seconds: float = 0.0
    warmup_seconds: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "model_key": self.model_key,
            "embedding_dim": self.embedding_dim,
            "providers_requested": list(self.providers_requested),
            "providers_active": list(self.providers_active),
            "det_size": (
                [[int(v) for v in self.det_size]]
                if len(self.det_size) == 2 and not isinstance(self.det_size[0], (list, tuple))
                else [[int(v) for v in pair] for pair in self.det_size]
            ),
            "model_dir": self.model_dir,
            "load_seconds": round(self.load_seconds, 4),
            "warmup_seconds": round(self.warmup_seconds, 4),
            "notes": self.notes,
        }


def _clip_bbox(bbox: np.ndarray | list[float], width: int, height: int) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    x1 = max(0.0, min(float(width), x1))
    y1 = max(0.0, min(float(height), y1))
    x2 = max(0.0, min(float(width), x2))
    y2 = max(0.0, min(float(height), y2))
    if x2 - x1 < 2.0 or y2 - y1 < 2.0:
        return None
    return (x1, y1, x2, y2)


class FaceEngine(ABC):
    """Common interface for face analysis backends."""

    info: EngineInfo

    @abstractmethod
    def load(self) -> None:
        """Prepare models; may download once. Must be idempotent."""

    @abstractmethod
    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        """Detect all faces, align, embed and measure quality for each."""

    @property
    def model_key(self) -> str:
        return self.info.model_key

    @property
    def loaded(self) -> bool:
        return getattr(self, "_loaded", False)

    def warmup(self) -> float:
        """Run one blank-frame inference so timings exclude lazy init costs."""
        t0 = time.perf_counter()
        blank = np.zeros((320, 320, 3), dtype=np.uint8)
        self.analyze(blank)
        return time.perf_counter() - t0


class InsightFaceEngine(FaceEngine):
    """InsightFace FaceAnalysis restricted to detection + recognition."""

    def __init__(
        self,
        config: FaceReelConfig,
        *,
        progress_cb: Any | None = None,
    ) -> None:
        cfg = config.data["models"]["insightface"]
        self.root = config.models_root
        self.name = str(cfg["name"])
        # Official FaceAnalysis 2.2 prepare(det_size=...): None means official Auto
        # (128x128 + 640x640). A pair or list of pairs is also accepted.
        self._det_size_prepare, self._det_size_display = _parse_det_size(cfg.get("det_size", "auto"))
        self.det_thresh = float(cfg.get("det_thresh", 0.5))
        # Official 2.2 FaceAnalysis still filters tasks via allowed_modules.
        self.allowed_modules = ["detection", "recognition"]
        self.providers = list(config.data["runtime"]["providers"])
        self.progress_cb = progress_cb
        self._app: Any = None
        self._loaded = False
        self.info = EngineInfo(
            backend="insightface",
            model_name=f"InsightFace {self.name}",
            model_key=f"insightface_{self.name}",
            embedding_dim=512,
            providers_requested=list(self.providers),
            providers_active=[],
            det_size=[list(pair) for pair in self._det_size_display],
            model_dir=str(self.root / "models" / self.name),
            notes=(
                "Official InsightFace 2.2 FaceAnalysis; detection (SCRFD) + recognition (ArcFace) "
                "modules only; age/gender/landmark models are not loaded. Pretrained weights: "
                "non-commercial research use only (per InsightFace README)."
            ),
        )

    def load(self) -> None:
        if self._loaded and self._app is not None:
            return
        t_start = time.perf_counter()
        try:
            # Import InsightFace first (official guidance): its __init__ disables
            # ONNX Runtime telemetry before ORT native initialization.
            import insightface  # noqa: F401
            from insightface.app import FaceAnalysis
            import onnxruntime as ort
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"无法导入 InsightFace / ONNX Runtime: {type(exc).__name__}: {exc}") from exc

        available = list(ort.get_available_providers())
        missing = [p for p in self.providers if p not in available]
        if missing:
            raise ModelError(
                f"请求的 ONNX Runtime Execution Provider 不可用: {missing}；"
                f"当前可用: {available}。请修改 config.yaml 的 runtime.providers。"
            )

        need_download = not insightface_model_ready(self.root, self.name)
        if need_download:
            cb = self.progress_cb or stderr_download_progress(f"下载 InsightFace {self.name} 模型")
            model_dir = ensure_insightface_model(self.root, self.name, progress_cb=cb)
        else:
            model_dir = self.root / "models" / self.name

        # InsightFace's prepare(ctx_id<0) resets sessions to CPU. For an opt-in
        # accelerator provider, pass ctx_id=0 so the requested providers stay.
        cpu_only = self.providers == ["CPUExecutionProvider"]
        ctx_id = -1 if cpu_only else 0
        try:
            sink = io.StringIO()
            with contextlib.redirect_stdout(sink):
                app = FaceAnalysis(
                    name=self.name,
                    root=str(self.root),
                    allowed_modules=self.allowed_modules,
                    providers=self.providers,
                )
                # Official FaceAnalysis 2.2 call. det_size=None selects the official
                # automatic 128x128 + 640x640 detection sizes.
                app.prepare(ctx_id=ctx_id, det_thresh=self.det_thresh, det_size=self._det_size_prepare)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(
                f"InsightFace 模型加载失败（{self.name}，providers={self.providers}）: "
                f"{type(exc).__name__}: {exc}\n模型目录: {model_dir}"
            ) from exc

        try:
            for task in ("detection", "recognition"):
                if task not in app.models:
                    raise ModelError(f"模型包缺少必需模块: {task}")
        except ModelError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"模型模块检查失败: {exc}") from exc

        self._app = app
        self._alloc_ms = (time.perf_counter() - t_start) * 1000.0
        self.info.model_dir = str(model_dir)
        self.info.providers_active = self._active_providers()
        # Report the effective detector input sizes (for auto: two sessions/sizes).
        try:
            sizes = getattr(app.det_model, "input_sizes", None)
            if sizes:
                self.info.det_size = [[int(w), int(h)] for w, h in sizes]
            elif getattr(app.det_model, "input_size", None):
                w, h = app.det_model.input_size
                self.info.det_size = [[int(w), int(h)]]
        except Exception:  # noqa: BLE001
            pass

        # Warm up once: run detection on a blank frame and the recognition
        # session on an all-zero aligned blob. This executes both ONNX graphs
        # without using any real face, and derives the true embedding dimension.
        try:
            blank = np.zeros((320, 320, 3), dtype=np.uint8)
            t_warm = time.perf_counter()
            app.det_model.detect(blank, max_num=0, metric="default")
            rec = app.models["recognition"]
            out_shape = rec.session.get_outputs()[0].shape
            if out_shape and isinstance(out_shape[-1], int):
                self.info.embedding_dim = int(out_shape[-1])
            zero_blob = np.zeros((1, 3, ALIGNED_SIZE, ALIGNED_SIZE), dtype=np.float32)
            out = rec.session.run(rec.output_names, {rec.input_name: zero_blob})[0]
            if getattr(out, "ndim", 0) >= 2 and out.shape[-1] > 0:
                self.info.embedding_dim = int(out.shape[-1])
            elif getattr(out, "ndim", 0) == 2 and out.shape[1] > 0:
                self.info.embedding_dim = int(out.shape[1])
            self.info.warmup_seconds = time.perf_counter() - t_warm
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"模型预热推理失败，推理后端可能不可用: {type(exc).__name__}: {exc}") from exc

        self.info.load_seconds = time.perf_counter() - t_start
        self._loaded = True

    def _active_providers(self) -> list[str]:
        active: list[str] = []
        for task in ("detection", "recognition"):
            try:
                for provider in self._app.models[task].session.get_providers():
                    if provider not in active:
                        active.append(provider)
            except Exception:  # noqa: BLE001
                continue
        return active

    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        if self._app is None:
            raise ModelError("人脸引擎尚未加载，请先调用 load()")
        from insightface.app.common import Face
        from insightface.utils import face_align

        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.size == 0:
            raise ModelError("无效图像输入")
        h, w = image_bgr.shape[:2]
        app = self._app
        timings = AnalysisTimings()

        # --- Detection (all faces, no max_num cap) ---
        t0 = time.perf_counter()
        try:
            bboxes, kpss = app.det_model.detect(image_bgr, max_num=0, metric="default")
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"人脸检测推理失败: {type(exc).__name__}: {exc}") from exc
        timings.detect_seconds = time.perf_counter() - t0

        faces: list[DetectedFace] = []
        n = 0 if bboxes is None else int(bboxes.shape[0])
        if n == 0:
            return AnalysisResult(faces=faces, timings=timings, image_width=w, image_height=h)

        rec_model = app.models["recognition"]
        for i in range(n):
            bbox = _clip_bbox(bboxes[i, :4], w, h)
            score = float(bboxes[i, 4])
            kps = None if kpss is None else np.asarray(kpss[i], dtype=np.float32)
            if bbox is None or kps is None or kps.shape != (5, 2) or not np.all(np.isfinite(kps)):
                continue
            try:
                # --- Recognition: alignment + embedding (feature extraction) ---
                t1 = time.perf_counter()
                face = Face(bbox=np.asarray(bboxes[i, :4], dtype=np.float32), kps=kps, det_score=score)
                with warnings.catch_warnings():
                    # ArcFaceONNX.get() aligns via norm_crop -> scikit-image's
                    # deprecated `estimate`; harmless dependency noise.
                    warnings.filterwarnings("ignore", message=".*`estimate` is deprecated.*", category=FutureWarning)
                    rec_model.get(image_bgr, face)
                raw_embedding = np.asarray(face.embedding, dtype=np.float32).reshape(-1)
                embedding = normalize_vector(raw_embedding)
                timings.extract_seconds += time.perf_counter() - t1

                # --- Quality: Laplacian variance on the aligned 112x112 crop ---
                t2 = time.perf_counter()
                with warnings.catch_warnings():
                    # InsightFace 2.2's norm_crop calls scikit-image's deprecated
                    # `estimate`; the warning is harmless dependency noise.
                    warnings.filterwarnings("ignore", message=".*`estimate` is deprecated.*", category=FutureWarning)
                    aligned = face_align.norm_crop(image_bgr, landmark=kps, image_size=ALIGNED_SIZE)
                blur = compute_blur_laplacian(aligned)
                timings.quality_seconds += time.perf_counter() - t2
            except ValueError:
                # Abnormal vector (NaN / zero norm): skip that face, keep others.
                continue
            except Exception as exc:  # noqa: BLE001
                raise ModelError(f"人脸特征提取推理失败: {type(exc).__name__}: {exc}") from exc

            faces.append(
                DetectedFace(
                    bbox=bbox, det_score=score, landmarks=kps,
                    embedding=embedding, blur_laplacian=blur,
                )
            )
        return AnalysisResult(faces=faces, timings=timings, image_width=w, image_height=h)


class OpenCVEngine(FaceEngine):
    """Fallback backend: OpenCV YuNet detector + SFace recognizer (CPU, OpenCV DNN)."""

    def __init__(self, config: FaceReelConfig, *, progress_cb: Any | None = None) -> None:
        self.yunet_path, self.sface_path = config.opencv_paths()
        cfg = config.data["models"]["opencv"]
        self.score_threshold = float(cfg.get("score_threshold", 0.6))
        self.nms_threshold = float(cfg.get("nms_threshold", 0.3))
        self.top_k = int(cfg.get("top_k", 5000))
        self.det_size = (640, 640)
        self.progress_cb = progress_cb
        self._detector: Any = None
        self._recognizer: Any = None
        self._loaded = False
        self.info = EngineInfo(
            backend="opencv",
            model_name="OpenCV YuNet + SFace",
            model_key="opencv_sface",
            embedding_dim=128,
            providers_requested=["OpenCV DNN (CPU)"],
            providers_active=[],
            det_size=[[640, 640]],
            model_dir=str(self.yunet_path.parent),
            notes="Fallback backend. Uses OpenCV DNN on CPU; ONNX Runtime providers do not apply.",
        )

    def load(self) -> None:
        if self._loaded and self._detector is not None and self._recognizer is not None:
            return
        t_start = time.perf_counter()
        if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
            raise ModelError(
                "当前 OpenCV 版本不包含 FaceDetectorYN / FaceRecognizerSF，无法使用 opencv 备用后端。"
                "请升级 opencv-python-headless 或改回 insightface 后端。"
            )
        if not (opencv_model_ready(self.yunet_path) and opencv_model_ready(self.sface_path)):
            cb = self.progress_cb or stderr_download_progress("下载 OpenCV YuNet + SFace 模型")
            ensure_opencv_models(self.yunet_path, self.sface_path, progress_cb=cb)
        try:
            # OpenCV 4.11: FaceDetectorYN.create(model, config, input_size, score_threshold, nms_threshold, top_k, ...)
            self._detector = cv2.FaceDetectorYN.create(
                str(self.yunet_path), "", self.det_size,
                self.score_threshold, self.nms_threshold, self.top_k,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(str(self.sface_path), "")
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"OpenCV 模型加载失败: {type(exc).__name__}: {exc}") from exc

        self.info.providers_active = ["OpenCV DNN (CPU)"]
        try:
            t_warm = time.perf_counter()
            self._detector.setInputSize((320, 320))
            self._detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
            self.info.warmup_seconds = time.perf_counter() - t_warm
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"OpenCV 模型预热失败: {type(exc).__name__}: {exc}") from exc
        self._loaded = True
        self.info.load_seconds = time.perf_counter() - t_start

    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        if self._detector is None or self._recognizer is None:
            raise ModelError("人脸引擎尚未加载，请先调用 load()")
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.size == 0:
            raise ModelError("无效图像输入")
        h, w = image_bgr.shape[:2]
        timings = AnalysisTimings()
        t0 = time.perf_counter()
        try:
            self._detector.setInputSize((w, h))
            _, detections = self._detector.detect(image_bgr)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"YuNet 人脸检测失败: {type(exc).__name__}: {exc}") from exc
        timings.detect_seconds = time.perf_counter() - t0

        faces: list[DetectedFace] = []
        if detections is None:
            return AnalysisResult(faces=faces, timings=timings, image_width=w, image_height=h)

        for row in np.asarray(detections):
            x, y, bw, bh = [float(v) for v in row[:4]]
            score = float(row[-1])
            kps = np.asarray(row[4:14], dtype=np.float32).reshape(5, 2)
            bbox = _clip_bbox([x, y, x + bw, y + bh], w, h)
            if bbox is None or not np.all(np.isfinite(kps)):
                continue
            row32 = np.asarray(row, dtype=np.float32).reshape(1, -1)
            try:
                t1 = time.perf_counter()
                aligned = self._recognizer.alignCrop(image_bgr, row32)
                feat = self._recognizer.feature(aligned)
                embedding = normalize_vector(np.asarray(feat, dtype=np.float32).reshape(-1))
                timings.extract_seconds += time.perf_counter() - t1
                t2 = time.perf_counter()
                blur = compute_blur_laplacian(aligned)
                timings.quality_seconds += time.perf_counter() - t2
            except ValueError:
                continue
            except Exception as exc:  # noqa: BLE001
                raise ModelError(f"SFace 特征提取失败: {type(exc).__name__}: {exc}") from exc
            faces.append(
                DetectedFace(
                    bbox=bbox, det_score=score, landmarks=kps,
                    embedding=embedding, blur_laplacian=blur,
                )
            )
        return AnalysisResult(faces=faces, timings=timings, image_width=w, image_height=h)


def create_engine(
    config: FaceReelConfig,
    *,
    progress_cb: Any | None = None,
    load: bool = True,
) -> FaceEngine:
    """Instantiate the configured backend. With ``load=False`` call ``load()`` later."""
    backend = config.backend
    if backend == "insightface":
        # Lazy import keeps OpenCV-fallback usable if insightface is not installed.
        engine: FaceEngine = InsightFaceEngine(config, progress_cb=progress_cb)
    elif backend == "opencv":
        engine = OpenCVEngine(config, progress_cb=progress_cb)
    else:  # pragma: no cover - validated earlier
        raise ModelError(f"未知的人脸后端: {backend}")
    if load:
        engine.load()
    return engine


def runtime_environment() -> dict[str, Any]:
    """Report runtime provider availability without loading any model."""
    info: dict[str, Any] = {"onnxruntime_available_providers": [], "coreml_available": False}
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        info["onnxruntime_available_providers"] = providers
        info["coreml_available"] = "CoreMLExecutionProvider" in providers
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def describe_runtime(config: FaceReelConfig | None = None) -> dict[str, Any]:
    """Provider availability report (no model load). Never enables anything by itself."""
    import os

    rt = runtime_environment()
    selected = list(config.providers) if config is not None else []
    return {
        "onnxruntime_available_providers": rt.get("onnxruntime_available_providers", []),
        "coreml_available": bool(rt.get("coreml_available", False)),
        "providers_selected": selected,
        "backend": config.backend if config is not None else None,
        "ort_disable_telemetry": os.environ.get("ORT_DISABLE_TELEMETRY") == "1",
        "error": rt.get("error"),
    }
