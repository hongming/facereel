"""FaceReel — local, consent-based face reference media search (MVP)."""

import os as _os

# Same switch InsightFace sets in its own __init__: disable ONNX Runtime
# telemetry before ORT is imported anywhere in the process. FaceReel never
# sends telemetry; this guarantees it even if ORT is imported before insightface.
_os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.1.0"
