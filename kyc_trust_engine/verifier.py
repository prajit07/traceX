from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from .config import EngineConfig
from .deepfake import DeepfakeDetector
from .geo import GeoTagChecker, check_geo_tag, extract_gps_from_jpeg
from .mnrl import MobileNumberRevocationChecker
from .quality import check_document_quality


@dataclass(frozen=True)
class BiometricResult:
    status: str = "INVALID_IMAGE"
    identity_score: float = 0.0
    liveness_score: float = 0.0
    deepfake_risk: float = 1.0
    raw_similarity: float | None = None
    live_face_count: int = 0
    doc_face_count: int = 0
    blur_variance: float | None = None
    glare_ratio: float | None = None
    live_bbox: tuple[float, float, float, float] | None = None
    doc_bbox: tuple[float, float, float, float] | None = None
    mnrl_status: str = "NOT_CHECKED"
    mobile_number_masked: str | None = None
    mobile_revoked: bool = False
    mnrl_reason: str | None = None
    mnrl_source: str | None = None
    geo_status: str = "NOT_CHECKED"
    geo_latitude: float | None = None
    geo_longitude: float | None = None
    geo_distance_km: float | None = None
    geo_source: str | None = None
    latency_ms: float = 0.0

    @property
    def is_ok(self) -> bool:
        return self.status == "OK"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "identity_score": float(self.identity_score),
            "liveness_score": float(self.liveness_score),
            "deepfake_risk": float(self.deepfake_risk),
            "raw_similarity": None if self.raw_similarity is None else float(self.raw_similarity),
            "live_face_count": int(self.live_face_count),
            "doc_face_count": int(self.doc_face_count),
            "blur_variance": self.blur_variance,
            "glare_ratio": self.glare_ratio,
            "live_bbox": list(self.live_bbox) if self.live_bbox is not None else None,
            "doc_bbox": list(self.doc_bbox) if self.doc_bbox is not None else None,
            "mnrl": {
                "status": self.mnrl_status,
                "mobile_number_masked": self.mobile_number_masked,
                "is_revoked": bool(self.mobile_revoked),
                "reason": self.mnrl_reason,
                "source": self.mnrl_source,
            },
            "geo": {
                "status": self.geo_status,
                "latitude": self.geo_latitude,
                "longitude": self.geo_longitude,
                "distance_km": None
                if self.geo_distance_km is None
                else round(float(self.geo_distance_km), 2),
                "source": self.geo_source,
            },
            "latency_ms": float(self.latency_ms),
        }


def _pdf_bytes_to_image(data: bytes, scale: float) -> np.ndarray | None:
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        if len(pdf) == 0:
            return None
        bitmap = pdf[0].render(scale=scale)
        arr = bitmap.to_numpy()
        if arr is None or arr.size == 0:
            return None
        arr = np.asarray(arr)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 4:
            return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if arr.ndim == 3 and arr.shape[2] == 1:
            return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        return None
    except Exception:
        return None


def _to_bgr_uint8(arr: np.ndarray) -> np.ndarray | None:
    if arr is None or arr.size == 0:
        return None
    out = np.asarray(arr)
    if out.dtype != np.uint8:
        if np.issubdtype(out.dtype, np.floating):
            out = np.clip(out * (255.0 if float(np.max(out)) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        else:
            out = np.clip(out, 0, 255).astype(np.uint8)
    if out.ndim == 2:
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    if out.ndim == 3 and out.shape[2] == 1:
        return cv2.cvtColor(out[:, :, 0], cv2.COLOR_GRAY2BGR)
    if out.ndim == 3 and out.shape[2] == 4:
        return cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    if out.ndim == 3 and out.shape[2] == 3:
        return out
    return None


def decode_image(
    data: np.ndarray | bytes | bytearray | memoryview | None,
    pdf_scale: float = 2.0,
) -> np.ndarray | None:
    if data is None:
        return None
    if isinstance(data, np.ndarray):
        return _to_bgr_uint8(data)
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        if len(raw) == 0:
            return None
        if raw[:4] == b"%PDF":
            return _pdf_bytes_to_image(raw, pdf_scale)
        try:
            decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            return None
        if decoded is None or decoded.size == 0:
            return None
        return decoded
    return None


def _bbox_tuple(face: Any) -> tuple[float, float, float, float]:
    bbox = np.asarray(face.bbox, dtype=np.float64).ravel()
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    width = max(0.0, bbox[2] - bbox[0])
    height = max(0.0, bbox[3] - bbox[1])
    return width * height


class KYCVerifier:
    def __init__(
        self,
        config: EngineConfig | None = None,
        deepfake_detector: DeepfakeDetector | None = None,
        deepfake_model_path: str | None = None,
        live_detector: Any | None = None,
        document_detector: Any | None = None,
        recognizer: Any | None = None,
        liveness_detector: Any | None = None,
        mnrl_checker: MobileNumberRevocationChecker | None = None,
        revoked_numbers: object = (),
    ) -> None:
        self._config = config if config is not None else EngineConfig()
        self._deepfake_detector = deepfake_detector
        self._deepfake_model_path = deepfake_model_path
        self._live_detector = live_detector
        self._document_detector = document_detector
        self._recognizer = recognizer
        self._liveness_detector = liveness_detector
        self._mnrl_checker = (
            mnrl_checker
            if mnrl_checker is not None
            else MobileNumberRevocationChecker(revoked_numbers=revoked_numbers)
        )
        self._geo_checker = GeoTagChecker(self._config.geo)
        self._models_ready = (
            self._live_detector is not None
            and self._document_detector is not None
            and self._recognizer is not None
            and self._liveness_detector is not None
        )

    @property
    def config(self) -> EngineConfig:
        return self._config

    def _ensure_face_models(self) -> None:
        if self._models_ready:
            return
        from uniface import MiniFASNet, MobileFace, SCRFD
        from uniface.constants import MiniFASNetWeights, SCRFDWeights

        cfg = self._config
        providers = list(cfg.providers)
        if self._live_detector is None:
            self._live_detector = SCRFD(
                model_name=SCRFDWeights.SCRFD_500M_KPS,
                input_size=cfg.detectors.live_input_size,
                confidence_threshold=cfg.detectors.confidence_threshold,
                nms_threshold=cfg.detectors.nms_threshold,
                providers=providers,
            )
        if self._document_detector is None:
            self._document_detector = SCRFD(
                model_name=SCRFDWeights.SCRFD_500M_KPS,
                input_size=cfg.detectors.document_input_size,
                confidence_threshold=cfg.detectors.confidence_threshold,
                nms_threshold=cfg.detectors.nms_threshold,
                providers=providers,
            )
        if self._recognizer is None:
            self._recognizer = MobileFace(providers=providers)
        if self._liveness_detector is None:
            self._liveness_detector = MiniFASNet(
                model_name=MiniFASNetWeights.V2,
                providers=providers,
            )
        self._models_ready = True

    def _get_deepfake_detector(self) -> DeepfakeDetector | None:
        if self._deepfake_detector is not None:
            return self._deepfake_detector
        try:
            path = self._deepfake_model_path or self._config.deepfake.model_path
            self._deepfake_detector = DeepfakeDetector(path, self._config.deepfake)
            return self._deepfake_detector
        except Exception:
            return None

    def verify(
        self,
        selfie: np.ndarray | bytes,
        document: np.ndarray | bytes,
        mobile_number: str | int | None = None,
        expected_geo: tuple[float, float] | None = None,
        selfie_gps: tuple[float, float] | None = None,
    ) -> BiometricResult:
        start = time.perf_counter()
        cfg = self._config

        def elapsed() -> float:
            return round((time.perf_counter() - start) * 1000.0, 2)

        mnrl_result = self._mnrl_checker.check(mobile_number)
        gps: tuple[float, float] | None = selfie_gps
        geo_source: str | None = "PROVIDED" if selfie_gps is not None else None
        if gps is None and isinstance(selfie, (bytes, bytearray, memoryview)):
            try:
                gps = extract_gps_from_jpeg(bytes(selfie))
            except Exception:
                gps = None
            if gps is not None:
                geo_source = "EXIF"
        geo_result = check_geo_tag(gps, expected_geo, cfg.geo, source=geo_source)
        extra: dict[str, object] = {
            "mnrl_status": mnrl_result.status,
            "mobile_number_masked": mnrl_result.mobile_number_masked,
            "mobile_revoked": bool(mnrl_result.is_revoked),
            "mnrl_reason": mnrl_result.reason,
            "mnrl_source": mnrl_result.source,
            "geo_status": geo_result.status,
            "geo_latitude": geo_result.latitude,
            "geo_longitude": geo_result.longitude,
            "geo_distance_km": geo_result.distance_km,
            "geo_source": geo_result.source,
        }

        try:
            live_img = decode_image(selfie, cfg.pdf_render_scale)
            doc_img = decode_image(document, cfg.pdf_render_scale)
        except Exception:
            return BiometricResult(status="INVALID_IMAGE", latency_ms=elapsed(), **extra)
        if live_img is None or doc_img is None:
            return BiometricResult(status="INVALID_IMAGE", latency_ms=elapsed(), **extra)
        self._ensure_face_models()
        live_faces = self._live_detector.detect(live_img)
        live_count = len(live_faces)
        if live_count == 0:
            return BiometricResult(
                status="NO_LIVE_FACE",
                live_face_count=0,
                latency_ms=elapsed(),
                **extra,
            )
        if live_count > 1:
            return BiometricResult(
                status="MULTIPLE_LIVE_FACES",
                live_face_count=live_count,
                latency_ms=elapsed(),
                **extra,
            )
        live_face = live_faces[0]
        live_bbox = _bbox_tuple(live_face)
        spoof = self._liveness_detector.predict(live_img, np.asarray(live_bbox))
        is_real = bool(getattr(spoof, "is_real"))
        confidence = float(getattr(spoof, "confidence"))
        liveness_score = confidence if is_real else 1.0 - confidence
        liveness_score = float(np.clip(liveness_score, 0.0, 1.0))
        detector = self._get_deepfake_detector()
        if detector is None:
            deepfake_risk = 1.0
        else:
            deepfake_risk = float(np.clip(detector.predict_risk(live_img, live_bbox), 0.0, 1.0))
        quality = check_document_quality(doc_img, cfg.quality)
        if quality.is_blurry:
            return BiometricResult(
                status="DOC_TOO_BLURRY",
                liveness_score=liveness_score,
                deepfake_risk=deepfake_risk,
                live_face_count=live_count,
                blur_variance=quality.blur_variance,
                glare_ratio=quality.glare_ratio,
                live_bbox=live_bbox,
                latency_ms=elapsed(),
                **extra,
            )
        if quality.has_excessive_glare:
            return BiometricResult(
                status="DOC_EXCESSIVE_GLARE",
                liveness_score=liveness_score,
                deepfake_risk=deepfake_risk,
                live_face_count=live_count,
                blur_variance=quality.blur_variance,
                glare_ratio=quality.glare_ratio,
                live_bbox=live_bbox,
                latency_ms=elapsed(),
                **extra,
            )
        doc_faces = self._document_detector.detect(doc_img)
        doc_count = len(doc_faces)
        if doc_count == 0:
            return BiometricResult(
                status="NO_DOC_FACE",
                liveness_score=liveness_score,
                deepfake_risk=deepfake_risk,
                live_face_count=live_count,
                doc_face_count=0,
                blur_variance=quality.blur_variance,
                glare_ratio=quality.glare_ratio,
                live_bbox=live_bbox,
                latency_ms=elapsed(),
                **extra,
            )
        doc_face = max(doc_faces, key=lambda f: _bbox_area(_bbox_tuple(f)))
        doc_bbox = _bbox_tuple(doc_face)
        live_emb = np.asarray(
            self._recognizer.get_normalized_embedding(live_img, live_face.landmarks),
            dtype=np.float64,
        ).ravel()
        doc_emb = np.asarray(
            self._recognizer.get_normalized_embedding(doc_img, doc_face.landmarks),
            dtype=np.float64,
        ).ravel()
        raw_similarity = float(np.clip(float(np.dot(live_emb, doc_emb)), -1.0, 1.0))
        low = cfg.identity.normalization_low
        high = cfg.identity.normalization_high
        identity_score = float(
            np.clip((raw_similarity - low) / (high - low), 0.0, 1.0)
        )
        return BiometricResult(
            status="OK",
            identity_score=identity_score,
            liveness_score=liveness_score,
            deepfake_risk=deepfake_risk,
            raw_similarity=raw_similarity,
            live_face_count=live_count,
            doc_face_count=doc_count,
            blur_variance=quality.blur_variance,
            glare_ratio=quality.glare_ratio,
            live_bbox=live_bbox,
            doc_bbox=doc_bbox,
            latency_ms=elapsed(),
                **extra,
        )
