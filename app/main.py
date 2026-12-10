from __future__ import annotations

import os
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from app.reports import investigation_report

from kyc_trust_engine import (
    DocumentOCR,
    EngineConfig,
    GeoConfig,
    KYCVerifier,
    TrustScoreEngine,
    decode_image,
)

ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 10_000_000

app = FastAPI(title="traceX", version="0.1.0")

_lock = threading.Lock()
_verifier: KYCVerifier | None = None
_ocr: DocumentOCR | None = None
_trust_engine = TrustScoreEngine()
_revoked_numbers: list[str] = []


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _deepfake_model_path() -> Path:
    return Path(os.environ.get("KYC_DEEPFAKE_MODEL", str(ROOT / "models" / "model_int8.onnx")))


def _expected_geo_defaults() -> tuple[float, float]:
    return (
        _env_float("KYC_EXPECTED_LAT", 28.6139),
        _env_float("KYC_EXPECTED_LON", 77.2090),
    )


def _load_revoked_numbers() -> list[str]:
    configured = os.environ.get("KYC_MNRL_LIST", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    candidates.append(ROOT / "data" / "demo_mnrl.txt")
    for path in candidates:
        if path.is_file():
            numbers: list[str] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if not cleaned or cleaned.startswith("#"):
                    continue
                cleaned = cleaned.split(",")[0].strip()
                if cleaned:
                    numbers.append(cleaned)
            return numbers
    return []


def _engine() -> tuple[KYCVerifier, DocumentOCR]:
    global _verifier, _ocr, _revoked_numbers
    if _verifier is None:
        with _lock:
            if _verifier is None:
                _revoked_numbers = _load_revoked_numbers()
                radius = _env_float("KYC_GEO_RADIUS_KM", 50.0)
                config = replace(
                    EngineConfig(), geo=GeoConfig(max_distance_km=radius)
                )
                _verifier = KYCVerifier(
                    config=config,
                    deepfake_model_path=str(_deepfake_model_path()),
                    revoked_numbers=list(_revoked_numbers),
                )
                _ocr = DocumentOCR()
    return _verifier, _ocr


async def _read_upload(upload: UploadFile) -> bytes:
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds 10 MB")
    if not content:
        raise HTTPException(422, "Empty upload")
    return content


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "tracex.html")


@app.get("/tracex")
def tracex():
    return FileResponse(ROOT / "web" / "tracex.html")


@app.get("/logo.png")
def logo():
    return FileResponse(ROOT / "web" / "logo.png", media_type="image/png")


@app.get("/api/health")
def health():
    return {"status": "ready", "service": "traceX"}


@app.post("/api/report")
def export_report(payload: dict = Body(...)):
    try:
        pdf = investigation_report(payload)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return Response(
        pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="traceX-investigation-report.pdf"'
        },
    )


@app.get("/api/kyc/status")
def kyc_status():
    verifier, _ = _engine()
    lat, lon = _expected_geo_defaults()
    model_path = _deepfake_model_path()
    return {
        "engine": "kyc_trust_engine",
        "mnrl_entries": len(_revoked_numbers),
        "expected_geo": {"latitude": lat, "longitude": lon},
        "geo_radius_km": verifier.config.geo.max_distance_km,
        "deepfake_model": str(model_path),
        "deepfake_model_exists": model_path.is_file(),
    }


@app.post("/api/kyc/verify")
async def kyc_verify(
    selfie: UploadFile = File(...),
    document: UploadFile = File(...),
    mobile_number: str | None = Form(default=None),
    document_type: str | None = Form(default=None),
    expected_lat: float | None = Form(default=None),
    expected_lon: float | None = Form(default=None),
    geo_radius_km: float | None = Form(default=None),
):
    verifier, ocr_engine = _engine()
    selfie_bytes = await _read_upload(selfie)
    document_bytes = await _read_upload(document)
    if (expected_lat is None) != (expected_lon is None):
        raise HTTPException(
            422, "expected_lat and expected_lon must be provided together"
        )
    expected_geo = _expected_geo_defaults()
    if expected_lat is not None and expected_lon is not None:
        expected_geo = (float(expected_lat), float(expected_lon))
    active_verifier = verifier
    if geo_radius_km is not None:
        config = replace(
            verifier.config, geo=GeoConfig(max_distance_km=float(geo_radius_km))
        )
        active_verifier = KYCVerifier(
            config=config,
            deepfake_model_path=str(_deepfake_model_path()),
            revoked_numbers=list(_revoked_numbers),
            deepfake_detector=verifier._get_deepfake_detector(),
            live_detector=verifier._live_detector,
            document_detector=verifier._document_detector,
            recognizer=verifier._recognizer,
            liveness_detector=verifier._liveness_detector,
        )
    biometric = active_verifier.verify(
        selfie_bytes,
        document_bytes,
        mobile_number=mobile_number,
        expected_geo=expected_geo,
    )
    doc_img = decode_image(document_bytes, active_verifier.config.pdf_render_scale)
    if doc_img is None:
        doc_img = np.empty((0, 0, 3), dtype=np.uint8)
    ocr = ocr_engine.extract(doc_img, expected_document_type=document_type)
    evaluation = _trust_engine.evaluate(biometric, ocr)
    return evaluation.to_dict()
