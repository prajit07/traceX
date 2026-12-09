# KYC Trust Engine — traceX

**Edge-lite 1:1 ID-to-selfie KYC verification, Indian document OCR (Aadhaar / PAN), and banking Trust Score evaluation — in a single standalone Python package.**

No web framework. No database. No server code. Just import it, instantiate it once, and call `verify()`.

---

## What it does

Given a **live selfie** and an **ID document image (or PDF)**, the engine answers one question: *is this the same person, really present, holding a genuine-looking Indian ID — and should a bank approve, review, or reject the onboarding?*

```
                ┌─────────────┐
  selfie ─────► │ Face detect │──► exactly 1 face required
                │  (320×320)  │
                └──────┬──────┘
                       │
            ┌──────────┴──────────┐
            ▼                     ▼
     MiniFASNet liveness    Deepfake detector
     (anti-spoofing)        (ViT, 384×384, CLIP norm)
            │                     │
  doc ────► │ Doc quality gates (blur / glare)
            │ Face detect (640×640, largest face)
            │ RapidOCR ──► PAN / Aadhaar extraction + Verhoeff
            └──────────┬──────────┘
                       ▼
            MobileFace embeddings (512-D)
            cosine similarity ──► identity_score
                       │
      mobile number ──► DoT MNRL revocation check
      selfie EXIF GPS ─► geo-tag vs expected location
                       ▼
              ┌─────────────────┐
              │  Trust Score    │──► APPROVE / MANUAL_REVIEW / REJECT
              │  0–100 + gates  │    + reason_codes + full breakdown
              └─────────────────┘
```

### Highlights

| Capability | Implementation |
|---|---|
| Face detection | `uniface` SCRFD-500M — 320×320 for selfie, 640×640 for document |
| Face recognition | `uniface` MobileFace (`w600k_mbf`, 512-D L2-normalized embeddings) |
| Anti-spoofing | `uniface` MiniFASNet V2 (passive, single-frame — no blink/head-turn challenges) |
| Deepfake detection | ONNX ViT (`models/model_int8.onnx`) — shortest-edge 440 → center-crop 384×384 → CLIP normalization; sigmoid (1-logit) or softmax (2-logit) heads both supported |
| Document OCR | RapidOCR (PP-OCRv4 ONNX) — PAN regex + 4th-char-`P` rule, Aadhaar regex + **Verhoeff checksum**, name/DOB/gender extraction |
| Document quality gates | OpenCV Laplacian blur variance (min 80.0) and glare ratio (max 0.05) |
| **DoT MNRL check** | Flags disconnected/reassigned mobile numbers (IBA Working Group recommendation). Local list or injected live provider; number stored only masked |
| **Geo-tagging check** | EXIF GPS from the selfie vs expected location (IBC/V-CIP + BC-assisted onboarding recommendation), haversine distance vs configurable radius |
| PDF documents | `pypdfium2` renders page 0 at 2× scale (~144 DPI) in memory — used for both face detection and OCR |

Total model footprint is ~62 MB on a single `onnxruntime` **CPU** backend — designed for edge-lite deployment.

---

## Installation

Requires **Python 3.11+**.

```bash
pip install -r requirements.txt        # or: pip install .
```

Dependencies: `uniface[cpu]`, `onnxruntime`, `rapidocr-onnxruntime`, `pypdfium2`, `opencv-python-headless`, `numpy`.

### Download the models

Face models (SCRFD, MobileFace, MiniFASNet) are fetched automatically by `uniface` on first use. The deepfake model is a single file — download the **corrected v1.1 INT8 export** (21.96 MB, single-logit sigmoid head):

```powershell
curl.exe -L "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model_int8.onnx" -o "models\model_int8.onnx"
```

> ⚠️ Do **not** use the deprecated onnx-community export of the same name. It carries wrong weights (2-logit head) and scored a real portrait at 0.383 risk vs a GAN deepfake at 0.425 — inside the noise band of the 0.50 gate. The corrected model scores the same pair at **0.0000035 vs 0.99994**.

---

## Quick start (library use)

Instantiate the verifiers **once** (singleton) — all models load lazily on first verification and are reused.

```python
from kyc_trust_engine import (
    DocumentOCR,
    KYCVerifier,
    TrustScoreEngine,
    decode_image,
)

verifier = KYCVerifier()                 # face + liveness + deepfake
ocr_engine = DocumentOCR()               # RapidOCR
trust_engine = TrustScoreEngine()        # score fusion + gates

def verify_onboarding(selfie_bytes: bytes, doc_bytes: bytes, mobile: str):
    biometric = verifier.verify(
        selfie_bytes,
        doc_bytes,
        mobile_number=mobile,                          # DoT MNRL check
        expected_geo=(28.6139, 77.2090),               # expected location (branch / BC point)
    )
    ocr = ocr_engine.extract(decode_image(doc_bytes))
    evaluation = trust_engine.evaluate(biometric, ocr)
    return evaluation.to_dict()          # JSON-serializable
```

Inputs accept either `bytes` (image or PDF — `%PDF` is auto-detected) or a BGR `np.ndarray`. Nothing raises on bad input: undecodable images return `status="INVALID_IMAGE"`.

### Command line

```bash
python -m kyc_trust_engine.cli \
  --selfie selfie.jpg \
  --doc aadhaar.pdf \
  --mobile "+91 98765 43210" \
  --mnrl-list revoked_numbers.txt \
  --expected-lat 28.6139 --expected-lon 77.2090 \
  --geo-radius-km 50 \
  --deepfake-model models/model_int8.onnx
```

Prints the full `TrustEvaluation` as JSON and exits 0.

---

## How verification works, step by step

1. **Decode** — image bytes via OpenCV, PDF bytes via page-0 rendering. Failure → `INVALID_IMAGE`.
2. **Live selfie** — SCRFD at 320×320 must find **exactly one** face (`NO_LIVE_FACE` / `MULTIPLE_LIVE_FACES`). Then, in parallel concepts:
   - MiniFASNet V2 → `liveness_score` ∈ [0, 1] (probability the face is real, derived from `is_real`/`confidence`).
   - Deepfake detector on a 1.3×-expanded face crop → `deepfake_risk` ∈ [0, 1].
3. **ID document** — quality gates first (`DOC_TOO_BLURRY` if Laplacian variance < 80.0, `DOC_EXCESSIVE_GLARE` if >5% of pixels exceed 245). SCRFD at 640×640; no face → `NO_DOC_FACE`, several faces → largest bounding box wins. Liveness/deepfake are **not** run on the document photo.
4. **Identity match** — MobileFace embeddings for both faces; `raw_similarity = dot(live_emb, doc_emb)`, linearly normalized into `[0, 1]` from `[0.18, 0.60]` (clamped) to give `identity_score`.
5. **OCR** (parallel, independent) — RapidOCR text boxes → document classification by keyword anchors, ID validation, field extraction, and a 0–1 `ocr_score`:
   - valid PAN regex (with 4th char `P`) **or** Verhoeff-valid Aadhaar: **+0.50**
   - name extracted: **+0.15** · DOB/YOB extracted: **+0.15**
   - **+0.20 × mean OCR confidence** across all text boxes
   - `UNKNOWN` document → `ocr_score = 0.0` immediately; invalid ID earns 0 for the validity component (never negative).
6. **MNRL check** — mobile normalized (`+91`/leading `0` stripped); revoked → hard fail (below). Only masked number (`******3210`) is kept.
7. **Geo-tag check** — EXIF GPS parsed from the selfie JPEG (or supplied via `selfie_gps=`); haversine distance vs the expected location and radius.
8. **Trust Score** — always computed for auditability, even when a hard gate fails (defaults are used: identity 0, liveness 0, deepfake risk 1).

---

## Trust Score: formula, gates, and tiers

```
Trust Score = 100 × [ 0.45·Identity + 0.30·Liveness + 0.20·(1 − DeepfakeRisk) + 0.05·OCR ]
```

**Hard-fail overrides → `REJECT`:** `biometric.status != "OK"`, `liveness_score < 0.75` (`LIVENESS_GATE_FAILED`), `deepfake_risk > 0.50` (`DEEPFAKE_GATE_FAILED`), `raw_similarity < 0.28` (`IDENTITY_GATE_FAILED`), MNRL match (`MOBILE_NUMBER_REVOKED_MNRL`).

**Tiers (all gates pass):** `≥ 80.0` → `APPROVE` · `60.0–79.99` → `MANUAL_REVIEW` · `< 60.0` → `REJECT` (`LOW_TRUST_SCORE`). A geo mismatch forces `MANUAL_REVIEW` (`GEO_LOCATION_MISMATCH`) rather than rejection — location can legitimately differ, so a human verifies it.

Every evaluation returns `trust_score`, `decision`, `reason_codes`, weighted `breakdown`, `latency_ms` (composite of biometric + OCR + evaluation time, measured with `perf_counter`), the full `biometric` result (status, raw similarity, face counts, quality metrics, MNRL and geo sub-objects), and the `ocr` result (document type, extracted fields, `ocr_score`, mean confidence). Worked check: identity 0.95, liveness 0.97, deepfake risk 0.04, OCR 0.92 → **95.65**.

### Status / reason codes

| Code | Meaning |
|---|---|
| `INVALID_IMAGE` | Selfie or document could not be decoded |
| `NO_LIVE_FACE` / `MULTIPLE_LIVE_FACES` | Selfie must contain exactly one face |
| `DOC_TOO_BLURRY` / `DOC_EXCESSIVE_GLARE` | Document quality gates |
| `NO_DOC_FACE` | No face found on the document |
| `LIVENESS_GATE_FAILED` | `liveness_score < 0.75` |
| `DEEPFAKE_GATE_FAILED` | `deepfake_risk > 0.50` |
| `IDENTITY_GATE_FAILED` | `raw_similarity < 0.28` |
| `MOBILE_NUMBER_REVOKED_MNRL` | Number found on the DoT MNRL (disconnected/reassigned) |
| `GEO_LOCATION_MISMATCH` | Selfie GPS outside the expected radius → manual review |
| `LOW_TRUST_SCORE` | All gates passed but Trust Score < 60 |

---

## The two IBA-recommended indicators, in detail

### DoT Mobile Number Revocation List (MNRL)

Fraudsters frequently onboard with disconnected or reassigned mobile numbers. The IBA Working Group recommends checking the DoT Mobile Number Revocation List during pre-onboarding. Plumbing in production:

```python
from kyc_trust_engine import MobileNumberRevocationChecker, RevocationInfo

def dot_provider(mobile_number: str):            # call your DoT/IBA API here
    ...                                          # return RevocationInfo(...) or None

checker = MobileNumberRevocationChecker(provider=dot_provider)
verifier = KYCVerifier(mnrl_checker=checker)
```

For offline/hackathon use, seed a local list instead:

```python
verifier = KYCVerifier(revoked_numbers=["9876543210", "+91 9123456781"])
# or: --mnrl-list revoked_numbers.txt  (one number per line)
```

No official MNRL data is bundled — wire your licensed feed/provider. With no provider configured, a supplied number reports `MNRL: UNAVAILABLE` rather than silently passing.

### Geo-tagging & location checks (V-CIP / BC-assisted onboarding)

The selfie camera's EXIF GPS is compared against the expected onboarding location (branch, BC point, or applicant-declared address coordinates):

```python
verifier.verify(selfie_bytes, doc_bytes, expected_geo=(lat, lon))   # radius from GeoConfig (default 50 km)
```

- GPS comes from EXIF (JPEG) or an explicit `selfie_gps=(lat, lon)` for app-captured coordinates.
- Within radius → `geo.status = "OK"` with `distance_km` recorded for audit.
- Outside radius → `MANUAL_REVIEW` with `GEO_LOCATION_MISMATCH`.
- No GPS on the selfie → `NO_GEO_TAG` (recorded; does not by itself change the decision).
- EXIF can be spoofed — treat geo as a consistency signal for the reviewing officer, not proof of presence. For BC-assisted flows, prefer app-supplied coordinates over EXIF when available.

---

## Configuration

All thresholds are dataclasses in `config.py` — override per deployment without touching code:

```python
from dataclasses import replace
from kyc_trust_engine import EngineConfig, GeoConfig, KYCVerifier

config = replace(EngineConfig(), geo=GeoConfig(max_distance_km=25.0))
verifier = KYCVerifier(config=config)
```

| Config | Key defaults |
|---|---|
| `QualityConfig` | blur min variance **80.0**, glare threshold pixel **245**, max ratio **0.05** |
| `DetectorConfig` | live input **320×320**, document input **640×640**, conf 0.5, NMS 0.4 |
| `IdentityConfig` | normalization **[0.18, 0.60]**, raw-similarity gate **0.28** |
| `GateConfig` | liveness min **0.75**, deepfake max risk **0.50** |
| `TrustWeights` | identity **0.45**, liveness **0.30**, deepfake **0.20**, OCR **0.05** |
| `TrustThresholds` | approve **≥80**, review **≥60** |
| `DeepfakeConfig` | `models/model_int8.onnx`, crop **384**, shortest edge **440**, CLIP mean/std, `fake_class_idx=0` (2-logit heads) |
| `OCRConfig` | validity **0.50**, name **0.15**, DOB **0.15**, confidence weight **0.20** |
| `GeoConfig` | max distance **50 km** |
| `EngineConfig` | `pdf_render_scale=2.0`, providers = `CPUExecutionProvider` only |

---

## traceX UI + backend

The single-file traceX dashboard (`web/tracex.html`) is served by a small FastAPI backend (`app/`) together with the KYC API — detection views keep their client-side analysis, and the **Onboarding** tab hosts the KYC form (selfie + document upload, mobile, expected location):

```powershell
pip install .
python -m app --port 8000
# UI: http://127.0.0.1:8000/  (also /tracex)
# KYC API: POST /api/kyc/verify   ·   GET /api/kyc/status   ·   GET /api/health
# Investigation report: the Export report button POSTs the current analysis snapshot to
# POST /api/report and downloads the branded PDF (ReportLab engine in app/reports.py,
# ported from the tracer workbench). If the PDF service is unavailable it falls back to the
# previous plain-text export.
```

Demo configuration ships in the repo: `data/demo_mnrl.txt` (demo revoked numbers — override with `KYC_MNRL_LIST`) and the default expected geo location New Delhi 28.6139, 77.2090, radius 50 km (`KYC_EXPECTED_LAT` / `KYC_EXPECTED_LON` / `KYC_GEO_RADIUS_KM`). The deepfake model defaults to `models/model_int8.onnx` (override with `KYC_DEEPFAKE_MODEL`).

## Module map

| File | Contents |
|---|---|
| `kyc_trust_engine/config.py` | All threshold/weight/model-path dataclasses |
| `kyc_trust_engine/quality.py` | Blur + glare document quality gates |
| `kyc_trust_engine/deepfake.py` | `DeepfakeDetector.predict_risk(image, bbox)` — ONNX ViT, 440→384 preprocessing |
| `kyc_trust_engine/ocr.py` | `DocumentOCR.extract()` — PAN/Aadhaar classification, Verhoeff, field extraction, `ocr_score` |
| `kyc_trust_engine/mnrl.py` | MNRL checker, local-list provider, number normalization/masking |
| `kyc_trust_engine/geo.py` | EXIF GPS parser, haversine distance, geo-tag checker |
| `kyc_trust_engine/verifier.py` | `KYCVerifier.verify()` — decode, faces, liveness, deepfake, identity, MNRL, geo → `BiometricResult` |
| `kyc_trust_engine/trust_engine.py` | `TrustScoreEngine.evaluate()` — formula, gates, tiers → `TrustEvaluation` |
| `kyc_trust_engine/cli.py` | `--selfie/--doc/--deepfake-model/--mobile/--mnrl-list/--expected-lat/--expected-lon/--geo-radius-km` → JSON |
| `kyc_trust_engine/__init__.py` | Public exports (all classes, dataclasses, helpers) |

Every result dataclass is frozen and provides `.to_dict()` returning plain JSON-serializable types.

---

## Example output (abridged)

```json
{
  "trust_score": 94.17,
  "decision": "APPROVE",
  "reason_codes": [],
  "breakdown": {
    "identity_contribution": 45.0,
    "liveness_contribution": 29.25,
    "deepfake_contribution": 20.0,
    "ocr_contribution": 0.0
  },
  "latency_ms": 8421.55,
  "biometric": {
    "status": "OK",
    "identity_score": 1.0,
    "liveness_score": 0.975,
    "deepfake_risk": 0.0000035,
    "raw_similarity": 0.967,
    "live_face_count": 1,
    "doc_face_count": 1,
    "blur_variance": 499.7,
    "glare_ratio": 0.002,
    "mnrl": { "status": "NOT_REVOKED", "mobile_number_masked": "******6780",
              "is_revoked": false, "reason": null, "source": null },
    "geo":  { "status": "OK", "latitude": 28.6139, "longitude": 77.209,
              "distance_km": 0.69, "source": "EXIF" }
  },
  "ocr": {
    "document_type": "PAN",
    "name": "Ramesh Kumar",
    "dob": "01/01/1990",
    "pan_number": "AAAPL1234C",
    "is_valid_id": true,
    "ocr_score": 0.99,
    "mean_ocr_confidence": 0.98
  }
}
```

---

## Limitations — read before production

- **Checksum/format checks ≠ document authenticity.** Verhoeff validates an Aadhaar number's structure and the PAN rule its pattern; neither proves the physical document is genuine, and OCR confidence only measures extraction quality.
- **Scores are probabilistic.** Face matching, liveness, and deepfake outputs vary with lighting, pose, camera, and novel attack/fake generators. Uncertain cases are routed to `MANUAL_REVIEW` by design — keep a human officer in the loop.
- **Public benchmarks ≠ KYC accuracy.** Model scores here come from the models' published/referenced performance; validate thresholds (especially the 0.28 raw-similarity gate and Trust tiers) on your own applicant population before go-live.
- **MNRL needs your feed.** No official DoT data ships with this package; `UNAVAILABLE` means "not wired", not "clean".
- **EXIF geo is spoofable** and JPEG-only — prefer app-attested location in BC/V-CIP flows, and retain geo only per your bank's retention policy.
- **Biometric/document data is sensitive.** Retention, consent, masking, and access controls remain the integrating bank's responsibility; this engine stores only masked mobile numbers and scores in its result objects.

---

## Project layout

```
kyc_trust_engine/     the package (importable anywhere, framework-free)
models/
  model_int8.onnx     corrected deepfake ViT export (21.96 MB) — see download above
pyproject.toml        dependencies + entry point (kyc-trust-engine CLI)
README.md             this file
```

*Built for traceX.*
