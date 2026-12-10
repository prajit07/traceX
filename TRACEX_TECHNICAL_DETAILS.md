# traceX — Complete Technical Architecture, Workflows & Implementation Details

> **Purpose:** Comprehensive technical reference for **traceX** (Financial Fraud Intelligence Workbench + `kyc_trust_engine`), structured for building technical architecture and hackathon/engineering presentation decks.

---

## 1. Executive Summary

**traceX** is an integrated financial fraud intelligence and customer onboarding verification platform consisting of two tightly coupled capabilities served through a unified FastAPI + single-file HTML workbench:

1. **Edge-Lite KYC Trust Engine (`kyc_trust_engine`)** — A standalone, framework-free Python package performing 1:1 ID-to-selfie biometric verification, passive anti-spoofing (liveness), Vision Transformer (ViT) deepfake detection, Indian identity document OCR (PAN & Aadhaar with Verhoeff checksum), DoT Mobile Number Revocation List (MNRL) screening, EXIF/app geo-tagging, and weighted Trust Score evaluation.
2. **AML & Money-Trail Fraud Intelligence Workbench (`web/tracex.html` + `app/reports.py`)** — A client-side behavioral transaction scoring engine, 60-minute onward-movement trail reconstructor, interactive directed network graph visualizer, and server-side ReportLab institutional PDF investigation report generator.

### Key Engineering Highlights
- **Edge-Lite CPU Footprint:** ~62 MB total model footprint running strictly on `onnxruntime` `CPUExecutionProvider` (no GPU required).
- **Zero-Database Architecture:** Browser-side transaction analysis (up to 10,000 transactions / 5 MB) and stateless/lazy-singleton KYC inference.
- **Regulatory Alignment:** Incorporates two IBA Working Group recommended fraud indicators — **DoT MNRL revocation checks** and **selfie geo-tagging** for V-CIP / BC-assisted onboarding.
- **Auditability & Privacy:** Every KYC evaluation outputs a deterministic JSON payload with weighted score breakdown, reason codes, and composite latency; mobile numbers are stored only masked (`******3210`).

---

## 2. System Architecture & Module Map

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Client["Browser Client (web/tracex.html)"]
        UI_AML["AML Workbench Tabs\n(Overview, Transactions, Anomalies,\nMoney Trail, Dataset, Report)"]
        UI_KYC["Onboarding Tab\n(WebRTC Camera + ID Upload)"]
        JS_Engine["Client-Side JS Engine\n(CSV/JSON Parser, 5 Risk Rules,\nUnion-Find Trail Builder, SVG Graph)"]
        UI_AML --> JS_Engine
    end

    subgraph API["FastAPI Backend (app/main.py, port 8000)"]
        EP_UI["GET / , /tracex , /logo.png"]
        EP_KYC["POST /api/kyc/verify\nGET /api/kyc/status"]
        EP_REP["POST /api/report"]
        EP_HEALTH["GET /api/health"]
    end

    subgraph Core["kyc_trust_engine Package (Singleton)"]
        VER["KYCVerifier\n(verifier.py)"]
        QUAL["DocumentQualityChecker\n(quality.py)"]
        DF["DeepfakeDetector\n(deepfake.py — ONNX ViT)"]
        OCR["DocumentOCR\n(ocr.py — RapidOCR PP-OCRv4)"]
        MNRL["MobileNumberRevocationChecker\n(mnrl.py)"]
        GEO["GeoTagChecker\n(geo.py — EXIF/Haversine)"]
        FUSION["TrustScoreEngine\n(trust_engine.py)"]
    end

    subgraph PDF["PDF Engine (app/reports.py)"]
        RL["ReportLab A4 Generator\n(SHA-256 Digest + Evidence Tables)"]
    end

    UI_KYC -- "Multipart Form (<=10 MB)" --> EP_KYC
    JS_Engine -- "Analysis Snapshot JSON" --> EP_REP
    EP_KYC --> VER
    EP_KYC --> OCR
    VER --> QUAL
    VER --> DF
    VER --> MNRL
    VER --> GEO
    VER --> FUSION
    OCR --> FUSION
    EP_REP --> RL
```

### Repository & File Structure

| Path | Role | Key Symbols / Details |
|---|---|---|
| `kyc_trust_engine/__init__.py` | Public library API exports | `KYCVerifier`, `DocumentOCR`, `TrustScoreEngine`, `EngineConfig`, `decode_image`, `verhoeff_validate` |
| `kyc_trust_engine/config.py` | Frozen configuration dataclasses | `QualityConfig`, `DetectorConfig`, `IdentityConfig`, `GateConfig`, `TrustWeights`, `TrustThresholds`, `DeepfakeConfig`, `OCRConfig`, `GeoConfig`, `EngineConfig` |
| `kyc_trust_engine/verifier.py` | End-to-end biometric pipeline | `KYCVerifier.verify()`, `decode_image()`, `_pdf_bytes_to_image()`, `BiometricResult` |
| `kyc_trust_engine/quality.py` | Document image quality gates | `check_document_quality()`, `DocumentQualityChecker`, `QualityResult` |
| `kyc_trust_engine/deepfake.py` | ONNX ViT deepfake inference | `DeepfakeDetector.predict_risk()` (`models/model_int8.onnx`) |
| `kyc_trust_engine/ocr.py` | Indian ID OCR & validation | `DocumentOCR.extract()`, `verhoeff_validate()`, `OCRResult` |
| `kyc_trust_engine/mnrl.py` | DoT MNRL phone revocation check | `MobileNumberRevocationChecker`, `LocalMNRLListProvider`, `normalize_mobile_number()`, `mask_mobile_number()` |
| `kyc_trust_engine/geo.py` | JPEG EXIF GPS & Haversine check | `extract_gps_from_jpeg()`, `haversine_km()`, `check_geo_tag()`, `GeoTagChecker` |
| `kyc_trust_engine/trust_engine.py` | Score fusion & decision tiering | `TrustScoreEngine.evaluate()`, `TrustEvaluation`, `TrustBreakdown` |
| `kyc_trust_engine/cli.py` | CLI entry point | `kyc-trust-engine` / `python -m kyc_trust_engine.cli` |
| `app/__main__.py` | Web server launcher | Runs `uvicorn.run("app.main:app", host="127.0.0.1", port=8000)` |
| `app/main.py` | FastAPI application & singleton | Thread-safe lazy initialization (`_lock`), `/api/kyc/verify`, `/api/report`, `/api/kyc/status`, `/api/health` |
| `app/reports.py` | ReportLab PDF generator | `investigation_report(payload)` with institutional styling & SHA-256 digest |
| `web/tracex.html` | Single-file web application | 7 navigation views, client-side AML engine, WebRTC selfie capture, KYC result UI |
| `models/model_int8.onnx` | Deepfake ViT INT8 ONNX model | ~21.96 MB (`23,028,026` bytes) — `CommunityForensics-DeepfakeDet-ViT` v1.1 |
| `data/demo_mnrl.txt` | Demo revoked numbers list | `9876543210`, `9123456781`, `9000000001` |
| `pyproject.toml` | Package metadata & dependencies | Python `>=3.11`, setuptools build, CLI script entry point |

---

## 3. Tech Stack & Models

### Python Dependencies (`pyproject.toml`)
- **Runtime:** Python `>=3.11`
- **Biometrics & Anti-Spoofing:** `uniface[cpu]`
  - **SCRFD-500M-KPS (`SCRFDWeights.SCRFD_500M_KPS`):** Dual instances (`320x320` for live selfie, `640x640` for ID document; `conf=0.5`, `nms=0.4`)
  - **MobileFace (`w600k_mbf`):** 512-D L2-normalized face embeddings
  - **MiniFASNet V2 (`MiniFASNetWeights.V2`):** Passive single-frame liveness / anti-spoofing
- **Deepfake Detection:** `onnxruntime` (`CPUExecutionProvider`) + `models/model_int8.onnx` (v1.1 INT8 ViT, 1-logit sigmoid or 2-logit softmax)
- **Document OCR:** `rapidocr-onnxruntime` (PP-OCRv4 ONNX)
- **Document / Image Processing:** `pypdfium2` (PDF page-0 rendering at 2.0x scale ≈ 144 DPI), `opencv-python-headless`, `numpy`
- **Web & Reporting:** `fastapi`, `uvicorn`, `python-multipart`, `reportlab`

> **Model Selection Note:** The engine specifically uses the corrected v1.1 INT8 export of `CommunityForensics-DeepfakeDet-ViT` (single-logit sigmoid head, ~21.96 MB) rather than the deprecated 2-logit `onnx-community` export, improving separation on benchmark portraits from `0.383 vs 0.425` to `0.0000035 vs 0.99994`.

---

## 4. Workflow 1: KYC Verification & Trust Score Pipeline

### End-to-End KYC Sequence

```mermaid
flowchart TD
    IN["Inputs: Selfie (Image/Camera) + ID Doc (Image/PDF) + Mobile + Expected Geo"] --> PRE

    subgraph PRE["1. Pre-Biometric Compliance Checks"]
        MNRL_CHK["DoT MNRL Check\nNormalize (+91/0 strip) -> Mask (******XXXX)\nCheck Provider / Local List"]
        GEO_CHK["Geo-Tag Check\nSelfie GPS (Explicit or JPEG EXIF 0x8825)\nHaversine vs Expected Lat/Lon (50 km)"]
    end

    PRE --> DEC["2. Decode Inputs (decode_image)\nOpenCV imdecode or pypdfium2 Page 0 (2.0x)"]
    DEC -- "Decode Fail" --> FAIL_IMG["INVALID_IMAGE -> REJECT"]
    DEC -- "OK" --> LIVE_DET

    subgraph SELFIE["3. Live Selfie Pipeline"]
        LIVE_DET["SCRFD-500M (320x320)\nFace Count Check"]
        LIVE_DET -- "0 faces" --> FAIL_NOFACE["NO_LIVE_FACE -> REJECT"]
        LIVE_DET -- ">1 faces" --> FAIL_MULTI["MULTIPLE_LIVE_FACES -> REJECT"]
        LIVE_DET -- "Exactly 1 face" --> PAR_SELFIE
        subgraph PAR_SELFIE["Biometric Spoof & Deepfake Checks"]
            LIVE_MODEL["MiniFASNet V2\nliveness_score in [0, 1]"]
            DF_MODEL["Deepfake ViT (INT8 ONNX)\n1.3x crop -> 440 -> 384x384 CLIP norm\ndeepfake_risk in [0, 1]"]
        end
    end

    subgraph DOC["4. ID Document Pipeline (Parallel/Sequential)"]
        QUAL_CHK["Quality Gates\nLaplacian Var >= 80.0\nGlare Ratio (>245px) <= 0.05"]
        QUAL_CHK -- "Blur < 80" --> FAIL_BLUR["DOC_TOO_BLURRY -> REJECT"]
        QUAL_CHK -- "Glare > 0.05" --> FAIL_GLARE["DOC_EXCESSIVE_GLARE -> REJECT"]
        QUAL_CHK -- "Quality OK" --> DOC_DET["SCRFD-500M (640x640)\nSelect Largest Face"]
        DOC_DET -- "0 faces" --> FAIL_DOCFACE["NO_DOC_FACE -> REJECT"]
        OCR_RUN["RapidOCR (PP-OCRv4)\nClassify PAN/Aadhaar\nValidate Pattern / Verhoeff\nExtract Name, DOB, Gender"]
    end

    PAR_SELFIE --> EMB
    DOC_DET -- "Face Found" --> EMB
    EMB["5. MobileFace (512-D Embeddings)\nraw_similarity = dot(live_emb, doc_emb)\nLinear Norm [0.18, 0.60] -> identity_score"]

    EMB --> FUSE
    OCR_RUN --> FUSE
    FUSE["6. TrustScoreEngine.evaluate()\nWeighted Formula + Hard Gates + Tiers"] --> OUT["Output: TrustEvaluation JSON\n(APPROVE / MANUAL_REVIEW / REJECT)"]
```

### Detailed Stage Specifications

#### Stage A: DoT MNRL Check (`kyc_trust_engine/mnrl.py`)
1. **Normalization (`normalize_mobile_number`):** Strips all non-digits (`\D`), removes leading `91` (if 12 digits) or `0` (if 11 digits), validates Indian 10-digit mobile regex `^[6-9]\d{9}$`.
2. **Privacy Masking (`mask_mobile_number`):** Masks to `"******" + normalized[-4:]`. Raw mobile numbers are never returned in `MNRLResult` or `TrustEvaluation`.
3. **Resolution Order:**
   - If empty/None -> `status = "NOT_CHECKED"`.
   - If invalid format -> `status = "INVALID_NUMBER"`.
   - Checks injected `MobileRevocationProvider` (live DoT/IBA API), falling back to `LocalMNRLListProvider` (`data/demo_mnrl.txt` or `--mnrl-list`).
   - If neither provider nor local list is configured -> `status = "UNAVAILABLE"` (never silently reports clean).
   - Match -> `status = "REVOKED"`, `is_revoked = True` -> triggers hard fail `MOBILE_NUMBER_REVOKED_MNRL`.

#### Stage B: Geo-Tagging Check (`kyc_trust_engine/geo.py`)
1. **GPS Extraction (`extract_gps_from_jpeg`):** Pure-Python binary JPEG segment scanner (`0xFFE1` APP1 `Exif\x00\x00`), parses TIFF header (`II` little-endian / `MM` big-endian), IFD0 pointer `0x8825` (GPS IFD), reads DMS rational tags (`1, 2, 3, 4`) and converts Degrees/Minutes/Seconds + N/S/E/W hemispheres to signed decimal coordinates.
   - Supports explicit `selfie_gps=(lat, lon)` (`source="PROVIDED"`) for app-attested coordinates, overriding EXIF (`source="EXIF"`).
2. **Distance Calculation (`haversine_km`):** Computes great-circle distance using Earth radius `6371.0088 km` against `expected_geo=(lat, lon)`.
3. **Evaluation:**
   - Within `GeoConfig.max_distance_km` (default `50.0 km`) -> `status = "OK"`.
   - Outside radius -> `status = "OUT_OF_AREA"` -> triggers `GEO_LOCATION_MISMATCH` (`MANUAL_REVIEW` unless a hard gate fails).
   - Missing EXIF GPS -> `status = "NO_GEO_TAG"` (recorded for audit; does not block approval).

#### Stage C: Document Decoding & Quality Gates (`verifier.py`, `quality.py`)
- **PDF Support:** Raw bytes starting with `%PDF` are rendered at `scale=2.0` (~144 DPI) for page `0` in memory via `pypdfium2`, converted to BGR `uint8`.
- **Blur Gate:** `cv2.Laplacian(gray, cv2.CV_64F).var() < 80.0` -> `DOC_TOO_BLURRY`.
- **Glare Gate:** `np.mean(gray > 245) > 0.05` (>5% near-saturated white pixels) -> `DOC_EXCESSIVE_GLARE`.

#### Stage D: Biometric Face Detection, Liveness, Deepfake & Matching (`verifier.py`, `deepfake.py`)
1. **Live Selfie Face Detection:** SCRFD-500M-KPS (`320x320`, `conf=0.5`, `nms=0.4`). Requires `live_face_count == 1`.
2. **Passive Anti-Spoofing (MiniFASNet V2):** Predicts `is_real` and `confidence` on `(live_img, live_bbox)`:
   $$\text{liveness\_score} = \text{clip}(\text{confidence if is\_real else } 1.0 - \text{confidence},\ 0,\ 1)$$
3. **Deepfake Detection (`DeepfakeDetector.predict_risk`):**
   - Expands `live_bbox` by `1.3x` centered on `(cx, cy)`, clamped to image boundaries.
   - Converts BGR/BGRA/Gray to RGB.
   - Resizes so shortest edge = `440` (`INTER_AREA` if downscaling, `INTER_LINEAR` if upscaling).
   - Applies `cv2.BORDER_REPLICATE` padding if either dimension `< 384`, then center-crops `384x384`.
   - Normalizes to `[0, 1]` and applies CLIP channel normalization:
     - `mean = (0.48145466, 0.4578275, 0.40821073)`
     - `std = (0.26862954, 0.26130258, 0.27577711)`
   - Transposes to `NCHW` (`(1, 3, 384, 384)` `float32`) and runs ONNX Runtime (`CPUExecutionProvider`).
   - Output head handling:
     - **1-logit head:** Numerically stable sigmoid $\sigma(z) \in [0, 1]$.
     - **2-logit head:** Softmax probability at `fake_class_idx=0`.
   - If deepfake model is missing or fails to load, `deepfake_risk` defaults to `1.0` (fail-closed).
4. **Document Face Detection:** SCRFD-500M-KPS (`640x640`). If multiple faces exist on the card (e.g., hologram/ghost image), selects the face with maximum bounding-box area. Liveness & deepfake checks are **not** run on the ID card photo.
5. **1:1 Face Matching (MobileFace):**
   - Extracts 512-D L2-normalized embeddings from facial landmarks (`live_face.landmarks`, `doc_face.landmarks`).
   - Computes cosine similarity via dot product: `raw_similarity = clip(dot(live_emb, doc_emb), -1.0, 1.0)`.
   - Linearly normalizes `[0.18, 0.60]` to `[0.0, 1.0]`:
     $$\text{identity\_score} = \text{clip}\left(\frac{\text{raw\_similarity} - 0.18}{0.60 - 0.18},\ 0.0,\ 1.0\right)$$

#### Stage E: Indian Document OCR & Validation (`kyc_trust_engine/ocr.py`)
1. **Text Recognition:** Runs RapidOCR (`PP-OCRv4`) on decoded BGR document image; collects non-empty text lines and clips per-line confidences to `[0, 1]`.
2. **Classification (`_classify`):** Classifies as `PAN`, `AADHAAR`, or `UNKNOWN` using keyword anchors (`AADHAAR`, `AADHAR`, `UIDAI`, `UNIQUE IDENTIFICATION`, `PERMANENT ACCOUNT`, `INCOME TAX`, `\bPAN\b`) combined with ID regex presence.
3. **Expected Type Verification:** If `expected_document_type` (`PAN` or `AADHAAR`) is supplied and differs from detected `document_type`, `document_type_match = False` -> triggers hard fail `DOC_TYPE_MISMATCH`.
4. **ID Pattern & Checksum Validation:**
   - **PAN:** Matches `[A-Z]{5}[0-9]{4}[A-Z]` and checks **4th character == `'P'`** (denoting an individual taxpayer).
   - **Aadhaar:** Matches `\b\d{4}\s?\d{4}\s?\d{4}\b` and runs **12-digit Verhoeff checksum** (`verhoeff_validate`, using permutation table `_VERHOEFF_P` and dihedral multiplication table `_VERHOEFF_D`).
5. **Field Extraction:**
   - **Name:** Checks labeled `NAME`/`नाम` regex first, then scans lines excluding government/tax/card stop tokens (`_STOP_TOKENS`) and ID/DOB patterns.
   - **DOB / YOB:** Extracts `DD/MM/YYYY` via labeled or bare regex; falls back to 4-digit birth year (`19xx`/`20xx`) on Aadhaar YOB lines.
   - **Gender:** Extracted only for `AADHAAR` (`MALE`, `FEMALE`, `TRANSGENDER`).
6. **OCR Score Calculation:**
   - If `document_type == "UNKNOWN"` and no `expected_document_type` is given -> `ocr_score = 0.0`, `mean_ocr_confidence = 0.0`.
   - Otherwise:
     $$\text{ocr\_score} = \text{clip}\big(0.50 \cdot \mathbb{I}(\text{is\_valid\_id}) + 0.15 \cdot \mathbb{I}(\text{name}) + 0.15 \cdot \mathbb{I}(\text{dob}) + 0.20 \cdot \text{mean\_ocr\_confidence},\ 0,\ 1\big)$$

#### Stage F: Trust Score Fusion & Decision Engine (`kyc_trust_engine/trust_engine.py`)

**Weighted Trust Score Formula (0–100):**
$$\text{Trust Score} = 100 \times \big[\, 0.45 \cdot \text{Identity} + 0.30 \cdot \text{Liveness} + 0.20 \cdot (1 - \text{DeepfakeRisk}) + 0.05 \cdot \text{OCR} \,\big]$$

*(Note: Trust Score is always computed for auditability, even when a biometric step fails early; failed steps use default `identity_score=0`, `liveness_score=0`, `deepfake_risk=1.0`.)*

**Decision Precedence & Gates:**

1. **Hard-Fail Overrides -> `REJECT`:**
   - `MOBILE_NUMBER_REVOKED_MNRL` (`biometric.mobile_revoked == True`)
   - `DOC_TYPE_MISMATCH` (`ocr.document_type_match == False`)
   - `biometric.status != "OK"` (`INVALID_IMAGE`, `NO_LIVE_FACE`, `MULTIPLE_LIVE_FACES`, `DOC_TOO_BLURRY`, `DOC_EXCESSIVE_GLARE`, `NO_DOC_FACE`)
   - `LIVENESS_GATE_FAILED` (`liveness_score < 0.75`)
   - `DEEPFAKE_GATE_FAILED` (`deepfake_risk > 0.50`)
   - `IDENTITY_GATE_FAILED` (`raw_similarity < 0.28` or `None`)
2. **Score Floor -> `REJECT`:**
   - If Trust Score `< 60.0` -> `REJECT` (`LOW_TRUST_SCORE`).
3. **Geo Mismatch Override -> `MANUAL_REVIEW`:**
   - If all hard gates pass and Trust Score `>= 60.0`, but `geo_status == "OUT_OF_AREA"` -> `MANUAL_REVIEW` (`GEO_LOCATION_MISMATCH`).
4. **Tier Evaluation (when all gates pass):**
   - `Trust Score >= 80.0` -> **`APPROVE`**
   - `60.0 <= Trust Score < 80.0` -> **`MANUAL_REVIEW`**
   - `Trust Score < 60.0` -> **`REJECT`** (`LOW_TRUST_SCORE`)

### Complete Status & Reason Codes Reference

| Code | Trigger Condition | Outcome |
|---|---|---|
| `INVALID_IMAGE` | Selfie or document cannot be decoded (image/PDF) | `REJECT` |
| `NO_LIVE_FACE` | 0 faces detected in selfie (SCRFD 320×320) | `REJECT` |
| `MULTIPLE_LIVE_FACES` | >1 face detected in selfie | `REJECT` |
| `DOC_TOO_BLURRY` | Document Laplacian variance `< 80.0` | `REJECT` |
| `DOC_EXCESSIVE_GLARE` | Document pixels `> 245` exceed `5%` (`0.05`) | `REJECT` |
| `NO_DOC_FACE` | 0 faces detected on document (SCRFD 640×640) | `REJECT` |
| `DOC_TYPE_MISMATCH` | Detected doc type differs from user-selected `document_type` | `REJECT` |
| `LIVENESS_GATE_FAILED` | `liveness_score < 0.75` | `REJECT` |
| `DEEPFAKE_GATE_FAILED` | `deepfake_risk > 0.50` | `REJECT` |
| `IDENTITY_GATE_FAILED` | `raw_similarity < 0.28` | `REJECT` |
| `MOBILE_NUMBER_REVOKED_MNRL` | Mobile number matched on DoT MNRL | `REJECT` |
| `LOW_TRUST_SCORE` | All gates pass, but Trust Score `< 60.0` | `REJECT` |
| `GEO_LOCATION_MISMATCH` | Selfie GPS distance `> max_distance_km` (default `50 km`) | `MANUAL_REVIEW` |

---

## 5. Workflow 2: Client-Side AML & Money-Trail Intelligence (`web/tracex.html`)

All transaction analysis runs **100% client-side in JavaScript** inside the browser tab (no server storage; reloading resets state).

### Data Ingestion & Validation (`parseCsv`, `parseJson`, `normalizeTransactions`)
- **Limits:** Up to **10,000 transactions** and **5 MB** file size.
- **Supported Formats:**
  1. **Standard Format:** `transaction_id, timestamp, from_account, to_account, amount, channel` (positive INR up to 2 decimal places).
  2. **Paise Format:** `id, timestamp, sender, receiver, amount_paise[, channel]` (integer paise converted to INR via `/ 100`).
- **Extended JSON Support:** Optional `accounts` array (maps account IDs to human names), per-transaction evaluation metadata (`is_suspicious`, `just_below_threshold`, `layering_stage`, `type`), and `complaints` array (linked to transfer IDs or stored as `unlinkedComplaints`).

### Behavioral Risk Scoring Rules (`analyze(rows)`)

Transactions are sorted chronologically and evaluated across **5 heuristic signals** (score capped at `99`, rule-flag threshold **`>= 45`**):

| Signal | Detection Logic | Score Weight |
|---|---|---|
| **Unusual amount** | `amount >= 50,000` OR `amount >= max(30,000, 2.8 * sender_median)` | `+65` (if `>= 100,000`) else `+46` |
| **High transfer frequency** | `>= 3` outgoing transfers from `t.from` within `±15 minutes` | `+50` |
| **Rapid onward transfer** | `t.from` received an incoming transfer `<= 20 minutes` earlier AND sends `>= 30%` of that amount | `+36` |
| **Potential money mule** | Either `t.from` or `t.to` has `>= 2` distinct incoming senders AND `>= 1` outgoing transfer within `±20 minutes` | `+44` |
| **Circular transfer** | 2-hop (`A -> B -> A`) or 3-hop (`A -> B -> C -> A`) cycle returning to `t.from` within the `60-minute` trail window | `+35` |

- **Isolated Large-Transfer Dampening:** If `Unusual amount` is the *only* triggered signal, the transfer has no linked incoming/outgoing hop within 60 minutes, `< 2` recent sender transfers (30-min window), and either `< 100,000` or no other `>= 50,000` transfer by the sender, the score is capped at `40` (below the `45` flag threshold) to prevent false positives on isolated high-value payments.
- **Risk Tiers:** Critical (`85–99`), High (`65–84`), Moderate (`45–64`), Low (`0–44`). Account risk equals the maximum score across all transactions involving that account.

### Money-Trail Reconstruction & Graph Visualization

```mermaid
flowchart LR
    T1["Time-Ordered Transactions"] --> UF["Union-Find Trail Builder\n(uploadedTrails, 60-min window)"]
    UF --> FILT["Filter Groups with Evidence\n(score >= 45 OR datasetSuspicious\nOR linked complaints)"]
    FILT --> RANK["Sort Trails\n(multi-hop > complaints > max risk)"]
    RANK --> SVG["Interactive SVG Network\n(Pan, Zoom 0.7x–1.8x, Focal Preview >10 nodes)"]
```

- **Node Role Classification (SVG Colors):**
  - **Origin Account (`#2476aa`):** 0 incoming edges in the trail.
  - **Downstream Account (`#178378`):** 0 outgoing edges in the trail.
  - **High-Risk Hub (`#b73854`):** `>= 4` total edges and account risk `>= 85`.
  - **Intermediary (`#ad4f76`):** All other intermediate routing accounts.
- **Performance & Evaluation Metrics (`metrics()`):** Computes real-time throughput (`tx/s`), average per-transaction detection latency (`ms`), and—when `is_suspicious` ground-truth labels are supplied—**Precision, Recall, F1-score, and False-Positive Rate**.

### Workbench Navigation Tabs (7 Views)
1. **Overview:** 4 KPI cards (`Transactions analyzed`, `Flagged transactions`, `High-risk accounts`, `Flagged transfer volume`), Money trail overview SVG, Priority alerts, Recent transactions table.
2. **Transactions:** Full searchable/filterable ledger with modal inspection for transaction signals and account activity.
3. **Anomaly detection:** Suspicious account clusters + filtered flagged transactions (`score >= 45`).
4. **Money trail:** Searchable trail picker, date-range filter, focal account selector, interactive pan/zoom SVG graph, and paginated transfer chronology.
5. **Investigation report:** Detection performance metrics card grid, paginated trail breakdown, and **Export report** (PDF via `/api/report` with automatic `.txt` fallback).
6. **Dataset:** Active dataset metadata, CSV/JSON upload form, and downloadable template files.
7. **On boarding:** WebRTC live selfie camera (`getUserMedia({video: {facingMode: 'user'}})` with animated oval/scan-line overlay, 4:3 center crop, JPEG `0.92` capture), ID document upload (image/PDF), document type selector (`Auto-detect`, `AADHAAR`, `PAN`), mobile number, expected lat/lon, geo radius, and human-friendly **"Why this decision?"** explanation card + expandable **"Developer details"**.

---

## 6. Workflow 3: Institutional PDF Report Engine (`app/reports.py`)

When the user clicks **Export report** in the UI:
1. Browser calls `reportSnapshot()` to serialize summary stats, confusion counts (`TP`, `FP`, `FN` at threshold `45`), performance metrics, reconstructed trails, flagged transfers, and unlinked complaints.
2. Sends `POST /api/report` to FastAPI (`app/main.py`).
3. `investigation_report(payload)` builds a branded A4 PDF using **ReportLab**:
   - **Cryptographic Integrity:** Computes a canonical **SHA-256** digest of the JSON payload and embeds it alongside the UTC generation timestamp in the footer of every page.
   - **Visual Chrome:** Navy/Teal institutional palette (`#172F49` / `#168C89`), `web/logo.png` header, `_NumberedCanvas` (`Page X of Y`).
   - **Report Sections:** Metadata summary grid -> 4-tile KPI strip -> Detection Performance table + confusion counts -> Trails With Review Evidence (per-trail header + transfer tables) -> Rule-Flagged Transactions (first 200 shown) -> Unlinked Complaints -> Sign-off block & legal disclaimer.
   - **Graceful Fallback:** If `POST /api/report` fails/times out, `tracex.html` automatically generates and downloads `tracex-investigation-report.txt` client-side.

---

## 7. API, CLI & Configuration Reference

### FastAPI Endpoints (`app/main.py`)
- **Launch:** `python -m app --port 8000` (binds `127.0.0.1:8000`; `10 MB` max upload size per file).
- **Thread-Safe Lazy Singleton:** `KYCVerifier` and `DocumentOCR` initialize once under `threading.Lock()` on the first `/api/kyc/*` request (`_engine()`).

| Method & Path | Purpose | Request / Parameters | Response |
|---|---|---|---|
| `GET /` & `GET /tracex` | Serve workbench UI | — | `web/tracex.html` |
| `GET /logo.png` | Serve brand logo | — | `web/logo.png` (`image/png`) |
| `GET /api/health` | Health probe | — | `{"status": "ready", "service": "traceX"}` |
| `GET /api/kyc/status` | KYC engine readiness | — | MNRL count, default geo, radius, deepfake model path & existence |
| `POST /api/kyc/verify` | Run full KYC pipeline | Multipart form: `selfie` (file), `document` (file), optional `mobile_number`, `document_type`, `expected_lat`, `expected_lon`, `geo_radius_km` | `TrustEvaluation.to_dict()` JSON |
| `POST /api/report` | Export investigation PDF | JSON snapshot (`trails`, `flagged`, `summary`, `metrics`, etc.) | `application/pdf` attachment (`traceX-investigation-report.pdf`) |

### Environment Variables (`app/main.py`)

| Variable | Default | Purpose |
|---|---|---|
| `KYC_DEEPFAKE_MODEL` | `models/model_int8.onnx` | Override ONNX ViT deepfake model path |
| `KYC_MNRL_LIST` | `data/demo_mnrl.txt` | Path to newline/CSV revoked mobile numbers list |
| `KYC_EXPECTED_LAT` | `28.6139` | Default expected latitude (New Delhi) |
| `KYC_EXPECTED_LON` | `77.2090` | Default expected longitude (New Delhi) |
| `KYC_GEO_RADIUS_KM` | `50.0` | Default geo-fence radius in km |

### CLI Usage (`kyc_trust_engine/cli.py`)

```bash
kyc-trust-engine \
  --selfie selfie.jpg \
  --doc aadhaar.pdf \
  --mobile "+91 98765 43210" \
  --mnrl-list data/demo_mnrl.txt \
  --expected-lat 28.6139 --expected-lon 77.2090 \
  --geo-radius-km 50 \
  --deepfake-model models/model_int8.onnx
```

### Configuration Defaults (`kyc_trust_engine/config.py`)

| Config Class | Parameters & Defaults |
|---|---|
| `QualityConfig` | `blur_min_variance=80.0`, `glare_max_ratio=0.05`, `glare_pixel_threshold=245` |
| `DetectorConfig` | `live_input_size=(320, 320)`, `document_input_size=(640, 640)`, `confidence_threshold=0.5`, `nms_threshold=0.4` |
| `IdentityConfig` | `normalization_low=0.18`, `normalization_high=0.60`, `gate_min_raw_similarity=0.28` |
| `GateConfig` | `liveness_min_score=0.75`, `deepfake_max_risk=0.50` |
| `TrustWeights` | `identity=0.45`, `liveness=0.30`, `deepfake=0.20`, `ocr=0.05` |
| `TrustThresholds` | `approve_min=80.0`, `review_min=60.0` |
| `DeepfakeConfig` | `model_path="models/model_int8.onnx"`, `input_size=384`, `resize_shortest_edge=440`, `fake_class_idx=0`, `bbox_expand_scale=1.3`, CLIP `mean`/`std` |
| `OCRConfig` | `id_validity_points=0.50`, `name_points=0.15`, `dob_points=0.15`, `confidence_weight=0.20` |
| `GeoConfig` | `max_distance_km=50.0` |
| `EngineConfig` | `pdf_render_scale=2.0`, `providers=("CPUExecutionProvider",)` |

---

## 8. Security, Privacy & Production Limitations

- **Format/Checksum ≠ Physical Authenticity:** Verhoeff validates Aadhaar checksum structure and regex/`4th-char == 'P'` validates PAN syntax; neither detects physical tampering or forged cards on its own.
- **Probabilistic Biometric Models:** Lighting, pose, camera optics, and novel generative attacks affect similarity, liveness, and deepfake outputs — uncertain scores (`60–79.99`) and geo mismatches route to `MANUAL_REVIEW` for human-in-the-loop oversight.
- **MNRL Feed Integration:** `data/demo_mnrl.txt` is strictly for evaluation; production deployments must inject a licensed DoT/IBA feed via `MobileRevocationProvider`. `UNAVAILABLE` indicates no provider is wired, not a clean number.
- **EXIF Geo-Tag Spoofability:** JPEG EXIF metadata can be altered and is absent from PNGs or stripped uploads; production BC/V-CIP flows should pass app-attested `selfie_gps=(lat, lon)`.
- **Data Minimization:** Mobile numbers are masked (`******XXXX`) inside `BiometricResult`, ID numbers are masked in the UI (`•••• XXXX`), and transaction datasets stay in browser memory.

---

## 9. Suggested PowerPoint (PPT) Slide Structure

| Slide # | Title | Content to Pull from This Document |
|---|---|---|
| **1** | **Title & Problem Statement** | traceX: Fraud Intelligence + Edge-Lite KYC Trust Engine (Section 1) |
| **2** | **End-to-End System Architecture** | Architecture Mermaid diagram + 3-layer stack: `web/`, `app/`, `kyc_trust_engine/` (Section 2) |
| **3** | **Tech Stack & Edge-Lite Footprint** | ~62 MB CPU-only ONNX stack: SCRFD, MobileFace, MiniFASNet, ViT INT8, RapidOCR, pypdfium2 (Section 3) |
| **4** | **KYC Verification Workflow** | 6-stage pipeline flowchart: Decode -> Face Detect -> Liveness & Deepfake -> Quality & OCR -> Embeddings -> Fusion (Section 4) |
| **5** | **Biometrics, Deepfake & OCR Validation** | 1.3x ViT preprocessing (`440 -> 384`), 512-D cosine norm `[0.18, 0.60]`, PAN 4th-char `P` & Aadhaar Verhoeff (Section 4D–E) |
| **6** | **Trust Score Formula & Decision Gates** | Formula (`45/30/20/5` weights), Hard Gates (`REJECT`), Geo override (`MANUAL_REVIEW`), Tiers (`>=80`, `60–79.99`, `<60`) (Section 4F) |
| **7** | **IBA Compliance Signals (MNRL & Geo)** | DoT MNRL masking/provider pattern + JPEG EXIF `0x8825` Haversine geo-fencing (Section 4A–B) |
| **8** | **AML Transaction & Money-Trail Detection** | 5 behavioral risk rules, isolated-tx dampening, 60-min Union-Find trail clustering, interactive SVG graph (Section 5) |
| **9** | **Institutional Investigation Reporting & UI** | 7-tab Workbench, WebRTC camera scan UI, ReportLab A4 PDF with SHA-256 digest (Sections 5 & 6) |
| **10** | **Limitations, Privacy & Production Roadmap** | Data minimization/masking, human-in-the-loop review, live DoT MNRL & app-attested GPS integration (Section 8) |
