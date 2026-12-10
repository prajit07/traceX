from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import OCRConfig

_PAN_RE = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
_AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
_DOB_RE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DOB_LABEL_RE = re.compile(
    r"(?:D\.?\s*O\.?\s*B\.?|DATE OF BIRTH|Year of Birth|YOB)[:\s\-]*(\d{2}/\d{2}/\d{4}|\d{4})",
    re.IGNORECASE,
)
_GENDER_WORD_RE = re.compile(r"\b(MALE|FEMALE|TRANSGENDER)\b", re.IGNORECASE)
_GENDER_LABEL_RE = re.compile(
    r"(?:GENDER|SEX)[:\s\-]*(MALE|FEMALE|TRANSGENDER|M|F|O)\b",
    re.IGNORECASE,
)
_NAME_LABEL_RE = re.compile(r"(?:NAME|नाम)[:\s\-]+(.+)", re.IGNORECASE)

_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 0, 9, 8, 2, 1, 5, 4, 3],
    [8, 7, 1, 0, 9, 3, 2, 6, 5, 4],
    [9, 8, 2, 1, 0, 4, 3, 7, 6, 5],
]
_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
    [0, 3, 2, 5, 8, 4, 9, 7, 1, 6],
    [1, 6, 5, 8, 3, 9, 0, 4, 2, 7],
]

_STOP_TOKENS = {
    "GOVERNMENT",
    "OF",
    "INDIA",
    "INCOME",
    "TAX",
    "PERMANENT",
    "ACCOUNT",
    "NUMBER",
    "UNIQUE",
    "IDENTIFICATION",
    "AUTHORITY",
    "AADHAAR",
    "AADHAR",
    "CARD",
    "SIGNATURE",
    "FATHER",
    "MOTHER",
    "ADDRESS",
    "DATE",
    "BIRTH",
    "DOB",
    "GENDER",
    "MALE",
    "FEMALE",
    "TRANSGENDER",
    "YEAR",
    "TO",
    "THE",
    "AND",
}


def verhoeff_validate(number: str) -> bool:
    digits = [int(ch) for ch in number if ch.isdigit()]
    if len(digits) != 12:
        return False
    checksum = 0
    for i, digit in enumerate(reversed(digits)):
        permuted = _VERHOEFF_P[i % 8][digit]
        checksum = _VERHOEFF_D[checksum][permuted]
    return checksum == 0


def _normalize_gender(raw: str) -> str | None:
    value = raw.strip().upper()
    if value in ("M", "MALE"):
        return "MALE"
    if value in ("F", "FEMALE"):
        return "FEMALE"
    if value in ("O", "TRANSGENDER", "OTHER"):
        return "TRANSGENDER"
    return None


def _clean_pan_candidate(text: str) -> str | None:
    for token in re.split(r"\s+", text.upper()):
        compact_token = re.sub(r"[^A-Z0-9]", "", token)
        if _PAN_RE.fullmatch(compact_token):
            return compact_token
    for line in text.splitlines() or [text]:
        compact = re.sub(r"[^A-Z0-9]", "", line.upper())
        if _PAN_RE.fullmatch(compact):
            return compact
    return None


def _is_plausible_name(line: str) -> bool:
    cleaned = line.strip()
    if len(cleaned) < 3:
        return False
    if _PAN_RE.search(re.sub(r"[^A-Z0-9]", "", cleaned.upper())):
        return False
    if _AADHAAR_RE.search(cleaned):
        return False
    if _DOB_RE.search(cleaned):
        return False
    letters = re.sub(r"[^A-Za-z ]", "", cleaned).strip()
    if len(letters) < 3:
        return False
    tokens = [t for t in re.split(r"\s+", letters.upper()) if t]
    if not tokens:
        return False
    meaningful = [t for t in tokens if t not in _STOP_TOKENS]
    if not meaningful:
        return False
    upper = cleaned.upper()
    compact_upper = re.sub(r"[^A-Z]", "", upper)
    if "GOVERNMENTOFINDIA" in compact_upper:
        return False
    for token in tokens:
        if token in _STOP_TOKENS and token not in (meaningful[0],):
            if token in ("GOVERNMENT", "PERMANENT", "IDENTITY", "AUTHORITY", "INCOME", "SIGNATURE"):
                return False
    return True


def _extract_name(lines: list[str], document_type: str) -> str | None:
    for line in lines:
        match = _NAME_LABEL_RE.search(line)
        if match:
            candidate = match.group(1).strip(" :-")
            if candidate and _is_plausible_name(candidate):
                return candidate.title()
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        upper = stripped.upper()
        compact = re.sub(r"[^A-Z]", "", upper)
        if any(
            key in upper
            for key in (
                "GOVERNMENT OF INDIA",
                "INCOME TAX",
                "PERMANENT ACCOUNT",
                "UNIQUE IDENTIFICATION",
                "DATE OF BIRTH",
                "YEAR OF BIRTH",
                "FATHER",
                "SIGNATURE",
            )
        ) or any(
            key in compact
            for key in (
                "GOVERNMENTOFINDIA",
                "INCOMETAX",
                "PERMANENTACCOUNT",
                "UNIQUEIDENTIFICATION",
            )
        ):
            continue
        if _is_plausible_name(stripped):
            return re.sub(r"[^A-Za-z ]", "", stripped).strip().title() or None
    return None


def _extract_dob(lines: list[str], document_type: str) -> str | None:
    joined = "\n".join(lines)
    match = _DOB_LABEL_RE.search(joined)
    if match:
        return match.group(1).strip()
    dob = _DOB_RE.search(joined)
    if dob:
        return dob.group(0)
    if document_type == "AADHAAR":
        for line in lines:
            if "BIRTH" in line.upper() or "YOB" in line.upper() or "DOB" in line.upper():
                year = _YEAR_RE.search(line)
                if year:
                    return year.group(0)
    return None


def _extract_gender(lines: list[str]) -> str | None:
    joined = "\n".join(lines)
    labelled = _GENDER_LABEL_RE.search(joined)
    if labelled:
        return _normalize_gender(labelled.group(1))
    word = _GENDER_WORD_RE.search(joined)
    if word:
        return _normalize_gender(word.group(1))
    return None


@dataclass(frozen=True)
class OCRResult:
    document_type: str = "UNKNOWN"
    name: str | None = None
    dob: str | None = None
    gender: str | None = None
    pan_number: str | None = None
    aadhaar_number: str | None = None
    is_valid_id: bool = False
    ocr_score: float = 0.0
    mean_ocr_confidence: float = 0.0
    texts: tuple[str, ...] = field(default_factory=tuple)
    latency_ms: float = 0.0
    expected_document_type: str | None = None
    document_type_match: bool = True

    @property
    def fields(self) -> dict[str, object]:
        return {
            "name": self.name,
            "dob": self.dob,
            "gender": self.gender,
            "pan_number": self.pan_number,
            "aadhaar_number": self.aadhaar_number,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "document_type": self.document_type,
            "name": self.name,
            "dob": self.dob,
            "gender": self.gender,
            "pan_number": self.pan_number,
            "aadhaar_number": self.aadhaar_number,
            "is_valid_id": bool(self.is_valid_id),
            "ocr_score": float(self.ocr_score),
            "mean_ocr_confidence": float(self.mean_ocr_confidence),
            "texts": list(self.texts),
            "latency_ms": float(self.latency_ms),
            "expected_document_type": self.expected_document_type,
            "document_type_match": bool(self.document_type_match),
            "fields": self.fields,
        }


class DocumentOCR:
    def __init__(self, config: OCRConfig | None = None, engine: Any | None = None) -> None:
        self._config = config if config is not None else OCRConfig()
        self._engine = engine

    @property
    def config(self) -> OCRConfig:
        return self._config

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def extract(
        self, doc_img: np.ndarray, expected_document_type: str | None = None
    ) -> OCRResult:
        start = time.perf_counter()
        cfg = self._config
        expected = (expected_document_type or "").strip().upper() or None
        if expected not in (None, "PAN", "AADHAAR"):
            expected = None
        if doc_img is None or not isinstance(doc_img, np.ndarray) or doc_img.size == 0:
            return OCRResult(latency_ms=round((time.perf_counter() - start) * 1000.0, 2))
        try:
            result, _elapse = self._get_engine()(doc_img)
        except Exception:
            return OCRResult(latency_ms=round((time.perf_counter() - start) * 1000.0, 2))
        texts: list[str] = []
        confidences: list[float] = []
        if result:
            for item in result:
                try:
                    text = str(item[1]).strip()
                    confidence = float(item[2])
                except Exception:
                    continue
                if text:
                    texts.append(text)
                confidences.append(float(np.clip(confidence, 0.0, 1.0)))
        mean_confidence = (
            float(np.clip(float(np.mean(confidences)), 0.0, 1.0)) if confidences else 0.0
        )
        joined = "\n".join(texts)
        upper = joined.upper()
        document_type = self._classify(upper, joined)
        if document_type == "UNKNOWN" and expected is None:
            return OCRResult(
                document_type="UNKNOWN",
                mean_ocr_confidence=0.0,
                texts=tuple(texts),
                latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
                expected_document_type=expected,
                document_type_match=expected is None,
            )
        effective_type = expected or document_type
        document_type_match = expected is None or document_type == expected
        pan_number: str | None = None
        aadhaar_number: str | None = None
        is_valid_id = False
        if effective_type == "PAN":
            pan_number = _clean_pan_candidate(joined)
            is_valid_id = bool(pan_number and pan_number[3] == "P")
        else:
            match = _AADHAAR_RE.search(joined)
            if match:
                digits = re.sub(r"\D", "", match.group(0))
                aadhaar_number = digits
                is_valid_id = verhoeff_validate(digits)
        name = _extract_name(texts, effective_type)
        dob = _extract_dob(texts, effective_type)
        gender = _extract_gender(texts) if effective_type == "AADHAAR" else None
        score = cfg.id_validity_points if is_valid_id else 0.0
        if name:
            score += cfg.name_points
        if dob:
            score += cfg.dob_points
        score += cfg.confidence_weight * mean_confidence
        score = float(np.clip(score, 0.0, 1.0))
        return OCRResult(
            document_type=document_type,
            name=name,
            dob=dob,
            gender=gender,
            pan_number=pan_number,
            aadhaar_number=aadhaar_number,
            is_valid_id=is_valid_id,
            ocr_score=score,
            mean_ocr_confidence=mean_confidence,
            texts=tuple(texts),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            expected_document_type=expected,
            document_type_match=document_type_match,
        )

    def _classify(self, upper: str, joined: str) -> str:
        has_aadhaar_keyword = (
            "AADHAAR" in upper
            or "AADHAR" in upper
            or "UNIQUE IDENTIFICATION" in upper
            or "UIDAI" in upper
        )
        has_pan_keyword = (
            "PERMANENT ACCOUNT" in upper
            or "INCOME TAX" in upper
            or re.search(r"\bPAN\b", upper) is not None
        )
        has_pan_pattern = _clean_pan_candidate(joined) is not None
        has_aadhaar_pattern = _AADHAAR_RE.search(joined) is not None
        if has_pan_keyword and has_pan_pattern and not (has_aadhaar_keyword and has_aadhaar_pattern and not has_pan_pattern):
            return "PAN"
        if has_aadhaar_keyword and has_aadhaar_pattern:
            return "AADHAAR"
        if has_aadhaar_keyword and not has_pan_keyword:
            return "AADHAAR"
        if has_pan_keyword and not has_aadhaar_keyword:
            return "PAN"
        if has_aadhaar_pattern and not has_pan_pattern:
            return "AADHAAR"
        if has_pan_pattern and not has_aadhaar_pattern:
            return "PAN"
        if has_aadhaar_keyword:
            return "AADHAAR"
        if has_pan_keyword:
            return "PAN"
        return "UNKNOWN"
