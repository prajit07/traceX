from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import EngineConfig
from .ocr import OCRResult
from .verifier import BiometricResult


@dataclass(frozen=True)
class TrustBreakdown:
    identity_contribution: float
    liveness_contribution: float
    deepfake_contribution: float
    ocr_contribution: float

    def to_dict(self) -> dict[str, object]:
        return {
            "identity_contribution": float(self.identity_contribution),
            "liveness_contribution": float(self.liveness_contribution),
            "deepfake_contribution": float(self.deepfake_contribution),
            "ocr_contribution": float(self.ocr_contribution),
        }


@dataclass(frozen=True)
class TrustEvaluation:
    trust_score: float
    decision: str
    reason_codes: tuple[str, ...]
    breakdown: TrustBreakdown
    latency_ms: float
    biometric: BiometricResult
    ocr: OCRResult

    def to_dict(self) -> dict[str, object]:
        return {
            "trust_score": float(self.trust_score),
            "decision": self.decision,
            "reason_codes": list(self.reason_codes),
            "breakdown": self.breakdown.to_dict(),
            "latency_ms": float(self.latency_ms),
            "biometric": self.biometric.to_dict(),
            "ocr": self.ocr.to_dict(),
        }


class TrustScoreEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self._config = config if config is not None else EngineConfig()

    @property
    def config(self) -> EngineConfig:
        return self._config

    def evaluate(
        self,
        biometric: BiometricResult,
        ocr: OCRResult,
    ) -> TrustEvaluation:
        start = time.perf_counter()
        cfg = self._config
        weights = cfg.trust_weights
        identity = float(np.clip(float(biometric.identity_score), 0.0, 1.0))
        liveness = float(np.clip(float(biometric.liveness_score), 0.0, 1.0))
        deepfake_risk = float(np.clip(float(biometric.deepfake_risk), 0.0, 1.0))
        ocr_score = float(np.clip(float(ocr.ocr_score), 0.0, 1.0))
        identity_contribution = 100.0 * weights.identity * identity
        liveness_contribution = 100.0 * weights.liveness * liveness
        deepfake_contribution = 100.0 * weights.deepfake * (1.0 - deepfake_risk)
        ocr_contribution = 100.0 * weights.ocr * ocr_score
        trust_score = float(
            np.clip(
                identity_contribution
                + liveness_contribution
                + deepfake_contribution
                + ocr_contribution,
                0.0,
                100.0,
            )
        )
        breakdown = TrustBreakdown(
            identity_contribution=round(identity_contribution, 2),
            liveness_contribution=round(liveness_contribution, 2),
            deepfake_contribution=round(deepfake_contribution, 2),
            ocr_contribution=round(ocr_contribution, 2),
        )
        trust_score = round(trust_score, 2)
        reasons: list[str] = []
        hard_failed = False
        geo_failed = False
        gates = cfg.gates
        if bool(getattr(biometric, "mobile_revoked", False)):
            reasons.append("MOBILE_NUMBER_REVOKED_MNRL")
            hard_failed = True
        if str(getattr(biometric, "geo_status", "NOT_CHECKED")) == "OUT_OF_AREA":
            reasons.append("GEO_LOCATION_MISMATCH")
            geo_failed = True
        if getattr(ocr, "document_type_match", True) is False:
            reasons.append("DOC_TYPE_MISMATCH")
            hard_failed = True
        if biometric.status != "OK":
            reasons.append(str(biometric.status))
            hard_failed = True
        else:
            if liveness < gates.liveness_min_score:
                reasons.append("LIVENESS_GATE_FAILED")
                hard_failed = True
            if deepfake_risk > gates.deepfake_max_risk:
                reasons.append("DEEPFAKE_GATE_FAILED")
                hard_failed = True
            raw = biometric.raw_similarity
            if raw is None or float(raw) < cfg.identity.gate_min_raw_similarity:
                reasons.append("IDENTITY_GATE_FAILED")
                hard_failed = True
        if hard_failed:
            decision = "REJECT"
        elif trust_score < cfg.trust_thresholds.review_min:
            decision = "REJECT"
            reasons.append("LOW_TRUST_SCORE")
        elif geo_failed:
            decision = "MANUAL_REVIEW"
        elif trust_score >= cfg.trust_thresholds.approve_min:
            decision = "APPROVE"
        elif trust_score >= cfg.trust_thresholds.review_min:
            decision = "MANUAL_REVIEW"
        else:
            decision = "REJECT"
            reasons.append("LOW_TRUST_SCORE")
        eval_ms = round((time.perf_counter() - start) * 1000.0, 2)
        total_latency = round(
            float(biometric.latency_ms) + float(ocr.latency_ms) + eval_ms,
            2,
        )
        return TrustEvaluation(
            trust_score=trust_score,
            decision=decision,
            reason_codes=tuple(reasons),
            breakdown=breakdown,
            latency_ms=total_latency,
            biometric=biometric,
            ocr=ocr,
        )
