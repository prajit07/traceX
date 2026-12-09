from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class QualityConfig:
    blur_min_variance: float = 80.0
    glare_max_ratio: float = 0.05
    glare_pixel_threshold: int = 245


@dataclass(frozen=True)
class DetectorConfig:
    live_input_size: tuple[int, int] = (320, 320)
    document_input_size: tuple[int, int] = (640, 640)
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4


@dataclass(frozen=True)
class IdentityConfig:
    normalization_low: float = 0.18
    normalization_high: float = 0.60
    gate_min_raw_similarity: float = 0.28


@dataclass(frozen=True)
class GateConfig:
    liveness_min_score: float = 0.75
    deepfake_max_risk: float = 0.50


@dataclass(frozen=True)
class TrustWeights:
    identity: float = 0.45
    liveness: float = 0.30
    deepfake: float = 0.20
    ocr: float = 0.05


@dataclass(frozen=True)
class TrustThresholds:
    approve_min: float = 80.0
    review_min: float = 60.0


@dataclass(frozen=True)
class DeepfakeConfig:
    model_path: str = "models/deepfake_mnv3_small_int8.onnx"
    input_size: int = 224
    fake_class_idx: int = 1
    bbox_expand_scale: float = 1.3
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class OCRConfig:
    id_validity_points: float = 0.50
    name_points: float = 0.15
    dob_points: float = 0.15
    confidence_weight: float = 0.20


@dataclass(frozen=True)
class EngineConfig:
    quality: QualityConfig = field(default_factory=QualityConfig)
    detectors: DetectorConfig = field(default_factory=DetectorConfig)
    identity: IdentityConfig = field(default_factory=IdentityConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    trust_weights: TrustWeights = field(default_factory=TrustWeights)
    trust_thresholds: TrustThresholds = field(default_factory=TrustThresholds)
    deepfake: DeepfakeConfig = field(default_factory=DeepfakeConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    pdf_render_scale: float = 2.0
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
