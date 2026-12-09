from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import EngineConfig, QualityConfig


@dataclass(frozen=True)
class QualityResult:
    blur_variance: float
    glare_ratio: float
    is_blurry: bool
    has_excessive_glare: bool

    @property
    def is_ok(self) -> bool:
        return not self.is_blurry and not self.has_excessive_glare

    def to_dict(self) -> dict[str, object]:
        return {
            "blur_variance": float(self.blur_variance),
            "glare_ratio": float(self.glare_ratio),
            "is_blurry": bool(self.is_blurry),
            "has_excessive_glare": bool(self.has_excessive_glare),
            "is_ok": bool(self.is_ok),
        }


def check_document_quality(
    image: np.ndarray,
    config: QualityConfig | None = None,
) -> QualityResult:
    cfg = config if config is not None else EngineConfig().quality
    if image is None or image.size == 0:
        return QualityResult(
            blur_variance=0.0,
            glare_ratio=1.0,
            is_blurry=True,
            has_excessive_glare=True,
        )
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray > cfg.glare_pixel_threshold))
    return QualityResult(
        blur_variance=blur_variance,
        glare_ratio=glare_ratio,
        is_blurry=blur_variance < cfg.blur_min_variance,
        has_excessive_glare=glare_ratio > cfg.glare_max_ratio,
    )


class DocumentQualityChecker:
    def __init__(self, config: QualityConfig | None = None) -> None:
        self._config = config if config is not None else EngineConfig().quality

    @property
    def config(self) -> QualityConfig:
        return self._config

    def check(self, image: np.ndarray) -> QualityResult:
        return check_document_quality(image, self._config)
