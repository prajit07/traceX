from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import DeepfakeConfig


class DeepfakeDetector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        config: DeepfakeConfig | None = None,
    ) -> None:
        self._config = config if config is not None else DeepfakeConfig()
        resolved = Path(model_path) if model_path is not None else Path(self._config.model_path)
        self._model_path = resolved
        if not resolved.is_file():
            raise FileNotFoundError(f"deepfake model not found: {resolved}")
        self._session = ort.InferenceSession(
            str(resolved),
            providers=["CPUExecutionProvider"],
        )
        inputs = self._session.get_inputs()
        outputs = self._session.get_outputs()
        self._input_name = inputs[0].name if inputs else "input"
        self._output_name = outputs[0].name if outputs else "output"

    @property
    def config(self) -> DeepfakeConfig:
        return self._config

    @property
    def model_path(self) -> Path:
        return self._model_path

    def predict_risk(
        self,
        image: np.ndarray,
        bbox: tuple[int, int, int, int] | list[int] | np.ndarray,
    ) -> float:
        cfg = self._config
        if image is None or image.size == 0:
            return 1.0
        x1, y1, x2, y2 = (float(v) for v in bbox[:4])
        width = float(image.shape[1])
        height = float(image.shape[0])
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = (x2 - x1) * cfg.bbox_expand_scale
        bh = (y2 - y1) * cfg.bbox_expand_scale
        ex1 = int(max(0, round(cx - bw / 2.0)))
        ey1 = int(max(0, round(cy - bh / 2.0)))
        ex2 = int(min(width, round(cx + bw / 2.0)))
        ey2 = int(min(height, round(cy + bh / 2.0)))
        if ex2 <= ex1 or ey2 <= ey1:
            return 1.0
        crop = image[ey1:ey2, ex1:ex2]
        if crop.size == 0:
            return 1.0
        return float(self._predict_crop(crop))

    def _predict_crop(self, crop: np.ndarray) -> float:
        cfg = self._config
        size = cfg.input_size
        if crop.ndim == 2:
            rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        elif crop.shape[2] == 4:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGRA2RGB)
        else:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        scale = float(cfg.resize_shortest_edge) / float(min(height, width))
        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
        if new_w < size or new_h < size:
            pad_h = max(0, size - resized.shape[0])
            pad_w = max(0, size - resized.shape[1])
            resized = cv2.copyMakeBorder(
                resized,
                pad_h // 2,
                pad_h - pad_h // 2,
                pad_w // 2,
                pad_w - pad_w // 2,
                cv2.BORDER_REPLICATE,
            )
        y0 = (resized.shape[0] - size) // 2
        x0 = (resized.shape[1] - size) // 2
        resized = resized[y0 : y0 + size, x0 : x0 + size]
        arr = resized.astype(np.float32) / 255.0
        mean = np.array(cfg.mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(cfg.std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
        outputs = self._session.run([self._output_name], {self._input_name: arr})
        logits = np.asarray(outputs[0], dtype=np.float64).ravel()
        if logits.size == 0:
            return 1.0
        if logits.size == 1:
            logit = float(logits[0])
            if logit >= 0.0:
                risk = 1.0 / (1.0 + float(np.exp(-logit)))
            else:
                exp_logit = float(np.exp(logit))
                risk = exp_logit / (1.0 + exp_logit)
            return float(np.clip(risk, 0.0, 1.0))
        shifted = logits - float(np.max(logits))
        exp = np.exp(shifted)
        probs = exp / float(np.sum(exp))
        idx = cfg.fake_class_idx
        if idx < 0 or idx >= probs.size:
            idx = int(np.argmax(probs))
        return float(np.clip(float(probs[idx]), 0.0, 1.0))
