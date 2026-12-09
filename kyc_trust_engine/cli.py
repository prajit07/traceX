from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import EngineConfig
from .ocr import DocumentOCR
from .trust_engine import TrustScoreEngine
from .verifier import KYCVerifier, decode_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kyc_trust_engine")
    parser.add_argument("--selfie", required=True)
    parser.add_argument("--doc", required=True)
    parser.add_argument("--deepfake-model", required=False, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    selfie_bytes = Path(args.selfie).read_bytes()
    doc_bytes = Path(args.doc).read_bytes()
    config = EngineConfig()
    verifier = KYCVerifier(config=config, deepfake_model_path=args.deepfake_model)
    biometric = verifier.verify(selfie_bytes, doc_bytes)
    doc_img = decode_image(doc_bytes, config.pdf_render_scale)
    if doc_img is None:
        doc_img = np.empty((0, 0, 3), dtype=np.uint8)
    ocr = DocumentOCR().extract(doc_img)
    evaluation = TrustScoreEngine(config).evaluate(biometric, ocr)
    print(json.dumps(evaluation.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
