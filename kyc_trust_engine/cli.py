from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import EngineConfig, GeoConfig
from .ocr import DocumentOCR
from .trust_engine import TrustScoreEngine
from .verifier import KYCVerifier, decode_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kyc_trust_engine")
    parser.add_argument("--selfie", required=True)
    parser.add_argument("--doc", required=True)
    parser.add_argument("--deepfake-model", required=False, default=None)
    parser.add_argument("--mobile", required=False, default=None)
    parser.add_argument("--expected-lat", required=False, type=float, default=None)
    parser.add_argument("--expected-lon", required=False, type=float, default=None)
    parser.add_argument("--geo-radius-km", required=False, type=float, default=None)
    parser.add_argument("--mnrl-list", required=False, default=None)
    return parser


def _load_revoked_numbers(path: str | None) -> list[str]:
    if path is None:
        return []
    numbers: list[str] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cleaned = line.strip().split(",")[0].strip()
        if cleaned:
            numbers.append(cleaned)
    return numbers


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.expected_lat is None) != (args.expected_lon is None):
        parser.error("--expected-lat and --expected-lon must be provided together")
    selfie_bytes = Path(args.selfie).read_bytes()
    doc_bytes = Path(args.doc).read_bytes()
    config = EngineConfig()
    if args.geo_radius_km is not None:
        config = replace(config, geo=GeoConfig(max_distance_km=float(args.geo_radius_km)))
    revoked = _load_revoked_numbers(args.mnrl_list)
    verifier = KYCVerifier(
        config=config,
        deepfake_model_path=args.deepfake_model,
        revoked_numbers=revoked,
    )
    expected_geo = None
    if args.expected_lat is not None and args.expected_lon is not None:
        expected_geo = (float(args.expected_lat), float(args.expected_lon))
    biometric = verifier.verify(
        selfie_bytes,
        doc_bytes,
        mobile_number=args.mobile,
        expected_geo=expected_geo,
    )
    doc_img = decode_image(doc_bytes, config.pdf_render_scale)
    if doc_img is None:
        doc_img = np.empty((0, 0, 3), dtype=np.uint8)
    ocr = DocumentOCR().extract(doc_img)
    evaluation = TrustScoreEngine(config).evaluate(biometric, ocr)
    print(json.dumps(evaluation.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
