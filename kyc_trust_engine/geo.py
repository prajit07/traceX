from __future__ import annotations

import math
import struct
from dataclasses import dataclass

from .config import GeoConfig


@dataclass(frozen=True)
class GeoTagResult:
    status: str = "NOT_CHECKED"
    latitude: float | None = None
    longitude: float | None = None
    distance_km: float | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "distance_km": None if self.distance_km is None else round(float(self.distance_km), 2),
            "source": self.source,
        }


def haversine_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return float(2.0 * radius_km * math.asin(min(1.0, math.sqrt(a))))


def _valid_coordinates(latitude: float, longitude: float) -> bool:
    return -90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0


def _parse_rational(data: bytes, offset: int, byte_order: str) -> float | None:
    if offset < 0 or offset + 8 > len(data):
        return None
    num, den = struct.unpack_from(byte_order + "II", data, offset)
    if den == 0:
        return None
    return float(num) / float(den)


def _read_ifd(
    data: bytes,
    tiff_start: int,
    ifd_offset: int,
    byte_order: str,
) -> dict[int, tuple[int, int, int]]:
    entries: dict[int, tuple[int, int, int]] = {}
    if ifd_offset < 0:
        return entries
    pos = tiff_start + ifd_offset
    if pos + 2 > len(data):
        return entries
    count = struct.unpack_from(byte_order + "H", data, pos)[0]
    for i in range(count):
        entry_pos = pos + 2 + i * 12
        if entry_pos + 12 > len(data):
            break
        tag, typ, num = struct.unpack_from(byte_order + "HHI", data, entry_pos)
        value_offset = entry_pos + 8
        entries[int(tag)] = (int(typ), int(num), int(value_offset))
    return entries


def _value_bytes_pos(
    data: bytes,
    tiff_start: int,
    entry: tuple[int, int, int],
    byte_order: str,
) -> int:
    typ, num, value_offset = entry
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
    total = type_sizes.get(typ, 1) * num
    if total <= 4:
        return value_offset
    if value_offset + 4 > len(data):
        return -1
    rel = struct.unpack_from(byte_order + "I", data, value_offset)[0]
    return tiff_start + int(rel)


def _entry_uint(
    data: bytes,
    pos: int,
    typ: int,
    byte_order: str,
) -> int | None:
    if pos < 0 or pos + 4 > len(data):
        return None
    if typ == 3:
        return int(struct.unpack_from(byte_order + "H", data, pos)[0])
    return int(struct.unpack_from(byte_order + "I", data, pos)[0])


def _entry_ascii(
    data: bytes,
    pos: int,
    typ: int,
    num: int,
) -> str:
    if pos < 0 or num <= 0:
        return ""
    raw = data[pos : pos + num]
    return raw.split(b"\x00")[0].decode("ascii", errors="ignore").strip()


def _dms_to_decimal(
    data: bytes,
    tiff_start: int,
    entry: tuple[int, int, int],
    byte_order: str,
) -> float | None:
    typ, num, _value_offset = entry
    if num < 3:
        return None
    pos = _value_bytes_pos(data, tiff_start, entry, byte_order)
    parts: list[float] = []
    for i in range(3):
        value = _parse_rational(data, pos + i * 8, byte_order)
        if value is None:
            return None
        parts.append(value)
    return parts[0] + parts[1] / 60.0 + parts[2] / 3600.0


def extract_gps_from_jpeg(data: bytes) -> tuple[float, float] | None:
    if data is None or len(data) < 4 or data[:2] != b"\xff\xd8":
        return None
    pos = 2
    tiff_start = -1
    while pos + 4 <= len(data):
        if data[pos] != 0xFF:
            break
        marker = data[pos + 1]
        if marker in (0xD9, 0xDA):
            break
        seg_len = struct.unpack_from(">H", data, pos + 2)[0]
        if seg_len < 2 or pos + 2 + seg_len > len(data) + 2:
            break
        if marker == 0xE1:
            payload_start = pos + 4
            if data[payload_start : payload_start + 6] == b"Exif\x00\x00":
                tiff_start = payload_start + 6
                break
        pos += 2 + seg_len
    if tiff_start < 0 or tiff_start + 8 > len(data):
        return None
    byte_order_mark = data[tiff_start : tiff_start + 2]
    if byte_order_mark == b"II":
        byte_order = "<"
    elif byte_order_mark == b"MM":
        byte_order = ">"
    else:
        return None
    try:
        ifd0_offset = struct.unpack_from(byte_order + "I", data, tiff_start + 4)[0]
    except Exception:
        return None
    ifd0 = _read_ifd(data, tiff_start, int(ifd0_offset), byte_order)
    gps_pointer = ifd0.get(0x8825)
    if gps_pointer is None:
        return None
    gps_pos = _value_bytes_pos(data, tiff_start, gps_pointer, byte_order)
    gps_rel = _entry_uint(data, gps_pos, gps_pointer[0], byte_order)
    if gps_rel is None:
        return None
    gps_ifd = _read_ifd(data, tiff_start, int(gps_rel), byte_order)
    lat_entry = gps_ifd.get(2)
    lat_ref_entry = gps_ifd.get(1)
    lon_entry = gps_ifd.get(4)
    lon_ref_entry = gps_ifd.get(3)
    if lat_entry is None or lon_entry is None:
        return None
    latitude = _dms_to_decimal(data, tiff_start, lat_entry, byte_order)
    longitude = _dms_to_decimal(data, tiff_start, lon_entry, byte_order)
    if latitude is None or longitude is None:
        return None
    if lat_ref_entry is not None:
        ref_pos = _value_bytes_pos(data, tiff_start, lat_ref_entry, byte_order)
        if _entry_ascii(data, ref_pos, lat_ref_entry[0], lat_ref_entry[1]).upper().startswith("S"):
            latitude = -latitude
    if lon_ref_entry is not None:
        ref_pos = _value_bytes_pos(data, tiff_start, lon_ref_entry, byte_order)
        if _entry_ascii(data, ref_pos, lon_ref_entry[0], lon_ref_entry[1]).upper().startswith("W"):
            longitude = -longitude
    if not _valid_coordinates(latitude, longitude):
        return None
    return (float(latitude), float(longitude))


def check_geo_tag(
    gps: tuple[float, float] | list[float] | None,
    expected: tuple[float, float] | list[float] | None,
    config: GeoConfig | None = None,
    source: str | None = None,
) -> GeoTagResult:
    cfg = config if config is not None else GeoConfig()
    if expected is None:
        if gps is None:
            return GeoTagResult(status="NOT_CHECKED", source=source)
        lat, lon = float(gps[0]), float(gps[1])
        if not _valid_coordinates(lat, lon):
            return GeoTagResult(status="INVALID_GEO_TAG", source=source)
        return GeoTagResult(
            status="OK",
            latitude=lat,
            longitude=lon,
            source=source,
        )
    if gps is None:
        return GeoTagResult(status="NO_GEO_TAG", source=source)
    lat, lon = float(gps[0]), float(gps[1])
    exp_lat, exp_lon = float(expected[0]), float(expected[1])
    if not _valid_coordinates(lat, lon) or not _valid_coordinates(exp_lat, exp_lon):
        return GeoTagResult(status="INVALID_GEO_TAG", source=source)
    distance = haversine_km(lat, lon, exp_lat, exp_lon)
    within = distance <= cfg.max_distance_km
    return GeoTagResult(
        status="OK" if within else "OUT_OF_AREA",
        latitude=lat,
        longitude=lon,
        distance_km=float(distance),
        source=source,
    )


class GeoTagChecker:
    def __init__(
        self,
        config: GeoConfig | None = None,
        expected_location: tuple[float, float] | None = None,
    ) -> None:
        self._config = config if config is not None else GeoConfig()
        self._expected = expected_location

    @property
    def config(self) -> GeoConfig:
        return self._config

    def check_bytes(
        self,
        data: bytes | None,
        expected: tuple[float, float] | None = None,
    ) -> GeoTagResult:
        exp = expected if expected is not None else self._expected
        if exp is None:
            return GeoTagResult(status="NOT_CHECKED")
        if data is None:
            return GeoTagResult(status="NO_GEO_TAG")
        gps = extract_gps_from_jpeg(bytes(data))
        return check_geo_tag(gps, exp, self._config, source="EXIF")

    def check_coordinates(
        self,
        gps: tuple[float, float] | None,
        expected: tuple[float, float] | None = None,
        source: str = "PROVIDED",
    ) -> GeoTagResult:
        exp = expected if expected is not None else self._expected
        return check_geo_tag(gps, exp, self._config, source=source)
