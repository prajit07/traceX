from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Protocol

_MOBILE_RE = re.compile(r"^[6-9]\d{9}$")


def normalize_mobile_number(value: str | int | None) -> str | None:
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if _MOBILE_RE.match(digits):
        return digits
    return None


def mask_mobile_number(normalized: str | None) -> str | None:
    if normalized is None:
        return None
    return "******" + normalized[-4:]


@dataclass(frozen=True)
class RevocationInfo:
    mobile_number: str
    reason: str | None = None
    source: str = "MNRL"


class MobileRevocationProvider(Protocol):
    def check(self, mobile_number: str) -> RevocationInfo | None:
        ...


@dataclass(frozen=True)
class MNRLResult:
    status: str = "NOT_CHECKED"
    mobile_number_masked: str | None = None
    is_revoked: bool = False
    reason: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "mobile_number_masked": self.mobile_number_masked,
            "is_revoked": bool(self.is_revoked),
            "reason": self.reason,
            "source": self.source,
        }


class LocalMNRLListProvider:
    def __init__(self, revoked_numbers: object = ()) -> None:
        self._revoked: dict[str, str | None] = {}
        items: object = revoked_numbers
        if isinstance(items, dict):
            for key, value in items.items():
                normalized = normalize_mobile_number(str(key))
                if normalized is not None:
                    self._revoked[normalized] = None if value is None else str(value)
        else:
            for item in items:
                normalized = normalize_mobile_number(str(item))
                if normalized is not None:
                    self._revoked[normalized] = None

    def check(self, mobile_number: str) -> RevocationInfo | None:
        normalized = normalize_mobile_number(mobile_number)
        if normalized is None or normalized not in self._revoked:
            return None
        return RevocationInfo(
            mobile_number=normalized,
            reason=self._revoked.get(normalized),
            source="MNRL_LOCAL_LIST",
        )

    def __len__(self) -> int:
        return len(self._revoked)


class MobileNumberRevocationChecker:
    def __init__(
        self,
        provider: MobileRevocationProvider | Callable[[str], RevocationInfo | None] | None = None,
        revoked_numbers: object = (),
    ) -> None:
        self._provider: object = provider
        self._local_provider = LocalMNRLListProvider(revoked_numbers)

    def check(self, mobile_number: str | int | None) -> MNRLResult:
        if mobile_number is None or str(mobile_number).strip() == "":
            return MNRLResult(status="NOT_CHECKED")
        normalized = normalize_mobile_number(mobile_number)
        if normalized is None:
            return MNRLResult(status="INVALID_NUMBER")
        masked = mask_mobile_number(normalized)
        info: RevocationInfo | None = None
        if self._provider is not None:
            try:
                if hasattr(self._provider, "check"):
                    info = self._provider.check(normalized)
                elif callable(self._provider):
                    info = self._provider(normalized)
            except Exception:
                return MNRLResult(
                    status="UNAVAILABLE",
                    mobile_number_masked=masked,
                )
        if info is None and len(self._local_provider) > 0:
            info = self._local_provider.check(normalized)
        if info is None:
            if self._provider is None and len(self._local_provider) == 0:
                return MNRLResult(status="UNAVAILABLE", mobile_number_masked=masked)
            return MNRLResult(status="NOT_REVOKED", mobile_number_masked=masked)
        return MNRLResult(
            status="REVOKED",
            mobile_number_masked=masked,
            is_revoked=True,
            reason=info.reason,
            source=info.source,
        )
