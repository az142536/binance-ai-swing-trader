"""Helpers for selecting fully closed market candles."""

import re
import time
from typing import Dict, List, Optional


_INTERVAL_PATTERN = re.compile(r"^([1-9]\d*)([mhdw])$")
_UNIT_MILLISECONDS = {
    "m": 60_000,
    "h": 3_600_000,
    "d": 86_400_000,
    "w": 604_800_000,
}


def interval_milliseconds(interval: str) -> int:
    match = _INTERVAL_PATTERN.fullmatch(interval)
    if match is None:
        raise ValueError(f"Unsupported candle interval: {interval}")
    return int(match.group(1)) * _UNIT_MILLISECONDS[match.group(2)]


def select_closed_candles(
    candles: List[Dict[str, float]],
    interval: str,
    now_ms: Optional[int] = None,
) -> List[Dict[str, float]]:
    """Exclude the latest candle if its interval has not fully elapsed."""
    duration_ms = interval_milliseconds(interval)
    if not candles:
        return []

    try:
        last_open_ms = int(candles[-1]["timestamp"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Candles must have a numeric open timestamp in milliseconds") from exc

    current_time_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    if last_open_ms + duration_ms > current_time_ms:
        return candles[:-1]
    return candles
