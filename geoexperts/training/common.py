"""Shared response handling and distance reward for GeoExperts GRPO."""

from __future__ import annotations

import math
import re

from geoexperts.distance import Coordinates, haversine_distance

_EMPTY_THINK = re.compile(r"\A\s*<think>\s*</think>\s*")


def strip_empty_think(text: str) -> str:
    return _EMPTY_THINK.sub("", text, count=1).strip()


def distance_reward(prediction: Coordinates | None, target: Coordinates | None) -> float:
    """Smooth reward at street, city, regional and global scales."""
    if prediction is None or target is None:
        return 0.0
    km = haversine_distance(*target, *prediction)
    global_signal = max(0.0, 1.0 - math.log1p(km) / math.log1p(20_020.0))
    return (
        0.15 * math.exp(-km)
        + 0.35 * math.exp(-km / 25.0)
        + 0.25 * math.exp(-km / 100.0)
        + 0.25 * global_signal
    )
