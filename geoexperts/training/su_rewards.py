"""ms-swift rewards for SU using frozen AC and RG adapters."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache

from swift.rewards import ORM, orms

from geoexperts import AC_MODEL
from geoexperts.client import ChatClient, RegionalGeocoder
from geoexperts.distance import Coordinates, is_valid_lat_lon
from geoexperts.outputs import parse_rg, su_fields
from geoexperts.training.common import distance_reward, strip_empty_think


_COORDINATE_TERMS = frozenset(
    "gps coordinate coordinates lat latitude lon long lng longitude n s e w north south east west"
    " 坐标 纬度 经度 北纬 南纬 东经 西经".split()
)


def has_location_text(text: str) -> bool:
    """Read only the location field, independently of the SU format reward."""
    try:
        value = json.loads(strip_empty_think(text))
    except (TypeError, ValueError):
        return False
    location = value.get("resolved_location") if isinstance(value, dict) else None
    if not isinstance(location, str):
        return False
    words = re.findall(r"[^\W\d_]+", location.casefold())
    return any(word not in _COORDINATE_TERMS for word in words)


def structured_address(text: str) -> str | None:
    try:
        _, address = su_fields(json.loads(strip_empty_think(text)))
        return address
    except (TypeError, ValueError):
        return None


def parse_solution(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(value, dict) and value.get("task_type") in ("N1", "N2"):
        return value
    return None


@cache
def _frozen_geocoder() -> RegionalGeocoder:
    url = os.environ.get("GEOEXPERTS_REWARD_URL", "").strip()
    if not url:
        raise RuntimeError("SU GRPO requires --reward-url for the frozen AC and RG service")
    client = ChatClient(
        url,
        api_key=os.environ.get(
            "GEOEXPERTS_REWARD_API_KEY", os.environ.get("GEOEXPERTS_API_KEY", "EMPTY")
        ),
        timeout=float(os.environ.get("GEOEXPERTS_REWARD_TIMEOUT", "120")),
        seed=int(os.environ.get("GEOEXPERTS_REWARD_SEED", "20260922")),
        disable_thinking=True,
    )
    return RegionalGeocoder(
        client,
        rg_max_tokens=int(os.environ.get("GEOEXPERTS_REWARD_RG_MAX_TOKENS", "128")),
        ac_max_tokens=int(os.environ.get("GEOEXPERTS_REWARD_AC_MAX_TOKENS", "8")),
        ac_model=os.environ.get("GEOEXPERTS_REWARD_AC_MODEL", AC_MODEL),
    )


@lru_cache(maxsize=4096)
def _geocode(address: str) -> Coordinates | None:
    """Cache deterministic geocoding across repeated GRPO generations."""
    _, raw = _frozen_geocoder().geocode(address)
    try:
        return parse_rg(raw)
    except ValueError:
        return None


def _score(text: str, solution: str) -> float:
    address = structured_address(text)
    truth = parse_solution(solution)
    if not address or not truth:
        return 0.0
    try:
        target = float(truth["latitude"]), float(truth["longitude"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0.0
    if not is_valid_lat_lon(*target):
        return 0.0
    try:
        prediction = _geocode(address)
    except (RuntimeError, OSError, ValueError):
        if os.environ.get("GEOEXPERTS_REWARD_FAIL_FAST", "1") == "1":
            raise
        return 0.0
    return distance_reward(prediction, target)


class SUFormat(ORM):
    def __call__(self, completions, **kwargs):
        return [float(structured_address(text) is not None) for text in completions]


class SUOutputType(ORM):
    def __call__(self, completions, solution, **kwargs):
        return [
            float(has_location_text(text) and parse_solution(truth) is not None)
            for text, truth in zip(completions, solution)
        ]


class SUDistance(ORM):
    def __call__(self, completions, solution, **kwargs):
        workers = min(len(completions), int(os.environ.get("GEOEXPERTS_REWARD_CONCURRENCY", "16")))
        if workers <= 1:
            return [_score(text, truth) for text, truth in zip(completions, solution)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_score, completions, solution))


orms["su_format"] = SUFormat
orms["su_output_type"] = SUOutputType
orms["su_distance"] = SUDistance
