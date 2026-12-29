"""RG and SU response contracts. Training checks the same required fields."""

import json
import re
from collections import Counter
from itertools import groupby
from typing import Any

from geoexperts.distance import Coordinates, is_valid_lat_lon

SU_ADDRESS_MAX_LENGTH = 256


def _response_format(name: str, fields: dict) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": fields,
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }


RG_FORMAT = _response_format(
    "rg_coordinates",
    {
        "latitude": {"type": "number", "minimum": -90, "maximum": 90},
        "longitude": {"type": "number", "minimum": -180, "maximum": 180},
    },
)
SU_FORMAT = _response_format(
    "su_address",
    {
        "reasoning": {
            "type": "array",
            "minItems": 2,
            "maxItems": 5,
            "items": {"type": "string", "minLength": 1, "maxLength": 320},
        },
        "resolved_location": {
            "type": "string",
            "minLength": 1,
            "maxLength": SU_ADDRESS_MAX_LENGTH,
        },
    },
)


def coordinates(value: Any) -> Coordinates:
    if not isinstance(value, dict) or set(value) != {"latitude", "longitude"}:
        raise ValueError("response must contain exactly latitude and longitude")
    lat, lon = value["latitude"], value["longitude"]
    if type(lat) not in (int, float) or type(lon) not in (int, float):
        raise ValueError("latitude and longitude must be JSON numbers")
    if not is_valid_lat_lon(lat, lon):
        raise ValueError("coordinate is outside WGS84 latitude/longitude bounds")
    return float(lat), float(lon)


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def parse_rg(text: str) -> Coordinates:
    """Require exactly one coordinate object with unique keys."""
    return coordinates(json.loads(text, object_pairs_hook=_unique_keys))


def su_fields(value: Any, *, require_four_parts: bool = True) -> tuple[list[str], str]:
    """Validate the SU payload. GRPO checks the unmodified address by default."""
    if not isinstance(value, dict) or set(value) != {"reasoning", "resolved_location"}:
        raise ValueError("SU must return exactly reasoning and resolved_location")
    steps, address = value["reasoning"], value["resolved_location"]
    if (
        not isinstance(steps, list)
        or not 2 <= len(steps) <= 5
        or not all(isinstance(step, str) and step.strip() for step in steps)
    ):
        raise ValueError("SU must return 2 to 5 non-empty reasoning steps")
    if not isinstance(address, str):
        raise ValueError("SU must return a structured address")
    if require_four_parts:
        parts = address.split(",")
        if len(parts) < 4 or not all(part.strip() for part in parts):
            raise ValueError("SU must return a structured address")
    return steps, address


def clean_address(address: str) -> str:
    """Drop empty comma-delimited fields without rewriting place names."""
    address = re.sub(r"[,，]\s*(?=[,，])", "", address.strip())
    address = address.strip(",，").strip()
    if not address:
        raise ValueError("Expected at least one non-empty address component")
    return address


# A Plus Code can end in a Q followed by digits, e.g. V26G+Q93.
_PLUS_CODE = re.compile(
    r"\b(?:[23456789CFGHJMPQRVWX]{2}){1,4}\+[23456789CFGHJMPQRVWX]{2,7}\b",
    flags=re.IGNORECASE | re.ASCII,
)
_HIDDEN_METADATA = re.compile(
    r"\b(?:benchmark|entity\s*key|answer\s*key|frozen\s*(?:truth|coordinate|label)|"
    r"manifest|candidate\s*list|task\s*(?:id|type)|Q\d{2,})\b|\bosm:(?:node|way|relation):\d+\b",
    flags=re.IGNORECASE,
)

# Match a whole coordinate pair only. Addresses can contain numbers and Plus Codes.
_DECIMAL = r"[+\-−]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COORDINATE_PAIR = re.compile(
    rf"(?:lat(?:itude)?\s*[:=]?\s*)?{_DECIMAL}(?:\s*°)?(?:\s*[NS])?"
    r"(?:\s*[,，;；]\s*|\s+)"
    rf"(?:(?:lon(?:gitude)?|lng)\s*[:=]?\s*)?{_DECIMAL}(?:\s*°)?(?:\s*[EW])?",
    re.IGNORECASE,
)


def parse_su(text: str, *, require_four_parts: bool = False) -> str:
    """Reject leaked metadata and generation loops before forwarding the address to AC."""
    payload = json.loads(text, object_pairs_hook=_unique_keys)
    steps, address = su_fields(payload, require_four_parts=require_four_parts)
    if len(address) > SU_ADDRESS_MAX_LENGTH:
        raise ValueError(f"resolved_location exceeds {SU_ADDRESS_MAX_LENGTH} characters")
    steps = [" ".join(step.split()) for step in steps]
    address = clean_address(address)
    if any(len(step) > 320 for step in steps) or sum(map(len, steps)) > 800:
        raise ValueError("SU reasoning is too long")
    if len(set(step.casefold() for step in steps)) != len(steps):
        raise ValueError("SU returned duplicate reasoning steps")
    if any(_HIDDEN_METADATA.search(_PLUS_CODE.sub(" ", field)) for field in [*steps, address]):
        raise ValueError("SU response contains hidden metadata")
    if address.casefold().startswith(("latitude", "longitude")):
        raise ValueError("Invalid SU address")
    if _COORDINATE_PAIR.fullmatch(address.strip("()[]（） \t\r\n")):
        raise ValueError("Expected a location name or address, got a coordinate pair")
    parts = [" ".join(part.split()).casefold() for part in re.split(r"[,，]", address)]
    # Province, district and city may share a name, also used by a POI.
    if any(count >= 5 for count in Counter(parts).values()) or any(
        len(list(run)) >= 4 for _, run in groupby(parts)
    ):
        raise ValueError("resolved_location contains repeated address components")
    return address
