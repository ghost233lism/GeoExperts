"""GeoMosaic metrics. Missing and invalid predictions count as misses."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict

from geoexperts.distance import haversine_distance, is_valid_lat_lon
from geoexperts.evaluation.geometry import point_in_spherical_geometry

THRESHOLDS_KM = (0.1, 1, 5, 25, 100)


def _p90(distances: list[float]) -> float | None:
    if not distances:
        return None
    ordered = sorted(distances)
    position = (len(ordered) - 1) * 0.90
    lower, upper = math.floor(position), math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _summarize(records: list) -> dict:
    distances = [d for d, _ in records if d is not None]
    # Only distance percentiles use the group's worst valid error for missing predictions.
    percentile_errors = distances
    invalid_count = len(records) - len(distances)
    if invalid_count and distances:
        percentile_errors = distances + [max(distances)] * invalid_count

    areas = [inside for _, inside in records if inside is not None]
    return {
        "rows": len(records),
        "valid_rate": len(distances) / len(records),
        "median_km": statistics.median(percentile_errors) if percentile_errors else None,
        "p90_km": _p90(percentile_errors),
        "accuracy_by_km": {
            str(km): sum(d <= km for d in distances) / len(records) for km in THRESHOLDS_KM
        },
        "compact_area_containment_rate": sum(areas) / len(areas) if areas else None,
    }


def score(rows: list[dict], predictions: dict) -> dict:
    if set(predictions) - {row["id"] for row in rows}:
        raise ValueError("Predictions contain IDs outside the selected benchmark rows")
    groups = defaultdict(list)
    for row in rows:
        prediction = predictions.get(row["id"], {})
        target = row["target"]
        lat, lon = prediction.get("latitude"), prediction.get("longitude")
        valid = prediction.get("valid_coordinate", True) is True and is_valid_lat_lon(lat, lon)
        distance = containment = None
        if valid:
            distance = haversine_distance(lat, lon, target["latitude"], target["longitude"])
        if target["geometry_kind"] == "compact_area":
            containment = bool(valid and point_in_spherical_geometry(lon, lat, target["geometry"]))
        for group in ("overall", row["task"]):
            groups[group].append((distance, containment))
    return {group: _summarize(records) for group, records in groups.items()}
