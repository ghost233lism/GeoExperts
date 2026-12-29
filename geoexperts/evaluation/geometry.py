"""Spherical containment for compact-area targets with great-circle edges."""

import math
from itertools import islice

Vector = tuple[float, float, float]


def _vector(position) -> Vector:
    lon, lat = map(math.radians, position[:2])
    return math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _angle(a: Vector, b: Vector) -> float:
    normal = _cross(a, b)
    return math.atan2(math.sqrt(_dot(normal, normal)), max(-1.0, min(1.0, _dot(a, b))))


def _inside_ring(point: Vector, ring: list) -> bool:
    """Use signed spherical winding to distinguish the ring from its antipodal image."""
    if len(ring) < 4 or ring[0] != ring[-1]:
        raise ValueError("Polygon rings must be closed and contain at least four positions")
    normals = [0.0] * 3
    vertices = [0.0] * 3
    winding = 0.0
    boundary = False
    b = _vector(ring[0])
    for position in islice(ring, 1, None):
        a, b = b, _vector(position)
        length = _angle(a, b)
        if length <= 1e-15:
            continue
        if abs(math.pi - length) <= 1e-12:
            raise ValueError("Antipodal segment is ambiguous")
        normal = _cross(a, b)
        for i in range(3):
            normals[i] += normal[i]
            vertices[i] += a[i]
        if abs(_angle(a, point) + _angle(point, b) - length) <= 1e-13:
            boundary = True
        numerator = _dot(point, normal)
        denominator = _dot(a, b) - _dot(point, a) * _dot(point, b)
        winding += math.atan2(numerator, denominator)
    orientation = _dot(tuple(normals), tuple(vertices))
    if abs(orientation) <= 1e-18:
        raise ValueError("Polygon ring has ambiguous spherical orientation")
    return boundary or winding * orientation > math.pi * abs(orientation)


def point_in_spherical_geometry(longitude: float, latitude: float, geometry: dict) -> bool:
    """GeoJSON is longitude-first. Include exterior boundaries and exclude holes."""
    point = _vector((longitude, latitude))
    kind = geometry.get("type")
    coords = geometry.get("coordinates")
    if kind not in ("Polygon", "MultiPolygon") or not isinstance(coords, list) or not coords:
        raise ValueError("Expected a non-empty Polygon or MultiPolygon")
    polygons = [coords] if kind == "Polygon" else coords
    for polygon in polygons:
        if not polygon:
            raise ValueError("Polygon must include an exterior ring")
        if _inside_ring(point, polygon[0]) and not any(
            _inside_ring(point, hole) for hole in polygon[1:]
        ):
            return True
    return False
