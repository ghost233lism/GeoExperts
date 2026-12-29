"""WGS84 coordinate validation and the GeoMosaic great-circle metric."""

import math

EARTH_RADIUS_KM = 6371.0
Coordinates = tuple[float, float]


def is_valid_lat_lon(lat: float, lon: float) -> bool:
    return (
        type(lat) in (int, float)
        and type(lon) in (int, float)
        and -90 <= lat <= 90
        and -180 <= lon <= 180
    )


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in km. Clamp roundoff at antipodal points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return EARTH_RADIUS_KM * (2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a))))
