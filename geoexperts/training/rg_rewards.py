"""ms-swift rewards for RG coordinate prediction."""

from __future__ import annotations

from swift.rewards import ORM, orms

from geoexperts.distance import Coordinates
from geoexperts.outputs import coordinates, parse_rg
from geoexperts.training.common import distance_reward, strip_empty_think


def strict_coordinates(value: str | dict) -> Coordinates | None:
    """Training requires the entire completion to be one coordinate object."""
    try:
        if isinstance(value, str):
            if value.startswith("<think>"):
                value = strip_empty_think(value)
            return parse_rg(value)
        return coordinates(value)
    except (TypeError, ValueError):
        return None


class RGFormat(ORM):
    def __call__(self, completions, **kwargs):
        return [float(strict_coordinates(text) is not None) for text in completions]


class RGDistance(ORM):
    def __call__(self, completions, solution, **kwargs):
        return [
            distance_reward(strict_coordinates(text), strict_coordinates(truth))
            for text, truth in zip(completions, solution)
        ]


orms["rg_format"] = RGFormat
orms["rg_distance"] = RGDistance
