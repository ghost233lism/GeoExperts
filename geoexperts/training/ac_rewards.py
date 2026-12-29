"""ms-swift rewards for AC partition classification."""

from __future__ import annotations

import json

from swift.rewards import ORM, orms

from geoexperts.iar import IAR_IDS
from geoexperts.training.common import strip_empty_think


def strict_label(text: str) -> str | None:
    label = strip_empty_think(text) if isinstance(text, str) else ""
    return label if label in IAR_IDS else None


def expected_label(solution: str) -> str | None:
    try:
        payload = json.loads(solution)
    except (TypeError, ValueError):
        return None
    label = str(payload.get("iar_id", "")).strip() if isinstance(payload, dict) else ""
    return label if label in IAR_IDS else None


class ACFormat(ORM):
    def __call__(self, completions, **kwargs):
        return [float(strict_label(text) is not None) for text in completions]


class ACExactMatch(ORM):
    def __call__(self, completions, solution, **kwargs):
        scores = []
        for text, truth in zip(completions, solution):
            expected = expected_label(truth)
            scores.append(float(expected is not None and strict_label(text) == expected))
        return scores


orms["ac_format"] = ACFormat
orms["ac_exact_match"] = ACExactMatch
