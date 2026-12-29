"""IAR membership shared by the AC prompt, AC rewards and RG serving."""

import json
import re
from pathlib import Path


def _load_partitions(path: Path) -> dict[str, dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {f"IAR-{i:02d}" for i in range(1, 11)}:
        raise ValueError("Expected IAR-01 through IAR-10")
    partitions = {}
    seen = set()
    for label in sorted(data):
        countries = data[label]["countries"]
        if not countries or seen.intersection(countries):
            raise ValueError(f"Empty or overlapping partition: {label}")
        seen.update(countries)
        partitions[label] = countries
    return partitions


PARTITIONS = _load_partitions(Path(__file__).resolve().parents[1] / "config" / "iar.json")
IAR_IDS = tuple(PARTITIONS)
_LABEL = re.compile(r"\b(?:" + "|".join(map(re.escape, IAR_IDS)) + r")\b")


def parse_iar(text: str) -> str:
    """Allow surrounding prose at inference only if the AC label is unambiguous."""
    matches = _LABEL.findall(text.upper())
    if len(matches) != 1:
        raise ValueError(f"Expected one unambiguous IAR label from AC: {text!r}")
    return matches[0]
