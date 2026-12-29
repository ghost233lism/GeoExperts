"""Read public GeoMosaic rows and expose only visible fields to the predictor."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

TEXT_TASKS = {"N1", "N2"}
TASKS = {"C", "A1", "A2", "A3", "A4", "A5"} | TEXT_TASKS

# A5 may carry a redundant address or the six published mixed-form noise fields.
_NOISE_VALUES = {
    "delivery_note": {
        "Call upon arrival",
        "Complete routine intake",
        "Use standard intake protocol",
        "ZR-115",
    },
    "department": {"Computer Science", "Archive Desk QK-389", "Internal Records ZX-831", "ZX-831"},
    "floor": {"3", "Level NQ-204", "Level TZ-614", "NQ-204"},
    "phone": {"000-000-0000"},
    "recipient": {"Dr. Smith", "Case Contact QX-731", "Form Contact ZV-643", "NXQ-731"},
    "room": {"B-204", "Room XM-508", "Room JX-205", "XM-508"},
}


def read_index(path: Path) -> dict:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL") from exc
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"{path}:{line_no}: expected a JSON object with an id")
            if row["id"] in rows:
                raise ValueError(f"Duplicate ID: {row['id']}")
            rows[row["id"]] = row
    return rows


def _visible_components(query: dict) -> dict[str, tuple[str, str]]:
    """Index visible role/value pairs by slot, retaining the source order."""
    components = query.get("address_components")
    if not isinstance(components, list):
        raise ValueError("Expected a list of address components")
    visible = {}
    seen = set()
    area_index = 0
    for component in components:
        if not isinstance(component, dict):
            raise ValueError("Invalid address component")
        role = str(component.get("role") or "").strip()
        slot = component.get("slot_id")
        if slot is None:
            slot = f"{role}[{area_index}]" if role == "administrative_area" else role
        if role == "administrative_area":
            area_index += 1
        if not isinstance(slot, str) or not slot.strip() or slot.strip() in seen:
            raise ValueError(f"Invalid or duplicate address slot: {slot!r}")
        slot = slot.strip()
        seen.add(slot)
        if component.get("status") == "visible":
            value = str(component.get("value") or "").strip()
            if not role or not value:
                raise ValueError(f"Missing role or value in visible slot {slot}")
            visible[slot] = (role, value)
    if not visible:
        raise ValueError("No visible address components")
    return visible


def _address(visible: dict, order: list | None) -> str:
    slots = defaultdict(list)
    for slot, (role, _) in visible.items():
        slots[role].append(slot)
    ordered = {}
    for token in order if isinstance(order, list) else []:
        token = str(token)
        if token in visible:
            ordered[token] = visible[token]
        elif len(slots[token]) == 1:
            slot = slots[token][0]
            ordered[slot] = visible[slot]
        elif slots[token]:
            raise ValueError(
                f"Ambiguous role in local_address_order, specify a slot_id for {token}"
            )
    ordered.update(visible)
    return ", ".join(value for _, value in ordered.values())


def _a5_fields(fields: dict, address: str, visible: dict) -> str:
    if not isinstance(fields, dict) or not fields:
        raise ValueError("A5 requires auxiliary fields")
    if not all(isinstance(value, str) and value.strip() for value in fields.values()):
        raise ValueError("Invalid A5 auxiliary value")
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    if "formatted_address" in fields:
        expected = {"formatted_address": address}
        for role, value in visible.values():
            if role in ("country", "locality"):
                expected[f"{role}_repeat"] = value
        if fields != expected:
            raise ValueError("A5 redundant fields must exactly repeat visible values")
    elif fields.keys() != _NOISE_VALUES.keys() or any(
        value not in _NOISE_VALUES[key] for key, value in fields.items()
    ):
        raise ValueError("Unrecognized A5 noise fields")
    return json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def visible_query(row: dict) -> str:
    query = row["query"]
    if row["task"] in TEXT_TASKS:
        text = query.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty text in {row['id']}")
        return text.strip()

    visible = _visible_components(query)
    address = _address(visible, row.get("local_address_order"))
    fields = query.get("auxiliary_fields")
    if row["task"] == "A5":
        return f"Address: {address}\nAuxiliary fields: {_a5_fields(fields, address, visible)}"
    if fields is not None:
        raise ValueError("Only A5 may contain auxiliary fields")
    return address
