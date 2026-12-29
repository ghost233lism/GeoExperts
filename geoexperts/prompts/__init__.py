"""Model-facing prompts shared by the training and inference paths."""

from pathlib import Path

from geoexperts.iar import PARTITIONS

_DIR = Path(__file__).parent
AC_PROMPT = (
    (_DIR / "ac.txt")
    .read_text(encoding="utf-8")
    .strip()
    .format(
        partition_map="\n".join(
            f"{label}: {', '.join(countries.values())}" for label, countries in PARTITIONS.items()
        )
    )
)
RG_PROMPT = (_DIR / "rg.txt").read_text(encoding="utf-8").strip()
SU_PROMPT = (_DIR / "su.txt").read_text(encoding="utf-8")


def rg_query(address: str) -> str:
    return (
        f"Geographic input:\n{address.strip()}\n\n"
        "Resolve the input using the procedure above and return exactly the required "
        "latitude/longitude JSON object."
    )
