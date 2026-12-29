"""Standalone GeoExperts inference. Inputs are visible text only."""

import time
from dataclasses import dataclass

from geoexperts import SU_MODEL
from geoexperts.client import ChatClient, RegionalGeocoder
from geoexperts.outputs import SU_FORMAT, clean_address, parse_rg, parse_su
from geoexperts.prompts import SU_PROMPT


@dataclass(frozen=True)
class GeoExperts:
    regional: RegionalGeocoder
    semantic: ChatClient
    su_model: str = SU_MODEL

    def resolve(self, text: str, *, require_four_parts: bool = False) -> str:
        response = self.semantic.generate(
            self.su_model,
            SU_PROMPT,
            text,
            max_tokens=384,
            schema=SU_FORMAT,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            presence_penalty=1.5,
            repetition_penalty=1.0,
        )
        return parse_su(response, require_four_parts=require_four_parts)

    def predict(
        self,
        query: str,
        *,
        natural_language: bool = False,
        continue_on_error: bool = False,
        require_four_parts: bool = False,
        preserve_address: bool = False,
    ) -> dict:
        """Geocode an address directly, or resolve a natural-language request with SU first."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a non-empty query")
        started = time.perf_counter()
        result = {"latitude": None, "longitude": None, "valid_coordinate": False}
        try:
            if natural_language:
                query = self.resolve(query, require_four_parts=require_four_parts)
                result["resolved_location"] = query
            elif not preserve_address:
                query = clean_address(query)
            iar, raw = self.regional.geocode(query)
            result.update(routed_iar=iar, raw_response=raw)
            try:
                lat, lon = parse_rg(raw)
            except ValueError as exc:
                result.update(parse_mode="failed", parse_error=str(exc))
            else:
                result.update(
                    latitude=lat,
                    longitude=lon,
                    valid_coordinate=True,
                    parse_mode="strict_json",
                    parse_error=None,
                )
        except (RuntimeError, OSError, ValueError) as exc:
            if not continue_on_error:
                raise
            result["error"] = str(exc)
        result["latency_seconds"] = time.perf_counter() - started
        return result
