"""Shared inference options for the standalone and benchmark commands."""

from __future__ import annotations

import argparse
import os
from typing import TYPE_CHECKING

from geoexperts import SU_MODEL

if TYPE_CHECKING:
    from geoexperts.inference import GeoExperts


def add_inference_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("GeoExperts inference")
    group.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="SG with AC and RG")
    group.add_argument("--semantic-url", default="http://127.0.0.1:8001/v1", help="SU endpoint")
    group.add_argument("--semantic-model", default=SU_MODEL, help="Served SU adapter name")
    group.add_argument("--max-tokens", type=int, default=64, help="RG output token limit")
    group.add_argument("--seed", type=int, default=20260801)
    group.add_argument("--timeout", type=float, default=120.0)
    group.add_argument(
        "--no-response-schema",
        action="store_true",
        help="For endpoints without JSON Schema support",
    )


def build_predictor(args: argparse.Namespace) -> GeoExperts:
    # Offline scoring does not require a service, the prompts or the partition file.
    from geoexperts.client import ChatClient, RegionalGeocoder
    from geoexperts.inference import GeoExperts

    def client(url: str) -> ChatClient:
        return ChatClient(
            url,
            api_key=os.environ.get("GEOEXPERTS_API_KEY", "EMPTY"),
            timeout=args.timeout,
            seed=args.seed,
            use_schema=not args.no_response_schema,
        )

    return GeoExperts(
        RegionalGeocoder(client(args.base_url), rg_max_tokens=args.max_tokens),
        client(args.semantic_url),
        args.semantic_model,
    )
