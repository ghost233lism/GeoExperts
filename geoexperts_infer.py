"""Predict WGS84 coordinates for one address or natural-language query."""

import argparse
import json

from geoexperts.cli import add_inference_options, build_predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--address", help="Visible address in local order (AC → RG)")
    source.add_argument("--text", help="Natural-language request (SU → AC → RG)")
    parser.add_argument(
        "--preserve-address",
        action="store_true",
        help="Keep empty fields in --address, matching Bench-C/A evaluation",
    )
    add_inference_options(parser)
    args = parser.parse_args()
    natural_language = args.text is not None
    if args.preserve_address and natural_language:
        parser.error("--preserve-address requires --address")
    query = args.text if natural_language else args.address
    if not query.strip() or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("Provide a non-empty query and positive token limit and timeout")
    result = build_predictor(args).predict(
        query, natural_language=natural_language, preserve_address=args.preserve_address
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
