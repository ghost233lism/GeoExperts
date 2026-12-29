"""Run or score GeoMosaic-Bench-C/A/N in the public Hugging Face format."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from geoexperts.cli import add_inference_options, build_predictor
from geoexperts.evaluation.benchmark import TASKS, TEXT_TASKS, read_index, visible_query
from geoexperts.evaluation.metrics import score


def predict_rows(rows, args):
    predictor = build_predictor(args)

    def predict(row):
        is_text = row["task"] in TEXT_TASKS
        result = predictor.predict(
            visible_query(row),
            natural_language=is_text,
            preserve_address=not is_text,  # C/A fields are already serialized, including test noise.
            continue_on_error=args.continue_on_error,
        )
        return {"id": row["id"], **result}

    predictions = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.output.open("x", encoding="utf-8") as handle,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for prediction in pool.map(predict, rows):
            handle.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            predictions[prediction["id"]] = prediction
            if len(predictions) % 100 == 0:
                handle.flush()
                print(f"{len(predictions)}/{len(rows)}", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write predictions as JSONL")
    mode.add_argument(
        "--predictions", type=Path, help="Score existing predictions without inference"
    )
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--continue-on-error", action="store_true")
    add_inference_options(parser)
    args = parser.parse_args()
    if args.workers < 1 or args.limit < 0 or args.max_tokens < 1 or args.timeout <= 0:
        parser.error("Invalid worker count, sample limit, token limit or timeout")
    if args.summary.exists() or args.summary in (args.output, args.predictions):
        parser.error("Choose a new summary path")
    rows = list(read_index(args.benchmark).values())
    if args.limit:
        rows = rows[: args.limit]
    if not rows or any(row.get("task") not in TASKS for row in rows):
        parser.error("Expected a non-empty public GeoMosaic-Bench-C/A/N file")
    predictions = read_index(args.predictions) if args.predictions else predict_rows(rows, args)
    summary = score(rows, predictions)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
