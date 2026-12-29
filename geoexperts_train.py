"""Launch GeoExperts SFT and GRPO recipes against released GeoMosaic JSONL."""

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from geoexperts.training.recipes import RECIPES, build_command

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--model", required=True, help="Base HF model ID or local model directory")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, help="Initial SFT LoRA for GRPO")
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--rollout-memory", type=float)
    parser.add_argument("--reward-url", help="Frozen AC + RG reward service, required for SU GRPO")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recipe = RECIPES[args.recipe]
    gpu_ids = args.gpus.split(",")
    if len(set(gpu_ids)) != len(gpu_ids) or not all(gpu.isdecimal() for gpu in gpu_ids):
        parser.error("--gpus must be a comma-separated list of distinct GPU IDs")
    micro = recipe.micro_batch if args.micro_batch is None else args.micro_batch
    if micro < 1 or recipe.batch % (micro * len(gpu_ids)):
        parser.error(f"GPU count multiplied by micro-batch must divide {recipe.batch}")
    if not args.dataset.is_file():
        parser.error(f"Dataset missing: {args.dataset}")
    if recipe.grpo and (not args.adapter or not (args.adapter / "adapter_config.json").is_file()):
        parser.error("GRPO requires --adapter pointing to the initial SFT checkpoint")
    if not recipe.grpo and args.adapter:
        parser.error("--adapter is for GRPO recipes")
    if args.recipe == "su-grpo" and not args.reward_url:
        parser.error("SU GRPO requires --reward-url")
    if args.recipe != "su-grpo" and args.reward_url:
        parser.error("--reward-url is only used by SU GRPO")
    if args.save_steps is not None and args.save_steps < 1:
        parser.error("--save-steps must be positive")

    command = build_command(args, micro, len(gpu_ids))
    if args.dry_run:
        print(shlex.join(command))
        return
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=args.gpus,
        NPROC_PER_NODE=str(len(gpu_ids)),
        MASTER_PORT=str(args.master_port),
        TOKENIZERS_PARALLELISM="false",
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    if args.reward_url:
        env["GEOEXPERTS_REWARD_URL"] = args.reward_url
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
