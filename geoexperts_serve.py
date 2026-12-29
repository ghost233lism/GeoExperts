"""Serve the released GeoExperts adapters on local vLLM endpoints."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from geoexperts import AC_MODEL, SG_MODEL, SU_MODEL
from geoexperts.iar import IAR_IDS


def adapter_rank(path):
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(path / "adapter_model.safetensors")
    return max([config["r"], *(config.get("rank_pattern") or {}).values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("routing", "semantic"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--base-model", help="Semantic base, default is Qwen/Qwen3.5-4B")
    parser.add_argument("--router-adapter", type=Path, help="Override the released AC adapter")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--port", type=int)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    gpu_ids = args.gpus.split(",")
    if (
        args.tp < 1
        or len(set(gpu_ids)) != args.tp
        or len(gpu_ids) != args.tp
        or not all(x.isdecimal() for x in gpu_ids)
    ):
        parser.error("--gpus must list one distinct GPU ID per TP rank")
    models = args.models.resolve()
    if args.role == "routing":
        base = str(models / "GeoExperts-SG")
        if not (Path(base) / "config.json").is_file():
            raise FileNotFoundError(Path(base) / "config.json")
        modules = {AC_MODEL: args.router_adapter or models / "GeoExperts-AC"}
        modules.update({label: models / "GeoExperts-RG" / label for label in IAR_IDS})
        served_name, default_port = SG_MODEL, 8000
    else:
        base = args.base_model or "Qwen/Qwen3.5-4B"
        modules = {SU_MODEL: models / "GeoExperts-SU"}
        served_name, default_port = "SEMANTIC_BASE", 8001
    max_rank = max(adapter_rank(path) for path in modules.values())
    supported_ranks = (8, 16, 32, 64, 128, 256, 320, 512)
    rank = next((supported for supported in supported_ranks if supported >= max_rank), None)
    if rank is None:
        parser.error(f"Unsupported adapter rank {max_rank}")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        base,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port or default_port),
        "--tensor-parallel-size",
        str(args.tp),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--enable-lora",
        "--max-lora-rank",
        str(rank),
        "--max-loras",
        str(len(modules)),
        "--max-cpu-loras",
        str(len(modules)),
        "--lora-modules",
        *(f"{name}={path.resolve()}" for name, path in modules.items()),
    ]
    if args.dry_run:
        print(json.dumps(command))
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpus)
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
