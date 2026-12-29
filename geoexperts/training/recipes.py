"""The seven published GeoMosaic recipes and their ms-swift arguments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from geoexperts.prompts import AC_PROMPT, SU_PROMPT


@dataclass(frozen=True)
class GRPO:
    completion: int
    save_steps: int
    rollout_memory: float
    rewards: tuple[tuple[str, str], ...]
    beta: str = "0.05"


@dataclass(frozen=True)
class Recipe:
    batch: int
    micro_batch: int
    learning_rate: str
    max_length: int
    seed: int
    epochs: int = 1
    rank: int = 0
    alpha: int = 0
    steps: int = -1
    grpo: GRPO | None = None


RECIPES = {
    "sg-sft": Recipe(1024, 128, "1e-4", 512, seed=42),
    "rg-sft": Recipe(128, 32, "5e-5", 512, seed=42, epochs=4, rank=64, alpha=192),
    "ac-sft": Recipe(256, 64, "1e-5", 1024, seed=20260820, rank=128, alpha=256),
    "su-sft": Recipe(128, 16, "1e-4", 1024, seed=20260824, rank=64, alpha=128),
    "rg-grpo": Recipe(
        64,
        2,
        "1e-5",
        512,
        seed=42,
        rank=64,
        alpha=192,
        grpo=GRPO(64, 100, 0.65, (("rg_format", "0.2"), ("rg_distance", "1.0")), beta="0.02"),
    ),
    "ac-grpo": Recipe(
        96,
        4,
        "5e-6",
        1024,
        seed=20260924,
        rank=128,
        alpha=256,
        grpo=GRPO(16, 250, 0.45, (("ac_format", "0.1"), ("ac_exact_match", "1.0"))),
    ),
    "su-grpo": Recipe(
        112,
        2,
        "2e-6",
        1024,
        seed=20260922,
        rank=64,
        alpha=128,
        steps=2143,
        grpo=GRPO(
            192,
            500,
            0.50,
            (
                ("su_format", "0.05"),
                ("su_output_type", "0.05"),
                ("su_distance", "0.90"),
            ),
        ),
    ),
}


def _grpo_options(args, recipe: Recipe, grpo: GRPO) -> dict:
    component = args.recipe.split("-")[0]
    plugin = Path(__file__).resolve().with_name(f"{component}_rewards.py")
    rewards, weights = zip(*grpo.rewards)
    adapter = args.adapter.resolve()
    options = {
        "rlhf_type": "grpo",
        "adapters": adapter,
        "ref_adapters": adapter,
        "external_plugins": plugin,
        "reward_funcs": rewards,
        "reward_weights": weights,
        "temperature": "0.9" if component == "su" else "1.0",
        "beta": grpo.beta,
        "epsilon": "0.2",
        "epsilon_high": "0.28",
        "scale_rewards": "none",
        "num_iterations": 1,
        "max_completion_length": grpo.completion,
        "generation_batch_size": recipe.batch,
        "num_generations": 8,
        "use_vllm": "true",
        "vllm_mode": "colocate",
        "vllm_tensor_parallel_size": 1,
        "vllm_gpu_memory_utilization": (
            grpo.rollout_memory if args.rollout_memory is None else args.rollout_memory
        ),
        "vllm_max_lora_rank": 128,
    }
    if component in {"ac", "su"}:
        options.update(top_p="0.9", top_k=50, repetition_penalty="1.0")
    return options


def build_command(args, micro: int, gpu_count: int) -> list[str]:
    recipe = RECIPES[args.recipe]
    save_steps = args.save_steps
    if recipe.grpo and save_steps is None:
        save_steps = recipe.grpo.save_steps
    options = {
        "model": args.model,
        "use_hf": "true",
        "check_model": "false",
        "template": "qwen3_5",
        "enable_thinking": "false",
        "torch_dtype": "bfloat16",
        "attn_impl": "flash_attention_2",
        "tuner_type": "lora" if recipe.rank else "full",
        "freeze_vit": "true",
        "freeze_aligner": "true",
        "dataset": args.dataset.resolve(),
        "split_dataset_ratio": 0,
        "max_length": recipe.max_length,
        "truncation_strategy": "delete",
        "dataset_num_proc": 2,
        "dataloader_num_workers": 4,
        "output_dir": args.output.resolve(),
        "report_to": "none",
        "logging_steps": 10,
        "per_device_train_batch_size": micro,
        "gradient_accumulation_steps": recipe.batch // (micro * gpu_count),
        "num_train_epochs": recipe.epochs,
        "max_steps": recipe.steps if args.max_steps is None else args.max_steps,
        "learning_rate": recipe.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": "0.05",
        "max_grad_norm": "1.0",
        "gradient_checkpointing": "true",
        "gradient_checkpointing_kwargs": '{"use_reentrant":false}',
        "deepspeed": "zero2",
        "save_strategy": "steps" if save_steps else "epoch",
        "save_total_limit": 8,
        "seed": recipe.seed,
        "data_seed": 20260801 if args.recipe == "sg-sft" else recipe.seed,
    }
    if save_steps:
        options["save_steps"] = save_steps
    if recipe.rank:
        options.update(
            lora_rank=recipe.rank,
            lora_alpha=recipe.alpha,
            lora_dropout="0.05",
            target_modules="all-linear",
        )
    if args.recipe.startswith("su-"):
        options["system"] = SU_PROMPT.strip()
    elif args.recipe == "ac-grpo":
        options["system"] = AC_PROMPT
    if recipe.grpo:
        options.update(_grpo_options(args, recipe, recipe.grpo))
    else:
        options.update(padding_free="true", group_by_length="true", weight_decay="0.01")

    command = ["swift", "rlhf" if recipe.grpo else "sft"]
    for name, value in options.items():
        command.append(f"--{name}")
        command.extend(value if isinstance(value, tuple) else [str(value)])
    return command
