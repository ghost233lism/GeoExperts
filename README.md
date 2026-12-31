<div align="center">

<h1>GeoExperts: Scaling Global Geocoding with Region-Aware LoRA Experts</h1>

[**Modi Jin**](https://ghost233lism.github.io/) · [**Chenyu Ge**](https://openreview.net/profile?id=~Chenyu_Ge1) · [**Boyuan Sun**](https://bbbbchan.github.io/) · [**Ming-Ming Cheng**](https://mmcheng.net/cmm/) · [**Qibin Hou**](https://houqb.github.io/)<sup>*</sup>

School of Computer Science, Nankai University · <sup>*</sup> Corresponding author

**ICLR 2027** · **English** | [简体中文](README_ZH.md)

<a href="https://arxiv.org/abs/2612.41775"><img src="assets/readme/arxiv.svg" alt="Paper (arXiv:2612.41775)"></a>
<a href="https://ghost233lism.github.io/GeoExperts-page/"><img src="assets/readme/page.svg" alt="Project page"></a>
<a href="https://huggingface.co/ghost233lism/GeoExperts"><img src="assets/readme/weights.svg" alt="GeoExperts models"></a>
<a href="https://huggingface.co/datasets/ghost233lism/GeoMosaic"><img src="assets/readme/data.svg" alt="GeoMosaic dataset and benchmarks"></a>
<a href="https://github.com/NK-JittorCV/nk-agent/tree/main/GeoExperts"><img src="assets/readme/jittor.svg" alt="GeoExperts for Jittor 2"></a>

</div>

**GeoExperts** converts addresses and natural-language descriptions into WGS84 latitude and longitude. It selects one of ten regional LoRA experts based on how an address is written. Once the models are loaded, geocoding requires no external map, gazetteer or search API.

[![How GeoExperts routes a query to one regional expert](assets/readme/method.png)](https://ghost233lism.github.io/GeoExperts-page/#method)


## How it works

**Address input.** The address classification adapter (AC) selects one Institutional Address Regime (IAR). The corresponding regional geocoding adapter (RG) predicts coordinates. AC and all ten RG adapters share the same geocoding backbone (SG). [`config/iar.json`](config/iar.json) defines the country and territory assignments for `IAR-01` through `IAR-10`.

**Natural-language input.** The semantic understanding adapter (SU) first resolves the clues into a structured address. For example, “Which embassy in South Korea is operated by Peru?” becomes an address in Seoul. AC and RG then locate the embassy. [Explore the six interactive cases](https://ghost233lism.github.io/GeoExperts-page/#files).

| Goal | Downloads | Services |
| --- | --- | --- |
| Geocode an address | GeoExperts | `routing` |
| Geocode natural language | GeoExperts + Qwen3.5-4B | `routing` + `semantic` |
| Run a benchmark | Corresponding models + benchmark JSONL | C/A use `routing`, N uses both |
| Score saved predictions | Benchmark JSONL + predictions | None |
| Train from scratch | Qwen3.5-4B + GeoMosaic training splits | Frozen `routing` for SU GRPO |

## Setup

Run the commands in Bash from the source directory containing `geoexperts_train.py`. For each new terminal, return to this directory and activate the environment. The inference client and offline scorer use only the Python 3.10+ standard library. If you already have predictions and a benchmark file, skip to [offline scoring](#offline-scoring).

### 1. Create an environment

The examples use [uv](https://docs.astral.sh/uv/getting-started/installation/) and Python 3.12. Install the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) for the downloads.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "huggingface-hub==1.28.0"
hf version
python geoexperts_infer.py --help
```

### 2. Serve models locally

Use a Linux host with NVIDIA GPUs and a compatible CUDA driver. Install [vLLM 0.19.1](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/) on the serving host. The [Linux wheels on PyPI](https://pypi.org/project/vllm/0.19.1/#files) require glibc 2.31 or newer. You can skip this step on machines that only send queries to existing endpoints.

```bash
nvidia-smi
getconf GNU_LIBC_VERSION
uv pip install "vllm==0.19.1" "transformers==5.12.1" --torch-backend=auto
python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.device_count())"
```

### 3. Add training dependencies

For training, complete step 2 first. The recipes use [ms-swift 4.4.2](https://pypi.org/project/ms-swift/4.4.2/), PyTorch 2.10.0, BF16, FlashAttention 2 and DeepSpeed ZeRO-2. [`training-environment.txt`](training-environment.txt) records the reference versions. When building CUDA extensions from source, use a CUDA toolkit compatible with the installed PyTorch build and make `nvcc` available.

```bash
uv pip install setuptools wheel packaging ninja psutil
uv pip install -r training-environment.txt --torch-backend=auto \
  --no-build-isolation-package flash-attn \
  --no-build-isolation-package causal-conv1d
uv pip check
python -c "import torch, swift, flash_attn, causal_conv1d, deepspeed; print(torch.cuda.is_bf16_supported())"
```

## Downloads

Download just the artifacts needed for your task. Append `--dry-run` to any `hf download` command to inspect the file list and size first. Keep the subdirectories intact.

**Models.** [GeoExperts](https://huggingface.co/ghost233lism/GeoExperts) contains the SG backbone and the AC, RG and SU adapters (about 13.75 GB). The SU adapter needs a separate [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) base (about 9.34 GB), also used to initialize SG and SU training.

```bash
hf download ghost233lism/GeoExperts --local-dir artifacts/GeoExperts
hf download Qwen/Qwen3.5-4B --local-dir artifacts/Qwen3.5-4B
```

**Evaluation.** The three [GeoMosaic-Bench](https://huggingface.co/datasets/ghost233lism/GeoMosaic/tree/main/benchmark) files total about 38 MB. For a single split, replace `*` with `GeoMosaic-Bench-C`, `GeoMosaic-Bench-A` or `GeoMosaic-Bench-N`.

```bash
hf download ghost233lism/GeoMosaic --repo-type dataset \
  --include 'benchmark/*/formal_test.jsonl' --local-dir artifacts/GeoMosaic
```

**Training.** [GeoMosaic](https://huggingface.co/datasets/ghost233lism/GeoMosaic/tree/main/dataset) contains 1,240,000 training rows, including 960,000 for SFT and 280,000 for GRPO. The 25 JSONL files total about 1.46 GB. To download one recipe, use a narrower pattern such as `'dataset/GeoMosaic-SU-SFT/train.jsonl'`.

```bash
hf download ghost233lism/GeoMosaic --repo-type dataset \
  --include 'dataset/*/*.jsonl' --local-dir artifacts/GeoMosaic
```

```text
artifacts/
├── GeoExperts/
│   ├── GeoExperts-SG/                 # config.json, tokenizer, model shards
│   ├── GeoExperts-AC/
│   ├── GeoExperts-RG/
│   │   ├── IAR-01/
│   │   ├── ...
│   │   └── IAR-10/
│   └── GeoExperts-SU/
├── Qwen3.5-4B/
└── GeoMosaic/
    ├── benchmark/GeoMosaic-Bench-{C,A,N}/formal_test.jsonl
    ├── dataset/GeoMosaic-{SG,AC,SU}-SFT/train.jsonl
    ├── dataset/GeoMosaic-{AC,SU}-GRPO/train.jsonl
    └── dataset/GeoMosaic-RG-{SFT,GRPO}/IAR-xx.jsonl
```

The braces and `xx` above abbreviate the directory tree. Each adapter directory must contain `adapter_config.json` and `adapter_model.safetensors`. The routing server requires all ten regional adapters at startup, then selects one per query.

## Inference

### 1. Start the services

**Terminal 1 · Address routing and geocoding.** Start this service for every query. The example uses GPUs 0–3. For a single GPU with enough memory, use `--gpus 0 --tp 1`. The tensor parallel size must match the number of distinct GPU IDs.

```bash
python geoexperts_serve.py routing --models artifacts/GeoExperts \
  --gpus 0,1,2,3 --tp 4
```

**Terminal 2 · Semantic understanding.** Start this service for `--text` and Bench-N. Use a separate GPU. If you omit `--base-model`, vLLM resolves `Qwen/Qwen3.5-4B` from the Hub or its cache.

```bash
python geoexperts_serve.py semantic --models artifacts/GeoExperts \
  --base-model artifacts/Qwen3.5-4B --gpus 4
```

Both launchers bind to `127.0.0.1`. Add `--dry-run` to check local adapter files and inspect the vLLM command without starting the server. To reduce memory usage, try lowering `--max-num-seqs` from its default of 256.

### 2. Check readiness and send a query

In a client terminal, check the endpoints you started. Port 8000 should list `SHARED`, `ROUTER` and `IAR-01` through `IAR-10`. Port 8001 should list `SU`.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8001/v1/models
```

Use exactly one input flag per call. These two commands refer to the same embassy in Seoul.

```bash
python geoexperts_infer.py \
  --address 'South Korea, 중구, 서울특별시, 세종대로, 주한페루대사관'
```

```bash
python geoexperts_infer.py \
  --text 'Which embassy in South Korea is operated by Peru?'
```

By default, `--address` removes empty comma-separated fields. When replaying a serialized Bench-C or Bench-A query, add `--preserve-address` to keep the same punctuation and noise as the evaluator. In Python, use `predict(query, preserve_address=True)`.

For `--text` and Bench-N, SU must return a single JSON object with unique keys. The parser enforces the 256-character limit before removing empty address fields. It accepts short addresses and rejects bare coordinate pairs before routing, even with `--no-response-schema`.

The client prints one JSON object. Check `valid_coordinate` before using `latitude` and `longitude` (decimal degrees). `routed_iar` identifies the selected RG adapter. For `--text`, `resolved_location` shows the address SU passed to AC. `raw_response`, `parse_error` and `latency_seconds` help diagnose unexpected predictions.

RG must return a single JSON object containing exactly one numeric `latitude` and one numeric `longitude`. Extra text, duplicate keys and multiple objects invalidate the prediction, even with `--no-response-schema`.

Inference and evaluation share `--base-url` (default `http://127.0.0.1:8000/v1`), `--semantic-url` (default `http://127.0.0.1:8001/v1`) and `--semantic-model` (default `SU`). Set `GEOEXPERTS_API_KEY` for authenticated endpoints. For servers without JSON Schema support, use `--no-response-schema`.

The [Seoul case](https://ghost233lism.github.io/GeoExperts-page/#files) illustrates the output fields below. These values come from a recorded prediction. The short question above may yield a different result.

```json
{
  "resolved_location": "South Korea, 중구, 서울특별시, 세종대로, 주한페루대사관",
  "latitude": 37.562001,
  "longitude": 126.977611,
  "valid_coordinate": true
}
```

## Evaluation

### Benchmarks and reported results

[GeoMosaic-Bench](https://ghost233lism.github.io/GeoExperts-page/#results) contains 40,000 queries. The table shows the paper's GeoExperts results. Each A and N subtask contains 5,000 examples.

| Split | Input | Queries | Median error ↓ | Within 5 km ↑ |
| --- | --- | ---: | ---: | ---: |
| Bench-C | C · Complete addresses | 5,000 | 1.44 km | 70.50% |
| Bench-A | A1–A5 · Address variants | 25,000 | 2.19 km | 64.50% |
| Bench-N | N1–N2 · Natural-language queries | 10,000 | 806.25 km | 9.22% |

### Run a small evaluation

With `routing` running, start with the first ten complete addresses. Only the visible query goes to the model. The scorer reads coordinates and geometry from `target` separately.

```bash
python geoexperts_eval.py \
  --benchmark artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-C/formal_test.jsonl \
  --output results/smoke-C.jsonl --summary results/smoke-C.json --limit 10
python -m json.tool results/smoke-C.json
```

`--output` writes one prediction per line with the original `id`. `--summary` contains `overall` and one entry per task. Choose fresh paths for each run. The evaluator creates missing parent directories and refuses to overwrite existing files.

### Run all three benchmarks

Start both services and omit `--limit`. Use `--workers` to control concurrent queries. Each query still runs its stages in sequence. Add `--continue-on-error` to record service failures as invalid predictions and continue.

```bash
for split in C A N; do
  python geoexperts_eval.py \
    --benchmark "artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-$split/formal_test.jsonl" \
    --output "results/bench-$split.jsonl" \
    --summary "results/bench-$split.json" --workers 8 || break
done
```

### Offline scoring

Pass `--predictions` in place of `--output` to score an existing JSONL file without running either model service. This example reuses the ten predictions above.

```bash
python geoexperts_eval.py \
  --benchmark artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-C/formal_test.jsonl \
  --predictions results/smoke-C.jsonl --limit 10 \
  --summary results/smoke-C-rescored.json
```

For custom predictions, provide `id`, `latitude` and `longitude` on each line. Use numeric coordinates and match IDs exactly. Duplicate IDs or IDs outside the selected benchmark rows are rejected. If you used `--limit`, score the same prefix.

The optional `valid_coordinate` field must be a JSON boolean. When omitted, validity depends on the coordinates alone. When present, only `true` with valid coordinates counts as a valid prediction. Strings such as `"true"` and `"false"` count as invalid.

| Summary field | Interpretation |
| --- | --- |
| `valid_rate` | Fraction of queries with a valid coordinate pair. |
| `median_km` · `p90_km` | Median and 90th percentile of Haversine errors in km, including penalties for missing or invalid predictions. |
| `accuracy_by_km` | Fraction of all rows within 0.1, 1, 5, 25 and 100 km. |
| `compact_area_containment_rate` | Fraction of compact-area targets containing the prediction, using spherical polygons. |

For Med. and P90, each missing or invalid prediction receives the largest valid error in its group. The scorer computes this maximum separately for `overall` and each task. If a group has no valid predictions, both distance metrics are `null`.

Rates are fractions in `[0, 1]`. Missing or invalid predictions count as misses for threshold accuracy and containment. A metric with no eligible rows is `null`.

## Training

The seven [training recipes](geoexperts/training/recipes.py) cover supervised fine-tuning (SFT) and group relative policy optimization (GRPO). SG uses full fine-tuning of the language backbone. AC, RG and SU use LoRA. The GPU layouts below assume that you run the recipes one at a time. Stop any inference services occupying GPUs you plan to train on.

| Recipe | Initial weights | GPUs | Global batch | Micro-batch per GPU |
| --- | --- | ---: | ---: | ---: |
| `sg-sft` | Qwen3.5-4B | 8 | 1,024 | 128 |
| `ac-sft` | SG | 2 | 256 | 64 |
| `rg-sft` | SG | 2 | 128 | 32 |
| `su-sft` | Qwen3.5-4B | 8 | 128 | 16 |
| `ac-grpo` | SG + AC SFT | 4 | 96 | 4 |
| `rg-grpo` | SG + RG SFT, same IAR, epoch 3 | 4 | 64 | 2 |
| `su-grpo` | Qwen3.5-4B + SU SFT | 7 + 1 frozen | 112 | 2 |

GRPO keeps the LoRA rank and alpha of each SFT adapter. The released adapters use 64/192 for all ten RG experts, 64/128 for SU, and 128/256 for AC.

**Before running.** Add `--dry-run` to any training command to validate the arguments and print the Swift command. The dataset file must exist. GRPO also checks for `adapter_config.json`. Replace each `VERSION/checkpoint-STEP` below with the actual relative path saved by that run. Find candidates with `find runs -name adapter_config.json -o -name config.json`.

If you change GPU count, set `--micro-batch` so that `GPU count × micro-batch` divides the global batch evenly. The launcher adjusts gradient accumulation. Use `--max-steps` for a short run, `--save-steps` for checkpoint frequency and `--rollout-memory` to tune colocated vLLM memory during GRPO.

### 1. Train SG and SU independently

Both start from Qwen3.5-4B. Keep the full SG checkpoint with its tokenizer and the separate SU SFT adapter.

```bash
python geoexperts_train.py sg-sft --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SG-SFT/train.jsonl \
  --output runs/sg-sft --gpus 0,1,2,3,4,5,6,7

python geoexperts_train.py su-sft --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SU-SFT/train.jsonl \
  --output runs/su-sft --gpus 0,1,2,3,4,5,6,7
```

Create a separate model tree for your checkpoints. The symlinks below keep the released weights untouched. If you want to reuse the released SG, link `artifacts/GeoExperts/GeoExperts-SG` as the source instead.

```bash
mkdir -p artifacts/trained/GeoExperts-RG
ln -s "$(realpath runs/sg-sft/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-SG
```

### 2. Train the AC router

Run AC SFT, then update the checkpoint path before running AC GRPO. Retain the SFT adapter for **both** AC GRPO and the SU reward service. The final AC GRPO adapter is used for inference.

```bash
python geoexperts_train.py ac-sft --model artifacts/trained/GeoExperts-SG \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-AC-SFT/train.jsonl \
  --output runs/ac-sft --gpus 0,1

python geoexperts_train.py ac-grpo --model artifacts/trained/GeoExperts-SG \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-AC-GRPO/train.jsonl \
  --adapter runs/ac-sft/VERSION/checkpoint-STEP \
  --output runs/ac-grpo --gpus 0,1,2,3
```

### 3. Train one RG adapter per IAR

Repeat this block for `IAR-01` through `IAR-10`. Keep the dataset, SFT adapter and output directory on the same IAR. RG SFT runs for four epochs. Select the **third-epoch** SFT checkpoint for GRPO, then link the resulting GRPO adapter into the serving tree.

```bash
IAR=IAR-01

python geoexperts_train.py rg-sft --model artifacts/trained/GeoExperts-SG \
  --dataset "artifacts/GeoMosaic/dataset/GeoMosaic-RG-SFT/$IAR.jsonl" \
  --output "runs/rg-sft/$IAR" --gpus 0,1

python geoexperts_train.py rg-grpo --model artifacts/trained/GeoExperts-SG \
  --dataset "artifacts/GeoMosaic/dataset/GeoMosaic-RG-GRPO/$IAR.jsonl" \
  --adapter "runs/rg-sft/$IAR/VERSION/checkpoint-STEP" \
  --output "runs/rg-grpo/$IAR" --gpus 0,1,2,3

ln -s "$(realpath "runs/rg-grpo/$IAR/VERSION/checkpoint-STEP")" \
  "artifacts/trained/GeoExperts-RG/$IAR"
```

### 4. Train SU with frozen geocoding rewards

**Reward terminal · GPU 7.** Once all ten RG GRPO adapters are in place, serve them with the SG backbone and explicitly select the **AC SFT** adapter. The example reserves port 8002 for rewards.

```bash
python geoexperts_serve.py routing --models artifacts/trained \
  --router-adapter runs/ac-sft/VERSION/checkpoint-STEP \
  --gpus 7 --tp 1 --port 8002
```

**Training terminal · GPUs 0–6.** Wait for the service to list all experts, then start SU GRPO. Only SU updates. The frozen service converts the proposed address to coordinates. The reward weights are 0.05 for format, 0.05 for output type and 0.90 for end-to-end distance.

```bash
curl -fsS http://127.0.0.1:8002/v1/models

python geoexperts_train.py su-grpo --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SU-GRPO/train.jsonl \
  --adapter runs/su-sft/VERSION/checkpoint-STEP \
  --reward-url http://127.0.0.1:8002/v1 \
  --output runs/su-grpo --gpus 0,1,2,3,4,5,6
```

### 5. Evaluate your checkpoints

Stop the reward server after training. Link the final AC and SU adapters, then repeat [inference](#inference) with `--models artifacts/trained` on both services. Omit `--router-adapter` so that the server loads the final AC. Use new result paths for [evaluation](#evaluation).

```bash
ln -s "$(realpath runs/ac-grpo/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-AC
ln -s "$(realpath runs/su-grpo/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-SU
```

For reproducibility, record the model and dataset revisions, selected checkpoints, decoding arguments and environment. The released SU adapter may differ from an earlier paper checkpoint.

## Code

| Entry point | Implementation |
| --- | --- |
| [`geoexperts_train.py`](geoexperts_train.py) | [SFT and GRPO recipes](geoexperts/training/recipes.py) · [AC](geoexperts/training/ac_rewards.py), [RG](geoexperts/training/rg_rewards.py) and [SU](geoexperts/training/su_rewards.py) rewards |
| [`geoexperts_serve.py`](geoexperts_serve.py) | vLLM launch and adapter discovery · [IAR definitions](config/iar.json) |
| [`geoexperts_infer.py`](geoexperts_infer.py) | [Pipeline](geoexperts/inference.py) · [Model client](geoexperts/client.py) · [Prompts](geoexperts/prompts/) · [Output validation](geoexperts/outputs.py) |
| [`geoexperts_eval.py`](geoexperts_eval.py) | [Benchmark inputs](geoexperts/evaluation/benchmark.py) · [Metrics](geoexperts/evaluation/metrics.py) · [Spherical geometry](geoexperts/evaluation/geometry.py) |

## Citation

```bibtex
@inproceedings{jin2027geoexperts,
  title = {{GeoExperts}: Scaling Global Geocoding with Region-Aware {LoRA} Experts},
  author = {Modi Jin and Chenyu Ge and Boyuan Sun and Ming-Ming Cheng and Qibin Hou},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=IJiSFv0Tly},
}
```

## License and attribution

The GeoExperts code, [model weights](https://huggingface.co/ghost233lism/GeoExperts) and original contributions to [GeoMosaic](https://huggingface.co/datasets/ghost233lism/GeoMosaic) are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Third-party materials retain their original terms. GeoMosaic includes geographic data from [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright). See the [Qwen3.5-4B license](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE) for the base model.
