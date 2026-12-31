<div align="center">

<h1>GeoExperts: Scaling Global Geocoding with Region-Aware LoRA Experts</h1>

[**Modi Jin**](https://ghost233lism.github.io/) · [**Chenyu Ge**](https://openreview.net/profile?id=~Chenyu_Ge1) · [**Boyuan Sun**](https://bbbbchan.github.io/) · [**Ming-Ming Cheng**](https://mmcheng.net/cmm/) · [**Qibin Hou**](https://houqb.github.io/)<sup>*</sup>

南开大学计算机学院 · <sup>*</sup> 通讯作者

**ICLR 2027** · [English](README.md) | **简体中文**

<a href="https://arxiv.org/abs/2612.41775"><img src="assets/readme/arxiv.svg" alt="论文 (arXiv:2612.41775)"></a>
<a href="https://ghost233lism.github.io/GeoExperts-page/"><img src="assets/readme/page.svg" alt="项目主页"></a>
<a href="https://huggingface.co/ghost233lism/GeoExperts"><img src="assets/readme/weights.svg" alt="GeoExperts 模型"></a>
<a href="https://huggingface.co/datasets/ghost233lism/GeoMosaic"><img src="assets/readme/data.svg" alt="GeoMosaic 数据集与评测集"></a>
<a href="https://github.com/NK-JittorCV/nk-agent/blob/main/GeoExperts/README_ZH.md"><img src="assets/readme/jittor.svg" alt="GeoExperts 的 Jittor 2 实现"></a>

</div>

**GeoExperts** 将地址或自然语言描述转换为 WGS84 经纬度。模型根据地址所属的书写体系，从十个区域 LoRA 专家中选出一个进行定位。模型加载完成后，推理无需外部地图、地名库或搜索 API。

[![GeoExperts 如何为每条查询选择区域专家](assets/readme/method.png)](https://ghost233lism.github.io/GeoExperts-page/#method)

## 方法

**地址输入。** 地址分类专家（AC）先判断地址属于哪一类制度性地址体系（IAR），再由对应的区域地理编码专家（RG）预测坐标。AC 和十个 RG 共用地理编码基座（SG）。[`config/iar.json`](config/iar.json) 统一维护国家和地区到 `IAR-01` 至 `IAR-10` 的映射。

**自然语言输入。** 语义理解专家（SU）先把线索转换为结构化地址。例如，“韩国境内哪座使馆由秘鲁运营？”会被解析为首尔的一条地址，随后由 AC → RG 定位使馆。[查看六个交互案例](https://ghost233lism.github.io/GeoExperts-page/#files)。

| 使用场景     | 需要下载                       | 需要启动的服务                       |
| ------------ | ------------------------------ | ------------------------------------ |
| 地址定位     | GeoExperts                     | `routing`                          |
| 自然语言定位 | GeoExperts + Qwen3.5-4B        | `routing` + `semantic`           |
| 在线评测     | 对应模型和评测 JSONL           | C/A 只需 `routing`，N 需要两个服务 |
| 离线评分     | 评测 JSONL 和已有预测          | 无                                   |
| 从头训练     | Qwen3.5-4B 和 GeoMosaic 训练集 | SU GRPO 需要冻结的 `routing` 服务  |

## 环境配置

以下命令在 Bash 中执行，工作目录为包含 `geoexperts_train.py` 的源码根目录。每次打开新终端，都要回到这个目录并激活环境。推理客户端和离线评分只依赖 Python 3.10 及以上版本的标准库。如果已有预测和评测文件，可以直接跳到[离线评分](#离线评分)。

### 1. 创建环境

示例使用 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 Python 3.12。通过 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) 下载模型和数据。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "huggingface-hub==1.28.0"
hf version
python geoexperts_infer.py --help
```

### 2. 配置本地模型服务

在配有 NVIDIA GPU 和兼容 CUDA 驱动的 Linux 主机上安装 [vLLM 0.19.1](https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/)。[PyPI 提供的 Linux 预编译包](https://pypi.org/project/vllm/0.19.1/#files)要求 glibc 2.31 及以上版本。如果本机只向已有服务发送查询，可以跳过这一步。

```bash
nvidia-smi
getconf GNU_LIBC_VERSION
uv pip install "vllm==0.19.1" "transformers==5.12.1" --torch-backend=auto
python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.device_count())"
```

### 3. 安装训练依赖

训练前先完成第 2 步。训练使用 [ms-swift 4.4.2](https://pypi.org/project/ms-swift/4.4.2/)、PyTorch 2.10.0、BF16、FlashAttention 2 和 DeepSpeed ZeRO-2。参考版本见 [`training-environment.txt`](training-environment.txt)。如果需要从源码编译 CUDA 扩展，请安装与当前 PyTorch 构建兼容的 CUDA Toolkit，确保可以调用 `nvcc`。

```bash
uv pip install setuptools wheel packaging ninja psutil
uv pip install -r training-environment.txt --torch-backend=auto \
  --no-build-isolation-package flash-attn \
  --no-build-isolation-package causal-conv1d
uv pip check
python -c "import torch, swift, flash_attn, causal_conv1d, deepspeed; print(torch.cuda.is_bf16_supported())"
```

## 下载模型和数据

按需执行下面的命令。在任意 `hf download` 命令末尾加上 `--dry-run`，可先查看文件清单和大小。下载后保留原有子目录。

**模型。** [GeoExperts](https://huggingface.co/ghost233lism/GeoExperts) 包含 SG 基座和 AC、RG、SU 适配器，约 13.75 GB。SU 还需要单独下载 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 基座，约 9.34 GB。SG 和 SU 的训练也从该基座初始化。

```bash
hf download ghost233lism/GeoExperts --local-dir artifacts/GeoExperts
hf download Qwen/Qwen3.5-4B --local-dir artifacts/Qwen3.5-4B
```

**评测集。** 三个 [GeoMosaic-Bench](https://huggingface.co/datasets/ghost233lism/GeoMosaic/tree/main/benchmark) 文件合计约 38 MB。只需要一组时，将 `*` 替换为 `GeoMosaic-Bench-C`、`GeoMosaic-Bench-A` 或 `GeoMosaic-Bench-N`。

```bash
hf download ghost233lism/GeoMosaic --repo-type dataset \
  --include 'benchmark/*/formal_test.jsonl' --local-dir artifacts/GeoMosaic
```

**训练集。** [GeoMosaic](https://huggingface.co/datasets/ghost233lism/GeoMosaic/tree/main/dataset) 共包含 124 万条训练记录，其中 SFT 96 万条，GRPO 28 万条。25 个 JSONL 文件合计约 1.46 GB。只训练单个模块时可以缩小匹配范围，例如 `'dataset/GeoMosaic-SU-SFT/train.jsonl'`。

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

上面的花括号和 `xx` 是目录简写。每个适配器目录都要包含 `adapter_config.json` 和 `adapter_model.safetensors`。路由服务启动时需要全部十个区域适配器，每条查询只选用一个。

## 推理

### 1. 启动服务

**终端 1 · 地址路由和定位。** 所有查询都需要这个服务。示例使用 GPU 0–3。单卡显存充足时可改成 `--gpus 0 --tp 1`。张量并行度 `--tp` 必须等于互不重复的 GPU 编号数量。

```bash
python geoexperts_serve.py routing --models artifacts/GeoExperts \
  --gpus 0,1,2,3 --tp 4
```

**终端 2 · 语义理解。** 处理 `--text` 或评测 Bench-N 时，在另一张 GPU 上启动此服务。省略 `--base-model` 时，vLLM 将从 Hugging Face 或本地缓存加载 `Qwen/Qwen3.5-4B`。

```bash
python geoexperts_serve.py semantic --models artifacts/GeoExperts \
  --base-model artifacts/Qwen3.5-4B --gpus 4
```

两个服务都绑定到 `127.0.0.1`。在命令末尾加 `--dry-run` 可以检查本地适配器文件、预览 vLLM 命令，不会启动服务。如果显存紧张，可以调低 `--max-num-seqs`，其默认值为 256。

### 2. 检查服务并发送查询

在客户端终端检查已经启动的服务。8000 端口应列出 `SHARED`、`ROUTER` 以及 `IAR-01` 至 `IAR-10`，8001 端口应列出 `SU`。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8001/v1/models
```

每次调用只选一种输入。下面两条命令查询的是首尔的同一座使馆。

```bash
python geoexperts_infer.py \
  --address 'South Korea, 중구, 서울특별시, 세종대로, 주한페루대사관'
```

```bash
python geoexperts_infer.py \
  --text 'Which embassy in South Korea is operated by Peru?'
```

`--address` 默认清理逗号之间的空段。复现 Bench-C 或 Bench-A 的输入时，传入序列化后的完整查询，并加上 `--preserve-address`，保留评测中的原始标点和噪声。Python 接口使用 `predict(query, preserve_address=True)`。

使用 `--text` 或评测 Bench-N 时，SU 输出必须是键名不重复的单个 JSON 对象。解析器先检查地址原文是否超过 256 个字符，再清理空段。短地址可以正常路由，纯经纬度对会在调用 AC 前被拒绝。使用 `--no-response-schema` 时这些规则仍然生效。

客户端输出一个 JSON 对象。读取十进制度数形式的 `latitude` 和 `longitude` 前，先检查 `valid_coordinate`。`routed_iar` 表示选中的 RG 适配器。使用 `--text` 时，`resolved_location` 会显示 SU 传给 AC 的地址。排查异常时可查看 `raw_response`、`parse_error` 和 `latency_seconds`。

RG 必须只返回一个 JSON 对象，其中仅含 `latitude` 和 `longitude` 两个数值字段，各出现一次。即使使用 `--no-response-schema`，附带说明文字、重复键或多个对象的输出也会被判为无效。

推理和评测共用 `--base-url`（默认 `http://127.0.0.1:8000/v1`）、`--semantic-url`（默认 `http://127.0.0.1:8001/v1`）和 `--semantic-model`（默认 `SU`）。服务需要鉴权时设置环境变量 `GEOEXPERTS_API_KEY`。服务不支持 JSON Schema 时可加 `--no-response-schema`。

以下字段摘自[首尔案例](https://ghost233lism.github.io/GeoExperts-page/#files)的历史预测记录。用上面的简短问题重新推理时，结果可能有所不同。

```json
{
  "resolved_location": "South Korea, 중구, 서울특별시, 세종대로, 주한페루대사관",
  "latitude": 37.562001,
  "longitude": 126.977611,
  "valid_coordinate": true
}
```

## 评测

### 评测任务与论文结果

[GeoMosaic-Bench](https://ghost233lism.github.io/GeoExperts-page/#results) 共 40,000 条查询。下表列出论文报告的 GeoExperts 结果。A 和 N 中的每个子任务各有 5,000 条查询。

| 评测集  | 输入                   | 查询数 | 中位误差 ↓ | 5 公里内命中率 ↑ |
| ------- | ---------------------- | -----: | ----------: | ----------------: |
| Bench-C | C · 完整地址          |  5,000 |     1.44 km |            70.50% |
| Bench-A | A1–A5 · 地址扰动     | 25,000 |     2.19 km |            64.50% |
| Bench-N | N1–N2 · 自然语言查询 | 10,000 |   806.25 km |             9.22% |

### 先试跑 10 条

启动 `routing` 后，先试跑前十条完整地址。模型只接收可见的查询内容，评分时再从 `target` 读取标注坐标和几何信息。

```bash
python geoexperts_eval.py \
  --benchmark artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-C/formal_test.jsonl \
  --output results/smoke-C.jsonl --summary results/smoke-C.json --limit 10
python -m json.tool results/smoke-C.json
```

`--output` 每行写入一条预测并保留原始 `id`。`--summary` 包含 `overall` 和各任务的统计结果。评测器会创建缺失的父目录，并拒绝覆盖已有文件。再次运行时请更换输出文件名。

### 运行三个完整评测集

启动两个服务并省略 `--limit`。`--workers` 控制并发查询数，单条查询内部仍按顺序执行。加上 `--continue-on-error` 可在服务报错时记录无效预测并继续运行。

```bash
for split in C A N; do
  python geoexperts_eval.py \
    --benchmark "artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-$split/formal_test.jsonl" \
    --output "results/bench-$split.jsonl" \
    --summary "results/bench-$split.json" --workers 8 || break
done
```

### 离线评分

将 `--output` 换成 `--predictions`，即可在不启动任何模型服务的情况下对已有 JSONL 评分。下面复用前面试跑生成的十条预测。

```bash
python geoexperts_eval.py \
  --benchmark artifacts/GeoMosaic/benchmark/GeoMosaic-Bench-C/formal_test.jsonl \
  --predictions results/smoke-C.jsonl --limit 10 \
  --summary results/smoke-C-rescored.json
```

自定义预测文件每行需要 `id`、`latitude`、`longitude` 三个字段。经纬度使用数字，ID 必须与评测集一致。重复 ID 或超出所选样本范围的 ID 会触发报错。如果推理时使用了 `--limit`，离线评分时请选取相同的前缀。

可选字段 `valid_coordinate` 应使用 JSON 布尔值。省略时，评测器根据坐标判断有效性。提供该字段时，只有布尔值 `true` 且坐标合法才计为有效，字符串 `"true"` 和 `"false"` 均按无效预测处理。

| 汇总字段                          | 含义                                                                |
| --------------------------------- | ------------------------------------------------------------------- |
| `valid_rate`                    | 有效坐标占全部查询的比例。                                          |
| `median_km` · `p90_km`       | 全部查询的 Haversine 误差中位数和第 90 百分位数，单位为公里。 |
| `accuracy_by_km`                | 全部查询中，误差分别不超过 0.1、1、5、25 和 100 公里的比例。        |
| `compact_area_containment_rate` | 仅统计紧凑区域目标，计算预测点落入球面多边形的比例。                |

计算 Med. 和 P90 时，每条缺失或无效预测的误差取同组有效预测的最大误差。`overall` 和各任务分别计算各自的最大误差。整组没有有效预测时，这两项均为 `null`。

比例字段取值范围为 `[0, 1]`。缺失或无效预测在阈值命中率和区域包含率中均按未命中计算。没有适用样本的指标为 `null`。

## 训练

七个[训练配置](geoexperts/training/recipes.py)覆盖监督微调（SFT）和组相对策略优化（GRPO）。SG 对语言基座做全量微调，AC、RG、SU 使用 LoRA。下表给出逐个运行任务时的示例 GPU 分配。开始训练前，请先停掉占用这些 GPU 的推理服务。

| 配置        | 初始化权重                            |                      GPU 数 | 全局批量 | 单卡微批量 |
| ----------- | ------------------------------------- | --------------------------: | -------: | ---------: |
| `sg-sft`  | Qwen3.5-4B                            |                           8 |    1,024 |        128 |
| `ac-sft`  | SG                                    |                           2 |      256 |         64 |
| `rg-sft`  | SG                                    |                           2 |      128 |         32 |
| `su-sft`  | Qwen3.5-4B                            |                           8 |      128 |         16 |
| `ac-grpo` | SG + AC SFT                           |                           4 |       96 |          4 |
| `rg-grpo` | SG + 同一 IAR 的 RG SFT 第 3 轮检查点 |                           4 |       64 |          2 |
| `su-grpo` | Qwen3.5-4B + SU SFT                   | 7 张训练卡 + 1 张奖励服务卡 |      112 |          2 |

GRPO 沿用各 SFT 适配器的 LoRA 参数。按 rank/alpha 顺序，公开权重中十个 RG 专家均为 64/192，SU 为 64/128，AC 为 128/256。

**运行前。** 训练命令加上 `--dry-run` 即可检查参数并打印 Swift 命令。此时数据文件必须存在，GRPO 还会检查 `adapter_config.json`。下文每个 `VERSION/checkpoint-STEP` 都要替换为对应训练任务实际保存的相对路径。可用 `find runs -name adapter_config.json -o -name config.json` 查找候选目录。

改变 GPU 数量时，用 `--micro-batch` 调整单卡微批量，确保“GPU 数 × 单卡微批量”能够整除全局批量。启动脚本会自动计算梯度累积步数。可用 `--max-steps` 缩短试跑，用 `--save-steps` 设置保存间隔，用 `--rollout-memory` 调整 GRPO 训练期间同卡 vLLM 的显存占比。

### 1. 分别训练 SG 和 SU

两者都从 Qwen3.5-4B 开始训练。请保留包含分词器的完整 SG 检查点和独立的 SU SFT 适配器。

```bash
python geoexperts_train.py sg-sft --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SG-SFT/train.jsonl \
  --output runs/sg-sft --gpus 0,1,2,3,4,5,6,7

python geoexperts_train.py su-sft --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SU-SFT/train.jsonl \
  --output runs/su-sft --gpus 0,1,2,3,4,5,6,7
```

为自己训练的模型建立单独的目录。下面使用符号链接，保留下载的原始权重。如果希望复用已发布的 SG，将链接源换成 `artifacts/GeoExperts/GeoExperts-SG` 即可。

```bash
mkdir -p artifacts/trained/GeoExperts-RG
ln -s "$(realpath runs/sg-sft/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-SG
```

### 2. 训练 AC 路由专家

先运行 AC SFT，再将生成的检查点路径填入 AC GRPO 命令。**保留 AC SFT 适配器**，后续 SU 奖励服务也会用到它。正式推理使用 AC GRPO 训练后的适配器。

```bash
python geoexperts_train.py ac-sft --model artifacts/trained/GeoExperts-SG \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-AC-SFT/train.jsonl \
  --output runs/ac-sft --gpus 0,1

python geoexperts_train.py ac-grpo --model artifacts/trained/GeoExperts-SG \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-AC-GRPO/train.jsonl \
  --adapter runs/ac-sft/VERSION/checkpoint-STEP \
  --output runs/ac-grpo --gpus 0,1,2,3
```

### 3. 为每个 IAR 训练一个 RG 适配器

对 `IAR-01` 至 `IAR-10` 分别执行下列步骤。每次使用同一区域的数据、SFT 适配器和输出目录。RG SFT 共训练四轮，GRPO 从**第 3 轮**的 SFT 检查点初始化。训练完成后，将该区域的 GRPO 适配器链接到服务目录。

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

### 4. 使用冻结的地理编码服务训练 SU

**奖励服务终端 · GPU 7。** 十个 RG GRPO 适配器全部就绪后，加载 SG 基座，显式指定 **AC SFT** 适配器。示例将奖励服务放在 8002 端口。

```bash
python geoexperts_serve.py routing --models artifacts/trained \
  --router-adapter runs/ac-sft/VERSION/checkpoint-STEP \
  --gpus 7 --tp 1 --port 8002
```

**训练终端 · GPU 0–6。** 等待服务列出所有专家后，启动 SU GRPO。只有 SU 更新参数。冻结的服务将 SU 生成的地址转换为坐标，用于计算端到端距离奖励。格式、输出类型和端到端距离三项奖励的权重依次为 0.05、0.05、0.90。

```bash
curl -fsS http://127.0.0.1:8002/v1/models

python geoexperts_train.py su-grpo --model artifacts/Qwen3.5-4B \
  --dataset artifacts/GeoMosaic/dataset/GeoMosaic-SU-GRPO/train.jsonl \
  --adapter runs/su-sft/VERSION/checkpoint-STEP \
  --reward-url http://127.0.0.1:8002/v1 \
  --output runs/su-grpo --gpus 0,1,2,3,4,5,6
```

### 5. 评测自己的检查点

训练结束后关闭奖励服务，链接最终的 AC 和 SU 适配器。重新执行[推理](#推理)中的两个服务命令，将两处模型目录改为 `--models artifacts/trained`，省略 `--router-adapter` 以加载最终 AC。重新[评测](#评测)时请使用新的结果文件名。

```bash
ln -s "$(realpath runs/ac-grpo/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-AC
ln -s "$(realpath runs/su-grpo/VERSION/checkpoint-STEP)" artifacts/trained/GeoExperts-SU
```

为了便于复现，请记录模型和数据集版本、所选检查点、解码参数以及运行环境。公开的 SU 适配器可能与论文实验早期使用的检查点不同。

## 代码结构

| 入口                                          | 对应实现                                                                                                                                                                             |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`geoexperts_train.py`](geoexperts_train.py) | [SFT 和 GRPO 配置](geoexperts/training/recipes.py) · [AC](geoexperts/training/ac_rewards.py)、[RG](geoexperts/training/rg_rewards.py)、[SU](geoexperts/training/su_rewards.py) 奖励函数 |
| [`geoexperts_serve.py`](geoexperts_serve.py) | vLLM 服务启动与适配器加载 · [IAR 划分](config/iar.json)                                                                                                                              |
| [`geoexperts_infer.py`](geoexperts_infer.py) | [推理流程](geoexperts/inference.py) · [模型客户端](geoexperts/client.py) · [提示词](geoexperts/prompts/) · [输出校验](geoexperts/outputs.py)                                          |
| [`geoexperts_eval.py`](geoexperts_eval.py)   | [评测输入](geoexperts/evaluation/benchmark.py) · [指标](geoexperts/evaluation/metrics.py) · [球面几何](geoexperts/evaluation/geometry.py)                                             |

## 引用

```bibtex
@inproceedings{jin2027geoexperts,
  title = {{GeoExperts}: Scaling Global Geocoding with Region-Aware {LoRA} Experts},
  author = {Modi Jin and Chenyu Ge and Boyuan Sun and Ming-Ming Cheng and Qibin Hou},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=IJiSFv0Tly},
}
```

## 许可与署名

GeoExperts 代码、[模型权重](https://huggingface.co/ghost233lism/GeoExperts)及 [GeoMosaic](https://huggingface.co/datasets/ghost233lism/GeoMosaic) 中的原创内容统一采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可。

第三方材料保留各自的使用条款。GeoMosaic 包含来自 [© OpenStreetMap 贡献者](https://www.openstreetmap.org/copyright)的地理数据。基座模型条款见 [Qwen3.5-4B 许可证](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE)。
