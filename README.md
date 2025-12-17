# MC Emerald Trainer（Minecraft 建筑补全 Emerald-S 训练仓库）

本仓库用于训练“Emerald-S”版本（基于 `diamond` 扩容：**1024 dim / 16 heads / 12 layers / emb=256**）的 Minecraft 建筑补全模型，并导出为 `minecraft-schematic-generator` 可直接加载的 `exported_model/` 目录。

## 目标与约束

- 训练：面向 **A100 80GB**（推荐 BF16 / FP16 mixed precision）
- 推理：面向 **12GB 显存**的高效推理（推荐 FP16；尽量降低 alternatives 数）
- 工作流：`diamond -> expand -> train -> export`

## 快速开始（A100/Linux 推荐）

建议使用单机单卡先跑通，再扩展到多卡。

1) 创建 venv 并安装依赖：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
# 安装 CUDA 版 PyTorch（示例：cu124，按你的环境调整）
pip install --index-url https://download.pytorch.org/whl/cu124 torch
pip install -e ".[all]"
```

如果你在 Windows 且仓库路径包含中文，`pip install -e` 可能因为 `.pth` 编码问题导致导入失败。
此时建议用非 editable 安装：

```powershell
pip install .
```

2) 检查系统 CUDA/GPU/Torch：

```bash
met system-info --json
```

3) 由 diamond 扩容生成 Emerald-S 初始模型目录：

```bash
met expand-emerald-s \
  --diamond-model-dir /path/to/diamond_model_dir \
  --output-dir ./models/emerald_s_base \
  --init-strategy copy_last
```

4) 训练（HDF5 由你现有的数据流水线产出；格式与 `mc-finetune-studio` 一致）：

```bash
met train \
  --base-model-dir ./models/emerald_s_base \
  --dataset-hdf5 /path/to/dataset.h5 \
  --dataset-name custom \
  --output-dir ./runs/emerald_s_run1 \
  --device cuda \
  --precision bf16 \
  --epochs 1 \
  --batch-size 32 \
  --grad-accum 1
```

也可以直接参考示例脚本：`configs/a100_emerald_s_example.sh`

## 数据集导入（把 .schem/.bp 扔进一个文件夹即可）

本仓库已内置 `build-dataset`，会递归扫描 `input-dir` 目录（含子目录）下的：

- `*.schem`
- `*.bp`

并输出一个 HDF5 数据集给 `met train` 使用。

默认会扫描 `./schems/`（含子目录），所以你只需要把数据丢进 `schems/` 即可。

示例（Windows）：

```powershell
met build-dataset `
  --model-dir E:\path\to\diamond_or_emerald_model_dir `
  --output .\data\dataset.h5 `
  --dataset-name custom `
  --default-data-version 3700 `
  --samples-per-file 32 `
  --min-non-air 30 `
  --augment-rotations `
  --rotation-oov-policy error
```

说明：
- `.bp` 通常自带 `DataVersion`；`.schem` 若缺失则需要 `--default-data-version`
- `--model-dir` 必须是包含 `block_str_mapping` 的模型目录（例如官方 `diamond` 或你训练导出的 `exported_model/`）
- `build-dataset` 默认启用四向旋转增强（0/90/180/270°，样本数量×4）；可用 `--no-augment-rotations` 关闭

## 无脑启动脚本

- Linux：`scripts/start_linux.sh`
- Windows：`scripts/start_win.ps1`
- 本地（building-dataset）：`scripts/start_local_building_dataset_linux.sh` / `scripts/start_local_building_dataset_win.ps1`
- Modal（building-dataset）：`scripts/start_modal_linux.sh` / `scripts/start_modal_win.ps1`（需先 `pip install modal` + `modal setup`）
- Modal 冒烟测试（使用仓库 `./test/*.schem`，最快参数，只验证链路无报错）：`scripts/smoke_modal_linux.sh` / `scripts/smoke_modal_win.ps1`
- Modal 测试2（快速过拟合：loss 尽快接近 0，用于验证训练逻辑）：`scripts/overfit_modal_linux.sh` / `scripts/overfit_modal_win.ps1`

两者都会按如下约定工作：

- 数据目录：`./schems/`（需要你提前放入 `.schem/.bp`，支持子目录）
- 模型目录：自动下载 `mmmfrieddough/minecraft-schematic-generator-diamond` 到 `./models/`
- 输出数据集：`./data/dataset.h5`
- 扩容输出：`./models/emerald_s_base`
- 训练输出：`./runs/emerald_s_run1/exported_model`

训练结束后会导出：

- `runs/.../exported_model/`（给 `minecraft-schematic-generator --model-path` 用）
- `runs/.../tb/`（TensorBoard 指标）
- `runs/.../progress.json`（GUI/监控可轮询）

## 推理建议（12GB 显存）

Emerald-S 参数量更大，推理时建议：

- 使用 `--device cuda`
- Craftpilot 侧将 `maxAlternatives` 调到 **1~2**
- 优先使用 FP16/AMP（服务端默认会自动混精）

## 与现有生态的关系

- 数据集构建/格式解析可以继续使用 `mc-finetune-studio`
- 本仓库只关注：扩容（emerald-s）与训练导出
