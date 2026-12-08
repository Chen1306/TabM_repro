# TabM 复现（数据挖掘课程期末项目）

复现 **TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling**（ICLR 2025）的核心结论：在公开表格数据集上，参数高效集成使 MLP 的预测性能优于普通 MLP。

> 项目根目录为 `tabm-repro/`。论文、官方仓库与课程材料位于上一级目录，不随项目提交。

- 论文：https://arxiv.org/abs/2410.24210
- 官方代码：https://github.com/yandex-research/tabm（Apache-2.0，commit `b53fd7c`）
- 数据：Hugging Face `rototoHF/tabm-data`（经 `hf-mirror.com` 镜像下载）

## 状态

进行中。进度见 `docs/progress.md`。

## 目录

```
src/tabm_repro/       本项目代码（vendor/ 内为未修改的官方模型包）
configs/              实验配置
scripts/              运行脚本
tests/                单元测试
results/raw/          原始实验结果
results/figures/      图表
docs/                 事实卡、实验计划、进度、环境记录
data/                 数据（不入库）
../_reference/       论文与官方仓库（只读，在项目目录之外）
```

## 环境

| 项目 | 版本 |
|------|------|
| 系统 | Windows 11 |
| CPU | AMD Ryzen 9 8945H（8C/16T） |
| 内存 | 32 GB |
| Python | 3.13.4 |
| PyTorch | 2.15.0+cpu |
| numpy / pandas / scikit-learn | 2.5.5 / 3.1.2 / 1.9.1 |

## 安装

```shell
python -m venv .venv
.venv/Scripts/python.exe -m pip install --upgrade pip
.venv/Scripts/python.exe -m pip install -e ".[dev]"
```

## 数据准备

```shell
mkdir -p data/raw
curl -L -o data/raw/tabm-data.tar \
  https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar
tar -xf data/raw/tabm-data.tar -C data/
```

解压后 `data/<数据集名>/` 中应包含 `X_num_*.npy`、`X_cat_*.npy`、`X_bin_*.npy`、
`Y_*.npy` 与 `info.json`。完整数据约 2GB，不纳入版本控制。

## 运行实验

```shell
# 冒烟测试（小样本、2 轮，约 10 秒）
.venv/Scripts/python.exe scripts/run.py --config configs/e0_smoke_adult.toml

# 正式实验（每个配置跑 3 个种子）
.venv/Scripts/python.exe scripts/run.py --config configs/e1_mlp_adult.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e2_tabm_adult.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e5_mlp_california.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e5_tabm_california.toml
```

结果逐种子写入 `results/raw/`，控制台打印最优轮次、验证/测试分数与耗时。

预期耗时（本机 CPU，8 核 16 线程）：

| 配置 | 预计耗时 |
|------|---------|
| `e0_smoke_adult` | 10 秒以内 |
| `e1_mlp_adult` | 约 2 分钟（3 种子） |
| `e2_tabm_adult` | 约 12 分钟（3 种子） |
| `e5_mlp_california` | 约 2 分钟（3 种子） |
| `e5_tabm_california` | 约 25 分钟（3 种子） |

## 汇总与图表

```shell
.venv/Scripts/python.exe scripts/summarize.py
.venv/Scripts/python.exe scripts/make_figures.py
```

## 测试

```shell
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m ruff check .
.venv/Scripts/python.exe -m ruff format --check .
```

## 主要结果

- `results/summary.md`：复现值与原文值的对照表（含 k 消融）；
- `results/figures/main_comparison.png`：adult 与 california 的主对比；
- `results/figures/k_ablation.png`：adult 上准确率随集成规模 k 的变化；
- 报告 `docs/report-draft.txt` 第 4—5 章给出完整分析。

## 已知限制

- 本机无 NVIDIA 显卡，实验在 CPU 上运行，耗时显著高于论文的 A100 环境。
- 官方 `paper/` 实验框架锁定 Python 3.10.12 + PyTorch 2.0.1，本项目改用作者声明的当前实现 `tabm.py` 并自建训练脚本。
- 集成规模 k=8（原文 32），随机种子 3 个（原文多数 15 个），超参数直接复用作者调优结果。
- Hugging Face 直连不可用，数据经第三方镜像 `hf-mirror.com` 下载。

## 来源与许可

- 本项目代码：Apache-2.0，见根目录 `LICENSE`。
- 模型实现：`yandex-research/tabm`，Apache-2.0，原样存于 `src/tabm_repro/vendor/`（见该目录 `NOTICE.md` 与 `LICENSE`）。
- 数据：`rototoHF/tabm-data`，沿用各数据集原始许可。
- 论文：TabM, ICLR 2025, arXiv:2410.24210。

## 团队分工

见 `DECLARATION.md`。

