# 复现卡

| 项目 | 内容 |
|------|------|
| 论文 | TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling |
| 作者 | Yury Gorishniy, Akim Kotelnikov, Artem Babenko |
| 发表 | ICLR 2025；arXiv:2410.24210 |
| 官方代码 | https://github.com/yandex-research/tabm |
| 代码版本 | commit `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（2026-11-07） |
| 代码许可 | Apache-2.0 |
| 数据 | Hugging Face `rototoHF/tabm-data`，`data.tar`（1,034,147,840 字节） |
| 数据获取方式 | 经 `hf-mirror.com` 镜像下载（Hugging Face 直连不可用），2026-12-01 |
| 复现目标 | adult 官方划分上，TabM 是否使测试准确率相对普通 MLP 正向提升 |
| 主方法 | TabM，k=8，4 层 × 320，dropout≈0.387，AdamW lr≈9.18e-4 |
| 基线 1 | 普通 MLP，4 层 × 400，dropout≈0.231，AdamW lr≈1.06e-4，wd≈0.0795 |
| 基线 2 | CatBoost（2000 轮上限、lr=0.03、depth=6，验证集早停 16；内部对照，无原文逐数据集数值） |
| 种子 | 42、3407、2026 |
| 扩展 | california 回归迁移，MLP 与 TabM 各 3 种子 |

## 与原文的差异

| 项目 | 论文 | 本项目 |
|------|------|--------|
| 数据集 | 46 个 | 1 个（adult）+ 1 个扩展（california） |
| 基线 | 十余种 | 普通 MLP + CatBoost（后者仅内部对照） |
| 种子 | 多数 15 个 | 3 个 |
| k | 32 | 8 |
| 调参 | 每个数据集 Optuna 50—100 次 | 直接复用作者调优配置 |
| 硬件 | NVIDIA A100 | CPU（Ryzen 9 8945H） |
| 实验框架 | `paper/`（pixi，Python 3.10.12 + PyTorch 2.0.1） | 官方 `tabm.py` + 自建训练脚本 |
| 混合精度 | 开启 | 关闭（CPU） |

## 关键命令

```shell
# 1. 环境
python -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[dev]"

# 2. 数据（约 1GB）
mkdir -p data/raw
curl -L -o data/raw/tabm-data.tar \
  https://hf-mirror.com/datasets/rototoHF/tabm-data/resolve/main/data.tar
tar -xf data/raw/tabm-data.tar -C data/

# 3. 冒烟测试
.venv/Scripts/python.exe scripts/run.py --config configs/e0_smoke_adult.toml

# 4. 正式实验
.venv/Scripts/python.exe scripts/run.py --config configs/e1_mlp_adult.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e2_tabm_adult.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e5_mlp_california.toml
.venv/Scripts/python.exe scripts/run.py --config configs/e5_tabm_california.toml

# 5. 汇总与图
.venv/Scripts/python.exe scripts/summarize.py
.venv/Scripts/python.exe scripts/make_figures.py
```

## 预期输出

- 每个种子一份 JSON，写入 `results/raw/<实验名>_s<种子>.json`；
- 控制台打印每种子最优轮次、验证/测试分数与耗时；
- 汇总脚本输出复现值与原文值对照表；
- 图表写入 `results/figures/main_comparison.png`。

## 已知问题

1. 官方 `paper/` 框架无法在本机复刻（需要 Python 3.10.12 + PyTorch 2.0.1 与 pixi），改用作者声明的当前实现 `tabm.py`。
2. 官方仓库 README 示例中的 adult 数值与当前 `report.json` 汇总相差约 0.0007，本项目以 `report.json` 为准。
3. 本机无 NVIDIA 显卡，训练耗时显著高于论文环境。
