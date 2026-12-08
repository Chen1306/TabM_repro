"""汇总 results/raw 的原始结果，并与原文数值对照。

用法::

    python scripts/summarize.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

REFERENCE_ROOT = Path("../_reference/tabm/paper/exp")
AUTHOR_MODEL = {"mlp": "mlp", "tabm": "tabm"}


def _author_reference(model: str, dataset: str) -> tuple[float, float, int] | None:
    """从官方仓库的 report.json 读取该模型/数据集的原文 15 种子结果。"""
    if model not in AUTHOR_MODEL:
        return None
    folder = REFERENCE_ROOT / AUTHOR_MODEL[model] / dataset / "0-evaluation"
    scores = []
    for path in sorted(folder.glob("*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        scores.append(report["metrics"]["test"]["score"])
    if not scores:
        return None
    return statistics.mean(scores), statistics.stdev(scores), len(scores)


def main() -> None:
    records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in Path("results/raw").glob("e[1235]*.json")
    ]
    by_experiment: dict[str, list[dict]] = {}
    for record in records:
        by_experiment.setdefault(record["experiment"], []).append(record)

    print("| 实验 | 模型 | 数据集 | n | 复现均值±标准差 | 原文均值±标准差 | 绝对差 |")
    print("|---|---|---|---|---|---|---|")
    for experiment, items in sorted(by_experiment.items()):
        model = items[0]["model"]
        dataset = items[0]["dataset"]
        scores = [item["test_score"] for item in items]
        mean = statistics.mean(scores)
        std = statistics.stdev(scores) if len(scores) > 1 else 0.0
        reference = (
            _author_reference(model, dataset) if REFERENCE_ROOT.exists() else None
        )
        ref_text = "—"
        diff_text = "—"
        if reference is not None:
            ref_mean, ref_std, ref_n = reference
            ref_text = f"{ref_mean:.4f}±{ref_std:.4f} (n={ref_n})"
            diff_text = f"{mean - ref_mean:+.4f}"
        print(
            f"| {experiment} | {model} | {dataset} | {len(scores)} "
            f"| {mean:.4f}±{std:.4f} | {ref_text} | {diff_text} |"
        )

    print()
    print("| 实验 | 参数量 | 单次训练时长（秒） | 轮数 |")
    print("|---|---|---|---|")
    for experiment, items in sorted(by_experiment.items()):
        params = items[0]["n_params"]
        params_text = f"{params:,}" if params else "—"
        times = [item["seconds"] for item in items]
        epochs = [item["epochs_run"] for item in items]
        print(
            f"| {experiment} | {params_text} | {statistics.mean(times):.1f} "
            f"| {statistics.mean(epochs):.1f} |"
        )


if __name__ == "__main__":
    main()
