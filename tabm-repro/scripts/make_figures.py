"""从 results/raw 生成报告用图（不手工改数据点）。

图 1：adult（准确率）与 california（RMSE）上，本项目与原文的均值±标准差。
形式为点图而非柱图：两组数值差距在千分位，柱图从零起会掩盖差异。
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = Path("results/raw")
FIGURES = Path("results/figures")
REFERENCE_ROOT = Path("../_reference/tabm/paper/exp")

COLOR_OURS = "#2a78d6"
COLOR_PAPER = "#eb6834"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#d9d8d4"


def _load(experiment: str) -> list[float]:
    return [
        json.loads(p.read_text(encoding="utf-8"))["test_score"]
        for p in sorted(RAW.glob(f"{experiment}_s*.json"))
    ]


def _author(model: str, dataset: str) -> tuple[float, float] | None:
    if model not in ("mlp", "tabm"):
        return None
    folder = REFERENCE_ROOT / model / dataset / "0-evaluation"
    scores = [
        json.loads(p.read_text(encoding="utf-8"))["metrics"]["test"]["score"]
        for p in sorted(folder.glob("*/report.json"))
    ]
    return statistics.mean(scores), statistics.stdev(scores)


def _stats(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def _panel(
    ax,
    title: str,
    dataset: str,
    ours: dict[str, list[float]],
    ylim: tuple[float, float],
    fmt: str,
    sign: float = 1.0,
) -> None:
    groups = ("mlp", "tabm", "catboost")
    positions = {"ours": -0.11, "paper": 0.11}
    for i, model in enumerate(groups):
        ours_mean, ours_std = _stats(ours[model])
        entries = [("ours", ours_mean * sign, ours_std, COLOR_OURS)]
        paper = _author(model, dataset)
        if paper is not None:
            entries.append(("paper", paper[0] * sign, paper[1], COLOR_PAPER))
        for source, mean, std, color in entries:
            x = i + positions[source]
            ax.errorbar(
                x,
                mean,
                yerr=std,
                fmt="o",
                markersize=9,
                color=color,
                ecolor=color,
                elinewidth=2,
                capsize=5,
                capthick=2,
            )
            ax.annotate(
                fmt.format(mean),
                (x, mean),
                textcoords="offset points",
                xytext=(-14, 0) if source == "ours" else (14, 0),
                ha="right" if source == "ours" else "left",
                fontsize=9,
                color=INK,
            )
    ax.set_xticks(range(len(groups)), ["MLP", "TabM", "CatBoost"])
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=INK_MUTED)


def _k_ablation() -> None:
    sources = (
        (1, "e3_tabm_adult_k1"),
        (8, "e2_tabm_adult"),
        (32, "e3_tabm_adult_k32"),
    )
    points = []
    for k, experiment in sources:
        values = _load(experiment)
        if values:
            points.append((k, *_stats(values)))
    if len(points) < 2:
        return

    figure, ax = plt.subplots(figsize=(6.4, 4.2))
    ks = [point[0] for point in points]
    means = [point[1] for point in points]
    stds = [point[2] for point in points]
    ax.errorbar(
        ks,
        means,
        yerr=stds,
        fmt="o-",
        markersize=9,
        linewidth=2,
        color=COLOR_OURS,
        ecolor=COLOR_OURS,
        capsize=5,
        capthick=2,
    )
    for k, mean in zip(ks, means, strict=True):
        ax.annotate(
            f"{mean:.4f}",
            (k, mean),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontsize=9,
            color=INK,
        )

    mlp_values = _load("e1_mlp_adult")
    if mlp_values:
        mlp_mean = statistics.mean(mlp_values)
        ax.axhline(mlp_mean, color=INK_MUTED, linewidth=1.5, linestyle="--")
        ax.annotate(
            "MLP baseline",
            (ks[-1], mlp_mean),
            textcoords="offset points",
            xytext=(-6, -14),
            ha="right",
            fontsize=9,
            color=INK_MUTED,
        )
    paper_mean, _ = _author("tabm", "adult")
    ax.axhline(paper_mean, color=COLOR_PAPER, linewidth=1.5, linestyle=":")
    ax.annotate(
        "Paper TabM (k=32)",
        (ks[0], paper_mean),
        textcoords="offset points",
        xytext=(6, 6),
        ha="left",
        fontsize=9,
        color=COLOR_PAPER,
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [f"k={k}" for k in ks])
    ax.set_xlim(min(ks) * 0.75, max(ks) * 1.35)
    ax.set_ylabel("Test accuracy", color=INK_MUTED)
    ax.set_title("Adult — accuracy vs ensemble size k", fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=INK_MUTED)
    figure.tight_layout()
    output = FIGURES / "k_ablation.png"
    figure.savefig(output, dpi=150)
    print(f"saved {output}")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    adult = {
        "mlp": _load("e1_mlp_adult"),
        "tabm": _load("e2_tabm_adult"),
        "catboost": _load("e1_catboost_adult"),
    }
    california = {
        "mlp": _load("e5_mlp_california"),
        "tabm": _load("e5_tabm_california"),
        "catboost": _load("e5_catboost_california"),
    }

    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    _panel(
        axes[0],
        "Adult — accuracy (higher is better)",
        "adult",
        adult,
        (0.8525, 0.8625),
        "{:.4f}",
    )
    _panel(
        axes[1],
        "California — RMSE (lower is better)",
        "california",
        california,
        (0.435, 0.505),
        "{:.4f}",
        sign=-1.0,
    )

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=COLOR_OURS),
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=COLOR_PAPER),
    ]
    figure.legend(
        handles,
        ["Ours (3 seeds, k=8)", "Paper (15 seeds, k=32)"],
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    output = FIGURES / "main_comparison.png"
    figure.savefig(output, dpi=150)
    print(f"saved {output}")

    _k_ablation()


if __name__ == "__main__":
    main()
