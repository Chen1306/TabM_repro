"""CatBoost 基线实验。

与 MLP/TabM 使用同一份预处理矩阵、同一划分、同一早停轮数与种子集合。
论文正文将 CatBoost 列为 GBDT 基线之一（§4.1、Figure 3），但官方仓库的
exp/ 目录没有 CatBoost 的逐数据集配置，因此本基线只做内部对照。
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import tomllib
from pathlib import Path

from catboost import CatBoostClassifier, CatBoostRegressor

from tabm_repro import data, metrics


def _run_one(cfg: dict, dataset: data.Dataset, seed: int) -> dict:
    common = {
        "iterations": int(cfg["iterations"]),
        "learning_rate": float(cfg["lr"]),
        "depth": int(cfg["depth"]),
        "l2_leaf_reg": float(cfg["l2_leaf_reg"]),
        "random_seed": seed,
        "thread_count": int(cfg.get("thread_count", 8)),
        "verbose": False,
        "allow_writing_files": False,
    }
    started = time.perf_counter()
    if dataset.is_regression:
        model = CatBoostRegressor(loss_function="RMSE", eval_metric="RMSE", **common)
    else:
        model = CatBoostClassifier(
            loss_function="Logloss", eval_metric="Accuracy", **common
        )

    model.fit(
        dataset.x["train"],
        dataset.y["train"],
        eval_set=(dataset.x["val"], dataset.y["val"]),
        early_stopping_rounds=int(cfg["patience"]),
        use_best_model=True,
    )
    seconds = time.perf_counter() - started
    prediction = model.predict(dataset.x["test"])
    if dataset.is_regression:
        score = -metrics.rmse(dataset.y["test"], prediction)
    else:
        score = metrics.accuracy(dataset.y["test"], prediction.astype(int))

    return {
        "seed": seed,
        "n_params": None,
        "best_epoch": None,
        "epochs_run": int(model.tree_count_),
        "val_score": None,
        "test_score": float(score),
        "seconds": seconds,
        "history": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default="results/raw")
    args = parser.parse_args()

    cfg = tomllib.loads(Path(args.config).read_text(encoding="utf-8"))
    seeds = cfg.get("seeds") or [cfg["seed"]]
    dataset = data.load_dataset(Path(args.data_root) / cfg["dataset"], seed=seeds[0])
    print(
        f"[{cfg['experiment']}] dataset={cfg['dataset']} "
        f"n_features={dataset.n_features} "
        f"train/val/test={len(dataset.x['train'])}/"
        f"{len(dataset.x['val'])}/{len(dataset.x['test'])}"
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        record = _run_one(cfg, dataset, seed)
        records.append(record)
        path = out_dir / f"{cfg['experiment']}_s{seed}.json"
        path.write_text(
            json.dumps({**cfg, **record}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            f"  seed={seed} trees={record['epochs_run']} "
            f"test={record['test_score']:.4f} time={record['seconds']:.1f}s "
            f"-> {path.name}"
        )

    if len(records) > 1:
        scores = [r["test_score"] for r in records]
        print(
            f"  mean±std = {statistics.mean(scores):.4f} "
            f"± {statistics.stdev(scores):.4f} over {len(scores)} seeds"
        )


if __name__ == "__main__":
    main()
