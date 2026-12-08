"""运行一次或一组实验（同一配置、多个种子）。

用法::

    python scripts/run.py --config configs/e0_smoke_adult.toml
"""

from __future__ import annotations

import argparse
import json
import statistics
import tomllib
from pathlib import Path

import torch

from tabm_repro import data, models, train


def _run_one(cfg: dict, dataset: data.Dataset, seed: int) -> dict:
    d_out = 1 if dataset.is_regression else dataset.n_classes
    model = models.build(cfg, dataset.n_features, d_out)
    n_params = sum(p.numel() for p in model.parameters())
    cfg = {**cfg, "seed": seed}
    result = train.train(model, dataset, cfg)
    return {
        "seed": seed,
        "n_params": n_params,
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "val_score": result.best_val_score,
        "test_score": result.test_score,
        "seconds": result.seconds,
        "history": result.history,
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
        f"n_features={dataset.n_features} n_classes={dataset.n_classes} "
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
            f"  seed={seed} best_epoch={record['best_epoch']} "
            f"val={record['val_score']:.4f} test={record['test_score']:.4f} "
            f"time={record['seconds']:.1f}s -> {path.name}"
        )

    if len(records) > 1:
        scores = [r["test_score"] for r in records]
        print(
            f"  mean±std = {statistics.mean(scores):.4f} "
            f"± {statistics.stdev(scores):.4f} over {len(scores)} seeds"
        )


if __name__ == "__main__":
    torch.set_num_threads(int(torch.get_num_threads()))
    main()
