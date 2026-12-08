"""模型封装：TabM 主方法与普通 MLP 基线。"""

from __future__ import annotations

import torch
from torch import nn

from tabm_repro.vendor import tabm


class MLP(nn.Module):
    """普通 MLP 基线，输出形状统一为 ``(batch, 1, d_out)``。"""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_blocks: int,
        d_block: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.backbone = tabm.MLPBackbone(
            d_in=d_in,
            n_blocks=n_blocks,
            d_block=d_block,
            dropout=dropout,
        )
        self.head = nn.Linear(d_block, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)).unsqueeze(1)


def build(cfg: dict, d_in: int, d_out: int) -> nn.Module:
    """按配置构造模型。"""
    common = {
        "n_blocks": cfg["n_blocks"],
        "d_block": cfg["d_block"],
        "dropout": cfg["dropout"],
    }
    if cfg["model"] == "tabm":
        return tabm.TabM.make(
            n_num_features=d_in,
            cat_cardinalities=[],
            d_out=d_out,
            k=cfg["k"],
            arch_type="tabm",
            **common,
        )
    if cfg["model"] == "mlp":
        return MLP(d_in=d_in, d_out=d_out, **common)
    raise ValueError(f"未知模型: {cfg['model']}")
