"""E0 前的最小模型检查：TabM 在 CPU 上能否前向/反向。"""

import torch

from tabm_repro.vendor import tabm


def main() -> None:
    torch.manual_seed(0)
    model = tabm.TabM.make(
        n_num_features=6,
        cat_cardinalities=[],
        k=8,
        n_blocks=3,
        d_block=64,
        d_out=1,
    )
    x = torch.randn(32, 6)
    y = torch.randn(32, 1)

    pred = model(x)
    print(f"output shape = {tuple(pred.shape)}")  # 期望 (32, 8, 1)
    loss = ((pred.mean(dim=1) - y) ** 2).mean()
    loss.backward()
    print(f"loss = {loss.item():.4f}, backward OK")
    print(f"params = {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()
