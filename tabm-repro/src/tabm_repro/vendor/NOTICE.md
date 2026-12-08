# 第三方代码说明

| 项目 | 内容 |
|------|------|
| 文件 | `tabm.py` |
| 来源 | https://github.com/yandex-research/tabm |
| 版本 | commit `b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c`（2026-11-07） |
| 许可证 | Apache-2.0（原文见本目录 `LICENSE`） |
| 修改情况 | **未修改**，原样复制 |
| 引入日期 | 2026-12-01 |
| 用途 | 提供论文作者声明的 TabM 当前官方实现（`paper/README.md`：该包取代 `paper/bin/model.py`） |

本文件所在目录仅存放外部代码，本项目的训练、评估与数据处理逻辑放在 `src/tabm_repro/` 的其他模块中。
