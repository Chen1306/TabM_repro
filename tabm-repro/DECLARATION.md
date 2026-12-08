# 外部代码来源说明与 AI 使用声明

## 外部代码、数据与文字来源

| 来源 | 用途 | 许可 |
|------|------|------|
| https://github.com/yandex-research/tabm（commit `b53fd7c`） | 模型实现 `src/tabm_repro/vendor/tabm.py`，未修改 | Apache-2.0 |
| Hugging Face `rototoHF/tabm-data` | 数据集，经 hf-mirror 镜像下载 | 沿用各数据集原始许可 |
| 论文 TabM (ICLR 2025, arXiv:2410.24210) | 方法与超参数来源 | 引用使用 |

## 生成式 AI 使用声明

本项目使用 Claude Code（Anthropic，模型 deepseek-4.1-flash）辅助完成：

- 理解论文与官方仓库结构；
- 编写数据加载、训练循环、评估脚本、单元测试与绘图脚本的框架；

使用范围：`src/tabm_repro/`、`scripts/`、`tests/`、`docs/`。

验证方式：所有代码由成员逐段审查并实际运行；指标实现配有手算单元测试；训练结果由本机实际运行产生，未编造；报告中的数字均可在 `results/raw/` 中查到；论文与仓库信息经官方页面核对。

实验数据、结果筛选、结论判断与最终表述由项目成员负责。生成式 AI 未用于伪造实验结果、引用或运行记录。
