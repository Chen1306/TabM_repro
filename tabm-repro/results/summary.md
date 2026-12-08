| 实验 | 模型 | 数据集 | n | 复现均值±标准差 | 原文均值±标准差 | 绝对差 |
|---|---|---|---|---|---|---|
| e1_catboost_adult | catboost | adult | 3 | 0.8598±0.0018 | — | — |
| e1_mlp_adult | mlp | adult | 3 | 0.8562±0.0013 | 0.8540±0.0018 (n=15) | +0.0021 |
| e2_tabm_adult | tabm | adult | 3 | 0.8570±0.0008 | 0.8575±0.0008 (n=15) | -0.0005 |
| e3_tabm_adult_k1 | tabm | adult | 3 | 0.8548±0.0012 | 0.8575±0.0008 (n=15) | -0.0027 |
| e3_tabm_adult_k32 | tabm | adult | 3 | 0.8574±0.0007 | 0.8575±0.0008 (n=15) | -0.0000 |
| e5_catboost_california | catboost | california | 3 | -0.4420±0.0007 | — | — |
| e5_mlp_california | mlp | california | 3 | -0.4948±0.0074 | -0.4948±0.0058 (n=15) | -0.0000 |
| e5_tabm_california | tabm | california | 3 | -0.4554±0.0029 | -0.4414±0.0012 (n=15) | -0.0140 |

| 实验 | 参数量 | 单次训练时长（秒） | 轮数 |
|---|---|---|---|
| e1_catboost_adult | — | 0.6 | 78.3 |
| e1_mlp_adult | 525,602 | 38.9 | 37.3 |
| e2_tabm_adult | 375,920 | 240.3 | 38.7 |
| e3_tabm_adult_k1 | 346,030 | 34.9 | 31.7 |
| e3_tabm_adult_k32 | 478,400 | 1272.6 | 51.7 |
| e5_catboost_california | — | 3.9 | 1931.7 |
| e5_mlp_california | 45,553 | 39.4 | 206.7 |
| e5_tabm_california | 352,072 | 464.0 | 185.7 |
