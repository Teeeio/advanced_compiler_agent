# kernel 来源

- 取自 **TileOPs-ascend950**（yyttt6/TileOPs ascend950）的 950PR kernel 实现。
- kernel commit：`2362d1e`
- 本目录收录的文件：

- `attention/gqa_paged.py`（paged 封装）
- `attention/gqa_varlen_v16_overlap.py`（路由：默认 `v35p`）
- `attention/gqa_varlen_v21.py`（varlen 侧实现）
- `attention/gqa_varlen_v32.py`（位宽加宽镜像）
- `attention/gqa_varlen_v34.py`（QK gemm 与 drain 独占 Stage(1)）
- `attention/gqa_varlen_v35.py`（深流水 num_stages=8 / k_l1=5 / v_l1=7，当前默认）

## 默认实现（路由）

默认 `CVGQA_VARLEN_IMPL=v35p`：varlen 走 `gqa_varlen_v21`，paged 走 `gqa_varlen_v35`
（并默认 `CVGQA_V32_REF=vec`、`CVGQA_V32_SUM=intl`、`CVGQA_V35_STAGES=8`、`CVGQA_V35_KL1=5`、`CVGQA_V35_VL1=7`）。
回退：`CVGQA_VARLEN_IMPL=v34p` → `v32p` → `v21p`。
