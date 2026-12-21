# MLADenseBwdOp 讲解报告

> 整理日期：2026-12-16 ｜ 负责人：lvpanhao ｜ 目标平台：Ascend 950PR（`ascend-950pr-9579`，28 Cube / 56 Vector）
> 当前生效实现：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/`（`_bwd_kernel.py` sha256 `604a54de…`）
> 当前生产报告：`examples/TileOPs/reports/tileops/20261201_035414_450141_MLADenseBwdOp/`（status=`passed`，correctness 10/10）
> 用途：面向讲解/汇报的完整材料，包含「30 秒版 → 技术细节 → 调优历程 → 瓶颈与结论 → 讲解提纲 / 预设问答」。

---

## 0. 30 秒 / 3 分钟速览

### 30 秒版

- **MLADenseBwdOp 是什么**：MLA（Multi-Head Latent Attention）prefill 阶段的**反向传播**，在 latent 已解压成每 head 独立的 `D_qk=192 / D_v=128` 之后，给定前向的 `q,k,v,o,lse` 与 `do`，算出 `dq, dk, dv`。
- **实现形态**：一次调用 = 6 个 device launch（`Range`×2 + `ZerosLike` + `_delta` + `_bwd` + `_dq_land`），核心是 `_bwd_kernel`（占 `T_op` 约 92–96%），采用 **Cube + Vector 混合（hybrid）编程**：5 个 GEMM 走显式 L0，逐元素 epilogue 走 AIV。
- **核心设计**：**key-stationary**——一个 block 负责 `(b, h, 96 个 key)`，`k/v/kT` 常驻 L1，沿可见的 query 块循环（`BM=64`）累加 `dK/dV`，每个 query 块用 store-atomic 向 fp32 `dq_acc` 累加 `dQ`。
- **最大的调度创新**：**A5「延迟梯度 GEMM」旋转**（v4）——把 `GB(k-1)={dV,dK,dQ}` 移到下一次迭代的 `EP(k)` 旁边，用两份静态命名缓冲（`_s0/_s1`）消掉跨 AIC/AIV 的依赖边，让 AIC 梯度 GEMM 与 AIV epilogue 重叠。仅此一项 8k 从 154.4 ms → 99.1 ms（−35.8%）。
- **当前成绩**（生产报告，单次 msprof）：

| case | T_op | MFU（cube 378 TFLOPS） | 相对最早 Stage 3 基线 |
|---|---:|---:|---:|
| ds-v3-4k bf16/fp16 | **9.999 ms** | **47.43%** | — |
| ds-v3-b2-8k bf16 | **74.441 ms** | **50.96%** | 154.4 ms → −51.8% |
| kimi-k2-8k bf16 | **18.214 ms** | **52.07%** | 38.4 ms → −52.6% |
| ds-v2-lite-3k bf16 | **3.168 ms** | **42.10%** | — |

- **全 tune case 平均 MFU = 48.00%（算术）/ 50.28%（加权）**。
- **当前结论**：`failed`（MFU < 90% 名义线）；但该线对本算子**结构上不可达**——L0B 只剩 4,096 B，五个 GEMM 的 B 操作数 118,784 B 无法双缓冲，AIC 迭代地板 = `cube 0.769 µs + B 搬运 0.418 µs + 不可隐藏 A 0.130 µs = 1.317 µs/迭代`，对应结构上限 cube share ≈ 58%，当前 8k/kimi 已到 ~0.56 cube share（结构地板的 ~95%）。
- **剩余的下一刀**：仅在**设计层改动**（换 L0B 分配/GEMM 形态/L0C 复用）或工具链能力（L0 双缓冲/更优 fixed schedule）中有意义；参数/tiling 与若干结构候选（v5、Nk=128、persistent 8k、rank-2 原子）已被实测否决。

### 3 分钟串讲（口头稿）

> “MLADenseBwd 是 MLA prefill 的反向。它的难点有三个：第一，三个输出 `dQ/dK/dV` 的归约方向不同；第二，每个 score 要做 `exp`、mask、`dS=P·(dP−delta)` 这些逐元素操作，落在 Vector；第三，Cube 和 Vector 在同一个 kernel 里交替，依赖链是 `MAD→fixpipe→AIV epilogue→scatter→MTE1→MAD`。
>
> 我们的实现是 key-stationary：一块负责一个 head 的 96 个 key，`k/v/kT` 常驻 L1，沿 query 块（64 行）循环；5 个 GEMM 全部走显式 L0 路径；`dQ` 用 store-atomic 累加到 fp32 缓冲，最后一个 launch 统一乘 scale 并 cast。
>
> 最重要的一步是 A5 旋转调度：原结构里 AIC 的梯度 GEMM 必须等 AIV 的 epilogue 写完 `P/dS`，于是 AIC 和 AIV 串行；我们把 `GB(k-1)` 拖到下一次迭代的 `EP(k)` 旁边，用两份静态版本的缓冲消掉这条 RAW 边，8k 从 154 ms 直接降到 99 ms。
>
> 之后 SIMD epilogue（`vaxpy/vexp/vcvt/vsts(PK_B32)`）把逐元素段从 SIMT 8-byte 宽度换成 64-lane 寄存器，再降 18%；接着把梯度 GEMM 顺序改成 `dQ→dK→dV` 并把常驻的 `kT` 拷贝提前，再降 4%；再把持久化 grid 按 128–200 tile/核的 band 打开，4k 再降 4.5%。
>
> 现在 8k 约 74.4 ms / MFU 51%，4k 10 ms / 47.4%，kimi 18.2 ms / 52.1%，3k 3.17 ms / 42.1%。我们卡在 L0B 容量：61,440/65,536 B 已占 93.75%，放不下 B 操作数的第二版本。按字节账，这个结构的 cube 地板大约 58% MFU，所以 90% 名义线不是这个设计族能到的；我们实测把参数、tile、持久化、rank-2 原子、v5 L0B 重排、Nk=128 等方向都试过并留了证据。”

---

## 1. 背景：MLA 反向要算什么

### 1.1 MLA 与 dense vs varlen

- MLA 是 DeepSeek-V3 / Kimi-K2 使用的注意力形态。本算子处理 **prefill 反向**，且假设 latent 已解压：每个 head 有自己的 `D_qk = 192`（`128 nope + 64 rope`）的 query/key 与 `D_v = 128` 的 value。
- **Dense**（本算子，`MLADenseBwdOp`）：固定长度请求，布局 BSHD，输入为 `[B, S, H, D]`。
- **Varlen**（`MLAVarlenBwdOp`）：变长 packed 请求（`cu_seqlens`），由另一个算子处理；两者共享同一份 GPU 源工厂 `_bwd_kernel`，并共享调优后的 `_dq_land_kernel`。

### 1.2 数学定义

对每个 `(b, h)` 与可见的 `(query m, key n)`：

```text
P[m,n]   = exp(scale * q_m · k_n - lse_m)
dP[m,n]  = do_m · v_n
dS[m,n]  = P[m,n] * (dP[m,n] - delta_m)
delta_m  = rowsum(o_m * do_m)                  # 由 _delta_kernel 预计算

dV[n,:]  = Σ_m P[m,n] * do[m,:]
dK[n,:]  = scale * Σ_m dS[m,n] * q[m,:]
dQ[m,:]  = scale * Σ_n dS[m,n] * k[n,:]
```

- 对齐方式是 **FA3 bottom-right**：query `i` 落在 key 位置 `i + (S_kv - S_q)`（`shift`），因果条件是 `n <= m + shift`（含对角）。
- `is_causal=False` 时无 mask。
- `P` 由前向的 `lse` **重算**，不复用前向概率；`delta_m = Σ_d o[m,d] * do[m,d]`。
- **数值契约**：
  - 输入 fp16/bf16，**所有 GEMM 累加器 fp32**；`P/dS` 在进入第二个 GEMM 前 cast 到输入 dtype；
  - `dK` 写回时乘 `scale` 再 cast；`dV` 直接 cast；`dQ` 只写 fp32 累加缓冲 `dq_acc`，由 `_dq_land_kernel` 统一乘 `scale` 并 cast；
  - 被 mask 的位置 `P=0 ⇒ dS=0`；`lse=-inf` 的行（看不到任何 key）梯度必须为 0 且不得产生 NaN；
  - `dQ` 跨 key-block 用 `T.atomic_add` 累加，**跨核到达顺序不确定**，因此 `dq_acc` 没有逐位可复现契约（抖动量级是 1 ulp / 数万元素中的少数）；
  - `dK/dV` 沿 query 块升序累加，**逐位可复现**；优化硬约束是 `dk/dv` 必须与基线逐位相同。

### 1.3 输入 / 输出

| 张量 | shape | dtype | 说明 |
|---|---|---|---|
| `q`、`k` | `[B, S_q/S_kv, H, 192]` | fp16/bf16 | query / key |
| `v`、`do`、`o` | `[B, S_q/S_kv, H, 128]` | fp16/bf16 | value / 输出梯度 / 前向输出 |
| `lse` | `[B, H, S_q]` | fp32 | **head-major**，自然对数 log-sum-exp |
| `delta` | `[B, H, S_q]` | fp32 | **内部中间量**（`_delta_kernel` 产出，不对外暴露） |
| `dq`、`dk`、`dv` | 同 `q`/`k`/`v` | 同输入 dtype | 三个输出 |

约束：`D_qk % 16 == 0`、`D_v % 16 == 0`；`S_kv > 0`；`sm_scale` 若给定须 `0 < sm_scale < inf`（默认 `D_qk ** -0.5`）；`lse` 必须是 head-major，token-major 会被 op 层直接拒绝；tensor 必须连续（op 做 contiguous 归一）。

> ⚠️ **4-D batch 视图**：`_bwd_kernel` 的 GM 张量使用 `(B, S, H, D)`，而不是 packed `(T, H, D)`。这是 v3 的关键修复：Ascend 的 OOB padding clamp 维度是 buffer 形状的行数，4-D 视图让尾块的 `dk/dv` store 按 **request** 裁剪，等价于 GPU 源的逐行守卫 `if n0+i < len_kv`；3-D 视图在 `B>=2` 时会把 request 0 的尾块写进 request 1 的 key 0..63，非因果实测 5/5 失败。`reshape/view` 在 host 侧是零拷贝。

---

## 2. 一次调用怎么执行（6 个 launch）

`MLADenseBwdKernel.forward` → `_run` 的 launch 序列（当前生产报告实测）：

| launch | 作用 | 4k bf16 | b2-8k bf16 | kimi-8k | 3k | 占比（8k） |
|---|---|---:|---:|---:|---:|---:|
| `Range` ×2 | 生成 `cu_seqlens_q/kv`（签名兼容，kernel 不真正使用） | 4.7 µs | 4.3 µs | 4.6 µs | 4.1 µs | ~0.0% |
| `ZerosLike` | `dq_acc = torch.zeros(q.shape, fp32)` 清零 | 207.2 µs | 959.1 µs | 206.2 µs | 47.1 µs | 1.3% |
| `_delta_main` | `delta[b,h,s] = Σ_d o*do`（fp32） | 186.7 µs | 716.1 µs | 187.9 µs | 72.2 µs | 1.0% |
| **`_bwd_main`** | **主 pass：算 `dq_acc` 累加、`dk`、`dv`** | **9,199.7 µs** | **71,159.1 µs** | **17,412.7 µs** | **2,894.6 µs** | **95.6%** |
| `_dq_land_main` | `dq = cast(fp32(dq_acc) * scale)` | 400.3 µs | 1,602.1 µs | 402.8 µs | 150.4 µs | 2.2% |
| **合计 `T_op`** | | **9,998.6 µs** | **74,440.7 µs** | **18,214.1 µs** | **3,168.4 µs** | 100% |

关键点：
- `T_op` 是**全部 launch 之和**（报告里的 `t_op_us`），不是单个最慢 kernel；报告表格的 `Latency (us)` 列其实是过滤到的 `Range` helper 的 207 µs 等，**讲解/对比一律用 `T_op`**（报告注记 `report-underreports: use t_op_us`）。
- `_bwd` 占 92–96%，其余 launch 都在访存地板上：`_dq_land` 已达 1.51 TB/s（4 B 读 + 2 B 写实测上限 1.512 TB/s），`_delta` 1.42–1.49 TB/s，`ZerosLike` 1.67–1.89 TB/s（写-only 名义峰值 1.6 TB/s 的 104–118%）。
- 为什么 `ZerosLike` 不能消掉：`dq_acc` 的每个 `(行块, head)` 会被 **1–86 个 CTA**（8k 平均约 43.3 个）原子累加，“首个写回非原子、其余原子加”在跨 CTA 时序下不成立（晚到的普通 store 会覆盖先到的原子结果，8k 实测 85% cell 越界），且破坏冻结的 store-atomic 契约用例。
- `_delta` 不能合进 `_bwd`：`delta` 是全 key 轴的 rowsum，而 `_bwd` 的 CTA 只看到自己 96 个 key；内联重算要重读 `o` 22.7 GB（约 12–15 ms）换 0.7 ms，不划算。

---

## 3. 主 kernel 算法与 tile 设计

### 3.1 任务映射（key-stationary）

- 逻辑块 = `(b, h, key_tile)`：`grid = H * B * ceil(S_kv / 96)`。
  - `ds-v3-4k`：`H=128, B=1, S_kv=4096` → `ceil(4096/96)=43` → **5,504 块**
  - `ds-v3-b2-8k`：`86 × 128 × 2` → **22,016 块**
  - `kimi-k2-8k`：`86 × 64` → **5,504 块**
  - `ds-v2-lite-3k`：`32 × 16 × 4` → **2,048 块**
  - smoke：`6 × 8 × 1` → **48 块**
- 每个 block 常驻加载 `k_s (96,192)`、`v_s (96,128)`、`kT_s (192,96)`（L1）；`dk_f/dv_f` 由 L0C 累加器跨 query 循环保留。
- query 循环区间由因果剪裁：`loop_st = max(0, (n0 - shift)/64)`，`loop_ed = ceil(S_q/64)`；每个 query 块 `BM=64`。
- 每个 block 内部循环：装载 `q/do`（以及转置版本 `qT/doT`）、`lse/delta` → 算 `s`、`dP` → Vector epilogue → 算 `dV/dK/dQ`。
- 分核策略：逻辑块超发、硬件按波次动态派发（因果下块间工作量差达 86 倍，动态派发天然负载均衡；固定 28 核静态切分会引入长尾）。**例外**：perf6 引入经验 band——tiles/core ∈ `[128, 200]` 时用 28 块持久化 grid（见 §5）。

### 3.2 Tile 形状与理由

| 参数 | 值 | 理由 |
|---|---:|---|
| `block_n`（key 方向，`_BN`） | **96** | L1 填充的摊薄杠杆：每 query 行要读 `q,qT,do,doT = 1280 B`，按 key 块重复 `S_kv/block_n` 次；64→96 把总 L1 填充从 171.8 GB 降到 116.6 GB（−32%）。再往上受 L0 容量夹住（Nk=128 会溢出，实测 +11%）。 |
| `block_m`（query 方向，`_BM`） | **64** | `dq_c = 64×192×4 = 48 KiB`；`dV/dK` 的 K=64 让 MAD 的 K 分块不退化；半区向量段 `48×64` 每 lane 2 元素，编译成 `float2` 无尾 lane；SIMD epilogue 一行 64-lane fp32 寄存器恰好等于一个 key 行的全部 query 列。 |
| 分形对齐 | 16 的倍数 | `D_qk=192=12×16`、`D_v=128=8×16`、`96/64` 均对齐 Cube 16×16 与 DMA 32B。 |

### 3.3 五个 GEMM（每迭代）

| 名称 | 表达式（形状） | 输出累加器 | FLOPs/迭代 | 关键操作数 |
|---|---|---|---:|---|
| `s` / `st` | `k (96,192) @ qᵀ (192,64)` | `st_c (96,64)` fp32 | 2.36 M | `k` 常驻 L1/L0A；`q` |
| `dP` / `dpt` | `v (96,128) @ doᵀ (128,64)` | `dpt_c (96,64)` fp32 | 1.57 M | `v`；`do` |
| `dV` | `P (96,64) @ do (64,128)` | `dv_c (96,128)` fp32 | 1.57 M | `P=p16`（Vector 产出）；`doT` |
| `dK` | `dS (96,64) @ q (64,192)` | `dk_c (96,192)` fp32 | 2.36 M | `dS=dsT`；`qT` |
| `dQ` | `dSᵀ (64,96) @ k (96,192)` | `dq_c (64,192)` fp32 | 2.36 M | 复用同一 `dsT`，`transpose_A=True` 走 MTE1 转置；`kT` 或 `k` |

- 合计约 **10.22 MFLOP/迭代**。
- 全为显式 L0 路径：`T.alloc_l0a/l0b` + 每次 GEMM 前 `T.copy(L1→L0)`（L1 operand 路径与显式 L0 buffer 在同 kernel 会互相覆盖，设计选显式 L0）。
- **`dS` 只存一份**（`dsT_s0/s1`）：dK 作为 A 消费，dQ 用 `transpose_A=True` 同一 tile，转置由 `asc_copy_l12l0a_transpose` 在 MTE1 完成，省掉 strided Vector 侧拷贝。
- `qT/doT` 是必需的：同一份 L0B 拷贝不能同时被 `transpose_B=True` 和 `False` 的 GEMM 共用（工具链报 `Get different layout`）；所以 `q`/`do` 与 `qᵀ`/`doᵀ` 各存一份。
- `dq` 用 `T.set_atomic("add","float32")` → `asc_copy_l0c2gm` 单条跨步区域原子写回，然后 `set_atomic_none()`。

### 3.4 2-tile 合并 epilogue（Vector 侧）

- `dual_copy` 把 `st_c` / `dpt_c`（96×64 fp32）按 96 行 2:1 分给两个 AIV；每个 AIV 持 `48×64`（`_HN=48`），`sid = asc_get_sub_block_id()` 决定身份。
- **快路（fast arm）**：块完全在因果可见区（`n0+96 <= S_kv`、`m0+64 <= S_q`、`n0+95 <= m0+shift` 等条件），无需 mask：
  - 早期是 `T.SimtVF` 逐元素 `exp` + `mul/sub`；**perf4 改为 `T.SimdVF` 64-lane**：
    一行 = 64 个 fp32 = 一个 2048-bit 寄存器；`vaxpy` 融合参数（避免 mul+sub 的 1 ulp 差异，`dk/dv` 才能逐位）、`vexp`、`vcvt(ROUND_R)`、`vsts(PK_B32)` 窄化打包落盘；`vld` 读 `st_u/dp_u`，`lse` 在循环外提出。
  - 效果：`aiv_vec_ratio` 从 ~88% 降到 ~28%，8k/4k/kimi/3k 全面 −9.7%~−18%，见 §7。
- **masked arm**（对角/边界块）：保留 `T.SimtVF(threads=128)`，位与 `bits & -pred` 做精确零掩码（不用乘法，避免 `nan*0=nan`），并保留 `gi < S_kv`、`gj < S_q` 的越界收口。
  - **2026-12-01 修复**：masked epilogue 的 `dsT_u` 对不可见行改为显式写 0，修掉 `S=97 H=127` 等尾几何 `dk` 单 head 整块 NaN（生产几何干净所以之前没有暴露）；`dk/dv` 逐位不变，性能 +0.3–0.7%。
- 规格：`st_u/dp_u/p16_u/dsT_u` 每个 AIV 一套；epilogue 在 AIV 上把 `P` 转成 `p16_u`、`dS` 转成 `dsT_u`，再经 `T.copy` 回 L1 的 `pT_s/dsT_s` 给 AIC 的 `dV/dK/dQ`。

---

## 4. 核心调度：A5 旋转（v4）与静态双版本

### 4.1 原结构的问题

v3 冻结结构的迭代顺序是：

```text
F(k) → GA(k) → EP(k) → GB(k)     # F=装载, GA=s/dP, EP=Vector epilogue, GB=dV/dK/dQ
```

`EP(k) → GB(k)` 是 **RAW** 依赖（AIC 的梯度 GEMM 必须等 AIV 写完 `pT/dsT`），于是 AIC 的 `mad`、`fixpipe`、AIV 的 `epilogue`、MTE1 搬运形成一条串行链。Stage 3 实测 AIC 五管道忙时之和 2.822 µs ≈ 每迭代 2.944 µs，**几乎零重叠**；`mad` 已经到峰值（13.32 TF/s/核）但 MFU 只有 24.6%。

### 4.2 A5 旋转的做法

```text
half body(k, version v) = F(k) → GA(k) → EP(k) → GB(k-1, read 1-v)
```

- 把梯度 GEMM `GB(k)` 延迟到下一次迭代，与 `EP(k+1)` 并行；
- **两份静态命名缓冲**（`*_s0` / `*_s1`，共 6 组：`q/qT/do/doT/pT/dsT` + `lse/delta`），因为 `T.gemm` 的 L0 operand region 原点必须静态，不能用运行期奇偶索引；
- 用 `T.serial(n_half)` 循环 + Python 级 **2-tile 静态展开**（`kq_a` 半体 A / `kq_b` 半体 B），第一次迭代没有 lagged `GB`，`clear_accum` 移到 `kq-1 == loop_st`，`dq` 写到 `(kq-1)*64`，循环末尾按 `n_it % 2` 做 drain（缺失 drain 会丢最后一个 query 块的 dK/dV）；
- **为什么不用 `T.Pipelined` / `num_stages`**：证据有四条——(1) 调度器在本 kernel 上 `Z3 unsat` 后退化成拓扑序，手工 `order=`/`stage=` 被忽略；(2) 版本化只作用于“装载目的地”，下标绑定当前迭代，**无法表达滞后一迭代的消费者**；(3) 机制层：`EP(k)→GB(k)` 是 RAW，加版本只放宽 WAR，对 RAW 无效；(4) 实测 13 个参数/配置分支最好 −0.95%，全在 ±3% 噪声内。
- 关键依赖：`GB(k-1)` 读 `pT_s` 的版本 A，`EP(k)` 写 `pT_s` 的版本 B → 依赖边不再存在（WAR 被两版本消掉）。

### 4.3 各版本演进与缓冲身份

| 版本 | 关键变化 | 8k T_op | MFU(8k) |
|---|---|---:|---:|
| 迁移直译（pre-Cube） | 纯 Vector 实现，慢 2.6–3× | ~455 ms（event 口径） | ~8% |
| **Cube 化重设计（v3 冻结）** | 5 个 GEMM 显式 L0 + `trans_A` 复用 `dS` + `Nk=96/BM=64` + 2-tile 合并 epilogue + 4-D batch 视图 | **154.4 ms** | 24.6% |
| **v4 / A5 旋转** | 延迟梯度 GEMM + 静态双版本 + drain 奇偶 | **99.1 ms**（−35.8%） | 38.3% |
| v4 + perf2 c11 | `st_u/dp_u` 双版本 + `a_p` 独立 L0A（dV 的 A 操作数不再和 dK/dQ 共用 `a_k`） | 94.2 ms（−4.9%） | 40.3% |
| v4 + perf4 SIMD epilogue | 快路 epilogue 向量化（`vaxpy/vexp/vcvt/vsts`） | 77.3 ms（−18.0%） | 49.1% |
| v4 + perf4 + aic-1 order | `_gradients` 顺序改 **dQ→dK→dV** + `kT` 拷贝提前进 `s` MAD 窗口 | 74.0 ms（−4.2%） | 51.2% |
| v5 L0B 常驻/三槽 chunk | 设计探针承诺 −8%，但真实部署体 **+23–29% 回归** → **已回滚** | 73.9 ms（回滚） | 51.3% |
| perf6 banded persistent | tiles/core ∈ [128,200] 时 28 块持久化 | 8k 持平；4k −4.5% | 51.0–51.2% |
| perf7–perf9 | rank-2 原子、`T.serial(1)`、persistent 全开、Nk=128 均无收益/回退 | 部署件不变 | — |
| **当前生效（含 dkfix）** | 上述之和 + masked epilogue NaN 修复 | **74.4 ms** | **51.0%** |

> 注：表中 8k 数字来自不同窗口，跨窗口设备态漂移 0.2–2%，同轮比较用交错 A/B；表中混合了历史/最终，只用于讲趋势。

### 4.4 `_delta` 与 `_dq_land` 两个辅助 kernel

- **`_delta_kernel`**：`delta[b,h,s] = Σ_d o*do`（fp32）；一维 grid，每核一个 `(b,h)` 行片，`T.Pipelined` 两 UB 版本；128-lane 向量 `vld→vcvt→vmul→vadd→vcadd→vsts`；`S % R != 0` 用静态 `nlast` 尾段。实测 1.42–1.49 TB/s 贴上地板，占总调用 1–2%。
- **`_dq_land_kernel`（已调优）**：`dq = cast(fp32(dq_acc) * scale)`，纯 4B 读 + 2B 写流。
  - 原始实现按「1 head × 64 行」切 block，GM run 仅 768 B，实测 1.448 TB/s；
  - 调优后改为 **`hp=16` 个相邻 head × `rows=6` token** 的 tile（GM run 12 KB、相邻 tile 沿 head 连续）、`versions=2`，`vld→vmuls→vcvt(part=0)→vsts(PK_B32)` 单条 SIMD 链；
  - 4k 416.6→400.6 µs，8k 1636→1601 µs；**达到 1.51 TB/s 的读+写地板**（独立 flat probe 上限 1.512 TB/s）；`dq` 与 golden 逐位一致。`D_qk` 不是 64 倍数的边界（96/144）保留原始 1-head 64-padded 路径。

---

## 5. 资源预算与容量墙

当前部署件（per AIC / per AIV）：

| 资源 | 用量 | 占比 | 关键组成 |
|---|---:|---:|---|
| **L1** | 311,296 B / 524,288 B | 59.4% | 常驻 `k_s 36,864 + v_s 24,576 + kT_s 36,864 = 98,304`；双版本 query 操作数 `2 × (q 24,576 + qT 24,576 + do 16,384 + doT 16,384 + pT 12,288 + dsT 12,288) = 212,992` |
| **L0A** | **61,440 / 65,536 B** | **93.75%** | `a_k (96,192)=36,864`（k/v/dsT）+ **`a_p (96,64)=12,288`（pT，perf2 解耦）** + `a_t (96,64)=12,288`（dQ 的 trans_A） |
| **L0B** | **61,440 / 65,536 B** | **93.75%** | `b_lo (64,192)=24,576`（q/do）+ `b_hi (192,96)=36,864`（qT/doT/kT），**仅剩 4,096 B** |
| **L0C** | 221,184 / 262,144 B | 84.4% | `st_c 24,576 + dpt_c 24,576 + dq_c 49,152 + dk_c 73,728 + dv_c 49,152` |
| **UB（每 AIV）** | ~154,624 / 253,952 B | 60.9% | `st_u0/1, dp_u0/1` 各 12,288（perf2 双版本）、`p16/dsT`、`tail_u/tailv_u`、`out_k/out_v`、`lse/delta` |

### 5.1 为什么 90% MFU / 高利用率在这里达不到

**L0B 是硬墙**：
- 每迭代 5 个 GEMM 的 B 操作数总计 **118,784 B**：`384·Mq(q) + 256·Mq(do) + 256·Mq(doT) + 384·Mq(qT) + 384·Nk(kT)`；
- 当前 L0B 用量 61,440 B（`b_lo 24,576 + b_hi 36,864`），只剩 4,096 B；任何一块 B 操作数的第二版本（最小也要 `b_hi` 36,864 或 `b_lo` 24,576）都放不下；
- 因此每个迭代的 `B 拷贝 → mad` 是硬串行：AIC 地板 ≈ `cube 0.769 µs + B/MTE1 0.418 µs + 不可隐藏 A 0.130 µs = 1.317 µs/迭代`；
- 这个地板下 **cube 忙时占比上限 ≈ 0.769 / 1.317 = 58.4%**，再扣辅助 launch（4–8%）和边界块/固定开销，**该结构的 MFU 上限约 56%**；
- 当前 8k/kimi 实测 `us/迭代 ≈ 1.39–1.43 µs`、cube share 0.56，**已经贴近这座结构地板（~95%）**，因此 `failed` 对 90% 名义线不是“还没调好”，而是**设计族上限**。

### 5.2 已尝试的“绕墙”结构路线的结论

| 路线 | 容量/实测结论 |
|---|---|
| `Nk 96→64` | L0B 仍放不下第二版本（`2×24,576 + 24,576 = 73,728 > 65,536`），迭代 ×1.488，总 MTE1 变差 |
| `Nk 96→48/32` | 48 时 `b_hi` 可双版本，但迭代 ×1.99 → 总 MTE1 53.4 ms > cube 39.0 ms；48/32 还会把 grid 支持 shape 砍半 |
| `Mq 64→128` | L0B 需 67,584（Nk=48）溢出；Nk=32 才 61,440 但 MTE1 +45% |
| `kT` 常驻 L0B | 36,864 常驻后剩余 28,672 < `q+do` 40,960，单独不可行 |
| **v5：`kT→k` 常驻 + `(64,64)` 三槽 chunk 池** | 设计探针每迭代 −8.1%，但**真实部署体生产报告 +23–29% 回归**（8k 73.9→95.1 ms）→ **已回滚**；原因：chunk/mad 对从 10/5 变 18/11，设备侧 flag 高水位，编译器调度插入大量同步；探针与真实体的编译形态不一致 |
| `Nk=128` 最小原型 | 能编译、精度全过，但 8k **+11.13%**：为塞进 L0 被迫 st/dP 共 L0C、dV 走 a_k、dQ 拆两段，AIC 流水被串行化（cube_share 0.558→0.483） |
| `block_n=80/112` | 被编译断言（`nd2nz ROWS % 16`）或 L0C 容量挡死；且改累加边界会破坏 `dk/dv` 逐位 |
| query-stationary / 拆两个 kernel | 需重算 s/dP，FLOPs ×1.4（cube 39→55.7 ms），且破坏三 launch 契约 |
| persistent / 28 块全开 | 8k 786 tile/核 时 L2 close-hit 97.7%→93.1%，MTE2 效率降 10%，**+1.09% 回退** → 仅 128–200 tile/核 band 打开（4k 得益 −4.5%，3k +0.4%） |
| rank-2 跨步原子 | 生产 4-D 原子目标已 lower 成单条 `asc_copy_l0c2gm` 跨步区域，无收益 |
| 块尾 SIMD | 生产几何 −1.3~−3.8%，但在尾几何触发 `dk` NaN（`0x7fff` 残留），带守卫版也失败 → 回滚 |

---

## 6. 当前性能与全 case 平均

### 6.1 生产报告逐 case（`20261201_035414_450141_MLADenseBwdOp`）

| case | B/S/H | dtype | T_op | 理想 FLOPs 下界 @378 TFLOPS | MFU | MBU（参考） |
|---|---:|---|---:|---:|---:|---:|
| ds-v3-4k | 1/4096/128 | bf16 | 9,998.6 µs | 4.74 ms | 47.43% | 8.40% |
| ds-v3-4k | 1/4096/128 | fp16 | 9,998.6 µs | 4.74 ms | 47.43% | 8.40% |
| ds-v3-b2-8k | 2/8192/128 | bf16 | 74,440.7 µs | 37.93 ms | 50.96% | 4.51% |
| kimi-k2-8k | 1/8192/64 | bf16 | 18,214.1 µs | 9.48 ms | 52.07% | 4.61% |
| ds-v2-lite-3k | 4/3072/16 | bf16 | 3,168.4 µs | 1.33 ms | 42.10% | 9.94% |

指标口径：
- 类别 `compute`，**MFU** 为正式指标；分母 `378 TFLOPS`（cube bf16/fp16 名义峰值，实测 matmul 370.5）。
- 算术平均 MFU = **48.00%**；加权 MFU（总 FLOPs / 总 T_op / 378） = **50.28%**。
- 报告 `status=passed`，correctness **10/10**，invalid=0、blocked=0、profiler_valid 5/5。
- 主 case（8k）MFU 50.96%，相对 `mfu` 目标 90% 判 `failed`（验收类别给 compute 统一 90%，对本算子不可达，见 §5.1）。

### 6.2 与最早的对比

| 阶段 | 8k T_op | 4k T_op | kimi T_op | 3k T_op |
|---|---:|---:|---:|---:|
| 迁移直译（pre-Cube） | ~455 ms | — | ~113.8 ms | ~16.6 ms |
| Cube 化（v3） | 154.4 ms | 20.57 ms | 38.42 ms | 6.30 ms |
| v4 A5 旋转 | 99.1 ms | 13.61 ms | 24.86 ms | 3.75 ms |
| perf2 c11 | 94.2 ms | 13.18 ms | 23.77 ms | 3.71 ms |
| perf4 SIMD epilogue | 77.3 ms | 11.08 ms | 19.47 ms | 3.34 ms |
| perf4+aic order | 74.0 ms | 10.43 ms | 18.24 ms | 3.15 ms |
| 当前（dkfix 后） | **74.4 ms** | **10.00 ms** | **18.21 ms** | **3.17 ms** |

> 每行来自对应窗口的生产报告/调优实测；跨窗口有 0.2–2% 机器态漂移，趋势可信。

### 6.3 精度 / 正确性

- 生产报告：pytest correctness **10/10 passed**（含 smoke bf16/fp16、S=200、S_q/S_kv 不等、非因果、自定义 scale 等）；`avg_max_abs_err = 1.32e-02`。
- 文件内分层：L0 **33/33**、L1 **8/8**、L2 **4/4**、boundary **10/10**（`604a54de` 最终版 `L0 max_diff=0.078373`、`L1 0.112534`）。
- 硬契约：`dk/dv` 与冻结 v3 逐位相同（多轮 parity）；`dq` 仅在 store-atomic 顺序抖动量级内（生产基线自比也有数千元素越界，改动后 0 越界或同量级）。
- `verify_equiv`/v4 rotation parity：v4 vs v3 `dk/dv` max_ulp=0，100% 逐位。
- 2026-12-01 修复：`dk` 单 head 尾块 NaN（原因：masked epilogue 对不可见 query 行未显式写 0，尾几何 `S=97/193 H=127` 触发）；修复后尾几何非有限 cell=0，`dk/dv` 逐位不变。

---

## 7. 优化历程（按轮次）

| 轮次 / 任务 | 起点 → 结果（8k / 4k / kimi / 3k） | 采纳手段 / 关键结论 |
|---|---|---|
| **Stage 3 / Cube 重设计（v3）** | ~455 ms → **154.4 / 20.57 / 38.42 / 6.30 ms** | 纯 Vector → Cube+Vector：5 个 GEMM 显式 L0、`trans_A` 复用 `dS`、`Nk=96/BM=64`、2-tile 合并 epilogue、4-D batch 视图修复跨 request 覆盖；AIC 五管道几乎串行 |
| **设计修订 v4 / A5 旋转** | 154.4 → **99.1 ms**（−35.8%） | 延迟梯度 GEMM `GB(k-1)` + 静态双版本 + 2-tile 展开 + drain 奇偶；把跨 AIC/AIV 的 RAW 边消掉；4k/kimi/3k −34~−40% |
| **perf1**（Stage 4 第 1 轮） | 154.2 → 152.6 ms（最好 −1%） | 13 个参数/配置分支全部 ±3% 噪声内（最好 c12 `num_stages=4+pT/dsT` 2 版本 −0.95%）；产出 `[DESIGN_LIMIT]` 推动 v4；确认 `mad` 已峰值、残差是依赖链 |
| **perf2** | 99.0 → **94.2 ms**（8k −4.9%，4k −3.2%，kimi −4.3%） | ① `st_u/dp_u` 按 half body 双版本（消 `fixpipe(k+1)→EP(k)` WAR，UB +24 KB）；② `a_p` 独立 L0A 装 dV 的 pT（不再和 dK/dQ 共用 `a_k`）；L0A 61,440/65,536 |
| **perf3** | 94.1 ms，无新改动 | 区域诊断：`wall = 1.265·n_it + 6.78 µs`（4k 5504 块）；epilogue 算术 0.316 µs/it 是墙；p1 nomath 证明 4k 可达 11.1 ms；但 `vpack` bf16 不导出等 API 结论错误判死（下一轮推翻） |
| **perf4** | 94.2 → **77.3 ms**（4k −15.9%，kimi −18.1%，3k −9.7%，8k −18.0%） | **SIMD 快路 epilogue**：`T.SimdVF` 64-lane，`vaxpy`（FMA 保证逐位）/`vexp`/`vcvt(part=0)`/`vsts(PK_B32)`；`aiv_vec_ratio` 88%→28%；**证伪 perf3 的“SIMD 不可表达”**（`PK_B32` 稠密打包可行）；目标全达成 |
| **aic_perf1** | 77.3 → **74.0 ms**（8k −4.2%，4k −5.8%，kimi −6.3%，3k −5.9%） | 消融探针：L2/HBM 不是墙，`kT` L1→L0 拷贝值 7.3%，dq 原子不是成本；把 `_gradients` 顺序改 **`dQ→dK→dV`**（dQ 的 B 是唯一与迭代无关的 `kT`，提前进 `s` MAD 窗口）+ `kT` 拷贝进一步提前；P2/p3 等无收益 |
| **dqland_perf1** | `_dq_land` 4k 416.6→400.6 µs（−3.7%） | head 分组 tile `hp=16/rows=6/v=2`，GM run 768B→12KB，达到 1.51 TB/s 读+写地板；`dq` 逐位一致 |
| **aux_perf1** | 无改动 | 验掉消 `ZerosLike`（首个非原子写在 1–86 个 CTA 下会被覆盖，8k 85% cell 越界，且破坏 store-atomic 契约）、合并 `_delta`（全 key 归约，内联要重读 22.7GB）；三个辅助 launch 均已在地板 |
| **设计 v5 + Stage 5 轮** | 73.9 → 95.1 ms（**+23~29%**），**回滚** | v5 设计（`k` 常驻 L0B + `(64,64)` 三槽 chunk 池）探针 −8.1%，但真实部署体因拷贝/mad 对数翻倍、调度同步增多严重回归；回滚到 `51dc0e81` |
| **perf5** | 74.4 → 73.4 ms（8k −1.3%，4k −2.9%）**后被回滚** | 块尾（dk/dv cast+写回）SIMD 化：2.23→0.67 µs/块；生产几何全过，但尾几何 `S=1008` 等 `dk` 出现 `0x7fff` 残留 NaN；带守卫版本仍失败 → **整轮回滚**，生产恢复 74.2 ms；教训：边界优化必须先做“尾几何扫描” |
| **perf6** | 74.2 → 74.35（8k 平） / 4k **−4.5%** / kimi −0.6% / 3k +0.4% | banded persistent：tiles/core∈[128,200] 时 28 块持久化 + round-robin（4k：196 tile/核；8k：786 tile/核 走普通 grid，因 L2 复用窗口丢失 MTE2 效率降 10%）；外加 NaN 守卫（`dsT` 写 0）与编译期持久化缓冲外提 |
| **perf7** | 无收益 | rank-2 跨步原子目标：设备码与生产逐字相同（早已 lower 成单条 `asc_copy_l0c2gm` 区域原子）；杠杆判死 |
| **perf8** | 无收益 | 证明 `T.serial(1)` 被 lower 折叠，改 trace-time `range(1)` 设备码逐字相同；3k 持久化任何切分都 +5~7% → 关闭 |
| **perf9** | 无采纳 | P0-b 8k 28 块持久化：MTE2 +9.9%，L2 close-hit 97.7%→93.1%（缓存窗口问题），+0.92%，不采纳；P0-a Nk=128 最小原型：编译/精度过但 **+11.13%**（L0 容量逼迫复用，流水串行化）；交付=部署体 |
| **dkfix（2026-12-01）** | 74.22 → **74.44 ms**（+0.29%，kimi 18.13→18.21，4k 9.95→10.00，3k 3.15→3.17） | 修复 masked epilogue 对不可见行未显式写 0 的 `dk` NaN；生产 10/10、尾几何非有限 0、`dk/dv` 逐位；是正确性必需的小回退 |

### 7.1 历次“大收益”排序

| 手段 | 相对收益（8k） | 本质 |
|---|---:|---|
| Cube 化（纯 Vector→显式 L0 五 GEMM） | ~3× | 用上 Cube 硬件 |
| **v4 A5 旋转调度** | **−35.8%** | 消除 AIC/AIV 跨迭代串行依赖 |
| **perf4 SIMD epilogue** | **−18.0%** | 256 B/指令的向量宽度 vs SIMT 8 B |
| **perf2 双版本 + `a_p`** | **−4.9%** | 去掉剩余 WAR 边 + 解耦 L0A 冲突 |
| **perf4+aic order（`dQ→dK→dV` + kT 提前）** | **−4.15%** | 顺序即优化：把常驻操作数搬进 MAD 空窗 |
| perf6 banded persistent（4k） | −4.5% | 摊薄块间固定开销（受 L2 窗口限制） |
| `_dq_land` tile 改 head 分组 | −3.7%（辅助 kernel） | 提高 GM run 长度贴 1.51 TB/s 地板 |

---

## 8. 已采纳与已否决清单（讲解时可直接引用）

### 8.1 已采纳（当前生效件包含）

1. **Cube 化**：5 个 GEMM 显式 L0；`dS` 单份 `trans_A` 复用；`Nk=96/BM=64`；4-D batch 视图（per-request 写回）。
2. **A5 旋转**：`F→GA→EP→GB(k-1)`，6 组双静态版本（`_s0/_s1`），2-tile 展开、drain 按 `n_it` 奇偶。
3. **perf2**：`st_u/dp_u` 双版本 + 独立 L0A `a_p`（dV 的 A 操作数）。
4. **perf4 SIMD epilogue**：快路 `T.SimdVF` 64-lane：`vaxpy`（FMA 逐位）/`vexp`/`vcvt(ROUND_R)`/`vsts(PK_B32)`；保留 masked SimtVF arm（含精确零位与越界守卫）。
5. **aic-1 order**：`_gradients` 顺序 `dQ→dK→dV`，并把 `kT_s→b_hi` 提前到 `s` MAD 窗口。
6. **perf6 banded persistent**：`tiles/core ∈ [128,200]` 时 `grid=28` + round-robin；L1/L0/UB 缓冲声明在任务循环外，实现跨 key-tile 的 k/v/kT 填充重叠；缓冲地址与编译产物满足非回退。
7. **dkfix**：masked epilogue 的 `dsT` 对不可见行显式写 0（消除尾几何 NaN）。
8. **`_dq_land` 调优**：`hp=16, rows=6, versions=2`，head 分组 tile，达到 1.51 TB/s 地板；`dq` 逐位不变。
9. **零拷贝 4-D 视图 + `.view()`**：host 侧元数据操作，不复制。

### 8.2 已实测否决 / 已回滚（避免重复试）

| 方向 | 结论 / 数字 |
|---|---|
| `num_stages` / 版本标注 / 手工 `order=`/`stage=` | Z3 unsat 退化拓扑序；13 个参数分支都 ±3% 内（最好 −0.95%） |
| `T.Pipelined` 与手写 lag-1 混用 | 版本下标绑定当前迭代，无法表达滞后消费者；只能显式静态双版本 |
| `Nk=64/48/32` | L0B 双缓冲仍放不下或总 MTE1 变差（48/32 迭代数 ×1.99/×2.99） |
| `Mq=128` | L0B 放不下，Nk=32 才装下但 MTE1 +45% |
| `kT` 常驻 L0B | 36,864 常驻后余 28,672 < `q+do` 40,960 |
| **v5：k 常驻 + 三槽 chunk** | 设计探针 −8.1%，真实部署体 **+23–29% 回滚**（同步/调度代价吃掉收益） |
| **`Nk=128` 原型** | 编译/精度过，8k **+11.13%**（st/dP 共 L0C、dV 走 a_k、dQ 拆两段导致流水串行） |
| persistent 全开（含 8k 786 tile/核） | 8k +1.09%（L2 close-hit 掉 4.7pt，MTE2 效率 −10%）；3k 任何持久化 +5~7%；仅 128–200 band 保留 |
| rank-2 跨步原子 | 设备码逐字相同（早已是单条跨步区域原子），无收益 |
| 消 `ZerosLike` / 首个写非原子 | 1–86 个 CTA 写同一 `(行块, head)`，晚到普通 store 覆盖原子结果：8k 85% cell 越界，破坏 P5 原子契约；不可采纳 |
| 合并 `_delta` 进 `_bwd` | delta 是全 key 轴 rowsum；内联需重读 `o` 22.7GB≈12–15ms 换 0.7ms |
| 块尾 SIMD cast | 生产几何 −1.3~−3.8%，尾几何 `dk` 出现 `0x7fff` 残留 NaN；带守卫版也失败 → 回滚 |
| 16 列窄条绕 nd2nz scatter | dk/dv 非逐位（错误） |
| `gpu warp policy` / swizzle 手写 | 平台布局由后端推导，手写会与 fractal 推导冲突 |
| 乘法掩码 `x*cond` | `nan*0=nan`，不满足“不可见位置精确 0” |
| 1 个 block 做多 key-tile（除 band） | 见 persistent 结论；8k 反向 |
| 降低 L0C/UB 复用以换 Nk=128 等 | 强制复用打散 AIC 流水，实测 +11% |

---

## 9. 当前瓶颈与下一步（给决策者）

### 9.1 瓶颈定量

- 主 pass 迭代地板 `1.317 µs/迭代`（`cube 0.769 + B MTE1 0.418 + 不可隐藏 A 0.130`）；当前实测 `us/it ≈ 1.39–1.43`，剩余 5–8% 是块固定开销、尾块/边界与调度残留。
- 每迭代端口字节：A 操作数 98,304 B + B 操作数 118,784 B = **217,088 B** 经 MTE1；B 操作数因 L0B 单版本无法与 MAD 重叠。
- 块固定成本约 **6.8 µs/块**（`wall ≈ 1.265·n_it + 6.78 µs`，4k 定标；含块首 k/v/kT 装载 98 KB ≈ 0.5 µs、块尾 dk/dv cast+写回、init/ramp/drain）→ 8k 上摊成 ~5.8% 的实现开销；perf5 的块尾 SIMD 可减 ~1.5 µs/块但正确性失败未采纳；persistent 在 4k band 可减 −4.5%，在 8k 反向（L2）。
- 辅助 launch 合计 4.3–8.5%：其中 `ZerosLike` 1.3–2.1%，`_dq_land` 2.2–4.7%，`_delta` 1.0–2.3%；都已在地板/契约必需。

### 9.2 还可以往哪走（按成本 / 风险）

1. **设计层（唯一有意义的大方向）**：重新设计 L0B 使用形态，使 B 操作数的 `copy→mad` 串行被打破——例如不同的 GEMM 形态（合并/拆分 96×192 与 96×128）、在不同 tile 下允许 L0B 双缓冲、或让 `q/do` 与 `dp/dk/dv` 的 B 操作数跨迭代复用。需要 Stage 1 设计修订 + 完整预算/探针；有 90% 目标需要超过结构上限，必须重写设计族而不是调参。
2. **块固定开销**：块首 k/v/kT 装载与块尾 dk/dv 写回的跨块重叠（persistent 只在 128–200 tile/核 band 有效；若解决 8k 的 L2 复用窗问题，可能进一步摊薄）；块尾 SIMD 的正确性（需要定位 `0x7fff` 残留根因，带守卫已被证伪）。
3. **工具链能力**：L0B/L0C 的循环版本化/调度器支持（现在 Z3 unsat 退化），或允许一个 L0B 操作数矩阵被 `transpose_B=True/False` 两种读取；这些是能力缺口而非设计可解。
4. **口径/验收**：`failed` 是 90% 名义线导致；建议在验收里对“多小 GEMM 的 attention backward”注明结构上限或采用相对基线/结构地板口径。

---

## 10. 团队验收状态与限制

- 交付包：`/tmp/opencode/aca/03-算子交付/MLADenseBwdOp/`（MANIFEST.yaml / 验收报告.md / kernel / perf / precision / tests）。
- 判定：`failed`（correctness 10/10、precision 最差 `rel_err 0.0312 < 0.05` 通过；性能 MFU 50.96% 主 case 未过 90%）。
- `TileOPs-ascend950` 落点：**未落点**（待单独集成）；集成包 `mla_dense_bwd_kernel` 已有，但未注册到上游 `TileOPs-ascend950` 交付目录（与 SharedExpert / MLA varlen forward 不同）。
- 数据限制：
  - 生产报告是**单次** msprof（仓规要求 3 次中位未补）；
  - 精度对比是 PyTorch golden，**无 GPU 持平对照**（正式豁免/对标证据缺口）；
  - 多轮调优中的对比多用同窗口交错 A/B，但跨会话存在 0.2–2% 机器态漂移；历史绝对数字不能直接横比。
- `dk/dv` 逐位是硬约束；`dq` 是 store-atomic 顺序抖动，不逐位（与 GPU 语义一致），不得误判为回归。

---

## 11. 讲解提纲（建议 12–15 分钟）

| 时间 | 内容 | 要点 / 可讲的数字 |
|---:|---|---|
| 0–1 min | **一句话定位** | MLA prefill 反向（潜变量已解压的 BSHD dense）；三个输出 `dq/dk/dv`；一次调用 6 个 launch，`_bwd` 占 95% |
| 1–3 min | **数学公式与契约** | `P=exp(scale·qk−lse)`、`dS=P(dP−delta)`、`dV=ΣP·do`、`dK=scale·ΣdS·q`、`dQ=scale·ΣdS·k`；fp32 累加、`dq_acc` store-atomic、`dk/dv` 逐位、4-D 视图防跨 request |
| 3–5 min | **Kernel 结构** | key-stationary、`grid=H·B·ceil(S_kv/96)`、`BM=64/BN=96`、5 个 GEMM、2-tile 合并 epilogue、L1/L0A/L0B/L0C/UB 预算（重点：L0B 61,440/65,536） |
| 5–8 min | **调度创新 A5 旋转** | 画 `F→GA→EP→GB(k-1)` 时序图；讲 RAW→双静态版本；为何 `T.Pipelined` 不行（Z3 unsat / 版本绑定当前迭代）；8k 154→99 ms |
| 8–11 min | **调优历程** | SIMD epilogue −18%；`st_u/dp_u` 双版本+`a_p` −5%；`dQ→dK→dV` + kT 提前 −4%；banded persistent −4.5%（4k）；v5 / Nk=128 / persistent 8k 被否决 |
| 11–13 min | **性能结果与瓶颈** | 5 case 表（8k 74.4 ms / 51.0%，全 case 均值 48%）；L0B 容量墙、迭代地板 1.317 µs、结构 MFU 上限 ~56%；辅助 launch 已在地板 |
| 13–15 min | **结论与下一步** | `failed` 是 90% 名义线 + 结构上限；需要设计层重排 L0B 或工具链能力；当前交付正确性 10/10，建 4k/8k 优化每一步有实测证据；Q&A |

### 讲解时的“三张图”（可在白板/PPT 画）

1. **数据流 / 5 GEMM 图**：`k/v/kT`（常驻 L1）→ `s`,`dP` → Vector `P,dS` → `dV,dK,dQ`。
2. **A5 旋转时序图**（迭代 k 与 k-1 重叠）：

   ```text
   iteration k-1:  F(k-1) → GA(k-1) → EP(k-1) → GB(k-2)
   iteration k  :  F(k)   → GA(k)   → EP(k)   → GB(k-1)   ← AIC 的 dV/dK/dQ(k-1) 与 AIV 的 EP(k) 重叠
                       └──── AIC ────┘   └── AIV ──┘
   ```

3. **L0B 容量条**：`b_lo 24,576 + b_hi 36,864 = 61,440 / 65,536`，剩 4,096 B；第二份 `b_hi` 要 36,864 B，放不下 → B 搬运与 MAD 串行 → 结构上限。

### 预设问答

| 问题 | 回答要点 |
|---|---|
| **为什么 MFU 只有 50%，90% 达不到？** | 五个小 GEMM 的 B 操作数 118,784 B/迭代必须经 L0B，而 L0B 93.75% 占用无法双缓冲；AIC 地板 `0.769(cube)+0.418(B)+0.130(A)=1.317 µs/迭代`，cube 占比上限 58.4%，扣辅助 launch 后 MFU 上限约 56%；当前 8k/kimi cube share 0.56 已到地板 ~95%。 |
| **能不能把 L0B 做大？** | 硬件 L0B 固定 65,536 B。可以减 tile（`Nk=64/48`）或改 GEMM/预算形态，但实测 Nk=64/48 放不下或总 MTE1 变差；`Nk=128` 原型 +11%（强制复用打散流水）。 |
| **为什么不用 `T.Pipelined` 自动流水？** | 调度器在 lag-1 消费者上 Z3 unsat 退化拓扑序；`num_stages` 只加宽 WAR 且下标绑定当前迭代，无法表达“读上一迭代版本”。我们用静态双版本 + 2-tile 展开 + drain 显式表达。 |
| **v5 / L0B 三槽为什么设计探针 −8% 却回滚？** | 探针是独立微基准编译形态，真实体的 18 条 L1→L0 copy 与 11 条 mad 使 InsertSync 同步/flag 变多，实际生产 +23%；必须用真产线验证。 |
| **为什么 `dq` 不能逐位？** | 跨 key-block 用 `T.atomic_add` 累加到 fp32 `dq_acc`，加法顺序不确定；`dk/dv` 沿 query 块顺序固定所以逐位。 |
| **为什么不把 `ZerosLike` 去掉？** | 同一 `(行块,head)` 有 1–86 个 CTA 原子累加，“首个写回非原子”会被晚到普通 store 覆盖（8k 85% cell 越界），且破坏 store-atomic 契约。 |
| **精度怎么保证没有退化？** | 生产 10/10，L0 33/33 / L1 8/8 / L2 4/4 / boundary 10/10；`dk/dv` 每轮与基线逐位；尾几何（S=97/193、H=127 等）做过非有限扫描；修复 NaN 后仍逐位。 |
| **是否用了团队经验？** | 用了：A5 延迟梯度 GEMM 参考同族 varlen；perf6 持久化参考 SharedExpert 轮转；`PK_B32` 窄化打包参考 `_dq_land` 已采纳实现；同时避开了手册里已证伪的常驻/tiling 路线。 |
| **下一步是什么？** | 若继续冲 MFU：必须做设计修订重排 L0B/GEMM 形态（打破 B copy→mad 串行），或推动工具链支持 L0 版本化/调度；参数级、persistent 全开、Nk=128、rank-2 原子均已关闭。若补验收：3 次中位 + GPU 持平对照 + 落点注册。 |

---

## 12. 复现与文件索引

### 12.1 关键文件

| 内容 | 路径 |
|---|---|
| 主 pass 生效件（含 golden/测试/main） | `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`（sha256 `604a54de…`） |
| `_delta` 生效件 | 同目录 `_delta_kernel.py`（`c5d68c5b…`） |
| `_dq_land` 生效件 | 同目录 `_dq_land_kernel.py`（`1060c4e5…`） |
| 设计文档（v5 记录 + v4 A5 主体） | `examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（+ `mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md`） |
| 设计检视 | 同目录 `REVIEW.md` |
| 调优日志（按轮） | `examples/mla_dense_bwd_perf{1..9}/perf_opt/opt_log.md`；`mla_dense_bwd_aic_perf1`、`mla_dense_bwd_dqland_perf1`、`mla_dense_bwd_aux_perf1` |
| 结构化性能记录 | 各任务 `perf_opt/perf_records.jsonl` |
| 当前生产报告 | `examples/TileOPs/reports/tileops/20261201_035414_450141_MLADenseBwdOp/` |
| 集成日志 | `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/integration_log.md` |
| 测试 / 基准 | `examples/TileOPs/tests/ops/test_mla_dense_bwd.py`、`examples/TileOPs/benchmarks/ops/bench_mla_dense_bwd.py` |
| 交付包 | `/tmp/opencode/aca/03-算子交付/MLADenseBwdOp/` |

### 12.2 复现命令（模板）

```bash
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace TMP=/workspace TEMP=/workspace
export TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd

# 精度门（L0/L1/L2/boundary）
/workspace/venv-ascend950/bin/python3 \
  tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py --level all

# 算子测试
/workspace/venv-ascend950/bin/python3 -m pytest tests/ops/test_mla_dense_bwd.py -q

# 生产报告（msprof，清理 /tmp 的 msprof 残留）
rm -rf /tmp/tileops_msprof_*
/workspace/venv-ascend950/bin/python3 -m tileops.reporting.cli run \
  --op MLADenseBwdOp --prof-mode msprof
```

### 12.3 关键 sha

| 文件 | sha256（前缀） |
|---|---|
| 当前生效 `_bwd_kernel.py` | `604a54de850f15e30b831645…` |
| 当前生效 `_delta_kernel.py` | `c5d68c5ba21da5b2178b9074…` |
| 当前生效 `_dq_land_kernel.py` | `1060c4e5ba3166370a220cbe…` |
| dkfix 前（`dbcbe8b9…`） | `history_version/_bwd_kernel_pre_dkfix.py` |
| v4 + SIMD + aic order（回滚基线） | `51dc0e81…` |
| v5 候选（已回滚） | `839dc89c…` |

---

## 13. 术语表

| 术语 | 含义 |
|---|---|
| HL / BSHD | host layout `[B, S, H, D]` |
| `T_op` | 一次算子调用全部 device launch 的 Task Duration 之和（本算子 6 个 launch） |
| MFU | 平台定义：`FLOPs / (T_op × 378 TFLOPS)`；本算子 class=`compute` |
| `_bwd_main` | 主 kernel `_bwd_kernel` 的 device 名（占 T_op ~95%） |
| A5 旋转 | v4 的延迟梯度 GEMM 调度：`GB(k-1)` 与 `EP(k)` 并行 |
| `p16` / `dsT` | Vector epilogue 产出的 `P`（输入 dtype，用于 dV）与 `dS^T`（用于 dK/dQ） |
| 静态双版本 `_s0/_s1` | 用两个不同名字的缓冲表达 lag-1 的两个版本（L0 operand 原点必须静态） |
| block_n / block_m | key 方向 96 / query 方向 64 |
| store-atomic | `T.set_atomic("add","float32")` + `T.copy(dq_c, dq_acc)` 的硬件原子累加 |
| L0B 墙 | L0B 61,440/65,536 已占 93.75%，B 操作数无法双缓冲，AIC `copy→mad` 串行 |
