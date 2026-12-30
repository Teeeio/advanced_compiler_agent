## 优化原理

MHADecodePagedWithKVCacheFwdOp 按 block_table 从 paged KV cache 读取有效 KV 并做 online softmax。OpenTileIR 初始实现每个 program 负责一个 (b,i,h)；Stage 4 对小并行度 case 采用 split-KV + combine 两阶段合并 softmax，对大 head case 使用 HEAD_BLOCK=4/8 合并同一物理行的多 head K/V 读取，并把 V 加载延后到 score/softmax 之后以降低峰值 live tile。

## 实测结果

本地开发验证 7/7 PASS（官方 verify 函数，1/1 输出检查，max_abs_err ≤3.05e-5）。本地 Stage 4 final 相对初版：serving-kv512-float16 43.086→16.395 µs，serving-kv1k-float16 83.517→25.302 µs，serving-p128-float16 45.177→25.783 µs，serving-b2-float16 81.871→50.372 µs，speculative-decode-float16 156.675→112.077 µs，opt-1.3b-b1-float16 162.738→123.359 µs，opt-1.3b-b16-float16 1595.760→764.936 µs。上述为 msopprof 开发口径，未按新仓 3/15/1GiB 协议复测。

## 局限与回退

split-KV 需要额外 combine kernel，当前测量按 split/combine 各自 min 求和；shared card 噪声及口径差异需要正式 runner 复核。HEAD_BLOCK/BLOCK_N 组合受 UB/live tile 限制，过大 tile 会编译失败；opt-1.3b-b1 仍受单核 MTE2 与 launch 地板限制。尚未与现有 AscendNPU-IR 40.877% MBU 在新口径下对照。

## 下一步

先用官方 runner 对 7 例 verify + 3/15/1GiB 复测，以 opt-1.3b-b1-float16、opt-1.3b-b16-float16、serving-kv1k-float16 为分档基准；后续验证 split 参数与 head-block 组合，保留标准为 7 例全过且均值提升、无单例明显回退。
