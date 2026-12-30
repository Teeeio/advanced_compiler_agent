## 优化原理

TopPMaskFwdOp 对每行 logits 计算 float32 softmax 概率并保留累计质量达到 p 的 token，边界等概率组同组保留。OpenTileIR 实现把浮点排序问题转成保序整数键上的单 program 二分阈值搜索，并处理 NaN、±inf、全 -inf、p=0、p=1 等特殊行；Stage 4 改为只加载一次 logits、用 dtype 转 fp32 与标量解码阈值比较，避免每遍同时加载 raw 位与 logits，并保留原始位模式写回。

## 实测结果

本地开发验证 9/9 PASS（官方 verify 函数，1/1 输出检查，max_abs_err=0）。本地 Stage 4 final 相对初版：deepseek-v3-b17-bfloat16 380.476→261.286 µs，llama-8b-b1-bfloat16 376.042→260.052 µs，llama-8b-b256-bfloat16 1899.360→1325.288 µs，llama-8b-b64-bfloat16 765.234→523.253 µs，gpt-oss-120b-b64-bfloat16 1194.603→850.801 µs，qwen3-235b-b128-bfloat16 1358.204→925.022 µs；其余两例同样约 -25% 到 -32%。上述为 msopprof 5 次最小值开发口径，未按新仓 3/15/1GiB 协议复测。

## 局限与回退

每行仍需多遍整行扫描（位宽二分），平均 MBU 仍低，距离 90% 目标远；CHUNK=16384 存在 UB 超限风险，最终保留 CHUNK=4096；向量 int32→fp32 bitcast 在当前 OpenTile 工具链不 lower，因此采用字典型标量比较。本地只做共享卡开发测量，未与现有 AscendNPU-IR 22.377% MBU 在新协议下对照。

## 下一步

先用官方 runner 对 9 例 verify 与 3/15/1GiB 采样，重点核对 llama-8b-b256-bfloat16 和 qwen3-235b-b128-bfloat16；后续评估减少二分扫描遍数或在线阈值候选，保留标准为 9 例全过、输出位模式一致且平均耗时下降。
