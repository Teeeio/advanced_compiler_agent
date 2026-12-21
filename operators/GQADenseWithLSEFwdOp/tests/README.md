# 正确性用例

- 用例：官方 Runner 6/6 `Runner.compare` verified（llama-8b short/long × fp16/bf16、70b-long、long-mha；12-17 commit c42dada6（显式 L0A/L0B + vcmps causal mask））；
  相对旧实现 o diff fp16 ≤4.9e-4 / bf16 ≤2.0e-3、lse ≤9.5e-7；额外校验 group=1/2/4/8、非 causal、
  S_q≠S_kv、S_q=300/384 尾块、Skv=256/512/768/1024 形状均通过参考比对（相对旧实现 o diff ≤2e-3 bf16 / 4.9e-4 fp16、lse ≤9.5e-7）。
- 复现：`python <workspace>/gla-opt-20261210/bench_gla.py`（改用 GQADenseWithLSEFwdOp）或 `bench5 --ops GQADenseWithLSEFwdOp`。
