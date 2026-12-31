# RoPE Round 11

本目录保存实际编译运行的 Round 11 候选。`rope-round11` 的 7 例包含 Llama 3、GPT-J 和 Phi-2。
复现时在授权、健康、空闲的 Ascend950PR_9579 使用 `environment.json` 中记录的工具链。
先加载实测环境中的 CANN 并确认当前进程只有获准的逻辑卡 0 可见。在本目录执行下列命令。

```sh
python -B verify_round11.py --bundle-dir bundle --output verify.json
python -B bundle/experiments/measure_all.py --module bundle/candidate/RoPEFwdOp.py --reps 5 --out-root profile --tag round11-s4 --json timing.json
```

固定种子 0，验证所有 Q/K 输出，Phi-2 仅有 Q。每例一次预热、五次单调用 `msopprof Task Duration` 采样。
逐例取中位数，用 1.6 TB/s 折算 MBU，再对七例等权平均。

[旧版计时与用例复现](https://github.com/Teeeio/advanced_compiler_agent/tree/d8df72104dd637dd282814f128e81ad6fd44f76a/archive/rope-round11-development)
