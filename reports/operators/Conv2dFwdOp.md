# Conv2dFwdOp

[项目进度](../README.md) · [原交付](https://github.com/Teeeio/advanced_compiler_agent/tree/team/operators/Conv2dFwdOp) · [首次提交](https://github.com/Teeeio/advanced_compiler_agent/blob/team/docs/guides/stages.md)

**尚无分阶段提交** · 原登记人 liqianrui · 31 例 · 平均 MFU ≥ 80%

下表是待核对的用例清单。历史交付单独保留，未计入本轮成绩。

`python -B scripts/stages/check.py Conv2dFwdOp --describe`

**当前用例版本**　`conv2d-delivery-event`


### 通用场景 · 共 31 例 · 暂无性能实测

| 旧交付用例 | 主输入与关键参数 | 最大绝对误差 | 实现或状态 | 耗时 μs | MFU | 差值 |
|---|---|---:|---|---:|---:|---:|
| `bottleneck-expand-bias-float16` | bias 512 float16 · dilation=1 · groups=1 · input 2×128×28×28 float16 · output 2×512×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 512×128×1×1 float16 | — | 未提交 | — | — | — |
| `bottleneck-expand-float16` | dilation=1 · groups=1 · input 2×128×28×28 float16 · output 2×512×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 512×128×1×1 float16 | — | 未提交 | — | — | — |
| `bottleneck-reduce-bias-float16` | bias 128 float16 · dilation=1 · groups=1 · input 2×512×28×28 float16 · output 2×128×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 128×512×1×1 float16 | — | 未提交 | — | — | — |
| `bottleneck-reduce-float16` | dilation=1 · groups=1 · input 2×512×28×28 float16 · output 2×128×28×28 float16 · padding=[0, 0] · stride=[1, 1] · weight 128×512×1×1 float16 | — | 未提交 | — | — | — |
| `classifier-1x1-bias-float16` | bias 2048 float16 · dilation=1 · groups=1 · input 1×512×7×7 float16 · output 1×2048×7×7 float16 · padding=[0, 0] · stride=[1, 1] · weight 2048×512×1×1 float16 | — | 未提交 | — | — | — |
| `classifier-1x1-float16` | dilation=1 · groups=1 · input 1×512×7×7 float16 · output 1×2048×7×7 float16 · padding=[0, 0] · stride=[1, 1] · weight 2048×512×1×1 float16 | — | 未提交 | — | — | — |
| `deeplabv3-aspp-float16` | dilation=[12, 12] · groups=1 · input 1×2048×32×32 float16 · output 1×256×32×32 float16 · padding=[12, 12] · stride=[1, 1] · weight 256×2048×3×3 float16 | — | 未提交 | — | — | — |
| `highres-bias-float16` | bias 512 float16 · dilation=1 · groups=1 · input 1×256×112×112 float16 · output 1×512×112×112 float16 · padding=[1, 1] · stride=[1, 1] · weight 512×256×3×3 float16 | — | 未提交 | — | — | — |
| `highres-float16` | dilation=1 · groups=1 · input 1×256×112×112 float16 · output 1×512×112×112 float16 · padding=[1, 1] · stride=[1, 1] · weight 512×256×3×3 float16 | — | 未提交 | — | — | — |
| `late-stage-1x1-bias-float16` | bias 1024 float16 · dilation=1 · groups=1 · input 1×256×14×14 float16 · output 1×1024×14×14 float16 · padding=[0, 0] · stride=[1, 1] · weight 1024×256×1×1 float16 | — | 未提交 | — | — | — |
| `late-stage-1x1-float16` | dilation=1 · groups=1 · input 1×256×14×14 float16 · output 1×1024×14×14 float16 · padding=[0, 0] · stride=[1, 1] · weight 1024×256×1×1 float16 | — | 未提交 | — | — | — |
| `mbv2-depthwise-float16` | dilation=1 · groups=32 · input 1×32×56×56 float16 · output 1×32×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 32×1×3×3 float16 | — | 未提交 | — | — | — |
| `midres-bias-float16` | bias 128 float16 · dilation=1 · groups=1 · input 1×64×56×56 float16 · output 1×128×56×56 float16 · padding=[2, 2] · stride=[1, 1] · weight 128×64×5×5 float16 | — | 未提交 | — | — | — |
| `midres-float16` | dilation=1 · groups=1 · input 1×64×56×56 float16 · output 1×128×56×56 float16 · padding=[2, 2] · stride=[1, 1] · weight 128×64×5×5 float16 | — | 未提交 | — | — | — |
| `resnet-1x1-bfloat16` | dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×256×56×56 bfloat16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 bfloat16 | — | 未提交 | — | — | — |
| `resnet-1x1-bias-bfloat16` | bias 256 bfloat16 · dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×256×56×56 bfloat16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 bfloat16 | — | 未提交 | — | — | — |
| `resnet-1x1-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×256×56×56 float16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 float16 | — | 未提交 | — | — | — |
| `resnet-1x1-float16` | dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×256×56×56 float16 · padding=[0, 0] · stride=[1, 1] · weight 256×64×1×1 float16 | — | 未提交 | — | — | — |
| `resnet-3x3-bfloat16` | dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×64×56×56 bfloat16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 bfloat16 | — | 未提交 | — | — | — |
| `resnet-3x3-bias-bfloat16` | bias 64 bfloat16 · dilation=1 · groups=1 · input 2×64×56×56 bfloat16 · output 2×64×56×56 bfloat16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 bfloat16 | — | 未提交 | — | — | — |
| `resnet-3x3-bias-float16` | bias 64 float16 · dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×64×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 float16 | — | 未提交 | — | — | — |
| `resnet-3x3-float16` | dilation=1 · groups=1 · input 2×64×56×56 float16 · output 2×64×56×56 float16 · padding=[1, 1] · stride=[1, 1] · weight 64×64×3×3 float16 | — | 未提交 | — | — | — |
| `resnext-grouped-3x3-float16` | dilation=1 · groups=32 · input 1×128×28×28 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[1, 1] · weight 256×4×3×3 float16 | — | 未提交 | — | — | — |
| `stage-down-3x3-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[2, 2] · weight 256×128×3×3 float16 | — | 未提交 | — | — | — |
| `stage-down-3x3-float16` | dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[1, 1] · stride=[2, 2] · weight 256×128×3×3 float16 | — | 未提交 | — | — | — |
| `stage-down-5x5-bias-float16` | bias 256 float16 · dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[2, 2] · stride=[2, 2] · weight 256×128×5×5 float16 | — | 未提交 | — | — | — |
| `stage-down-5x5-float16` | dilation=1 · groups=1 · input 1×128×56×56 float16 · output 1×256×28×28 float16 · padding=[2, 2] · stride=[2, 2] · weight 256×128×5×5 float16 | — | 未提交 | — | — | — |
| `stem-bias-float16` | bias 64 float16 · dilation=1 · groups=1 · input 1×3×112×112 float16 · output 1×64×56×56 float16 · padding=[1, 1] · stride=[2, 2] · weight 64×3×3×3 float16 | — | 未提交 | — | — | — |
| `stem-float16` | dilation=1 · groups=1 · input 1×3×112×112 float16 · output 1×64×56×56 float16 · padding=[1, 1] · stride=[2, 2] · weight 64×3×3×3 float16 | — | 未提交 | — | — | — |
| `stride2-bfloat16` | dilation=1 · groups=1 · input 1×128×28×28 bfloat16 · output 1×128×14×14 bfloat16 · padding=[1, 1] · stride=[2, 2] · weight 128×128×3×3 bfloat16 | — | 未提交 | — | — | — |
| `stride2-bias-bfloat16` | bias 128 bfloat16 · dilation=1 · groups=1 · input 1×128×28×28 bfloat16 · output 1×128×14×14 bfloat16 · padding=[1, 1] · stride=[2, 2] · weight 128×128×3×3 bfloat16 | — | 未提交 | — | — | — |
