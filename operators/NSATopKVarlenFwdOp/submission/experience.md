# NSATopKVarlenFwdOp · OpenTileIR 经验

## 优化原理

使用 Triton 实现 importance 与 top-k 两阶段路径；importance 阶段按 pair 方式共享部分索引解析，top-k 阶段采用 2D 抽取减少重复扫描。

## 实测结果

官方 10/10 用例通过 Verify 全输出检查。历史优化中 2D top-k 与 pair importance 累计降低了耗时；本地开发口径均值为 MBU 3.905%、MFU 1.372%，尚未按仓库协议采集。

## 局限与回退

长上下文用例耗时仍高，距离 90% 目标较大；4-token top-k 批处理在编译器 pass 失败，未合并；不稳定的参数配置保留原实现。

## 下一步

按仓库协议采集中长上下文代表用例并升级 S3，继续拆分两阶段耗时。
