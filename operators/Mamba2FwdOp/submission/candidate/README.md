# Mamba2FwdOp OpenTileIR 当前开发实现

当前计分入口为variants/current/mamba2_weighted_t128.py中的Mamba2FwdOp，参数chunk_size=256、dt_softplus来自用例；固定weighted BT128、chunk K128/N64、state W2048、scan BM256/BK128。支持本轮8个Q256/P64/N128/G1整块用例，FP16与BF16、可选dt_bias及FP32 initial_states，输出y和final_states。

```bash
candidate=operators/Mamba2FwdOp/submission/candidate
PYTHONPATH="$candidate/variants/current:$candidate${PYTHONPATH:+:$PYTHONPATH}" \
  bash scripts/setup/opentile/ot.sh run python -B -c 'import mamba2_weighted_t128 as m; print(m.__file__)'
```

此命令只核对模块加载位置。执行内核前按AGENTS.md取得卡号/登记时段，核对映射。使用verify.py及获准取得的原始参考文件可复查8例正确性；参考文件Git blob必须匹配provenance.json。不把私有框架、编译工具或参考完整源码放入公开提交。OpenTile环境按docs/guides/opentile.md配置，TRITON_BACKEND=opentile、OPENTILE_TARGET=opentile_ascend、TRITON_ASCEND_ARCH=Ascend950PR_9579。

```bash
ASCEND_RT_VISIBLE_DEVICES="$PHYSICAL_CARD" \
  bash scripts/setup/opentile/ot.sh run python -B "$candidate/verify.py" \
  --physical-device "$PHYSICAL_CARD" --reserved-until "$RESERVATION_END_EPOCH" \
  --registered --reference-file "$AUTHORIZED_REFERENCE_FILE" --variant baseline
```

当前计分记录来自2026-12-31物理卡4的新环境：Python3.12.9、torch2.13.0+cpu、torch_npu2.13.0.rc1、TileLang0.1.15、CANN组件9.2.0。官方1GiB清缓存标记已确认；8/8双输出、每例3次预热15样本，等权MBU 17.3741%。共享未锁频，观察到其他进程显存占用，不是正式验收。样本见results.jsonl，新轮证据见retest_20261231.json；历史自定义清缓存窗口单列history_20261230.json。环境字段来源于真实重测，不是改写旧成绩。

variants/current/mamba2_scan_tri128.py为下三角分块备选，8/8双输出通过，但性能在启动设备上下文之前失败，未测得性能，不是当前计分实现。源文件初建时的UNTESTED注释保留原始字节以便与运行指纹对应；实际覆盖以results.jsonl及experiments.json为准。

这是开发进度，不是S4、正式验收或生产准入。公开包不包含私有依赖、模型会话、个人路径、机器地址或整套环境。原AscendNPU-IR交付包保留在Git基线cf5436e2c39a04a0d827faa0d758a6d404082a30的历史中。
