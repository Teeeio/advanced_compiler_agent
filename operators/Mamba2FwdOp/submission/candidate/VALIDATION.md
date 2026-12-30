# 发布前自检

已独立复核8个官方case_id、参数、种子、每例15个原始样本、区间并集记录与均值、全部Python源码语法、候选指纹和PR问题反馈结构；个人路径与机器地址扫描通过。verify.py --help在无设备环境通过。没有执行新的NPU操作。

仓库原生检查命令分别执行：

```bash
python -B scripts/stages/check.py Mamba2FwdOp --seal
python -B scripts/stages/check.py Mamba2FwdOp --base FETCH_HEAD --pr-body pr.md
```

两者均停在“与本批950PR开发环境不符”。实际Python3.12.3、未安装TileLang，部分组件版本未留档。没有修改规则或伪填环境；基线比较、完整检查与自动预览未通过，不能将独立数据复核称为仓库自检通过。保留S3 blocked草稿，请维护者核对开发环境适配。该结果不是正式验收。
