"""KDA TP1 16x8192 独立计时批次，保留 CPU 与设备端两份序列边界。"""
if __package__:
    from .kda_long import OP, XL as CASES, build, check, inputs, variants
else:
    from kda_long import OP, XL as CASES, build, check, inputs, variants

CPU_INPUTS = (6,)
