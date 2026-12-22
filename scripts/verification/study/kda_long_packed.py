"""KDA 打包序列。第七个输入为 CPU 上的前缀边界。"""
if __package__:
    from .kda_long import OP, PACKED as CASES, build, check, inputs, variants
else:
    from kda_long import OP, PACKED as CASES, build, check, inputs, variants

CPU_INPUTS = (6,)
