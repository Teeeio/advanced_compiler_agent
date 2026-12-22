"""KDA 大规格。4x8192 仅有设备边界，等长未打包的三项无边界张量。"""
if __package__:
    from .kda_long import OP, LARGE as CASES, build, check, inputs, variants
else:
    from kda_long import OP, LARGE as CASES, build, check, inputs, variants
