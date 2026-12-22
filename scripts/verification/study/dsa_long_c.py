if __package__:
    from .dsa_long import ALL, OP, inputs, variants, build, check
else:
    from dsa_long import ALL, OP, inputs, variants, build, check


CASES = {name: ALL[name] for name in (
    "mla-d512-h128-kv48k-bfloat16",
    "mla-d512-h128-kv64k-bfloat16",
)}
