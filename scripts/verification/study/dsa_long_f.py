if __package__:
    from .dsa_long import ALL, OP, inputs, variants, build, check
else:
    from dsa_long import ALL, OP, inputs, variants, build, check


CASES = {name: ALL[name] for name in (
    "mla-d576-h128-kv128k-bfloat16",
)}
