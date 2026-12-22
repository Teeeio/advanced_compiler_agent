"""Add distribution checks in the isolated sampling worker without changing pinned historical runners."""
from types import SimpleNamespace


def with_distribution(validate):
    def check(module, fn, args, inputs, expected):
        if not hasattr(module, "probe"):
            return validate(module, fn, args, inputs, expected)
        bound = SimpleNamespace(check=lambda out, ref: module.check(out, ref, inputs))
        validate(bound, fn, args, inputs, expected)
        module.probe(fn, inputs)

    return check
