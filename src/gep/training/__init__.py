"""Training loops, loss functions and checkpoint utilities."""

__all__ = ("digest", "inputs", "labeled", "load_base", "loss_fn", "save_json", "schedule")


def __getattr__(name):
    if name in __all__:
        from . import core
        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
