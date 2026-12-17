"""Position preparation, validation and simulation."""

__all__ = (
    "FIELDS", "WIDTH", "build", "exclusions", "family", "main", "parse", "scores",
    "validate_boards", "validate_inputs",
)


def __getattr__(name):
    if name in __all__:
        from . import prepare
        return getattr(prepare, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
