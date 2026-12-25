"""GridPulse: live demand, generation, prices and projects for the U.S. power grid."""

__version__ = "0.2.0"
__all__ = ["GridPulse"]


def __getattr__(name):
    # Loaded when first used, so that `import gridpulse` stays quick and needs no key.
    if name == "GridPulse":
        from .client import GridPulse

        return GridPulse
    raise AttributeError(name)
