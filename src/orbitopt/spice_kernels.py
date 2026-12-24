"""The one place that loads TudatPy's standard SPICE kernels."""
from __future__ import annotations

_LOADED = "_orbitopt_kernels_loaded"


def load_once(spice) -> None:
    """Load the standard kernels into ``tudatpy.interface.spice`` unless this process has done so.

    SPICE keeps the names of every load. With TudatPy 1.0.0 a process that loads the same kernels again and again
    fills that table, and then every later call fails with KERVARTOOBIG.
    """
    if not getattr(spice, _LOADED, False):
        spice.load_standard_kernels()
        setattr(spice, _LOADED, True)
