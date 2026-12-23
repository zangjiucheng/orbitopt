"""High-fidelity re-propagation (tudatpy), the targeters built on it, and the verification report they all write.

This unit is below the mission and flight packages: they import it, and it imports nothing of them except the tool
version lookup in :mod:`orbitopt.flightlab.toolchain`. The harnesses that fly those packages again to check them are
in :mod:`orbitopt.verify`.
"""
