"""The single error of the uncertainty registry (E16-02).

Every rejection — a malformed distribution, a correlation matrix that is not
positive definite, a duplicate registry name, an unknown sampler — raises
``UncertaintyError`` with a message that names the entry and the defect, the
same rule ``orbitopt.science.errors`` follows: callers branch on the type,
never on the message.
"""

from __future__ import annotations


class UncertaintyError(ValueError):
    """A random variable, distribution, uncertainty set or registry that does not hold together."""
