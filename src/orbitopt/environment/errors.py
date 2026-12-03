"""The exception family of the space-environment contract (E20-01).

Every failure the contract raises is a :class:`SpaceEnvironmentError`: the
one except-clause a caller needs to catch "the environment contract was
violated". ``EnvironmentError`` is deliberately *not* the base name -- in
Python 3 it is an alias of ``OSError`` and would swallow I/O bugs.
"""
from __future__ import annotations


class SpaceEnvironmentError(Exception):
    """Base for every space-environment contract violation (fail-closed)."""


class ContractRegistrationError(SpaceEnvironmentError):
    """A force model was registered twice, not registered, or failed to
    satisfy the :class:`~orbitopt.environment.contract.ForceModel` protocol."""


class FrameContractError(SpaceEnvironmentError):
    """A sample or stack member is expressed in a frame the contract does
    not allow: force models are only valid in the frame they declare."""


class ValidityViolationError(SpaceEnvironmentError):
    """A sample lies outside a model's validity domain and the domain's
    breach policy is ``"error"`` (the fail-closed default)."""


class SpacecraftContractError(SpaceEnvironmentError):
    """Spacecraft physical properties are missing or non-physical, or a
    model asked for a property the spacecraft record does not carry."""


class IlluminationContractError(SpaceEnvironmentError):
    """An illumination (eclipse/shadow) provider returned a value outside
    [0, 1] or non-finite, or a constant illumination was constructed
    out-of-range (E20-05). Fail-closed: the shadow factor is validated,
    never clamped."""


class ConfigSerializationError(SpaceEnvironmentError):
    """A force-model-stack document is malformed, of the wrong schema
    version, or carries a value strict JSON cannot round-trip."""


class EphemerisContractError(SpaceEnvironmentError):
    """An ephemeris provider cannot deliver what a third-body model asked it
    for: not a provider at all, the wrong frame, an unknown body, a position
    that is not three finite metres, or an epoch outside its declared range.

    An epoch outside the provider's range raises
    :class:`ValidityViolationError` instead, so the epoch checks of an ephemeris
    and those of a model's validity domain stay one failure mode."""


class UnitContractError(SpaceEnvironmentError):
    """A backend's declared or delivered units violate the unit contract:
    a length unit outside the adapter's closed vocabulary, or a probe state
    whose magnitude is what the numbers would be in a *different* unit (the
    km-given-as-m case). Refused at registration, before dispatch (E20-11)."""


class BackendUnavailableError(SpaceEnvironmentError):
    """The library an adapter's backend needs is not installed. Raised at
    construction -- an unavailable backend is a configuration refusal, not
    an ImportError at the first acceleration call (E20-11)."""
