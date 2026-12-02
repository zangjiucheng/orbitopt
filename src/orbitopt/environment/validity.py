"""Validity envelopes and fail-closed breach checks (E20-01).

A perturbation model answers only inside the regime it was fitted for: an
exponential-atmosphere drag law is meaningless above ~1000 km and fiction
below ~80 km; a geopotential truncation is worthless inside the central
body; an EOP-dependent model says nothing outside its table's epoch span.
Every registered force model therefore carries a :class:`ValidityDomain` --
**required, with no default** -- and every evaluation checks the sample
against it first.

Fail-closed means the *absence* of a check never reads as a pass: the
domain is a mandatory metadata field, an unbounded bound must be declared
as such (``None``), and a breach raises by default (``on_breach="error"``).
A domain may explicitly downgrade breaches to warnings
(``on_breach="warn"``) -- that is a declared judgement about soft edges
(e.g. SRP flux still meaningful beyond 2 AU, just scaling-uncertain), not
a silent skip.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

from .errors import SpaceEnvironmentError, ValidityViolationError

#: What a model does when a sample falls outside its validity domain.
BREACH_POLICIES = ("error", "warn")

#: The quantities a validity domain can constrain, checked against an
#: :class:`~orbitopt.environment.contract.EnvironmentSample`.
VALIDITY_QUANTITIES = ("altitude_m", "epoch_mjd2000")

#: Fallback message when a domain carries no custom note, so every finding
#: still says what the model claimed.
_GENERIC_NOTE = "outside the model's declared validity domain"


@dataclass(frozen=True)
class ValidityDomain:
    """The regime in which one force model's numbers mean anything.

    ``min_altitude_m`` / ``max_altitude_m`` bound the sample's altitude
    above the central body's equatorial radius; ``min_epoch_mjd2000`` /
    ``max_epoch_mjd2000`` bound the epoch (MJD2000, the package's time
    label). A ``None`` bound is a *declared* open end -- required by the
    type, never defaulted. ``on_breach`` is the model's policy: ``"error"``
    (fail-closed default) or ``"warn"`` for soft edges the author declares.
    """

    min_altitude_m: float | None
    max_altitude_m: float | None
    min_epoch_mjd2000: float | None
    max_epoch_mjd2000: float | None
    on_breach: str = "error"
    note: str = ""

    def __post_init__(self):
        for name in ("min_altitude_m", "max_altitude_m", "min_epoch_mjd2000", "max_epoch_mjd2000"):
            bound = getattr(self, name)
            if bound is not None:
                try:
                    bound = float(bound)
                except (TypeError, ValueError):
                    raise SpaceEnvironmentError(f"validity bound {name}={bound!r} is not a number") from None
                object.__setattr__(self, name, bound)
        for lo_name, hi_name in (("min_altitude_m", "max_altitude_m"),
                                 ("min_epoch_mjd2000", "max_epoch_mjd2000")):
            lo, hi = getattr(self, lo_name), getattr(self, hi_name)
            if lo is not None and hi is not None and lo > hi:
                raise SpaceEnvironmentError(f"validity domain is empty: {lo_name}={lo} exceeds {hi_name}={hi}")
        if self.on_breach not in BREACH_POLICIES:
            raise SpaceEnvironmentError(f"on_breach {self.on_breach!r} not in {BREACH_POLICIES}")

    def to_dict(self) -> dict:
        return {
            "min_altitude_m": self.min_altitude_m,
            "max_altitude_m": self.max_altitude_m,
            "min_epoch_mjd2000": self.min_epoch_mjd2000,
            "max_epoch_mjd2000": self.max_epoch_mjd2000,
            "on_breach": self.on_breach,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> "ValidityDomain":
        return cls(min_altitude_m=doc.get("min_altitude_m"), max_altitude_m=doc.get("max_altitude_m"),
                   min_epoch_mjd2000=doc.get("min_epoch_mjd2000"), max_epoch_mjd2000=doc.get("max_epoch_mjd2000"),
                   on_breach=doc.get("on_breach", "error"), note=doc.get("note", ""))


@dataclass(frozen=True)
class ValidityFinding:
    """One model's verdict on one sample: in domain, or breaching one bound.

    ``severity`` mirrors the domain's policy at check time, so a finding is
    self-describing once collected (``registry.compare`` records findings
    instead of raising).
    """

    model_id: str
    quantity: str
    observed: float
    bound: float
    breach: str  # "below" | "above"
    severity: str  # "error" | "warn"
    note: str

    @property
    def message(self) -> str:
        return (f"{self.model_id}: {self.quantity} {self.observed:.6g} is {self.breach} the valid bound "
                f"{self.bound:.6g} ({self.note or _GENERIC_NOTE})")

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "quantity": self.quantity, "observed": self.observed,
                "bound": self.bound, "breach": self.breach, "severity": self.severity, "note": self.note}


def check_domain(domain: ValidityDomain, model_id: str, *, altitude_m: float,
                 epoch_mjd2000: float) -> tuple[ValidityFinding, ...]:
    """Every bound of ``domain`` this sample breaches, as findings (empty
    tuple when the sample lies inside). This never raises: enforcing the
    policy is :func:`enforce_findings`' job, so callers that only want the
    audit trail (comparison reports) can collect findings from many models
    before deciding."""
    checks = ((domain.min_altitude_m, domain.max_altitude_m, "altitude_m", float(altitude_m)),
              (domain.min_epoch_mjd2000, domain.max_epoch_mjd2000, "epoch_mjd2000", float(epoch_mjd2000)))
    findings = []
    for lo, hi, quantity, observed in checks:
        if lo is not None and observed < lo:
            findings.append(ValidityFinding(model_id, quantity, observed, lo, "below",
                                           domain.on_breach, domain.note))
        if hi is not None and observed > hi:
            findings.append(ValidityFinding(model_id, quantity, observed, hi, "above",
                                           domain.on_breach, domain.note))
    return tuple(findings)


def enforce_findings(findings: tuple[ValidityFinding, ...]) -> tuple[ValidityFinding, ...]:
    """Apply each finding's declared policy: warn-severity findings emit a
    :class:`UserWarning` and pass through; any error-severity finding
    raises :class:`~orbitopt.environment.errors.ValidityViolationError`
    naming every error breach. Returns the warning-severity findings."""
    errors = [f for f in findings if f.severity == "error"]
    warns = [f for f in findings if f.severity != "error"]
    for f in warns:
        warnings.warn(f"validity: {f.message}", UserWarning, stacklevel=3)
    if errors:
        raise ValidityViolationError("; ".join(f.message for f in errors))
    return tuple(warns)
