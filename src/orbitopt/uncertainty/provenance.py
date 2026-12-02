"""Sampling provenance: what a drawn batch actually is, and what a statistic may assume of it (E16C-05).

A batch of uniforms carries the method that made it, and every classical
confidence statement rests on an assumption about exactly that. A Clopper-
Pearson bound is an exact binomial statement, a Student-t or bootstrap or
Hoeffding interval is an i.i.d. statement, and none of them survives contact
with a low-discrepancy sequence: scrambled Sobol rows are not independent,
deterministic Sobol rows are not independent *or* random, and Latin hypercube
rows are stratified, not i.i.d. A point estimate usually survives — a
scrambled sequence is unbiased — but the interval around it must come from the
estimator that fits the provenance: for randomized QMC, the spread across
independently scrambled replicates.

So a batch is tagged, and a statistic declares what it assumes:

``IID``
    independent, identically distributed pseudorandom draws (Monte Carlo).
    Every i.i.d. bound applies.
``RANDOMIZED_QMC``
    a scrambled Sobol sequence: unbiased, and error is estimated from
    independent replicates drawn under distinct scramble seeds; no i.i.d.
    interval applies.
``QMC_SOBOL``
    a deterministic (unscrambled) Sobol sequence: a quadrature rule, not a
    sample; unbiasedness and any interval are properties of the integrand's
    regularity, so no probabilistic interval applies at all.
``LHS``
    Latin hypercube: stratified randomization; unbiased, but replicate or
    staging error estimation is out of scope, so no interval applies.

:func:`require_iid` and :func:`require_rqmc` raise
:class:`SamplingContractError` when a statistic is asked of a batch whose
provenance cannot support it; a verifier may instead downgrade the certificate
fail-closed, but may never silently certify a non-i.i.d. batch with an
i.i.d. bound.
"""

from .errors import UncertaintyError

SAMPLING_PROVENANCES = ("IID", "QMC_SOBOL", "RANDOMIZED_QMC", "LHS")
"""The four provenances a drawn batch can carry."""


class SamplingContractError(UncertaintyError):
    """A statistic was asked of a sample batch whose provenance cannot support it."""


def provenance_of(method: str, scramble: bool = True) -> str:
    """The provenance of a batch drawn with ``(method, scramble)`` from the E16-02 kernel."""
    if method == "monte-carlo":
        return "IID"
    if method == "latin-hypercube":
        return "LHS"
    if method == "sobol":
        return "RANDOMIZED_QMC" if scramble else "QMC_SOBOL"
    raise UncertaintyError(f"unknown sampling method {method!r}: no provenance can be derived for it")


def iid_compatible(provenance: str) -> bool:
    """Whether exact or asymptotic i.i.d. bounds (Clopper-Pearson, Student-t, bootstrap, Hoeffding) apply."""
    return provenance == "IID"


def rqmc_compatible(provenance: str) -> bool:
    """Whether replicate-based randomized-QMC error estimation applies."""
    return provenance == "RANDOMIZED_QMC"


def require_iid(provenance: str, statistic: str) -> None:
    """Refuse an i.i.d.-only ``statistic`` on any batch that is not ``IID``."""
    if not iid_compatible(provenance):
        raise SamplingContractError(
            f"{statistic} assumes independent, identically distributed draws, but the sample provenance is "
            f"{provenance!r}; draw with method 'monte-carlo' or withhold the interval")


def require_rqmc(provenance: str, estimator: str) -> None:
    """Refuse a randomized-QMC replicate ``estimator`` on any batch that is not ``RANDOMIZED_QMC``."""
    if not rqmc_compatible(provenance):
        raise SamplingContractError(
            f"{estimator} estimates error from independently scrambled replicates, but the sample provenance is "
            f"{provenance!r}; a deterministic or stratified batch has no scramble to randomize over")
