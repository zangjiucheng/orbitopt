"""Input uncertainty: independent distributions over the contract's inputs, sampled from a seed (E15-07).

Uncertainty propagation needs a probability statement, and the contract is
deliberately silent on one — it declares bounds, not beliefs. This module makes
the missing statement explicit and small: one :class:`InputDistribution` per
contract input, either ``uniform`` on the support or ``truncated-normal`` on
it, all independent. Both kinds are inverse-CDF samplers, so every scheme here
(i.i.d. Monte Carlo, Saltelli's design for Sobol indices) draws the same
distribution from the same uniforms.

The default specification is derived the same way the surrogate window is: the
:class:`~orbitopt.science.surrogates.design.DesignWindow` around the contract's
canonical inputs, with :func:`uniform_window` placing a uniform on it and
:func:`truncated_normal_window` a normal centred on the window's centre with
sigma a fraction of its width. A different region or shape is a different
answer, so the study records the full specification beside its numbers.

Integer contract inputs (a panel count, a grid size) are rounded after the
inverse CDF, at the field's declared unit, and the domain is checked — the same
rule :func:`~orbitopt.science.surrogates.design.sample_design` applies, so a
row of a UQ sample is an evaluation the contract would accept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.stats import norm

from ..contract import check_domain, coerce_input
from ..errors import ScienceError
from ..registry import ExperimentCase
from ..surrogates.design import DesignWindow, design_window

DISTRIBUTION_KINDS = ("uniform", "truncated-normal")
"""What an input distribution may be: flat on its support, or normal truncated to it."""

IID_SAMPLER = "independent-inverse-cdf"
"""How i.i.d. samples are drawn: seeded uniforms through each input's inverse CDF."""

SALTELLI_SAMPLER = "iid-inverse-cdf-saltelli"
"""How Sobol designs are drawn: i.i.d. seeded uniforms — independent by construction, see ``saltelli_matrices``."""


@dataclass(frozen=True)
class InputDistribution:
    """One input's uncertainty: a kind, a support in SI, and (for normals) mean and sigma in SI.

    ``lower_si``/``upper_si`` are SI; ``mean_si``/``sd_si`` are the untruncated
    normal's parameters and are ``None`` for a uniform.
    """

    name: str
    unit: str
    kind: str
    lower_si: float
    upper_si: float
    mean_si: float | None = None
    sd_si: float | None = None

    def __post_init__(self):
        if not self.name or self.name != self.name.strip():
            raise ScienceError(f"input distribution name {self.name!r} is blank")
        if self.kind not in DISTRIBUTION_KINDS:
            raise ScienceError(f"distribution {self.name}: kind {self.kind!r} is not one of "
                               f"{DISTRIBUTION_KINDS}")
        if not (math.isfinite(self.lower_si) and math.isfinite(self.upper_si)) or self.lower_si >= self.upper_si:
            raise ScienceError(f"distribution {self.name}: support [{self.lower_si}, {self.upper_si}] is not a "
                               f"finite interval with a positive width")
        if self.kind == "truncated-normal" and not (self.mean_si is not None and self.sd_si is not None
                                                    and math.isfinite(self.mean_si)
                                                    and math.isfinite(self.sd_si) and self.sd_si > 0.0):
            raise ScienceError(f"distribution {self.name}: a truncated normal needs a finite mean and a "
                               f"positive finite sigma")

    def to_dict(self) -> dict:
        return {"name": self.name, "unit": self.unit, "kind": self.kind, "lower_si": self.lower_si,
                "upper_si": self.upper_si, "mean_si": self.mean_si, "sd_si": self.sd_si}

    @classmethod
    def from_dict(cls, data: dict) -> "InputDistribution":
        """A distribution written by ``to_dict``."""
        return cls(name=str(data["name"]), unit=str(data.get("unit", "")), kind=str(data["kind"]),
                   lower_si=float(data["lower_si"]), upper_si=float(data["upper_si"]),
                   mean_si=None if data.get("mean_si") is None else float(data["mean_si"]),
                   sd_si=None if data.get("sd_si") is None else float(data["sd_si"]))

    def inverse_cdf(self, u: np.ndarray) -> np.ndarray:
        """Quantiles at uniforms ``u`` in (0, 1): support-linear for a uniform, truncated-normal otherwise.

        The uniforms are clipped off the endpoints so a normal's tail cannot
        produce an infinite quantile; the bias (about 1e-15) is irrelevant to a
        Monte Carlo estimate and keeps every sampled row finite.
        """
        u = np.clip(np.asarray(u, dtype=float), 1e-15, 1.0 - 1e-15)
        if self.kind == "uniform":
            return self.lower_si + u * (self.upper_si - self.lower_si)
        low = float(norm.cdf(self.lower_si, self.mean_si, self.sd_si))
        high = float(norm.cdf(self.upper_si, self.mean_si, self.sd_si))
        return norm.ppf(low + u * (high - low), self.mean_si, self.sd_si)


@dataclass(frozen=True)
class InputUncertainty:
    """Independent uncertainty over every input of one contract: a named distribution each.

    ``integer`` flags which inputs the contract declares integral; sampled
    rows for those inputs are rounded to the declared unit before evaluation.
    """

    model_id: str
    distributions: tuple[InputDistribution, ...]
    integer: tuple[bool, ...]

    def __post_init__(self):
        names = [d.name for d in self.distributions]
        if not names:
            raise ScienceError("an input uncertainty needs at least one distribution")
        if len(set(names)) != len(names):
            raise ScienceError(f"input uncertainty for {self.model_id} repeats an input name")
        if len(self.integer) != len(names):
            raise ScienceError(f"input uncertainty for {self.model_id} has {len(names)} distributions but "
                               f"{len(self.integer)} integer flags")
        for dist, flag in zip(self.distributions, self.integer):
            if flag and dist.kind == "truncated-normal":
                raise ScienceError(f"input {dist.name}: an integer input takes a uniform support, not a "
                                   f"truncated normal (rounding a quantile would change its distribution)")

    @property
    def dimension(self) -> int:
        """How many inputs."""
        return len(self.distributions)

    @property
    def names(self) -> tuple[str, ...]:
        """Input names, in distribution order."""
        return tuple(d.name for d in self.distributions)

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "integer": list(self.integer),
                "distributions": [d.to_dict() for d in self.distributions]}

    @classmethod
    def from_dict(cls, data: dict) -> "InputUncertainty":
        """An uncertainty written by ``to_dict``."""
        return cls(model_id=str(data["model_id"]),
                   distributions=tuple(InputDistribution.from_dict(d) for d in data["distributions"]),
                   integer=tuple(bool(flag) for flag in data["integer"]))


def uniform_window(window: DesignWindow) -> InputUncertainty:
    """A uniform on each axis of ``window``: the default E15-07 specification."""
    return InputUncertainty(
        model_id=window.model_id, integer=window.integer,
        distributions=tuple(InputDistribution(name, unit, "uniform", low, high) for name, unit, low, high
                            in zip(window.names, window.unit, window.lower_si, window.upper_si)))


def truncated_normal_window(window: DesignWindow, sigma_fraction: float = 1.0 / 6.0) -> InputUncertainty:
    """A normal per axis, centred on the window's centre, sigma ``sigma_fraction`` of the window width.

    ``sigma_fraction`` defaults to one sixth, so the window covers about plus
    and minus three sigma; the distribution is still truncated to the window,
    so no sample can leave the region the contract's evaluation accepts. An
    integer input is left uniform — rounding a normal quantile would silently
    change its distribution.
    """
    if not 0.0 < sigma_fraction <= 0.5:
        raise ScienceError(f"sigma fraction must be in (0, 0.5], got {sigma_fraction!r}")
    centre = window.center_si
    return InputUncertainty(
        model_id=window.model_id, integer=window.integer,
        distributions=tuple(InputDistribution(name, unit, "uniform" if is_int else "truncated-normal",
                                              low, high, None if is_int else float(mid),
                                              None if is_int else float(sigma_fraction * (high - low)))
                            for name, unit, low, high, mid, is_int
                            in zip(window.names, window.unit, window.lower_si, window.upper_si, centre,
                                   window.integer)))


def uncertainty_for_case(experiment: ExperimentCase, fraction: float = 0.25,
                         kind: str = "uniform", sigma_fraction: float = 1.0 / 6.0) -> InputUncertainty:
    """The default specification for a registered case: a windowed uniform or truncated normal."""
    window = design_window(experiment, fraction)
    if kind == "uniform":
        return uniform_window(window)
    if kind == "truncated-normal":
        return truncated_normal_window(window, sigma_fraction)
    raise ScienceError(f"distribution kind {kind!r} is not one of {DISTRIBUTION_KINDS}")


def _through_cdf(cube: np.ndarray, uncertainty: InputUncertainty) -> np.ndarray:
    rows = np.empty_like(cube)
    for column, dist in enumerate(uncertainty.distributions):
        rows[:, column] = dist.inverse_cdf(cube[:, column])
    return rows


def sample_rows(uncertainty: InputUncertainty, n: int, seed: int, sampler: str = IID_SAMPLER) -> np.ndarray:
    """``n`` SI rows from ``uncertainty``: i.i.d. seeded uniforms through each input's inverse CDF."""
    if n < 1:
        raise ScienceError(f"a Monte Carlo sample needs at least one row, got {n}")
    if sampler != IID_SAMPLER:
        raise ScienceError(f"sample_rows draws i.i.d. rows only; for a Sobol design use saltelli_matrices")
    cube = np.clip(np.random.default_rng(int(seed)).random((int(n), uncertainty.dimension)),
                   1e-15, 1.0 - 1e-15)
    return _through_cdf(cube, uncertainty)


def saltelli_matrices(uncertainty: InputUncertainty, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The Saltelli ``A`` and ``B`` blocks: ``n`` independent rows each, from seeded inverse-CDF uniforms.

    Deliberately i.i.d., not two Sobol sequences: rows of low-discrepancy
    sequences are stratum-aligned across sequences even with different seeds
    (measured row-wise correlation −0.8 on the unit cube), and Saltelli's
    estimators pair ``A`` and ``B`` row by row — an aligned pair is then not an
    independent pair, and the variance estimate inflates (about +15% on
    Ishigami, biased differently per index). An i.i.d. design is the standard
    assumption the estimators and their bootstrap intervals are derived under;
    where QMC variance reduction matters, the cheap accelerator is the
    metamodel's sensitivity, not a subtler design on the expensive simulator.
    The hybrid matrices ``AB_i`` the estimators need are formed in
    :mod:`orbitopt.science.uq.sensitivity` by exchanging whole columns.
    """
    if n < 8:
        raise ScienceError(f"a Saltelli design needs at least 8 base rows per block, got {n}")
    cube = np.clip(np.random.default_rng(int(seed)).random((2 * int(n), uncertainty.dimension)),
                   1e-15, 1.0 - 1e-15)
    return _through_cdf(cube[:n], uncertainty), _through_cdf(cube[n:], uncertainty)


def conform_rows(rows: np.ndarray, experiment: ExperimentCase, names: Sequence[str]) -> np.ndarray:
    """Round integral inputs at the declared unit and domain-check every field; the sample-design rule.

    ``names`` maps row columns to contract inputs. Returns the rows the
    evaluator actually sees (rounded where the contract demands integers);
    ``ContractError`` when a row leaves the contract's domain, so an
    uncertainty specification outside the contract fails loudly instead of
    silently evaluating off-support.
    """
    rows = np.atleast_2d(np.asarray(rows, dtype=float)).copy()
    if rows.shape[1] != len(names):
        raise ScienceError(f"rows have {rows.shape[1]} columns, the names list {len(names)}")
    for column, name in enumerate(names):
        field = experiment.contract.field(name)
        values = rows[:, column]
        if field.kind == "integer":
            values = np.round(values / field.si_scale) * field.si_scale
        for row in range(rows.shape[0]):
            value = coerce_input(field, float(values[row]))
            check_domain(field, value)
            rows[row, column] = value
    return rows
