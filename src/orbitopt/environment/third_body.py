"""Third-body gravity: cancellation-free acceleration, analytical partials (E20-03).

The acceleration of a spacecraft by a third body (Sun, Moon, a planet) is the
difference of two nearly-equal accelerations,

    a_3b = -mu_k * ( (r - r_k) / |r - r_k|^3 + r_k / |r_k|^3 )

and for a LEO satellite pulled by the Sun each term is ~6e-3 m/s^2 while their
difference -- the tidal acceleration that actually matters -- is ~5e-7.
Evaluating the definition literally in double precision keeps about four of the
sixteen digits, and it keeps fewer the smaller ``|r|/|r_k|`` is: at |r| = 1 mm
the literal definition returns no correct digits at all. This module evaluates
the *same* acceleration through Battin's ``f(q)`` grouping, which keeps the
difference in product form, and the test suite measures the gap against a
60-digit reference: the grouping stays at ~1e-16 relative on every geometry
tried, while the literal definition reaches ~1e-11 for a Sun-perturbed LEO
orbit and degrades to order one as |r| shrinks.

The grouping is an identity, not an approximation (:func:`third_body_direct_acceleration`
is the definition, kept so the claim stays a measured comparison), and it comes
with its partials for free: the indirect term ``r_k / |r_k|^3`` does not depend
on the spacecraft position at all, so ``da/dr`` is exactly the direct term's
Jacobian ``mu_k (-I/rho^3 + 3 rho rho^T / rho^5)`` and ``da/dv`` is zero. A
propagator carrying a state-transition matrix gets the analytical Jacobian
rather than a finite-difference one.

:class:`ThirdBodyGravityModel` wraps one body and one
:class:`~orbitopt.environment.ephemerides.EphemerisProvider` as a contract
force model: the provider's fidelity, accuracy sentence, epoch range and
provenance are copied into the model metadata, so a run records *which*
ephemeris produced an acceleration and inherits its validity interval as a
fail-closed epoch domain. :func:`third_body_models` builds the lunisolar pair
(one model per body, so a stack can toggle the Moon without touching the Sun)
against any provider.
"""
from __future__ import annotations

import cmath
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from .contract import ForceModelMetadata
from .ephemerides import (AnalyticalKeplerianEphemeris, LUNISOLAR_BODIES, EphemerisProvider,
                          PerturbingBody, require_ephemeris_provider, require_perturbing_body)
from .errors import ContractRegistrationError, EphemerisContractError
from .models import GCRS
from .validity import ValidityDomain
from orbitopt.data_provenance import DataSource

_REFERENCE = ("Battin, R. H., An Introduction to Methods of Celestial Mechanics, AIAA Education "
              "Series (1987) -- the f(q) grouping of the third-body indirect term; direct+indirect "
              "definition as in Vallado & McClain, Fundamentals of Astrodynamics and Applications, "
              "4th ed. (third-body perturbations)")

_FQ_DERIVATION = DataSource(
    item="battin_f_q_grouping", provenance="derived",
    source="orbitopt: the direct+indirect third-body acceleration regrouped as mu_k |r|/|r_k|^3 "
           "(f_q r_k_hat - inv_rho3 r_hat) with f_q = u (1+s+f2)/((1+s) f2 s), f2 = rho^2/|r_k|^2, "
           "s = sqrt(f2), u = 2 cos(theta) - |r|/|r_k|",
    accuracy="exact algebraic identity; verified against the literal definition in 60-digit decimal "
             "arithmetic -- the accuracy of the number is that of the ephemeris")


def _sqrt(v):
    """``math.sqrt`` for floats, ``cmath.sqrt`` for the complex arguments the
    complex-step check passes in. One dispatch, so the kernel below stays a
    single expression under both."""
    return cmath.sqrt(v) if isinstance(v, complex) else math.sqrt(v)


def _norm3(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _require_positive(name: str, value, mu_m3_s2: float) -> None:
    """Reject the singular geometries: a zero body position, or a spacecraft
    sitting on the perturber. Complex arguments arise only from the
    complex-step check, where the geometry is a real one shifted by 1e-30j and
    so never singular."""
    if isinstance(value, complex):
        return
    if not value > 0.0:
        raise EphemerisContractError(
            f"third body (mu={mu_m3_s2:g}): {name}={value!r} is not positive -- a third-body "
            "acceleration is singular there")


def third_body_acceleration(mu_m3_s2: float, r_m, r_k_m) -> tuple:
    """The direct+indirect third-body acceleration in Battin's ``f(q)`` grouping.

    Returns ``mu_k |r|/|r_k|^3 (f_q r_k_hat - inv_rho3 r_hat)``, identical to
    the definition with ``f_q = |r_k|^3 (1/rho^3 - 1/|r_k|^3)/|r|``. Every
    factor of ``f_q`` is a product or a ratio of like quantities, so nothing
    subtracts two nearly-equal numbers however small ``|r|/|r_k|`` is: as the
    spacecraft approaches the central body ``inv_rho3`` and ``f_q`` each grow
    like ``|r_k|^3/rho^3`` and cancel only after the multiplication, at the one
    place where the result itself is small.

    Accepts complex ``r_m`` (with unchanged ``r_k_m``), so a caller can take
    the derivative of this function by the complex-step method rather than by
    differencing it -- see :func:`third_body_jacobian` and the test suite.
    """
    dot = r_m[0] * r_k_m[0] + r_m[1] * r_k_m[1] + r_m[2] * r_k_m[2]
    r2 = r_m[0] * r_m[0] + r_m[1] * r_m[1] + r_m[2] * r_m[2]
    rk2 = r_k_m[0] * r_k_m[0] + r_k_m[1] * r_k_m[1] + r_k_m[2] * r_k_m[2]
    rho2 = (r_m[0] - r_k_m[0]) ** 2 + (r_m[1] - r_k_m[1]) ** 2 + (r_m[2] - r_k_m[2]) ** 2
    _require_positive("|r_k|^2", rk2, mu_m3_s2)
    _require_positive("|r - r_k|^2", rho2, mu_m3_s2)
    r_norm, rk_norm = _sqrt(r2), _sqrt(rk2)
    _require_positive("|r|^2", r2, mu_m3_s2)
    s = _sqrt(rho2) / rk_norm
    f2 = s * s
    # u = (1 - f2) |r_k|/|r| written as 2 cos(theta) - |r|/|r_k|: the two terms
    # are then of the same order as the result, so no digits are lost even as
    # |r|/|r_k| -> 0 (where 1 - f2 would subtract two numbers that are both ~1).
    u = 2.0 * dot / (r_norm * rk_norm) - r_norm / rk_norm
    f_q = u * (1.0 + s + f2) / ((1.0 + s) * f2 * s)
    inv_rho3 = 1.0 / (f2 * s)
    scale = mu_m3_s2 * r_norm / (rk2 * rk_norm)
    return tuple(scale * (f_q * r_k_m[i] / rk_norm - inv_rho3 * r_m[i] / r_norm) for i in range(3))


def third_body_direct_acceleration(mu_m3_s2: float, r_m, r_k_m) -> tuple:
    """The definition, evaluated literally: ``-mu_k (rho/rho^3 + r_k/|r_k|^3)``.

    This is what the AC's reference stands against and what a naive
    implementation computes. It is kept and tested so the accuracy claim of
    :func:`third_body_acceleration` is a measured comparison rather than an
    assertion: for ``|r| << |r_k|`` it loses digits, and the test shows how
    many."""
    rho = (r_m[0] - r_k_m[0], r_m[1] - r_k_m[1], r_m[2] - r_k_m[2])
    rho_norm, rk_norm = _norm3(rho), _norm3(r_k_m)
    _require_positive("|r_k|", rk_norm, mu_m3_s2)
    _require_positive("|r - r_k|", rho_norm, mu_m3_s2)
    k_direct = -mu_m3_s2 / rho_norm ** 3
    k_indirect = -mu_m3_s2 / rk_norm ** 3
    return tuple(k_direct * rho[i] + k_indirect * r_k_m[i] for i in range(3))


def third_body_jacobian(mu_m3_s2: float, r_m, r_k_m) -> tuple:
    """``d a_3b / dr`` as an analytical 3x3 matrix: ``mu_k (-I/rho^3 + 3 rho
    rho^T / rho^5)``.

    The indirect term is constant in the spacecraft position, so the Jacobian
    of the grouped acceleration and of the literal definition are the same
    matrix -- nothing cancellation-prone survives into it, and there is no
    reason to finite-difference it. Rows are ``(da_x, da_y, da_z)`` against
    ``(dx, dy, dz)``; the velocity block is zero for every third-body model.
    """
    rho = (r_m[0] - r_k_m[0], r_m[1] - r_k_m[1], r_m[2] - r_k_m[2])
    rho_norm = _norm3(rho)
    _require_positive("|r - r_k|", rho_norm, mu_m3_s2)
    inv3 = mu_m3_s2 / rho_norm ** 3
    inv5 = 3.0 * inv3 / rho_norm ** 2
    return tuple(tuple(inv5 * rho[i] * rho[j] - (inv3 if i == j else 0.0) for j in range(3))
                 for i in range(3))


@dataclass(frozen=True)
class ThirdBodyGravityModel:
    """One third body, one ephemeris, one contract force model.

    The gravitational parameter is the catalogue value for the body (see
    :data:`~orbitopt.environment.ephemerides.PERTURBING_BODIES`) and its
    provenance is part of the model's; a ``mu_m3_s2`` in ``with_parameters``
    overrides the number for sensitivity runs and says so in the accuracy claim
    and the provenance list, so an overridden GM never travels under the
    catalogue's citation. ``body`` and ``ephemeris`` are identity keys: changing
    either means building a different model, and a configuration that asks for
    it fails rather than silently re-pointing a registered model at another
    body or another ephemeris.

    Validity is altitude-unbounded (a point-mass third-body term means anything
    outside the central body, and what bounds the sample is the sample) with the
    *ephemeris'* epoch range as a fail-closed epoch domain: a run in 2060
    against the analytic fit asks for an acceleration the fit cannot honestly
    give.
    """

    body: str
    ephemeris: EphemerisProvider = field(repr=False, default_factory=AnalyticalKeplerianEphemeris)
    gm_m3_s2: float | None = None
    model_id: str = ""

    def __post_init__(self):
        entry = require_perturbing_body(self.body, "third-body model")
        object.__setattr__(self, "body", entry.name)
        require_ephemeris_provider(self.ephemeris, f"model third-body-{entry.name}")
        if entry.name not in self.ephemeris.bodies:
            raise EphemerisContractError(
                f"model third-body-{entry.name}: ephemeris {self.ephemeris.provider_id} does not "
                f"deliver it, it covers {tuple(self.ephemeris.bodies)}")
        if not self.model_id:
            object.__setattr__(self, "model_id", f"third-body-{entry.name}")
        if self.gm_m3_s2 is not None:
            gm = float(self.gm_m3_s2)
            if not math.isfinite(gm) or gm <= 0.0:
                raise ContractRegistrationError(
                    f"{self.model_id}: gm_m3_s2={self.gm_m3_s2!r} must be finite and positive")
            object.__setattr__(self, "gm_m3_s2", gm)

    @property
    def body_entry(self) -> PerturbingBody:
        """The catalogue entry this model was built against."""
        return require_perturbing_body(self.body, f"model {self.model_id}")

    @property
    def mu_m3_s2(self) -> float:
        """The gravitational parameter in use: the override, else the catalogue."""
        return self.body_entry.gm_m3_s2 if self.gm_m3_s2 is None else self.gm_m3_s2

    @property
    def metadata(self) -> ForceModelMetadata:
        provider = self.ephemeris
        rng = provider.epoch_range_mjd2000
        if rng is None:
            note = (f"epochs unbounded because ephemeris {provider.provider_id} declares no epoch "
                    "range (its contract, not this model's silence); altitude unbounded -- a "
                    "point-mass third-body term means anything outside the central body")
        else:
            note = (f"epochs bounded by ephemeris {provider.provider_id} ({rng[0]:.1f} to "
                    f"{rng[1]:.1f} MJD2000): outside that the body position is not a claim, so "
                    "neither is the force; altitude unbounded -- a point-mass third-body term "
                    "means anything outside the central body")
        accuracy = (f"the acceleration error is the ephemeris' position error carried through the "
                    f"tidal sensitivity 2/|r - r_k|: {provider.accuracy_note}")
        provenance = [self.body_entry.gm_data_source(), _FQ_DERIVATION, *provider.provenance()]
        if self.gm_m3_s2 is not None:
            accuracy += (f"; gm overridden to {self.mu_m3_s2:g} m^3/s^2 by configuration, so the "
                         f"catalogue accuracy of gm_{self.body} does not apply")
            provenance.append(DataSource(
                item=f"gm_{self.body}_override", provenance="illustrative",
                source=f"configuration override of gm_{self.body} on model {self.model_id}",
                accuracy="whatever the caller intended it for"))
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(None, None, None if rng is None else rng[0],
                                    None if rng is None else rng[1], "error", note),
            fidelity=provider.fidelity, accuracy=accuracy, reference=_REFERENCE,
            provenance=tuple(provenance),
            supports_partials=True,
            summary=f"{self.body} third-body gravity via ephemeris {provider.provider_id}")

    # -- ForceModel protocol -------------------------------------------------
    def acceleration(self, sample) -> tuple:
        """a_3b at the sample's state and epoch, m/s^2, GCRS."""
        return third_body_acceleration(self.mu_m3_s2, sample.r_m,
                                       self._body_position_m(sample.t_mjd2000))

    def partials(self, sample) -> tuple:
        """Analytical ``(da/dr, da/dv)``; the velocity block is exactly zero."""
        j_v = tuple(tuple(0.0 for _ in range(3)) for _ in range(3))
        return third_body_jacobian(self.mu_m3_s2, sample.r_m,
                                   self._body_position_m(sample.t_mjd2000)), j_v

    def parameters(self) -> dict:
        return {"body": self.body, "mu_m3_s2": self.mu_m3_s2,
                "ephemeris": self.ephemeris.provider_id}

    def with_parameters(self, theta: Mapping) -> ThirdBodyGravityModel:
        """Rebuild with a new ``mu_m3_s2``; ``body`` and ``ephemeris`` must be
        confirmed unchanged, since they identify the model and the provider
        object behind an id cannot be reconstructed from a configuration
        document."""
        for key in theta:
            if key not in ("body", "mu_m3_s2", "ephemeris"):
                raise ContractRegistrationError(
                    f"{self.model_id}: unknown parameter {key!r}; this model takes "
                    "['body', 'mu_m3_s2', 'ephemeris']")
        for key, current in (("body", self.body), ("ephemeris", self.ephemeris.provider_id)):
            if key in theta and str(theta[key]).strip().lower() != current:
                raise ContractRegistrationError(
                    f"{self.model_id}: {key}={theta[key]!r} does not match this model's {current!r}; "
                    "a third-body model is built for one body and one ephemeris, not re-pointed")
        gm = theta.get("mu_m3_s2")
        # A value equal to the catalogue is the same claim the model already
        # makes, not an override: recording it as one would make a round-trip
        # through a configuration document change the disclosure.
        override = None if gm is None or float(gm) == self.body_entry.gm_m3_s2 else float(gm)
        return ThirdBodyGravityModel(body=self.body, ephemeris=self.ephemeris,
                                     gm_m3_s2=override, model_id=self.model_id)

    def _body_position_m(self, epoch_mjd2000: float) -> tuple:
        return self.ephemeris.position_m(self.body, epoch_mjd2000)


def third_body_models(ephemeris: EphemerisProvider | None = None,
                      bodies: tuple[str, ...] = LUNISOLAR_BODIES,
                      model_id_prefix: str = "third-body") -> tuple[ThirdBodyGravityModel, ...]:
    """One model per body against one ephemeris -- the pair to put in a stack.

    Defaults to the lunisolar pair (the two terms that dominate every geocentric
    budget) on a fresh
    :class:`~orbitopt.environment.ephemerides.AnalyticalKeplerianEphemeris`, so
    ``third_body_models()`` is a usable self-describing default and
    ``third_body_models(CallableEphemeris(...))`` is the high-precision one.
    Pass ``bodies=LUNISOLAR_BODIES + PLANET_BODIES`` for the full N-body tail.
    """
    wanted = tuple(dict.fromkeys(require_perturbing_body(b, "third_body_models").name
                                 for b in bodies))
    if not wanted:
        raise EphemerisContractError(
            "third_body_models: bodies must name at least one perturbing body")
    provider = (AnalyticalKeplerianEphemeris(bodies=wanted) if ephemeris is None else ephemeris)
    return tuple(ThirdBodyGravityModel(body=name, ephemeris=provider,
                                       model_id=f"{model_id_prefix}-{name}") for name in wanted)


__all__ = ["ThirdBodyGravityModel", "third_body_acceleration", "third_body_direct_acceleration",
           "third_body_jacobian", "third_body_models"]
