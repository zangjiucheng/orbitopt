"""Reference adapters: existing point-mass and ephemeris paths, gated (E20-11).

The contract layer (E20-01) says *how* a perturbation is registered,
disclosed and composed; this module answers "what about the physics paths
that already exist?" -- the SPICE-backed body states of
:mod:`orbitopt.bodies` / :mod:`orbitopt.verify.tudat_propagate` and the
seeded point-mass (two-body) Moon/Sun states of
:mod:`orbitopt.dynamics.nbody_gpu`. Those paths speak kilometres, sometimes
the ecliptic frame, and they fail *late* (a missing kernel surfaces as an
import or SPICE error at the first sample). An adapter re-exposes them as
:class:`~orbitopt.environment.contract.ForceModel` instances and moves every
refusal *before dispatch*: construction probes the backend and rejects

* **invalid coverage** -- an ephemeris whose declared epoch span does not
  contain the run's epoch window (or declares no span at all);
* **incompatible frames or centers** -- a rotating or ecliptic-without-a-
  defined-rotation frame, or a vector centered anywhere but the Earth,
  which is the central body of every contract model here;
* **unit errors** -- a declared length unit outside the closed vocabulary,
  or a probe state whose magnitude is what the numbers would be in a
  *different* unit (the classic km-given-as-m, a 1000x-sized acceleration);
* **unavailable backends** -- the optional library is not installed, which
  raises :class:`~orbitopt.environment.errors.BackendUnavailableError`
  here, at registration time, instead of at the first acceleration call.

Everything after the gate is the E20-01 contract unchanged: the models
register in a :class:`~orbitopt.environment.registry.ForceModelRegistry`,
compose in a :class:`~orbitopt.environment.stack.ForceModelStack`, and
carry metadata whose frame, epoch domain, fidelity and provenance are the
*backend's* disclosures -- a model may never advertise more than the
ephemeris driving it delivers. E20-12 qualifies exactly these adapters.

The module keeps the package's stdlib-only import rule: the tudatpy and
nbody paths are imported lazily, inside the concrete backends, so importing
:mod:`orbitopt.environment` never needs numpy, tudatpy or SPICE.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from typing import Mapping, Protocol, Sequence, runtime_checkable

from .contract import ForceModelMetadata
from .errors import (BackendUnavailableError, ContractRegistrationError,
                     FrameContractError, UnitContractError,
                     ValidityViolationError)
from .validity import ValidityDomain
from orbitopt.data_provenance import DataSource

#: Closed vocabulary of length units a backend may state its vectors in.
#: The adapter, not the caller, converts to metres -- every historical
#: ephemeris unit bug is a forgotten conversion, so conversion is centralised
#: and the vocabulary is closed: an undeclared unit is a refusal, not a guess.
POSITION_UNITS: Mapping[str, float] = {
    "m": 1.0,
    "km": 1.0e3,
    "AU": 1.495978707e11,  # IAU 2012 resolution B2, exact by definition
}

#: Obliquity of the ecliptic of the J2000 epoch in radians, as the SPICE frame
#: ECLIPJ2000 defines it: 84381.448" (IAU 1976, NAIF frames required reading).
#: ECLIPJ2000 is the frame the backends state, so its rotation to the J2000
#: mean equator uses the frame's own constant, not the IAU 2006 value
#: 84381.406" (0.042" apart: 30 km at 1 au). The rotation is exact and fixed
#: -- unlike MECLIPJ2000 (mean ecliptic of date), which is not and is
#: therefore refused.
ECLIPTIC_J2000_OBLIQUITY_RAD = math.radians(84381.448 / 3600.0)

#: Backend frame names mapped to the contract frame they may state a force
#: law in. The equatorial aliases agree with GCRS to frame-bias level
#: (< ~200 m at lunar distance, ~1e-6 relative on a third-body
#: acceleration); the ecliptic entry is accepted only because the rotation
#: into the equatorial frame is exact by the frame's definition. Anything
#: else -- rotating Earth-fixed frames, TEME, frames of date -- raises:
#: conversion of *samples* stays in orbitopt.flightlab.frames, and a force
#: model silently evaluated in axes rotated 23 degrees from its own is
#: exactly the error this gate exists to refuse.
BACKEND_FRAME_ALIASES: Mapping[str, tuple[str, bool]] = {
    "GCRS": ("GCRS", False),
    "J2000": ("GCRS", False),
    "EME2000": ("GCRS", False),
    "ICRF": ("GCRS", False),
    "ICRS": ("GCRS", False),
    "ECLIPJ2000": ("GCRS", True),
}

#: Backend centre names accepted, normalised. The contract models here are
#: geocentric; a solar-system-barycentric or planet-centric vector is not
#: "the same position in a different center" for a direct+indirect third
#: body -- the subtraction *is* the physics -- so anything but Earth is a
#: refusal, naming what was found.
BACKEND_CENTRE_ALIASES: Mapping[str, str] = {
    "EARTH": "earth",
    "399": "earth",
    "TEME": "earth",  # center name only; the TEME *frame* is refused above
}

#: The gravitational parameters the reference third-body models use, keyed
#: by lower-case body name, each carrying its own citation. Earth is absent
#: on purpose: it is the central body, not a perturber.
REFERENCE_THIRD_BODY_GM: Mapping[str, DataSource] = {
    "sun": DataSource(item="gm_sun", provenance="official",
                      source="JPL DE440 gravitational parameter (1.327124400419e20 m^3/s^2)",
                      accuracy="1e-9 relative", as_of="2020"),
    "moon": DataSource(item="gm_moon", provenance="official",
                       source="JPL DE440 gravitational parameter (4.9028000661e12 m^3/s^2)",
                       accuracy="1.5e-4 relative (lunar GM from lunar laser ranging)", as_of="2020"),
}
_GM_M3_S2 = {"sun": 1.327124400419e20, "moon": 4.9028000661e12}

#: Conservative declared coverage of the standard tudat SPICE kernel pool:
#: 1950-01-01 to 2050-01-01 in MJD2000. The planetary DE kernel reaches
#: farther, but the companion kernels (frames, atmospheres, Earth orientation)
#: are narrower, and an adapter may only claim what the whole pool delivers.
#: Construction accepts an override for a caller who loaded a wider, *known*
#: kernel set -- and the probe still refuses if the epoch cannot be delivered.
SPICE_STANDARD_KERNELS_COVERAGE_MJD2000 = (-18262.0, 18263.0)

#: Geocentric distance [m] and speed [m/s] windows, wide enough to bound any
#: epoch of a circular orbit but tight enough to separate metres, kilometres
#: and astronomical units (they differ by 1e3 and 1.5e11). The probe checks
#: every delivered state against its body's window; a miss that lands inside
#: another unit's window is reported as that unit error.
_STATE_WINDOWS = {
    "sun": ((1.38e11, 1.62e11), (2.5e4, 3.4e4)),
    "moon": ((3.4e8, 4.6e8), (0.5e3, 2.0e3)),
    "default": ((3.5e10, 5.1e12), (5.0, 1.0e5)),
}


def unit_factor_to_metres(unit: object, where: str) -> float:
    """The metre conversion factor of a declared length unit; raises
    :class:`~orbitopt.environment.errors.UnitContractError` for anything
    outside the closed :data:`POSITION_UNITS` vocabulary (fail-closed: an
    unknown unit is never guessed at)."""
    if not isinstance(unit, str) or unit not in POSITION_UNITS:
        raise UnitContractError(
            f"{where}: length unit {unit!r} not in the closed vocabulary "
            f"{sorted(POSITION_UNITS)} -- declare the unit the backend actually "
            "returns; conversion is the adapter's job")
    return POSITION_UNITS[unit]


def ecliptic_to_equatorial(vector: Sequence[float]) -> tuple[float, float, float]:
    """Rotate a J2000 ecliptic (ECLIPJ2000) vector into the J2000
    mean-equatorial frame: R1(obliquity) about the shared x axis (the
    equinox). Exact by the definition of ECLIPJ2000; applies to positions
    and velocities alike."""
    x, y, z = (float(c) for c in vector)
    cos_e, sin_e = math.cos(ECLIPTIC_J2000_OBLIQUITY_RAD), math.sin(ECLIPTIC_J2000_OBLIQUITY_RAD)
    return (x, cos_e * y - sin_e * z, sin_e * y + cos_e * z)


def normalize_backend_frame(frame: object, where: str) -> tuple[str, bool]:
    """The ``(contract_frame, rotates_from_ecliptic)`` pair a backend frame
    name maps to; raises :class:`~orbitopt.environment.errors.FrameContractError`
    for a frame outside :data:`BACKEND_FRAME_ALIASES` (rotating frames,
    frames of date, unknown dialects -- see the table's comment)."""
    key = str(frame).strip().upper() if isinstance(frame, str) else frame
    if key not in BACKEND_FRAME_ALIASES:
        raise FrameContractError(
            f"{where}: backend frame {frame!r} is not an accepted geocentric inertial frame "
            f"{sorted(BACKEND_FRAME_ALIASES)}; force models must be stated in an inertial frame "
            "(convert sample frames via orbitopt.flightlab.frames, never by relabelling)")
    return BACKEND_FRAME_ALIASES[key]


def normalize_backend_center(center: object, where: str) -> str:
    """The normalised centre name of a backend, validated to be the Earth;
    raises :class:`~orbitopt.environment.errors.FrameContractError` naming
    the centre found otherwise (frame and centre are one coordinate system,
    so one error type covers both refusals)."""
    key = str(center).strip().upper() if isinstance(center, str) else center
    if key in BACKEND_CENTRE_ALIASES:
        return BACKEND_CENTRE_ALIASES[key]
    raise FrameContractError(
        f"{where}: backend centre {center!r} is not the Earth; the contract's reference models "
        "are geocentric and a barycentric or planet-centric state is not convertible by relabeling")


def validate_coverage(coverage: object, epoch_window: tuple[float, float] | None,
                      where: str) -> tuple[float, float]:
    """The declared coverage, checked to be a usable epoch span containing
    the requested window; raises
    :class:`~orbitopt.environment.errors.ContractRegistrationError` on an
    undeclared, malformed, reversed or non-finite span, or on a requested
    window that reaches outside the coverage. An ephemeris that cannot say
    what it covers has no validity domain to disclose, so it does not adapt.
    Returns the coverage ``(lo, hi)`` as floats."""
    if not isinstance(coverage, (tuple, list)) or len(coverage) != 2:
        raise ContractRegistrationError(
            f"{where}: coverage must be a declared (min, max) MJD2000 pair; an ephemeris that "
            "does not state its epoch span cannot back a model with a validity domain")
    lo, hi = coverage
    try:
        lo, hi = float(lo), float(hi)
    except (TypeError, ValueError):
        raise ContractRegistrationError(
            f"{where}: coverage bounds {coverage!r} are not numbers") from None
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        raise ContractRegistrationError(
            f"{where}: coverage ({lo!r}, {hi!r}) is not a finite, ordered epoch span")
    if epoch_window is not None:
        w_lo, w_hi = (float(epoch_window[0]), float(epoch_window[1]))
        if not (math.isfinite(w_lo) and math.isfinite(w_hi)) or w_lo > w_hi:
            raise ContractRegistrationError(
                f"{where}: requested epoch window {epoch_window!r} is not a finite, ordered pair")
        if w_lo < lo or w_hi > hi:
            raise ContractRegistrationError(
                f"{where}: requested epoch window ({w_lo}, {w_hi}) is outside the backend coverage "
                f"({lo}, {hi}) -- the ephemeris would silently extrapolate or raise mid-run")
    return (lo, hi)


def require_backend(module_name: str, where: str) -> object:
    """Import an optional backend module *now*, before any dispatch; returns
    the module. Raises :class:`~orbitopt.environment.errors.BackendUnavailableError`
    when it is not installed -- an unavailable backend is a configuration
    refusal, not a runtime surprise at the first sample."""
    try:
        return import_module(module_name)
    except ImportError:
        raise BackendUnavailableError(
            f"{where}: backend module {module_name!r} is not installed; install it or "
            "register a model against an available backend") from None


@runtime_checkable
class EphemerisBackend(Protocol):
    """What an adapter needs from a state-delivering library.

    The protocol is *declarations plus one call*: the declarations (identity,
    frame, centre, native length unit, coverage span, fidelity, accuracy
    sentence, provenance) are what the gate checks and what the model's
    metadata discloses; ``state_at`` is the only physics call. A backend
    hands back vectors in its own declared frame/centre/unit and must itself
    fail closed on an epoch outside its coverage or an undeliverable body.
    """

    backend_id: str
    frame: str
    center: str
    length_unit: str
    coverage_mjd2000: tuple[float, float] | None
    fidelity: str
    accuracy_note: str
    provenance: tuple[DataSource, ...]

    def state_at(self, body: str, t_mjd2000: float) -> tuple[Sequence[float], Sequence[float]]:
        """Position and velocity of ``body`` relative to the declared centre
        at UTC epoch ``t_mjd2000``, in the declared frame and unit."""
        ...


@dataclass(frozen=True)
class BackendGate:
    """The vetted view of a backend: what the gate accepted, as values.

    Produced by :func:`validate_backend`; a model holds one instead of a raw
    backend, so "was checked before dispatch" is part of the object's type,
    not a memory of its constructor."""

    backend: EphemerisBackend
    frame: str
    rotates_from_ecliptic: bool
    center: str
    length_unit: str
    unit_factor_m: float
    coverage_mjd2000: tuple[float, float]
    epoch_window_mjd2000: tuple[float, float] | None

    def state_m(self, body: str, t_mjd2000: float) -> tuple[tuple, tuple]:
        """The backend's state, converted to metres (and rotated into the
        equatorial frame when the backend states ECLIPJ2000). The one unit
        conversion site for every dispatched evaluation."""
        position, velocity = self.backend.state_at(body, t_mjd2000)
        r = tuple(float(c) * self.unit_factor_m for c in position)
        v = tuple(float(c) * self.unit_factor_m for c in velocity)
        if self.rotates_from_ecliptic:
            r, v = ecliptic_to_equatorial(r), ecliptic_to_equatorial(v)
        return r, v


def third_body_direct_acceleration(body_r_m: Sequence[float], mu_m3_s2: float,
                                   r_m: Sequence[float]) -> tuple[float, float, float]:
    """The literal direct+indirect third-body acceleration
    ``mu_k (rho/rho^3 - r_k/r_k^3)`` for a geocentric body state.

    Kept literal (no f(q) regrouping) because these adapters exist to be
    *compared against* the contract's own models, not to out-evaluate them:
    the cancellation here is |r|/|r_k| ~ 4e-5 for lunisolar geometry, ~5
    digits lost, ~11 kept -- far inside the tolerance of any comparison this
    layer is built for. A model that must hold precision in adversarial
    geometry is the third-body contract model's job, not the adapter's.
    """
    br, rr = (tuple(float(c) for c in body_r_m), tuple(float(c) for c in r_m))
    rho = tuple(br[i] - rr[i] for i in range(3))
    rho_n = math.sqrt(sum(c * c for c in rho))
    br_n = math.sqrt(sum(c * c for c in br))
    if rho_n <= 0.0 or br_n <= 0.0:
        raise ValidityViolationError("third-body acceleration is singular at r_k = 0 or r = r_k")
    k_direct = mu_m3_s2 / rho_n ** 3
    k_indirect = -mu_m3_s2 / br_n ** 3
    return tuple(k_direct * rho[i] + k_indirect * br[i] for i in range(3))


def _plausibility_finding(unit: str, factor: float, body: str,
                          position_m: float, speed_m_s: float) -> str | None:
    """Empty when the converted probe state sits inside the body's window;
    otherwise the diagnosis sentence -- naming another unit when the raw
    numbers are what they would be in it (the constructive check that turns
    "implausible" into "you handed km and called it m")."""
    pos_lo, pos_hi = _STATE_WINDOWS.get(body, _STATE_WINDOWS["default"])[0]
    vel_lo, vel_hi = _STATE_WINDOWS.get(body, _STATE_WINDOWS["default"])[1]
    if pos_lo <= position_m <= pos_hi and vel_lo <= speed_m_s <= vel_hi:
        return None
    raw_pos = position_m / factor
    raw_speed = speed_m_s / factor
    for candidate, candidate_factor in POSITION_UNITS.items():
        if candidate == unit:
            continue
        p, s = raw_pos * candidate_factor, raw_speed * candidate_factor
        if pos_lo <= p <= pos_hi and vel_lo <= s <= vel_hi:
            return (f"the state magnitude is what it would be in {candidate!r}, not the declared "
                    f"{unit!r} (position {position_m:.6g} m, speed {speed_m_s:.6g} m/s; expected "
                    f"position within [{pos_lo:.6g}, {pos_hi:.6g}] m)")
    return (f"position {position_m:.6g} m / speed {speed_m_s:.6g} m/s is outside the physical window "
            f"for body {body!r} about Earth: position [{pos_lo:.6g}, {pos_hi:.6g}] m, "
            f"speed [{vel_lo:.6g}, {vel_hi:.6g}] m/s")


def validate_backend(backend: EphemerisBackend, *, bodies: Sequence[str] = (),
                     epoch_window_mjd2000: tuple[float, float] | None = None,
                     where: str = "backend") -> BackendGate:
    """The whole pre-dispatch gate, in refusal order: structure, frame,
    centre, unit vocabulary, coverage vs. the requested window, then a live
    probe of every body the model will ask for (delivered? finite? the right
    order of magnitude to be metres given the declared unit?).

    Raises the contract error naming what was refused; returns the
    :class:`BackendGate` only when every check passed."""
    if not isinstance(backend, EphemerisBackend):
        raise ContractRegistrationError(
            f"{where}: {type(backend).__name__} is not an EphemerisBackend (needs backend_id, "
            "frame, center, length_unit, coverage_mjd2000, fidelity, accuracy_note, "
            "provenance, state_at)")
    backend_id = getattr(backend, "backend_id", None)
    if not isinstance(backend_id, str) or not backend_id.strip():
        raise ContractRegistrationError(f"{where}: backend_id must be a non-blank string")
    where = f"{where} {backend_id!r}"
    frame, rotates = normalize_backend_frame(backend.frame, where)
    center = normalize_backend_center(backend.center, where)
    factor = unit_factor_to_metres(backend.length_unit, where)
    coverage = validate_coverage(backend.coverage_mjd2000, epoch_window_mjd2000, where)
    if not isinstance(backend.fidelity, str) or not backend.fidelity:
        raise ContractRegistrationError(f"{where}: fidelity disclosure is required")
    if not isinstance(backend.accuracy_note, str) or not backend.accuracy_note.strip():
        raise ContractRegistrationError(f"{where}: accuracy_note disclosure is required")
    provenance = tuple(getattr(backend, "provenance", ()))
    if not provenance or not all(isinstance(p, DataSource) for p in provenance):
        raise ContractRegistrationError(
            f"{where}: provenance must declare at least one DataSource")
    lo, hi = epoch_window_mjd2000 if epoch_window_mjd2000 is not None else coverage
    probe_t = 0.5 * (lo + hi)
    for body in bodies:
        try:
            position, velocity = backend.state_at(str(body), probe_t)
        except ValidityViolationError:
            raise
        except Exception as exc:
            raise ContractRegistrationError(
                f"{where}: probe state of body {body!r} at epoch {probe_t!r} failed: {exc}") from None
        vectors = (tuple(position), tuple(velocity))
        if any(len(vec) != 3 or not all(math.isfinite(c) for c in map(float, vec))
               for vec in vectors):
            raise ContractRegistrationError(
                f"{where}: probe state of body {body!r} is not two finite 3-vectors: {vectors}")
        r_m = tuple(float(c) * factor for c in vectors[0])
        v_m = tuple(float(c) * factor for c in vectors[1])
        r_norm = math.sqrt(sum(c * c for c in r_m))
        v_norm = math.sqrt(sum(c * c for c in v_m))
        finding = _plausibility_finding(backend.length_unit, factor, str(body).lower(),
                                        r_norm, v_norm)
        if finding is not None:
            raise UnitContractError(f"{where}: probe of body {body!r}: {finding}")
    return BackendGate(backend=backend, frame=frame, rotates_from_ecliptic=rotates,
                       center=center, length_unit=backend.length_unit, unit_factor_m=factor,
                       coverage_mjd2000=coverage, epoch_window_mjd2000=epoch_window_mjd2000)


class ReferenceThirdBodyModel:
    """One lunisolar point-mass third body, pointed by a gated backend.

    Wraps the existing SPICE / seeded-point-mass state paths as a contract
    force model: ``acceleration(sample)`` evaluates the direct+indirect
    point-mass term at the body state the backend delivers, in metres, in
    the model's frame. The metadata is *derived, not asserted*: frame and
    epoch domain come from the gate, and fidelity, accuracy and provenance
    from the backend's own disclosures, so a model driven by a Kepler-seeded
    state never advertises DE440. ``body`` and ``backend`` are identity keys
    a configuration cannot re-point (that would be a different model, with a
    different id); only the gravitational parameter is tunable, and an
    override is disclosed as one.
    """

    def __init__(self, body: str, backend: EphemerisBackend, *,
                 model_id: str = "", epoch_window_mjd2000: tuple[float, float] | None = None,
                 mu_m3_s2: float | None = None):
        key = str(body).strip().lower()
        if key not in _GM_M3_S2:
            raise ContractRegistrationError(
                f"reference third body {body!r} not in {sorted(_GM_M3_S2)}; the Earth is the "
                "central body, not a perturber")
        self._body = key
        self._gate = validate_backend(backend, bodies=(key,),
                                      epoch_window_mjd2000=epoch_window_mjd2000,
                                      where="reference third-body model")
        catalogue = _GM_M3_S2[key]
        if mu_m3_s2 is None:
            self._mu = catalogue
            self._mu_source = REFERENCE_THIRD_BODY_GM[key]
            self._mu_accuracy = catalogue_accuracy(key)
        else:
            mu = float(mu_m3_s2)
            if not math.isfinite(mu) or mu <= 0.0:
                raise ContractRegistrationError(
                    f"reference-third-body-{key}: mu_m3_s2={mu_m3_s2!r} must be finite and positive")
            self._mu = mu
            self._mu_source = DataSource(
                item=f"gm_{key}", provenance="derived",
                source=f"caller override {mu!r} m^3/s^2 (catalogue value was {catalogue!r})",
                accuracy="as declared by the caller")
            self._mu_accuracy = f"caller override ({self._mu_accuracy_note(mu, catalogue)})"
        self._model_id = str(model_id).strip() if model_id else f"reference-third-body-{key}"
        self._provenance = (tuple(self._gate.backend.provenance) + (self._mu_source,))

    def _mu_accuracy_note(self, mu: float, catalogue: float) -> str:
        rel = abs(mu - catalogue) / catalogue
        return f"{rel:.3g} relative to the DE440 catalogue value"

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def body(self) -> str:
        return self._body

    @property
    def gate(self) -> BackendGate:
        return self._gate

    @property
    def metadata(self) -> ForceModelMetadata:
        backend = self._gate.backend
        lo, hi = (self._gate.epoch_window_mjd2000 if self._gate.epoch_window_mjd2000 is not None
                  else self._gate.coverage_mjd2000)
        validity = ValidityDomain(
            None, None, lo, hi, "error",
            note=("valid only where the driving ephemeris covers the epoch "
                  f"(backend {backend.backend_id} claims [{self._gate.coverage_mjd2000[0]}, "
                  f"{self._gate.coverage_mjd2000[1]}]); point-mass body, direct+indirect form"))
        return ForceModelMetadata(
            model_id=self._model_id, frame=self._gate.frame, validity=validity,
            fidelity=backend.fidelity,
            accuracy=(f"position source: {backend.accuracy_note}; plus the direct+indirect "
                      f"point-mass form itself (no figure/planets), gravity field not involved; "
                      f"body GM accuracy {self._mu_accuracy}"),
            reference=("Brouwer & Clemence, Methods of Celestial Mechanics (1961), §5.6 "
                       "(direct + indirect third-body acceleration); Vallado 4th ed., §8.5"),
            provenance=self._provenance,
            required_inputs=(),
            supports_partials=False,
            summary=f"third-body point-mass gravity of {self._body} via backend "
                    f"{backend.backend_id}")

    def acceleration(self, sample) -> tuple:
        body_r_m, _ = self._gate.state_m(self._body, sample.t_mjd2000)
        return third_body_direct_acceleration(body_r_m, self._mu, sample.r_m)

    def parameters(self) -> dict:
        return {"body": self._body, "mu_m3_s2": self._mu, "backend": self._gate.backend.backend_id}

    def with_parameters(self, theta) -> "ReferenceThirdBodyModel":
        theta = dict(theta)
        for key in theta:
            if key not in ("body", "mu_m3_s2", "backend"):
                raise ContractRegistrationError(
                    f"{self._model_id}: unknown parameter {key!r}; takes "
                    "body, mu_m3_s2, backend")
        for key, current in (("body", self._body), ("backend", self._gate.backend.backend_id)):
            if key in theta and str(theta[key]) != current:
                raise ContractRegistrationError(
                    f"{self._model_id}: {key} is an identity key (this model is "
                    f"{current!r}); build the other model instead of re-pointing it")
        mu = theta.get("mu_m3_s2")
        return ReferenceThirdBodyModel(
            self._body, self._gate.backend, model_id=self._model_id,
            epoch_window_mjd2000=self._gate.epoch_window_mjd2000,
            mu_m3_s2=None if mu is None or float(mu) == self._mu else float(mu))


def catalogue_accuracy(body: str) -> str:
    """The declared accuracy sentence of the catalogue GM for one body."""
    return REFERENCE_THIRD_BODY_GM[body].accuracy or "as published"


class TudatSpiceBackend:
    """The existing tudatpy SPICE state path, declared.

    Queries ``tudatpy.interface.spice.get_body_cartesian_state_at_epoch`` --
    the same call the verification propagator and the n-body seeding use --
    geocentric, in the backend frame given at construction (default
    ``"J2000"``,     the contract-compatible one; ``"ECLIPJ2000"`` is accepted
    too, and the adapter rotates it). SPICE through tudat delivers
    **metres** (tudat is SI-internal -- the reason ``nbody_gpu``'s seed
    helpers divide the raw state by 1000 to get their kilometres), so that is
    what the backend declares and what the gate checks. ``state_at`` converts
    the contract's UTC MJD2000
    epoch to TDB seconds with the package's own
    :func:`orbitopt.timescales.utc_mjd2000_to_tdb_seconds`, the existing
    time path, and refuses epochs outside the declared coverage before SPICE
    sees them.
    """

    def __init__(self, *, frame: str = "J2000",
                 coverage_mjd2000: tuple[float, float] | None = SPICE_STANDARD_KERNELS_COVERAGE_MJD2000,
                 kernels: str = "standard"):
        require_backend("tudatpy", "TudatSpiceBackend")
        if kernels != "standard":
            raise ContractRegistrationError(
                f"TudatSpiceBackend: kernels={kernels!r} unknown; this backend loads tudat's "
                "standard pool only -- wrap your own kernel set behind another backend object")
        self._frame = str(frame)
        self._coverage = (None if coverage_mjd2000 is None
                          else validate_coverage(coverage_mjd2000, None, "TudatSpiceBackend"))

    @property
    def backend_id(self) -> str:
        return "tudat-spice"

    @property
    def frame(self) -> str:
        return self._frame

    @property
    def center(self) -> str:
        return "EARTH"

    @property
    def length_unit(self) -> str:
        return "m"

    @property
    def coverage_mjd2000(self) -> tuple[float, float] | None:
        return self._coverage

    @property
    def fidelity(self) -> str:
        return "high-fidelity"

    @property
    def accuracy_note(self) -> str:
        return ("DE440-class planetary ephemeris via SPICE: sub-kilometre body positions at "
                "1 AU for the standard kernel pool")

    @property
    def provenance(self) -> tuple[DataSource, ...]:
        return (DataSource(
            item="spice_standard_kernels", provenance="official",
            source="NASA NAIF SPICE kernels as loaded by tudat "
                   "(tudatpy.interface.spice.load_standard_kernels; DE440 planetary ephemeris)",
            accuracy="DE440 fit residuals (sub-km at 1 AU, degraded for the Moon)",
            as_of="2020"),)

    def state_at(self, body: str, t_mjd2000: float):
        if self._coverage is None:
            raise ValidityViolationError("TudatSpiceBackend: no coverage declared")
        lo, hi = self._coverage
        t = float(t_mjd2000)
        if not (lo <= t <= hi):
            raise ValidityViolationError(
                f"TudatSpiceBackend: epoch {t!r} MJD2000 is outside the declared coverage "
                f"[{lo}, {hi}] -- refusing to extrapolate the kernel pool")
        from orbitopt.timescales import utc_mjd2000_to_tdb_seconds
        from tudatpy.interface import spice
        if not getattr(spice, "_orbitopt_kernels_loaded", False):
            spice.load_standard_kernels()
            setattr(spice, "_orbitopt_kernels_loaded", True)
        state = spice.get_body_cartesian_state_at_epoch(
            str(body).capitalize(), "Earth", self._frame, "NONE",
            utc_mjd2000_to_tdb_seconds(t))
        return (tuple(float(c) for c in state[:3]), tuple(float(c) for c in state[3:]))


class NbodyKeplerPointMassBackend:
    """The existing seeded point-mass path of
    :mod:`orbitopt.dynamics.nbody_gpu`, declared.

    ``get_moon_state0`` / ``get_sun_state0`` sample SPICE once at a seed
    epoch and propagate the state as a two-body orbit under its module
    constants -- cheap, dependency-light, and honest about its envelope: the
    osculating ellipse diverges from the real Moon "by hundreds of thousands
    of km" over years, so this backend's coverage is *seeded epoch ± span*,
    the narrowest honest span the point-mass path claims (default ±3 days),
    not the kernel's. The probe at construction seeds through the same path,
    so an unavailable tudatpy or an unsplittable seed epoch is a refusal
    before dispatch. States come back in the module's own conventions:
    ECLIPJ2000, kilometres -- the gate rotates and converts.
    """

    def __init__(self, body: str, *, seed_epoch_mjd2000: float, span_days: float = 3.0):
        key = str(body).strip().lower()
        if key not in ("sun", "moon"):
            raise ContractRegistrationError(
                f"NbodyKeplerPointMassBackend: body {body!r} not in ('sun', 'moon')")
        require_backend("tudatpy", "NbodyKeplerPointMassBackend")
        require_backend("numpy", "NbodyKeplerPointMassBackend")
        self._body = key
        self._seed = float(seed_epoch_mjd2000)
        span = float(span_days)
        if not math.isfinite(self._seed) or not math.isfinite(span) or span <= 0.0:
            raise ContractRegistrationError(
                f"NbodyKeplerPointMassBackend: seed {seed_epoch_mjd2000!r} / span "
                f"{span_days!r} must be finite, span positive")
        self._span_s = span * 86400.0
        self._coverage = (self._seed - span, self._seed + span)

    @property
    def backend_id(self) -> str:
        return f"nbody-kepler-{self._body}"

    @property
    def frame(self) -> str:
        return "ECLIPJ2000"

    @property
    def center(self) -> str:
        return "EARTH"

    @property
    def length_unit(self) -> str:
        return "km"

    @property
    def coverage_mjd2000(self) -> tuple[float, float] | None:
        return self._coverage

    @property
    def fidelity(self) -> str:
        return "two-body"

    @property
    def accuracy_note(self) -> str:
        return ("two-body osculating propagation of one SPICE-seeded state; diverges from the "
                "real body orbit as 1.5e-5 km/day-ish over days (node regression, solar "
                "perturbation neglected) and by hundreds of thousands of km over years -- "
                "valid only inside its seed window")

    @property
    def provenance(self) -> tuple[DataSource, ...]:
        return (DataSource(
            item=f"nbody_seed_{self._body}", provenance="official",
            source="tudatpy SPICE seed state via orbitopt.dynamics.nbody_gpu.get_"
                   f"{self._body}_state0, propagated by the module's universal-variable Kepler core",
            accuracy="seed state DE440-class; propagated two-body",
            as_of="2020"),)

    def state_at(self, body: str, t_mjd2000: float):
        if str(body).strip().lower() != self._body:
            raise ValidityViolationError(
                f"NbodyKeplerPointMassBackend: body {body!r} is not the seeded body {self._body!r}")
        t = float(t_mjd2000)
        lo, hi = self._coverage
        if not (lo <= t <= hi):
            raise ValidityViolationError(
                f"NbodyKeplerPointMassBackend: epoch {t!r} is outside the seed window "
                f"[{lo}, {hi}] -- the osculating point-mass path diverges outside it")
        import numpy as np

        from orbitopt.dynamics.nbody_gpu import moon_state_batch, sun_state_batch
        from orbitopt.timescales import utc_mjd2000_to_tdb_seconds
        seed_tdb = utc_mjd2000_to_tdb_seconds(self._seed)
        dt = np.array([utc_mjd2000_to_tdb_seconds(t) - seed_tdb])
        # The module's own seeded path: one SPICE sample at the seed epoch,
        # propagated as a two-body relative orbit (the Moon with mu_earth +
        # mu_moon, per moon_state_batch's docstring). use_gpu=False keeps it
        # on the host; the returned (1, 3) arrays are kilometres, ECLIPJ2000.
        propagate = moon_state_batch if self._body == "moon" else sun_state_batch
        r_km, v_km_s = propagate(dt, use_gpu=False, seed_epoch_ephemeris_seconds=seed_tdb)
        return (tuple(float(c) for c in r_km[0]), tuple(float(c) for c in v_km_s[0]))


def foundation_models(backend: EphemerisBackend, *, bodies: Sequence[str] = ("sun", "moon"),
                      epoch_window_mjd2000: tuple[float, float] | None = None,
                      model_id_prefix: str = "reference") -> tuple[ReferenceThirdBodyModel, ...]:
    """Build (and gate) one :class:`ReferenceThirdBodyModel` per body.

    This is the registration entry point E20-11's subject asks for: pass the
    backend you want pointed at and the epoch window your run spans, and
    every refusal -- coverage, frame, centre, unit, missing library --
    raises here, before any model exists to dispatch. The models are opt-in:
    hand the returned tuple to ``ForceModelRegistry().register`` (or
    ``default_registry()`` then ``register``); the built-in catalogue and its
    digests are deliberately not moved."""
    out = []
    for body in bodies:
        out.append(ReferenceThirdBodyModel(
            body, backend, model_id=f"{model_id_prefix}-third-body-{str(body).strip().lower()}",
            epoch_window_mjd2000=epoch_window_mjd2000))
    return tuple(out)
