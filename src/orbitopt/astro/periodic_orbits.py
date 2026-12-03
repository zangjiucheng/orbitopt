"""Periodic-orbit differential correctors, continuation and family catalogs (E17-06, task #518).

This is the periodic-orbit machinery :mod:`orbitopt.astro.cr3bp` deliberately
left out: on top of the exact model and its state-transition matrix it
provides

* symmetry-exploiting correctors for the two crossing classes that carry the
  Earth-Moon standard families -- ``"planar"`` (orthogonal crossing of the
  x axis: every planar symmetric orbit and the distant retrograde orbits)
  and ``"xz"`` (orthogonal crossing of the primaries' orbital plane: halo,
  vertical and axial orbits) -- driven by the variational propagation of
  E17-02, so the Newton Jacobian is the STM itself, not a finite-difference
  shadow of it;
* general periodic-orbit correctors -- single shooting and multiple
  shooting on the full closure residual with a transversal phase condition
  and an energy condition -- for orbits of unknown symmetry (the family
  builders below do not use them: every catalog member is symmetric);
* natural-parameter and pseudo-arclength continuation. Pseudo-arclength is
  what crosses folds and branch points: the halo family folds in ``C_J``
  toward the near-rectilinear regime, and the vertical and halo families
  branch off the planar one, where a natural parameter marches the Newton
  system into a singular Jacobian;
* the characterization every acceptance number is stated in: period ``T``,
  Jacobi constant ``C_J``, monodromy matrix ``M = Phi(T, 0)``, closure
  residual, eigenvalue classification -- one variational propagation per
  orbit produces all of it, and it seals into the contract's
  :class:`~orbitopt.astro.multibody.PeriodicOrbitArtifact` and
  :class:`~orbitopt.astro.multibody.StabilityCertificate`;
* family builders for the catalog the task names -- planar Lyapunov L1/L2,
  northern/southern halo L1/L2 through the near-rectilinear fold, DRO,
  vertical and axial L1/L2 -- collected into strict-JSON catalogs
  (:class:`PeriodicOrbitFamily` documents, schema
  ``orbitopt/schemas/periodic-orbit-family-1.0.json``) for E18.

Conventions are the contract's (:mod:`orbitopt.astro.multibody`): canonical
synodic units, ``mu`` derived from the system, ``C_J = 2*Omega - |v|^2``,
time in TU. The numerics: DOP853 at ``rtol = 1e-13 / atol = 1e-14`` for the
standalone correctors and one notch tighter (``CATALOG_RTOL`` /
``CATALOG_ATOL``) for every catalog member (the closure criterion is
``1e-11`` and the corrector residual is dominated by integration error, so
the tolerance sits below it, not on top of it), Newton to ``1e-13``
max-residual, pseudo-arclength steps accepted only when they stay on their
branch (bounded sideways deviation and tangent turn, else halved), and an
arclength floor that turns a failed step into a recorded terminus instead of
an exception. The halo branches are seeded off the planar family's
vertical-critical orbit with ``z0`` held away from zero, so the planar
branch the xz residual also admits cannot be reached.

    from orbitopt.astro.multibody import system_from_preset
    from orbitopt.astro.cr3bp import CR3BPModel
    from orbitopt.astro.periodic_orbits import correct_planar, planar_lyapunov_seed
    model = CR3BPModel(system_from_preset("earth-moon"))
    orbit = correct_planar(model, *planar_lyapunov_seed(model, "L2", 1.0e-4))
    orbit.closure_inf        # ~1e-13: ||x(T) - x(0)||_inf
    orbit.classification     # 'unstable' -- collinear families always are

Closure is reported as ``max_j |x(T)_j - x(0)_j|`` from the final variational
propagation (an ``inf`` norm, as the acceptance criterion states it); the
sealed contract artifact recomputes its own 2-norm gap from its stored
samples, which is the same error seen through a different norm.
"""
from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    CR3BPModelError,
    SingularityGuardTrip,
    eom_jacobian,
    equations_of_motion,
    jacobi_constant,
    pseudo_potential_gradient,
)
from orbitopt.astro.multibody import (
    PeriodicOrbitArtifact,
    Provenance,
    StabilityCertificate,
    classify_monodromy,
)

#: Newton stops at this max-abs residual (the acceptance criterion is 1e-11;
#: the corrector drives an order below it so integration error, not iteration
#: error, is the reported floor).
DEFAULT_NEWTON_TOL = 1.0e-13
#: Integration tolerances for every corrector/characterization propagation.
CORRECTOR_RTOL = 1.0e-13
CORRECTOR_ATOL = 1.0e-14
#: Pseudo-arclength step (in the mixed DU/VU/TU space of the corrector
#: unknowns): the starting step, its growth factor after an easy step, its
#: cap, and the floor below which a step that still fails means the family
#: has ended rather than the step being too large.
DEFAULT_ARC_STEP = 2.0e-3
ARC_GROWTH = 1.25
MAX_ARC_STEP = 5.0e-2
MIN_ARC_STEP = 2.0e-5
#: Step control that keeps a pseudo-arclength step on its branch: a
#: converged step is accepted only if it moved at most
#: ``STEP_DEVIATION_MAX * ds`` in the unknown space (the arclength
#: constraint fixes the tangential part at ``ds``, so anything beyond it is
#: a jump sideways) and its secant turned the tangent by at most
#: ``acos(TANGENT_COS_MIN)``; otherwise the step is halved. Newton gets
#: ``STEP_NEWTON_ITER`` iterations, and a step that converged in at most
#: ``EASY_STEP_ITER`` grows the next one.
STEP_DEVIATION_MAX = 1.1
TANGENT_COS_MIN = 0.97
STEP_NEWTON_ITER = 10
EASY_STEP_ITER = 3
#: A turning point of ``C_J`` along the arclength is recorded as a fold only
#: when the ``C_J`` changes on both sides exceed this (Newton converges each
#: member to 1e-13, so smaller wiggles are noise, not folds).
FOLD_NOISE_FLOOR = 1.0e-9

#: The crossing classes the symmetric correctors solve, as the data their
#: residual is built from: the free state components (the crossing form is
#: identically zero on the rest) and the residual rows evaluated where the
#: half-period return meets the crossing plane again. ``planar`` orbits meet
#: the x axis orthogonally twice per period -- residual (y, vx); ``xz``
#: orbits meet the z = 0 plane the same way -- residual (y, vx, vz).
CROSSING_CLASSES: Mapping[str, dict] = {
    "planar": {"state_index": (0, 4), "residual_rows": (1, 3)},
    "xz": {"state_index": (0, 2, 4), "residual_rows": (1, 3, 5)},
}


class PeriodicOrbitFamilyError(ValueError):
    """The periodic-orbit machinery cannot produce what was asked: an
    unknown crossing class, a Newton iteration that diverged or exhausted
    itself, a seed that is not a valid crossing state, or a catalog that
    fails validation. Continuation terminations (collision, fold,
    non-convergence at the edge of a family) are NOT errors -- they end a
    family and are recorded as catalog events."""


def _require_numpy():
    """The linear algebra needs numpy (scipy already implies it; the lazy
    import keeps ``import orbitopt.astro`` dependency-free like the rest of
    the contract modules)."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover -- environment defect
        raise PeriodicOrbitFamilyError(
            "periodic_orbits needs numpy (install orbitopt[solvers])") from exc
    return np


# ---------------------------------------------------------------------------
# collinear libration points (every family seed hangs off these)
# ---------------------------------------------------------------------------


def collinear_x(mu: float, point: str) -> float:
    """x coordinate of the collinear equilibrium ``point`` ("L1", "L2", "L3")
    for mass parameter ``mu``: the root of ``dOmega/dx(x, 0, 0) = 0`` on the
    primaries' axis, bracketed (the singularities of the gradient at the
    primaries and the sign change between neighbouring points bound the
    bracket) and polished by Newton. The polished residual is below
    ``1e-13``; the equilibrium artifacts of downstream tasks recompute from
    exactly these coordinates."""
    if not 0.0 < mu <= 0.5:
        raise PeriodicOrbitFamilyError(f"mu: must lie in (0, 0.5], got {mu}")
    if point == "L1":
        lo, hi = -mu + 1.0e-6, 1.0 - mu - 1.0e-6
    elif point == "L2":
        lo, hi = 1.0 - mu + 1.0e-6, 1.0 - mu + 0.4
    elif point == "L3":
        lo, hi = -mu - 1.4, -mu - 1.0e-6
    else:
        raise PeriodicOrbitFamilyError(f"point {point!r}: collinear points are L1/L2/L3")

    def gx(x: float) -> float:
        d1, d2 = abs(x + mu), abs(x - 1.0 + mu)
        return x - (1.0 - mu) * (x + mu) / (d1 ** 3) - mu * (x - 1.0 + mu) / (d2 ** 3)

    def gpx(x: float) -> float:
        d1, d2 = abs(x + mu), abs(x - 1.0 + mu)
        return 1.0 + 3.0 * (1.0 - mu) / (d1 ** 3) + 3.0 * mu / (d2 ** 3)

    a, b = (lo, hi) if gx(lo) < 0.0 else (hi, lo)
    fa = gx(a)
    for _ in range(200):
        mid = 0.5 * (a + b)
        fm = gx(mid)
        if fa * fm <= 0.0:
            b = mid
        else:
            a, fa = mid, fm
        if b - a < 1.0e-13 * max(1.0, abs(mid)):
            break
    x = 0.5 * (a + b)
    for _ in range(4):
        step = gx(x) / gpx(x)
        x -= step
        if abs(step) < 1.0e-16:
            break
    if abs(gx(x)) > 1.0e-13:
        raise PeriodicOrbitFamilyError(f"{point}: root polish failed, |gx| = {abs(gx(x)):g}")
    return x


def linear_modes(mu: float, point: str) -> dict:
    """The linearisation of collinear ``point``: ``{"x": x_L, "omega": ...,
    "nu": ..., "s": ...}`` -- in-plane centre frequency ``omega`` (the larger
    imaginary pair; its small-amplitude period is the E17-02 reference
    ``2*pi/omega``), out-of-plane frequency ``nu``, growth rate ``s``. The
    planar Lyapunov family departs along the ``omega`` mode, the vertical
    family along the ``nu`` mode (linear vertical period ``2*pi/nu``), so the
    seeds below and the period guesses of every family builder come from
    these numbers."""
    np = _require_numpy()
    x_l = collinear_x(mu, point)
    jac = np.array(eom_jacobian((x_l, 0.0, 0.0, 0.0, 0.0, 0.0), mu), dtype=float)
    eig = np.linalg.eigvals(jac)
    if sum(1 for z in eig if abs(z.imag) <= 1.0e-8 and z.real != 0.0) != 2:
        raise PeriodicOrbitFamilyError(f"{point}: linearisation is not saddle + two centres")
    blk = np.array([[jac[i][j] for j in (0, 1, 3, 4)] for i in (0, 1, 3, 4)])
    eb = np.linalg.eigvals(blk)
    reals = sorted((abs(z.real) for z in eb if abs(z.imag) <= 1.0e-8), reverse=True)
    imags = sorted((abs(z.imag) for z in eb if abs(z.real) <= 1.0e-8), reverse=True)
    if len(reals) < 2 or len(imags) < 2:
        raise PeriodicOrbitFamilyError(f"{point}: linearisation is not saddle + two centres")
    nu2 = -jac[5][2]
    if nu2 <= 0.0:
        raise PeriodicOrbitFamilyError(f"{point}: out-of-plane mode is not oscillatory")
    omega, nu, s = float(imags[0]), float(math.sqrt(nu2)), float(reals[0])
    if not omega > 0.0:
        raise PeriodicOrbitFamilyError(f"{point}: unexpected spectrum (omega={omega}, nu={nu})")
    return {"x": float(x_l), "omega": float(omega), "nu": float(nu), "s": float(s)}


def planar_lyapunov_seed(model: CR3BPModel, point: str, amplitude: float,
                         branch: int = 1) -> tuple:
    """Linear planar Lyapunov seed about collinear ``point`` with x-excursion
    ``amplitude`` DU: ``((x_L + branch*A, 0, 0, 0, vy, 0), 2*pi/omega)`` with
    ``vy`` from the in-plane centre eigenvector, phase-set onto the crossing
    line so the seed lies on the family to ``O(A^2)`` -- the planar corrector
    then converges in one or two Newton steps to machine closure.
    ``branch = +1`` is the anti-Earth side, ``branch = -1`` the Earth side
    (the branch the E17-02 reference L2 orbit sits on); ``vy`` is positive on
    either branch, so the two seeds bracket the two halves of the family that
    meet at the equilibrium."""
    if not (math.isfinite(amplitude) and 0.0 < amplitude < 1.0):
        raise PeriodicOrbitFamilyError(f"amplitude: must lie in (0, 1), got {amplitude}")
    if branch not in (-1, 1):
        raise PeriodicOrbitFamilyError(f"branch: +-1, got {branch}")
    np = _require_numpy()
    lm = linear_modes(model.mu, point)
    jac = np.array(eom_jacobian((lm["x"], 0.0, 0.0, 0.0, 0.0, 0.0), model.mu), dtype=float)
    eig, vecs = np.linalg.eig(jac)
    k = int(min(range(6), key=lambda i: abs(abs(eig[i]) - lm["omega"])))
    v = vecs[:, k]
    # real trajectory through the mode: q(t) = Re(v exp(i*omega*t)); phase-set
    # so y = 0 at t = 0, then keep the branch whose crossing vy is positive.
    ang = math.atan2(v.imag[1], v.real[1]) - math.pi / 2.0
    q = (v * complex(math.cos(ang), math.sin(ang))).real
    if abs(q[0]) < 1.0e-15:
        raise PeriodicOrbitFamilyError("seed eigenvector is degenerate in x")
    q = q * (amplitude / abs(q[0]))
    vy = abs(float(q[4]))
    state = (lm["x"] + branch * amplitude, 0.0, 0.0, 0.0, vy, 0.0)
    return (state, 2.0 * math.pi / lm["omega"])


# ---------------------------------------------------------------------------
# variational propagation + characterization
# ---------------------------------------------------------------------------


def _variational(model: CR3BPModel, state: Sequence[float], arc_tu: float, *,
                 rtol: float = CORRECTOR_RTOL, atol: float = CORRECTOR_ATOL,
                 max_step_tu: float = 0.0):
    """One arc of the 42-state variational system: ``(end_state, Phi(arc,0))``
    from E17-02's :meth:`CR3BPIntegrator.propagate_variational` at the
    corrector tolerances (or tighter, for the polish pass). Guard trips and
    model errors propagate unchanged -- a corrector arc that hits a primary
    has hit it, and the continuation layer is what decides what that means
    for the family."""
    integrator = CR3BPIntegrator(rtol=rtol, atol=atol, max_step_tu=max_step_tu)
    traj = integrator.propagate_variational(model, tuple(float(v) for v in state), 0.0,
                                            float(arc_tu))
    return traj.states[-1], traj.stm(-1)


def _eig_pairs(phi) -> tuple:
    """Monodromy eigenvalues as six ``[re, im]`` contract pairs, sorted for a
    deterministic serialization. The trivial pair (the multiplier 1, twice:
    flow direction and Jacobi integral) is exact in theory; numerically the
    defective pair splits by ~sqrt(eps), real or complex at random, and that
    split would decide the classification of a stable orbit. So the two
    eigenvalues nearest 1 are stored as exactly 1, as
    :func:`orbitopt.astro.stability.floquet_multipliers` does."""
    np = _require_numpy()
    eig = list(np.linalg.eigvals(np.array(phi, dtype=float)))
    for k in sorted(range(6), key=lambda i: abs(eig[i] - 1.0))[:2]:
        eig[k] = 1.0 + 0.0j
    return tuple(sorted((float(z.real), float(z.imag)) for z in eig))


def _winding(model: CR3BPModel, state: Sequence[float], period_tu: float,
             center: Sequence[float]) -> int:
    """Net turns the orbit makes about ``center`` (the reference libration
    point) in the synodic frame, from the wrapped polar angle along one
    densely-sampled period. This separates the axial orbits (``|winding|
    == 1``: the orbit encircles the libration point once per period) from the
    Lyapunov/vertical/halo families (0), and it is a measured property of the
    computed trajectory, not a label."""
    integrator = CR3BPIntegrator(rtol=CORRECTOR_RTOL, atol=CORRECTOR_ATOL, nodes=241)
    traj = integrator.propagate(model, tuple(float(v) for v in state), 0.0, float(period_tu))
    total, prev = 0.0, None
    for s in traj.states:
        cur = math.atan2(s[1] - center[1], s[0] - center[0])
        if prev is not None:
            d = cur - prev
            if d > math.pi:
                d -= 2.0 * math.pi
            elif d < -math.pi:
                d += 2.0 * math.pi
            total += d
        prev = cur
    return round(total / (2.0 * math.pi))


@dataclass(frozen=True)
class PeriodicOrbit:
    """One converged periodic orbit with everything the task uses to
    characterize it: crossing state, period, Jacobi constant, closure
    residual ``||x(T) - x(0)||_inf`` (recomputed from the final variational
    propagation, never carried from the Newton loop), monodromy matrix
    ``M = Phi(T, 0)``, its eigenvalues and the contract classification
    derived from them, plus family bookkeeping (label, arclength, winding,
    corrector and integrator provenance). A catalog row and a contract
    artifact are both produced from this one record.

    Built by the correctors and continuation, never from unverified numbers:
    ``__post_init__`` re-derives the classification from the stored
    eigenvalues exactly like the contract's
    :class:`~orbitopt.astro.multibody.StabilityCertificate`, and recomputes
    ``jacobi_c`` from the stored state, so a record whose verdict or Jacobi
    constant does not follow from its own data cannot exist."""

    state: tuple
    period_tu: float
    closure_inf: float
    jacobi_c: float
    monodromy: tuple
    eigenvalues: tuple
    classification: str
    model: CR3BPModel = field(compare=False, repr=False)
    family: str = "unassigned"
    label: str = ""
    arc_s: float = 0.0
    planar: bool = False
    winding: int = 0
    corrector: str = ""
    method: str = "DOP853"
    rtol: float = CORRECTOR_RTOL
    atol: float = CORRECTOR_ATOL
    max_step_tu: float = 0.0
    iterations: int = 0

    def __post_init__(self):
        state = tuple(float(v) for v in self.state)
        if len(state) != 6 or not all(math.isfinite(v) for v in state):
            raise PeriodicOrbitFamilyError(
                f"PeriodicOrbit.state: 6 finite numbers, got {self.state!r}")
        if not (math.isfinite(self.period_tu) and self.period_tu > 0.0):
            raise PeriodicOrbitFamilyError(f"period_tu: must be > 0, got {self.period_tu}")
        closure = float(self.closure_inf)
        if not (math.isfinite(closure) and 0.0 <= closure < 1.0):
            raise PeriodicOrbitFamilyError(
                f"closure_inf: must be finite and in [0, 1), got {self.closure_inf}")
        mon = tuple(tuple(float(v) for v in row) for row in self.monodromy)
        if len(mon) != 6 or any(len(r) != 6 for r in mon):
            raise PeriodicOrbitFamilyError("PeriodicOrbit.monodromy: must be 6x6")
        eigs = tuple((float(p[0]), float(p[1])) for p in self.eigenvalues)
        if len(eigs) != 6:
            raise PeriodicOrbitFamilyError("PeriodicOrbit.eigenvalues: six [re, im] pairs")
        derived = classify_monodromy([list(p) for p in eigs])
        if derived != self.classification:
            raise PeriodicOrbitFamilyError(
                f"PeriodicOrbit.classification {self.classification!r} does not follow from "
                f"the stored eigenvalues (contract derives {derived!r})")
        if not isinstance(self.model, CR3BPModel):
            raise PeriodicOrbitFamilyError("PeriodicOrbit.model: must be a CR3BPModel")
        ref = jacobi_constant(state, self.model.mu)
        stored = float(self.jacobi_c)
        if abs(stored - ref) > 1.0e-9 * max(1.0, abs(ref)):
            raise PeriodicOrbitFamilyError(
                f"PeriodicOrbit.jacobi_c {stored!r} does not match the stored state "
                f"(recomputed {ref!r})")
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "monodromy", mon)
        object.__setattr__(self, "eigenvalues", eigs)
        object.__setattr__(self, "closure_inf", closure)

    @property
    def lyapunov_index(self) -> float:
        """max(0, max_j ln|lambda_j|) per period -- derived from the stored
        eigenvalues, same definition as the contract certificate."""
        return max(0.0, max(math.log(math.hypot(re, im)) for re, im in self.eigenvalues))

    @property
    def monodromy_trace(self) -> float:
        """Sum of the eigenvalue real parts == trace of ``M`` -- derived;
        cross-checks the STM against its own eigen-decomposition."""
        return sum(re for re, _ in self.eigenvalues)

    @property
    def vertical_index(self) -> float:
        """``k_v = M_zz + M_vzvz``, as :func:`orbitopt.astro.stability.vertical_index`:
        for a planar orbit the out-of-plane variations decouple and their
        2x2 monodromy block has multipliers ``(k_v +- sqrt(k_v^2 - 4)) / 2``.
        Where ``k_v`` crosses ``+2`` that pair passes through ``+1``: the
        vertical-critical orbits where the halo and axial families branch
        off the planar one. Meaningless for a spatial orbit."""
        return self.monodromy[2][2] + self.monodromy[5][5]

    def to_artifact(self, artifact_id: str, provenance: Provenance,
                    nodes: int = 61) -> PeriodicOrbitArtifact:
        """Seal as a contract
        :class:`~orbitopt.astro.multibody.PeriodicOrbitArtifact`: one full
        period re-propagated from the crossing state on a ``nodes``-point
        grid -- the artifact carries its own samples and its own recomputed
        closure gap (a validator therefore measures this orbit against the
        integrator, not against the corrector that found it), with the family
        name in ``member_of``."""
        if nodes < 3:
            raise PeriodicOrbitFamilyError(f"nodes: >= 3, got {nodes}")
        integrator = CR3BPIntegrator(rtol=self.rtol, atol=self.atol, nodes=nodes)
        traj = integrator.propagate(self.model, self.state, 0.0, self.period_tu)
        gap = math.sqrt(sum((self.state[i] - traj.states[-1][i]) ** 2 for i in range(6)))
        return PeriodicOrbitArtifact(
            artifact_id=artifact_id, system_id=self.model.system.system_id,
            mu=self.model.mu, state_representation="canonical_cartesian",
            times_tu=tuple(traj.times_tu), states=traj.states,
            period_tu=self.period_tu, closed_gap=gap + 1.0e-15,
            planar=bool(self.planar), member_of=self.family,
            integrator=traj.to_artifact(artifact_id + ":spec", self.model,
                                        provenance).integrator,
            provenance=provenance,
            metadata={"corrector": self.corrector, "closure_inf": self.closure_inf,
                      "winding": int(self.winding), "arc_s": self.arc_s,
                      "jacobi_c": self.jacobi_c})

    def to_stability_certificate(self, artifact_id: str, provenance: Provenance,
                                 target_artifact_id: str) -> StabilityCertificate:
        """Seal as a contract
        :class:`~orbitopt.astro.multibody.StabilityCertificate` for this
        orbit: the eigenvalues are the data, the classification is re-derived
        inside the certificate from them."""
        return StabilityCertificate(
            artifact_id=artifact_id, system_id=self.model.system.system_id,
            mu=self.model.mu, target_kind="periodic_orbit",
            target_artifact_id=target_artifact_id,
            eigenvalues=[list(p) for p in self.eigenvalues],
            classification=self.classification, method="monodromy",
            provenance=provenance)

    def to_document(self) -> dict:
        """Strict-JSON catalog member row: identification, the four
        characterizing quantities (T, C_J, closure, M), the eigenvalues and
        derived stability numbers, and continuation provenance. Validated by
        ``periodic-orbit-family-1.0.json``."""
        return {
            "family": self.family,
            "label": self.label,
            "state": list(self.state),
            "period_tu": self.period_tu,
            "jacobi_c": self.jacobi_c,
            "closure_inf": self.closure_inf,
            "monodromy": [list(r) for r in self.monodromy],
            "eigenvalues": [list(p) for p in self.eigenvalues],
            "classification": self.classification,
            "lyapunov_index": self.lyapunov_index,
            "monodromy_trace": self.monodromy_trace,
            "arc_s": self.arc_s,
            "planar": bool(self.planar),
            "winding": int(self.winding),
            "corrector": self.corrector,
            "integrator": {"method": self.method, "tolerance_rel": self.rtol,
                           "tolerance_abs": self.atol, "max_step_tu": self.max_step_tu,
                           "iterations": self.iterations},
        }


def characterize(model: CR3BPModel, state: Sequence[float], period_tu: float, *,
                 family: str = "unassigned", label: str = "", arc_s: float = 0.0,
                 planar: bool = False, wind_about: Sequence[float] | None = None,
                 corrector: str = "", iterations: int = 0,
                 rtol: float = CORRECTOR_RTOL, atol: float = CORRECTOR_ATOL,
                 max_step_tu: float = 0.0) -> PeriodicOrbit:
    """Characterize a candidate periodic orbit by one full-period variational
    propagation: closure ``||x(T) - x(0)||_inf``, Jacobi constant, monodromy
    ``M = Phi(T, 0)`` and its eigenvalues, classification via the contract's
    :func:`~orbitopt.astro.multibody.classify_monodromy`. This is the single
    source of the acceptance numbers -- correctors and continuation all
    report through it, so a catalog member's closure was always measured
    AFTER its last correction, never claimed from inside the Newton loop."""
    end, phi = _variational(model, state, period_tu, rtol=rtol, atol=atol,
                            max_step_tu=max_step_tu)
    closure = max(abs(end[i] - float(state[i])) for i in range(6))
    eigs = _eig_pairs(phi)
    winding = _winding(model, state, period_tu, wind_about) if wind_about else 0
    return PeriodicOrbit(
        state=tuple(float(v) for v in state), period_tu=float(period_tu),
        closure_inf=closure, jacobi_c=jacobi_constant(state, model.mu),
        monodromy=phi, eigenvalues=eigs,
        classification=classify_monodromy([list(p) for p in eigs]),
        model=model, family=family, label=label, arc_s=float(arc_s),
        planar=bool(planar), winding=winding, corrector=corrector,
        iterations=int(iterations), rtol=float(rtol), atol=float(atol),
        max_step_tu=float(max_step_tu))


# ---------------------------------------------------------------------------
# symmetric correctors (half-period Newton, STM as the Jacobian)
# ---------------------------------------------------------------------------


class _SymmetricResidual:
    """Residual function of one crossing class: unknown vector
    ``u = (free state components..., tau)`` with ``tau`` the HALF period,
    residual = the crossing-condition violation at the half-period return.
    ``residual(u)`` returns ``(r, J)``, ``J`` dense ``m x n``: the state
    columns are the corresponding STM entries (the residual rows of the
    propagated ``Phi``), and the ``tau`` column is the field equation
    evaluated at the return point (Leibniz: the derivative of an endpoint
    with respect to its integration time is the vector field there). An arc
    that trips the singularity guard returns a large finite residual/Jacobian
    instead of raising -- Newton then steps away from it, and the caller
    classifies a non-converged step as a terminus."""

    def __init__(self, model: CR3BPModel, kind: str, *,
                 rtol: float = CORRECTOR_RTOL, atol: float = CORRECTOR_ATOL,
                 max_step_tu: float = 0.0):
        if kind not in CROSSING_CLASSES:
            raise PeriodicOrbitFamilyError(
                f"kind {kind!r}: crossing classes are {sorted(CROSSING_CLASSES)}")
        self.model = model
        self.kind = kind
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.max_step_tu = float(max_step_tu)
        self.si = CROSSING_CLASSES[kind]["state_index"]
        self.rr = CROSSING_CLASSES[kind]["residual_rows"]
        self.n = len(self.si) + 1
        self.m = len(self.rr)

    def unpack(self, u: Sequence[float]) -> tuple:
        state = [0.0] * 6
        for k, idx in enumerate(self.si):
            state[idx] = float(u[k])
        return tuple(state), float(u[-1])

    def pack(self, state: Sequence[float], tau: float) -> tuple:
        return tuple(float(state[i]) for i in self.si) + (float(tau),)

    def residual(self, u: Sequence[float]):
        np = _require_numpy()
        state, tau = self.unpack(u)
        if not math.isfinite(tau) or tau <= 1.0e-4:
            big = 1.0e6
            return np.full(self.m, big), np.full((self.m, self.n), big)
        try:
            end, phi = _variational(self.model, state, tau, rtol=self.rtol,
                                    atol=self.atol, max_step_tu=self.max_step_tu)
        except (SingularityGuardTrip, CR3BPModelError):
            big = 1.0e6
            return np.full(self.m, big), np.full((self.m, self.n), big)
        r = np.array([end[i] for i in self.rr])
        j = np.empty((self.m, self.n))
        for c, si in enumerate(self.si):
            for ri_i, ri in enumerate(self.rr):
                j[ri_i, c] = phi[ri][si]
        f = equations_of_motion(end, self.model.mu)
        for ri_i, ri in enumerate(self.rr):
            j[ri_i, -1] = f[ri]
        return r, j


def _newton(res_fun, u0: Sequence[float], tol: float, max_iter: int = 40,
            fix: tuple | None = None, diverge_abort: float | None = None) -> tuple:
    """Damped Newton on a residual ``u -> (r, J)``.

    Square system when ``fix`` is ``None``; with ``fix = (index, value)``
    that component is HELD at ``value`` and the system is solved on the rest
    -- the natural-parameter mode, in which one component of the unknowns is
    the family parameter and holding it is what squares an underdetermined
    closure system. Damping: a step that grows ``|r|_inf`` more than 8x is
    halved, up to 6 times. Returns ``(u, |r|_inf, iterations)`` and leaves
    the convergence judgement (exception vs terminus) to the caller."""
    np = _require_numpy()
    u = np.array(u0, dtype=float)
    if fix is not None:
        u[fix[0]] = fix[1]
    free = [i for i in range(len(u)) if fix is None or i != fix[0]]
    r, j = res_fun(u)
    norm = float(np.max(np.abs(r)))
    for it in range(1, max_iter + 1):
        if norm <= tol:
            return tuple(u), norm, it - 1
        if diverge_abort is not None and norm > diverge_abort:
            return tuple(u), norm, it
        jj = j[np.ix_(range(len(r)), free)]
        step = None
        if jj.shape[0] == jj.shape[1]:
            try:
                step = np.linalg.solve(jj, r)
            except np.linalg.LinAlgError:
                step = None
        if step is None:
            step = np.linalg.lstsq(jj, r, rcond=None)[0]
        lam, ok, trial, n2 = 1.0, False, u, norm
        for _ in range(7):
            trial = u.copy()
            trial[free] = u[free] - lam * step
            if fix is not None:
                trial[fix[0]] = fix[1]
            r2, j2 = res_fun(trial)
            n2 = float(np.max(np.abs(r2)))
            if math.isfinite(n2) and n2 <= max(8.0 * norm, tol):
                ok = True
                break
            lam *= 0.5
        if not ok:
            return tuple(u), norm, it
        u, r, j, norm = trial, r2, j2, n2
    return tuple(u), norm, max_iter


def _symmetric_correct(model: CR3BPModel, kind: str, state: Sequence[float],
                       period_tu: float, *, fix: tuple | None = None,
                       tol: float = DEFAULT_NEWTON_TOL, family: str = "unassigned",
                       label: str = "", arc_s: float = 0.0, planar: bool = False,
                       wind_about: Sequence[float] | None = None,
                       rtol: float = CORRECTOR_RTOL, atol: float = CORRECTOR_ATOL,
                       max_step_tu: float = 0.0) -> PeriodicOrbit:
    """Shared path of the symmetric correctors: seed crossing state + full
    period -> half-period Newton on the crossing residual -> ``characterize``.
    ``fix`` selects the held component as an index into the unknown vector
    (the held value is taken from the seed); the default holds the FIRST free
    state component -- ``x0``, the classical natural parameter of collinear
    families -- and lets the period and remaining components float. Holding
    the PERIOD instead is the wrong default near the organizing center: at
    the small-amplitude limit T(A) has an extremum, so a fixed-period section
    is a bifurcation problem whose Newton iteration drifts to the
    equilibrium and stagnates."""
    res = _SymmetricResidual(model, kind, rtol=rtol, atol=atol,
                             max_step_tu=max_step_tu)
    tau = float(period_tu) / 2.0
    u0 = res.pack(state, tau)
    if fix is None:
        fix = (0, u0[0])
    elif isinstance(fix, int):
        fix = (fix, u0[fix])
    u, norm, iters = _newton(res.residual, u0, tol, fix=fix)
    if norm > 100.0 * tol:
        raise PeriodicOrbitFamilyError(
            f"{kind} corrector did not converge from seed {tuple(state)}: "
            f"residual {norm:.3g} after {iters} iterations")
    full, tau_half = res.unpack(u)
    return characterize(model, full, 2.0 * tau_half, family=family, label=label,
                        arc_s=arc_s, planar=planar, wind_about=wind_about,
                        corrector=f"{kind}-symmetric-single-shooting",
                        iterations=iters, rtol=rtol, atol=atol,
                        max_step_tu=max_step_tu)


def correct_planar(model: CR3BPModel, state0: Sequence[float], period_tu: float, *,
                   fix: str | None = None, **kw) -> PeriodicOrbit:
    """Converge a planar orbit from a seed crossing state
    ``(x0, 0, 0, 0, vy0, 0)`` and a period guess: the two symmetry residuals
    ``(y(T/2), vx(T/2))`` killed by Newton with the STM as Jacobian.
    ``fix`` selects the held component -- ``"x0"`` (the default), ``"vy0"``
    or ``"period"`` -- the rest floats; holding ``x0`` is the natural
    parameter and stays well conditioned right up to the equilibrium. Raises
    :class:`PeriodicOrbitFamilyError` on non-convergence."""
    res = _SymmetricResidual(model, "planar")
    return _symmetric_correct(model, "planar", state0, period_tu,
                              fix=_fix_index(res, fix), **kw)


def correct_xz(model: CR3BPModel, state0: Sequence[float], period_tu: float, *,
               fix: str | None = None, **kw) -> PeriodicOrbit:
    """Converge a 3-D orbit with the z = 0 plane symmetry (halo, vertical,
    axial branches) from a seed ``(x0, 0, z0, 0, vy0, 0)`` and a period
    guess: residuals ``(y, vx, vz)`` at the half-period return, same STM
    Jacobian machinery as :func:`correct_planar`."""
    res = _SymmetricResidual(model, "xz")
    return _symmetric_correct(model, "xz", state0, period_tu,
                              fix=_fix_index(res, fix), **kw)


#: Integration tolerances of every catalog member (continuation steps and
#: characterization alike): one notch tighter than the corrector defaults,
#: just above the DOP853 floor (100 eps). A long unstable member's closure
#: is its half-period residual amplified by the flow, so the catalog needs
#: the extra digit; integrating every step at it (rather than re-solving
#: noisy members afterwards under several configurations and keeping the
#: best) keeps each recorded closure a single deterministic measurement.
CATALOG_RTOL = 2.3e-14
CATALOG_ATOL = 3.0e-15
#: The contract gate on the characterized closure, ``||x(T) - x(0)||_inf``.
#: A member above it sits on the float64 roundoff floor of the variational
#: integration over its (long, unstable) arc, so it is excluded from the
#: catalog with a "noise-floor" ledger event instead of shipping an
#: uncertifiable number.
CLOSURE_CONTRACT = 1.0e-11


def _fix_index(res: _SymmetricResidual, fix: str | None) -> int | None:
    """Translate the public ``fix`` name (``"x0"``/``"z0"``/``"vy0"``/
    ``"period"``) into the position of that component in the corrector's
    unknown vector; ``None`` means hold the default (the first free state
    component). The held VALUE is the seed's own value, taken in
    ``_symmetric_correct``."""
    if fix is None:
        return None
    if fix == "period":
        return res.n - 1
    names = {0: "x0", 2: "z0", 4: "vy0"}
    pos = {names[i]: k for k, i in enumerate(res.si)}
    if fix not in pos:
        raise PeriodicOrbitFamilyError(
            f"fix {fix!r}: free components of a {res.kind} crossing are "
            f"{sorted(pos)} plus 'period'")
    return pos[fix]


# ---------------------------------------------------------------------------
# general correctors (no symmetry assumed)
# ---------------------------------------------------------------------------


def _phase_row(model: CR3BPModel, state: Sequence[float]) -> int:
    """State component used as the phase condition of the general correctors:
    the component whose seed rate ``|f(x0)_i|`` is largest, i.e. where the
    imposed section is most transverse to the flow. (A component with zero
    rate -- z of a planar orbit, for instance -- would make the phase
    condition tangent to the flow and the Newton system singular; this
    rule cannot pick one.)"""
    f = equations_of_motion(state, model.mu)
    return int(max(range(6), key=lambda k: abs(f[k])))


def _jacobi_gradient(model: CR3BPModel, state: Sequence[float]) -> tuple:
    """``dC/dx`` of ``C = 2*Omega - |v|^2``: ``(2*grad Omega, -2*v)``."""
    gx, gy, gz = pseudo_potential_gradient(state[0], state[1], state[2], model.mu)
    return (2.0 * gx, 2.0 * gy, 2.0 * gz,
            -2.0 * state[3], -2.0 * state[4], -2.0 * state[5])


def _general_constraints(model: CR3BPModel, x0: Sequence[float],
                         state0: Sequence[float], i: int):
    """The two scalar conditions that make a general periodic orbit
    isolated: the phase (``x0[i]`` held on the seed's value, a section
    transverse to the flow) and the energy (``C(x0) = C(seed)``; periodic
    orbits come in one-parameter families, and without this row the
    closure system is rank-deficient along the family). Returns
    ``(rows, jacobian_rows)`` over the 6 state unknowns."""
    np = _require_numpy()
    r = np.array([x0[i] - state0[i],
                  jacobi_constant(x0, model.mu) - jacobi_constant(state0, model.mu)])
    j = np.zeros((2, 6))
    j[0, i] = 1.0
    j[1, :] = _jacobi_gradient(model, x0)
    return r, j


def _single_shooting_residual(model: CR3BPModel, state0: Sequence[float], i: int):
    """``u = (x0[6], T) -> (r, J)`` for single shooting: the 6 closure
    errors ``x(T) - x0`` (Jacobian ``[Phi - I | f(x(T))]`` from one
    variational propagation), then the phase and energy rows of
    :func:`_general_constraints`. 8 equations in 7 unknowns, consistent at
    a periodic orbit and full column rank there, so Newton runs in the
    least-squares sense and converges quadratically."""
    np = _require_numpy()
    state0 = tuple(float(v) for v in state0)

    def res(u):
        x0, period = tuple(float(v) for v in u[:6]), float(u[6])
        if not (math.isfinite(period) and period > 1.0e-4):
            return np.full(8, 1.0e6), np.full((8, 7), 1.0e6)
        try:
            end, phi = _variational(model, x0, period)
        except (SingularityGuardTrip, CR3BPModelError):
            return np.full(8, 1.0e6), np.full((8, 7), 1.0e6)
        f_end = equations_of_motion(end, model.mu)
        r = np.empty(8)
        j = np.zeros((8, 7))
        for k in range(6):
            r[k] = end[k] - x0[k]
            for m in range(6):
                j[k, m] = phi[k][m] - (1.0 if k == m else 0.0)
            j[k, 6] = f_end[k]
        r[6:], j[6:, :6] = _general_constraints(model, x0, state0, i)
        return r, j
    return res


def correct_general_single_shooting(model: CR3BPModel, state0: Sequence[float],
                                    period_tu: float, *, phase_index: int | None = None,
                                    tol: float = DEFAULT_NEWTON_TOL, **kw
                                    ) -> PeriodicOrbit:
    """Full 6-state closure Newton with free period (single shooting), for
    orbits whose symmetry is not known or not trusted: unknowns
    ``(x0..z0, vx0..vz0, T)``, residuals the 6 closure errors plus a phase
    condition (``x0[i]`` held, ``i`` the most transverse component unless
    ``phase_index`` names one) and an energy condition (the Jacobi constant
    held at the seed's). The converged orbit is the periodic orbit through
    the seed's section at the seed's energy. One full-period arc carries the
    orbit's instability into the Newton model, so on a collinear-point orbit
    (``|lambda| ~ 1e3`` per period) the basin is small (a 1e-6 perturbation
    converges, 1e-5 does not); use multiple shooting there. Raises
    :class:`PeriodicOrbitFamilyError` on non-convergence."""
    np = _require_numpy()
    state0 = tuple(float(v) for v in state0)
    i = phase_index if phase_index is not None else _phase_row(model, state0)
    u0 = np.array(list(state0) + [float(period_tu)])
    u, norm, iters = _newton(_single_shooting_residual(model, state0, i), u0, tol)
    if norm > 100.0 * tol:
        raise PeriodicOrbitFamilyError(
            f"general single shooting did not converge from seed {state0}: "
            f"residual {norm:.3g} after {iters} iterations")
    return characterize(model, tuple(u[:6]), float(u[6]), corrector=(
        f"general-single-shooting(phase={i})"), iterations=iters, **kw)


def _multiple_shooting_residual(model: CR3BPModel, state0: Sequence[float],
                                n: int, i: int):
    """``u = (X_0, ..., X_{n-1}, T) -> (r, J)`` for multiple shooting: the
    cyclic continuity defects ``phi(X_k, T/n) - X_{k+1}`` (``X_n = X_0``),
    then the phase and energy rows on ``X_0``. ``6n + 2`` equations in
    ``6n + 1`` unknowns, Jacobian blocks ``Phi_k`` and ``-I`` plus the
    period column ``f(phi(X_k, T/n)) / n``."""
    np = _require_numpy()
    state0 = tuple(float(v) for v in state0)
    rows, cols = 6 * n + 2, 6 * n + 1

    def res(u):
        xs = [tuple(float(v) for v in u[6 * k:6 * k + 6]) for k in range(n)]
        period = float(u[6 * n])
        if not (math.isfinite(period) and period > 1.0e-4):
            return np.full(rows, 1.0e6), np.full((rows, cols), 1.0e6)
        r = np.empty(rows)
        j = np.zeros((rows, cols))
        for k in range(n):
            try:
                end, phi = _variational(model, xs[k], period / n)
            except (SingularityGuardTrip, CR3BPModelError):
                return np.full(rows, 1.0e6), np.full((rows, cols), 1.0e6)
            f_end = equations_of_motion(end, model.mu)
            base, nxt = 6 * k, 6 * ((k + 1) % n)
            for a in range(6):
                r[base + a] = end[a] - xs[(k + 1) % n][a]
                for b in range(6):
                    j[base + a, base + b] = phi[a][b]
                j[base + a, nxt + a] -= 1.0
                j[base + a, 6 * n] = f_end[a] / n
        r[6 * n:], j[6 * n:, :6] = _general_constraints(model, xs[0], state0, i)
        return r, j
    return res


def correct_general_multiple_shooting(model: CR3BPModel, state0: Sequence[float],
                                      period_tu: float, segments: int = 6, *,
                                      seed_states: Sequence | None = None,
                                      tol: float = DEFAULT_NEWTON_TOL, **kw
                                      ) -> PeriodicOrbit:
    """Multiple-shooting periodic-orbit corrector: the period is cut into
    ``segments`` arcs with an unknown state on every interface, and Newton
    solves the cyclic continuity system plus the phase and energy
    conditions of :func:`correct_general_single_shooting` (least-squares
    Newton on ``6N + 2`` equations in ``6N + 1`` unknowns). The interface
    seeds are ``seed_states`` when given (e.g. nodes of a contract
    artifact), otherwise the seed's own trajectory sampled at ``T/N`` -- a
    seed with every interface on one point admits the spurious solution
    ``T = 0`` (every continuity defect vanishes when the arcs have zero
    length), which is where the iteration then goes. Raises
    :class:`PeriodicOrbitFamilyError` on non-convergence."""
    np = _require_numpy()
    n = int(segments)
    if n < 2:
        raise PeriodicOrbitFamilyError(f"segments: >= 2, got {segments}")
    state0 = tuple(float(v) for v in state0)
    i = _phase_row(model, state0)
    if seed_states is not None:
        if len(seed_states) != n:
            raise PeriodicOrbitFamilyError(
                f"seed_states: {n} states expected, got {len(seed_states)}")
        guess = [tuple(float(v) for v in s) for s in seed_states]
    else:
        traj = CR3BPIntegrator(rtol=CORRECTOR_RTOL, atol=CORRECTOR_ATOL,
                               nodes=n + 1).propagate(model, state0, 0.0,
                                                      float(period_tu))
        guess = [tuple(s) for s in traj.states[:n]]
    u0 = np.array([v for s in guess for v in s] + [float(period_tu)])
    u, norm, iters = _newton(_multiple_shooting_residual(model, state0, n, i), u0,
                             tol, max_iter=60)
    if norm > 100.0 * tol:
        raise PeriodicOrbitFamilyError(
            f"multiple shooting ({n} segments) did not converge: residual "
            f"{norm:.3g} after {iters} iterations")
    return characterize(model, tuple(u[:6]), float(u[6 * n]), corrector=(
        f"general-multiple-shooting(N={n},phase={i})"), iterations=iters, **kw)


# ---------------------------------------------------------------------------
# continuation (natural parameter + pseudo-arclength)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilyEvent:
    """Something the continuation observed at one point of a family: a
    ``"fold"`` (turning point in ``C_J`` along the arclength), a
    ``"bifurcation"`` (a non-trivial monodromy eigenvalue at ``+1`` -- the
    halo/vertical families leaving the planar one), or a terminus
    (``"collision"``, ``"non_convergent"``, ``"limit"``), or a
    ``"noise-floor"`` exclusion (a member whose closure sits on the float64
    measurement floor, see ``CLOSURE_CONTRACT``). Events are recorded,
    never raised: a family that ends is data, not an error."""

    kind: str
    at_arc_s: float
    label: str = ""
    detail: str = ""

    def to_document(self) -> dict:
        return {"kind": self.kind, "at_arc_s": self.at_arc_s, "label": self.label,
                "detail": self.detail}


def _palc_step(res: _SymmetricResidual, u_prev, tangent, ds: float, tol: float):
    """One pseudo-arclength step: Newton on the augmented system
    ``[r(u); (u - u_prev).t - ds]`` (square: m residuals + 1 constraint on
    n = m+1 unknowns, Jacobian rows ``[J_r; t]``), from the predictor
    ``u_prev + ds * t``. Returns ``(u, converged, iterations)``."""
    np = _require_numpy()

    def res_aug(u):
        r, j = res.residual(u)
        return np.append(r, float(np.dot(u - u_prev, tangent)) - ds), np.vstack([j, tangent])

    u, norm, iters = _newton(res_aug, u_prev + ds * tangent, tol,
                             max_iter=STEP_NEWTON_ITER)
    return np.array(u, dtype=float), norm <= 100.0 * tol, iters


def _accept_step(u_prev, u_new, tangent, ds: float):
    """Branch-safety test of a converged step (see ``STEP_DEVIATION_MAX``):
    returns the new unit secant tangent, or ``None`` when the step jumped
    sideways or turned too sharply to be the same branch."""
    np = _require_numpy()
    du = u_new - u_prev
    norm = float(np.linalg.norm(du))
    if not (0.0 < norm <= STEP_DEVIATION_MAX * ds):
        return None
    t_new = du / norm
    if float(np.dot(t_new, tangent)) < TANGENT_COS_MIN:
        return None
    return t_new


def continue_symmetric(model: CR3BPModel, kind: str, start: PeriodicOrbit, *,
                       direction: Sequence[float] | None = None,
                       ds: float = DEFAULT_ARC_STEP, ds_max: float = MAX_ARC_STEP,
                       n_steps: int = 40, family: str = "unassigned",
                       label_prefix: str | None = None, planar: bool = False,
                       wind_about: Sequence[float] | None = None,
                       stop=lambda orbit, index: False,
                       events: list | None = None,
                       time_budget: float | None = None,
                       rtol: float = CORRECTOR_RTOL, atol: float = CORRECTOR_ATOL
                       ) -> list:
    """Pseudo-arclength continuation of a symmetric family from a converged
    member, in the corrector's unknown space (free crossing components +
    half period). Each step: predict along the running secant tangent,
    Newton the augmented system, and accept only a step that stays on the
    branch (:func:`_accept_step`); a rejected step is halved, and one that
    still fails below ``MIN_ARC_STEP`` ends the family as a recorded
    ``"non_convergent"`` event. Easy steps grow by ``ARC_GROWTH`` up to
    ``ds_max``. Every member is solved and characterized at ``rtol`` /
    ``atol``; members whose closure exceeds ``CLOSURE_CONTRACT`` are
    excluded with a ``"noise-floor"`` event. Returns the members in
    arclength order, labeled ``<label_prefix>:<step>`` (``label_prefix``
    defaults to ``family``; give each continuation from one seed its own).

    Events recorded along the way: ``"fold"`` (a ``C_J`` turning point whose
    changes on both sides exceed ``FOLD_NOISE_FLOOR``), ``"bifurcation"``
    (planar members only: :attr:`PeriodicOrbit.vertical_index` crossing
    ``+2`` between two members, the halo/axial branch points),
    ``"limit"`` (``stop(orbit, index)`` or the time budget)."""
    np = _require_numpy()
    if direction is None:
        raise PeriodicOrbitFamilyError("continue_symmetric needs an initial tangent")
    res = _SymmetricResidual(model, kind, rtol=rtol, atol=atol)
    events = events if events is not None else []
    prefix = label_prefix or family
    u = np.array(res.pack(start.state, start.period_tu / 2.0), dtype=float)
    tangent = np.array(direction, dtype=float)
    tangent = tangent / float(np.linalg.norm(tangent))
    members, s_now, ds_now = [], float(start.arc_s), float(ds)
    prev, c_sign = start, 0.0
    t_wall = time.monotonic()
    for step in range(1, n_steps + 1):
        if time_budget is not None and time.monotonic() - t_wall > time_budget:
            events.append(FamilyEvent("limit", s_now, label=f"{prefix}:{step:03d}",
                                      detail="time budget exhausted"))
            break
        t_new, tried = None, ds_now
        while tried >= MIN_ARC_STEP:
            u_new, ok, iters = _palc_step(res, u, tangent, tried, DEFAULT_NEWTON_TOL)
            t_new = _accept_step(u, u_new, tangent, tried) if ok else None
            if t_new is not None:
                break
            tried *= 0.5
        if t_new is None:
            events.append(FamilyEvent("non_convergent", s_now, label=f"{prefix}:{step:03d}",
                                      detail="no branch-safe step above the arclength "
                                             "floor: the family ends here (fold, "
                                             "collision or boundary)"))
            break
        s_now += float(np.linalg.norm(u_new - u))
        u, tangent = u_new, t_new
        full, tau = res.unpack(u)
        orb = characterize(model, full, 2.0 * tau, family=family,
                           label=f"{prefix}:{step:03d}", arc_s=s_now,
                           planar=planar, wind_about=wind_about,
                           corrector=f"{kind}-symmetric-PALC", iterations=iters,
                           rtol=rtol, atol=atol)
        members.append(orb)
        d_c = orb.jacobi_c - prev.jacobi_c
        if abs(d_c) > FOLD_NOISE_FLOOR:
            sign = math.copysign(1.0, d_c)
            if c_sign != 0.0 and sign != c_sign:
                events.append(FamilyEvent("fold", prev.arc_s, label=prev.label,
                                          detail=f"C_J turning point near {prev.jacobi_c:.9f}"))
            c_sign = sign
        if planar and (prev.vertical_index - 2.0) * (orb.vertical_index - 2.0) < 0.0:
            events.append(FamilyEvent("bifurcation", orb.arc_s, label=orb.label,
                                      detail=f"vertical index crosses +2 between "
                                             f"{prev.label or 'start'} "
                                             f"({prev.vertical_index:.6f}) and "
                                             f"{orb.label} ({orb.vertical_index:.6f}): "
                                             "halo/axial branch point"))
        prev = orb
        if stop(orb, step):
            events.append(FamilyEvent("limit", orb.arc_s, label=orb.label,
                                      detail="stop predicate"))
            break
        ds_now = min(tried * ARC_GROWTH, ds_max) if iters <= EASY_STEP_ITER else tried
    kept = []
    for orb in members:
        if orb.closure_inf > CLOSURE_CONTRACT:
            events.append(FamilyEvent("noise-floor", orb.arc_s, label=orb.label,
                                      detail=f"closure {orb.closure_inf:.2e} above the "
                                             f"{CLOSURE_CONTRACT:g} contract: float64 "
                                             "variational measurement floor"))
        else:
            kept.append(orb)
    return kept


def correct_with_natural_parameter(model: CR3BPModel, kind: str, start: PeriodicOrbit,
                                   fix_name: str, values: Sequence[float], *,
                                   family: str = "unassigned", planar: bool = False,
                                   wind_about: Sequence[float] | None = None,
                                   label_base: str = ""
                                   ) -> list:
    """Natural-parameter continuation of a symmetric family: sweep one
    crossing component through ``values`` (e.g. ``"x0"`` for the planar
    Lyapunov family, ``"z0"`` for a halo), re-solving the corrector at each
    value with the previous member as the seed. Works exactly as long as the
    chosen component is monotone along the family -- through a fold or
    bifurcation it is not, which is why the catalog builders use this to
    APPROACH those points and pseudo-arclength to cross them."""
    res = _SymmetricResidual(model, kind)
    names = {"x0": 0, "z0": 2, "vy0": 4}
    if fix_name not in names or res.si.index(names[fix_name]) is None:
        raise PeriodicOrbitFamilyError(f"fix_name {fix_name!r} not free for {kind}")
    fix_pos = res.si.index(names[fix_name])
    u = list(res.pack(start.state, start.period_tu / 2.0))
    out, last = [], start
    for k, val in enumerate(values):
        u[fix_pos] = float(val)
        try:
            u, norm, iters = _newton(res.residual, tuple(u), DEFAULT_NEWTON_TOL,
                                     fix=(fix_pos, float(val)))
            u = list(u)
            if norm > 100.0 * DEFAULT_NEWTON_TOL:
                raise PeriodicOrbitFamilyError("residual")
        except PeriodicOrbitFamilyError as exc:
            raise PeriodicOrbitFamilyError(
                f"natural-parameter continuation of the {family} family stopped at "
                f"{fix_name} = {val}: {exc}") from exc
        full, tau = res.unpack(u)
        last = characterize(model, full, 2.0 * tau, family=family,
                            label=f"{label_base or family}:np{k:03d}",
                            arc_s=float(abs(float(val) - values[0])),
                            planar=planar, wind_about=wind_about,
                            corrector=f"{kind}-symmetric-natural-parameter({fix_name})",
                            iterations=iters)
        out.append(last)
    return out


# ---------------------------------------------------------------------------
# family catalogs (strict-JSON artifacts for E18)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodicOrbitFamily:
    """One traced family: an identification (catalog name, point, family
    kind), the ordered members, the events continuation observed along the
    way, and the method block the numbers were produced with.
    ``to_document``/``to_json_text`` produce the strict-JSON artifact
    (schema ``orbitopt/schemas/periodic-orbit-family-1.0.json``);
    ``validate_json`` runs jsonschema over it so a catalog that would
    deserialize wrong cannot be written."""

    family: str
    family_kind: str
    point: str
    members: tuple
    events: tuple = ()
    method: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self):
        if not str(self.family).strip():
            raise PeriodicOrbitFamilyError("PeriodicOrbitFamily.family: required")
        if len(self.members) < 1:
            raise PeriodicOrbitFamilyError(
                f"family {self.family}: needs at least one member")
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "events", tuple(self.events))

    @property
    def max_closure_inf(self) -> float:
        """Worst closure over the catalog -- the acceptance number, computed
        from members, never stored."""
        return max(m.closure_inf for m in self.members)

    def summary(self) -> dict:
        """Compact per-family ledger for the run summary: count, period and
        C_J ranges, worst closure, event tally."""
        cs = [m.jacobi_c for m in self.members]
        ts = [m.period_tu for m in self.members]
        kinds: dict = {}
        for ev in self.events:
            kinds[ev.kind] = kinds.get(ev.kind, 0) + 1
        return {"members": len(self.members),
                "period_tu_min": min(ts), "period_tu_max": max(ts),
                "jacobi_c_min": min(cs), "jacobi_c_max": max(cs),
                "closure_inf_max": self.max_closure_inf, "events": kinds}

    def to_document(self, provenance: Provenance) -> dict:
        """Strict-JSON family document."""
        return {
            "schema_version": "1.0",
            "artifact_kind": "periodic_orbit_family",
            "family": self.family,
            "family_kind": self.family_kind,
            "point": self.point,
            "system_id": self.members[0].model.system.system_id,
            "mu": self.members[0].model.mu,
            "method": dict(self.method),
            "provenance": provenance.to_document(),
            "notes": self.notes,
            "summary": self.summary(),
            "events": [ev.to_document() for ev in self.events],
            "members": [m.to_document() for m in self.members],
        }

    def to_json_text(self, provenance: Provenance, validate: bool = True) -> str:
        """Serialize the family catalog, schema-validated first (validation
        is part of producing the artifact, not an optional extra)."""
        doc = self.to_document(provenance)
        if validate:
            validate_family_document(doc)
        return _strict_json(doc)


def _strict_json(doc: Any) -> str:
    """JSON with ``allow_nan=False``: NaN/Inf cannot be written, which is
    what 'strict JSON' has to mean for a downstream machine reader. Keys
    sorted for byte-stable artifacts."""
    import json
    return json.dumps(doc, allow_nan=False, indent=1, sort_keys=True,
                      separators=(",", ": "))


def validate_family_document(doc: Mapping[str, Any]) -> None:
    """Validate a family catalog document against
    ``orbitopt/schemas/periodic-orbit-family-1.0.json`` (draft 2020-12).
    Raises :class:`PeriodicOrbitFamilyError` with the first violations."""
    import jsonschema
    schema = _family_schema()
    errs = sorted(jsonschema.Draft202012Validator(schema).iter_errors(doc),
                  key=lambda e: list(e.absolute_path))
    if errs:
        raise PeriodicOrbitFamilyError(
            "family catalog failed schema validation: "
            + "; ".join("/".join(str(p) for p in e.absolute_path) + ": " + e.message
                        for e in errs[:5]))


_SCHEMA_CACHE: dict = {}


def _family_schema() -> dict:
    if "doc" not in _SCHEMA_CACHE:
        import json
        from importlib import resources
        text = resources.files("orbitopt").joinpath(
            "schemas", "periodic-orbit-family-1.0.json").read_text(encoding="utf-8")
        _SCHEMA_CACHE["doc"] = json.loads(text)
    return _SCHEMA_CACHE["doc"]


# ---------------------------------------------------------------------------
# family builders (the catalogs the task names)
# ---------------------------------------------------------------------------


def _method(**extra) -> dict:
    """The method block of a family catalog: every parameter that decides
    which members exist and what their numbers are -- correctors,
    integrator (tolerances and step cap), Newton tolerance, arclength step
    schedule and branch-safety thresholds, fold noise floor, closure
    contract -- plus the builder's own seed and stop parameters in
    ``extra``. No polish or best-of-N selection runs: each member is one
    corrector solve and one characterization at the recorded tolerances."""
    return {"correctors": ("planar-symmetric", "xz-symmetric"),
            "continuation": ("pseudo-arclength",),
            "integrator": {"method": "DOP853", "tolerance_rel": CATALOG_RTOL,
                           "tolerance_abs": CATALOG_ATOL, "max_step_tu": 0.0},
            "newton_tol": DEFAULT_NEWTON_TOL,
            "arc_step": {"max": MAX_ARC_STEP, "min": MIN_ARC_STEP,
                         "growth": ARC_GROWTH},
            "step_control": {"deviation_max_over_ds": STEP_DEVIATION_MAX,
                             "tangent_cos_min": TANGENT_COS_MIN,
                             "newton_iterations": STEP_NEWTON_ITER,
                             "easy_step_iterations": EASY_STEP_ITER},
            "fold_noise_floor": FOLD_NOISE_FLOOR,
            "closure_contract": CLOSURE_CONTRACT,
            "selection": "none: every converged branch-safe step is a member "
                         "unless its closure exceeds the contract",
            **extra}


#: Kept for callers that build a family document by hand (tests).
_METHOD = _method()


def _amplitude(orbit: PeriodicOrbit, x_ref: float) -> float:
    """x-axis excursion of a planar orbit past its libration point -- the
    classical family parameter, computed from the crossing state."""
    return abs(orbit.state[0] - x_ref)


def _crossing_side(point: str) -> int:
    """Which x-axis crossing of a collinear-point orbit the catalogs track:
    the one away from the Moon (L1: Earth side, ``-1``; L2: far side,
    ``+1``). Every orbit crosses twice, so tracking both crossings would
    list every orbit twice; the far-from-Moon crossing is the halo apolune
    and stays well conditioned as the families approach the Moon."""
    if point == "L1":
        return -1
    if point == "L2":
        return 1
    raise PeriodicOrbitFamilyError(f"point {point!r}: family builders cover L1/L2")


def _min_distance(model: CR3BPModel, orbit: PeriodicOrbit, center: Sequence[float],
                  nodes: int = 401) -> float:
    """Smallest distance (DU) from ``center`` over one period sampled on
    ``nodes`` points: the perilune radius when ``center`` is the Moon."""
    traj = CR3BPIntegrator(rtol=CORRECTOR_RTOL, atol=CORRECTOR_ATOL,
                           nodes=nodes).propagate(model, orbit.state, 0.0,
                                                  orbit.period_tu)
    return min(math.dist(s[:3], center) for s in traj.states)


def build_planar_lyapunov(model: CR3BPModel, point: str, *, amplitude_max: float = 0.15,
                          n_steps: int = 80, ds: float = 1.0e-2,
                          seed_amplitude: float = 1.0e-4,
                          time_budget: float | None = None,
                          period_max: float = 5.6) -> PeriodicOrbitFamily:
    """Planar Lyapunov family about collinear ``point``, tracked on its
    x-axis crossing away from the Moon (:func:`_crossing_side`), so each
    orbit appears once: a linear seed at ``seed_amplitude`` DU converged by
    the planar corrector, then pseudo-arclength (analytic initial tangent)
    out to ``amplitude_max`` DU or ``period_max`` TU. The ledger records
    where the vertical index crosses ``+2`` -- the halo and axial branch
    points, located exactly by :func:`locate_vertical_critical`."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-planar-Lyapunov"
    side = _crossing_side(point)
    events: list = []
    seed_state, seed_t = planar_lyapunov_seed(model, point, seed_amplitude, side)
    start = correct_planar(model, seed_state, seed_t, family=family,
                           label=f"{family}:000", planar=True,
                           wind_about=(lm["x"], 0.0), rtol=CATALOG_RTOL,
                           atol=CATALOG_ATOL)
    # at the seed the linear family is exact to O(A^2), so d/dA (x0, vy0,
    # tau) = (side, vy0/A, 0) is a predictor good to 1e-8
    tangent = (float(side), float(start.state[4]) / seed_amplitude, 0.0)
    got = continue_symmetric(model, "planar", start, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family, planar=True,
                             wind_about=(lm["x"], 0.0), events=events,
                             time_budget=time_budget, rtol=CATALOG_RTOL,
                             atol=CATALOG_ATOL,
                             stop=lambda o, i: (_amplitude(o, lm["x"]) > amplitude_max
                                                or o.period_tu > period_max))
    if len(got) < 2:
        raise PeriodicOrbitFamilyError(f"{family}: continuation died immediately")
    return PeriodicOrbitFamily(
        family=family, family_kind="planar_lyapunov", point=point,
        members=tuple([start] + got), events=tuple(events),
        method=_method(seed={"amplitude_du": seed_amplitude, "crossing_side": side},
                       arc_step_initial=ds, n_steps=n_steps,
                       stop={"amplitude_max_du": amplitude_max,
                             "period_max_tu": period_max}),
        notes=f"one crossing per orbit (side {side:+d} of {point}); linear seed at "
              f"{seed_amplitude:g} DU, PALC to {amplitude_max} DU or {period_max} TU")


def locate_vertical_critical(model: CR3BPModel, planar: PeriodicOrbitFamily, *,
                             which: int = 0, tol: float = 1.0e-10) -> PeriodicOrbit:
    """The planar orbit where the vertical index crosses ``+2`` for the
    ``which``-th time along ``planar`` (0: the halo branch point, 1: the
    axial one): the bracketing members are found in the family, then the
    crossing is refined by Illinois false position on ``x0`` with the
    planar corrector, seeds interpolated between the bracket, to
    ``|vertical_index - 2| <= tol``."""
    ms = planar.members
    brackets = [k for k in range(len(ms) - 1)
                if (ms[k].vertical_index - 2.0) * (ms[k + 1].vertical_index - 2.0) < 0.0]
    if len(brackets) <= which:
        raise PeriodicOrbitFamilyError(
            f"{planar.family}: vertical index crosses +2 only {len(brackets)} times")
    a, b = ms[brackets[which]], ms[brackets[which] + 1]
    fa, fb = a.vertical_index - 2.0, b.vertical_index - 2.0
    for _ in range(60):
        w = fb / (fb - fa)
        x0 = b.state[0] - w * (b.state[0] - a.state[0])
        guess = (x0, 0.0, 0.0, 0.0, w * a.state[4] + (1.0 - w) * b.state[4], 0.0)
        c = correct_planar(model, guess, w * a.period_tu + (1.0 - w) * b.period_tu,
                           fix="x0", family=planar.family, planar=True,
                           label=f"{planar.family}:vertical-critical-{which}",
                           rtol=CATALOG_RTOL, atol=CATALOG_ATOL)
        fc = c.vertical_index - 2.0
        if abs(fc) <= tol:
            return c
        if fc * fb < 0.0:
            a, fa = b, fb
        else:
            fa *= 0.5
        b, fb = c, fc
    raise PeriodicOrbitFamilyError(
        f"{planar.family}: vertical-critical orbit not refined below {tol:g} "
        f"(last |k - 1| = {abs(fb):.3g})")


def _xz_seed_pair(model: CR3BPModel, base: Sequence[float], tau: float,
                  z0: float, family: str):
    """Two xz-corrector solutions with ``z0`` held at ``z0`` and ``2 z0``
    from the crossing ``base`` (half period ``tau``): with ``z0`` held away
    from zero the planar branch is not a solution, so Newton can only land
    on a spatial orbit. Returns ``(u_first, unit_tangent)``."""
    np = _require_numpy()
    res = _SymmetricResidual(model, "xz", rtol=CATALOG_RTOL, atol=CATALOG_ATOL)
    out = []
    u = np.array([base[0], z0, base[4], tau], dtype=float)
    for z in (z0, 2.0 * z0):
        u, norm, _ = _newton(res.residual, u, DEFAULT_NEWTON_TOL, fix=(1, z))
        if norm > 100.0 * DEFAULT_NEWTON_TOL:
            raise PeriodicOrbitFamilyError(
                f"{family}: no spatial orbit with z0 = {z:g} near the seed "
                f"(residual {norm:.3g})")
        u = np.array(u, dtype=float)
        out.append(u)
    t = out[1] - out[0]
    return out[0], t / float(np.linalg.norm(t))


def _spatial_family(model: CR3BPModel, point: str, family: str,
                    u_first, tangent, *, ds: float, n_steps: int, stop,
                    z_min: float, time_budget: float | None, events: list) -> list:
    """Characterize the first spatial member and continue away from it;
    every member must keep ``|z0| >= z_min`` (a member below it would be
    the planar branch the xz residual also admits, i.e. the continuation
    slid back through the branch point -- an error, not a member)."""
    lm = linear_modes(model.mu, point)
    res = _SymmetricResidual(model, "xz")
    full, tau = res.unpack(u_first)
    first = characterize(model, full, 2.0 * tau, family=family, label=f"{family}:000",
                         wind_about=(lm["x"], 0.0), corrector="xz-symmetric-single-shooting",
                         rtol=CATALOG_RTOL, atol=CATALOG_ATOL)
    got = continue_symmetric(model, "xz", first, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family,
                             wind_about=(lm["x"], 0.0), events=events, stop=stop,
                             time_budget=time_budget, rtol=CATALOG_RTOL,
                             atol=CATALOG_ATOL)
    members = [first] + got
    flat = [m.label for m in members if abs(m.state[2]) < z_min]
    if flat:
        raise PeriodicOrbitFamilyError(
            f"{family}: members {flat[:3]} have |z0| < {z_min:g}: the continuation "
            "slid onto the planar branch")
    if len(members) < 2:
        raise PeriodicOrbitFamilyError(f"{family}: fewer than 2 members")
    return members


def _mirror_family(model: CR3BPModel, point: str, members: list, family: str) -> list:
    """The z -> -z image of a spatial family (an exact symmetry of the
    CR3BP), every member re-characterized from its mirrored state."""
    lm = linear_modes(model.mu, point)
    return [characterize(model, (o.state[0], 0.0, -o.state[2], 0.0, o.state[4], 0.0),
                         o.period_tu, family=family,
                         label=family + o.label[o.label.rindex(":"):],
                         arc_s=o.arc_s, wind_about=(lm["x"], 0.0),
                         corrector=o.corrector + "+z-mirror", iterations=o.iterations,
                         rtol=o.rtol, atol=o.atol)
            for o in members]


def build_halo(model: CR3BPModel, point: str, planar: PeriodicOrbitFamily, *,
               north: bool = True, seed_z0: float = 2.0e-3, z_min: float = 1.0e-3,
               perilune_min_km: float = 2000.0, n_steps: int = 200,
               ds: float = 5.0e-3, time_budget: float | None = None
               ) -> PeriodicOrbitFamily:
    """Northern (z0 > 0 at the tracked crossing) or Southern (its exact
    z -> -z mirror) halo family about ``point``. The planar family's first
    vertical-critical orbit (:func:`locate_vertical_critical`) is where the
    halo branch leaves it; the xz corrector is solved there with ``z0``
    held at ``seed_z0`` and ``2 seed_z0`` (so the planar branch, which the
    xz residual also admits, is excluded), and pseudo-arclength continues
    away from the branch point -- through the ``C_J`` fold and into the
    near-rectilinear regime -- until the perilune radius drops below
    ``perilune_min_km``. Every member has ``|z0| >= z_min``."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-halo-{'N' if north else 'S'}"
    north_family = f"{point}-halo-N"
    crit = locate_vertical_critical(model, planar, which=0)
    u_first, tangent = _xz_seed_pair(model, crit.state, crit.period_tu / 2.0,
                                     seed_z0, north_family)
    moon = (1.0 - model.mu, 0.0, 0.0)
    r_stop = perilune_min_km / model.system.du_km
    events = [FamilyEvent("bifurcation", 0.0, label=crit.label,
                          detail=f"branches from {planar.family} at the vertical-critical "
                                 f"orbit x0 = {crit.state[0]:.12f}, C_J = "
                                 f"{crit.jacobi_c:.12f}, T = {crit.period_tu:.12f}")]
    members = _spatial_family(model, point, north_family, u_first, tangent,
                              ds=ds, n_steps=n_steps, z_min=z_min,
                              time_budget=time_budget, events=events,
                              stop=lambda o, i: _min_distance(model, o, moon) < r_stop)
    if len(members) > 2 and _min_distance(model, members[-1], moon) < r_stop:
        # the member that tripped the stop is inside it: excluded, and its
        # limit event says so
        events = [FamilyEvent(e.kind, e.at_arc_s, e.label,
                              f"perilune below {perilune_min_km:g} km; this orbit "
                              "is excluded") if e.label == members[-1].label
                  and e.kind == "limit" else e for e in events]
        members = members[:-1]
    perilune_km = _min_distance(model, members[-1], moon) * model.system.du_km
    if not north:
        members = _mirror_family(model, point, members, family)
        events = [FamilyEvent(e.kind, e.at_arc_s, e.label.replace(north_family, family),
                              e.detail) for e in events]
    zs = [abs(m.state[2]) for m in members]
    ts = [m.period_tu for m in members]
    return PeriodicOrbitFamily(
        family=family, family_kind="halo", point=point, members=tuple(members),
        events=tuple(events),
        method=_method(seed={"from": planar.family, "vertical_critical_x0": crit.state[0],
                             "vertical_critical_vy0": crit.state[4],
                             "vertical_critical_period_tu": crit.period_tu,
                             "z0_held": [seed_z0, 2.0 * seed_z0], "mirror": not north},
                       arc_step_initial=ds, n_steps=n_steps, z0_min=z_min,
                       stop={"perilune_min_km": perilune_min_km}),
        notes=f"branches from the vertical-critical {planar.family} orbit "
              f"(C_J = {crit.jacobi_c:.6f}, T = {crit.period_tu:.6f}); |z0| from "
              f"{min(zs):.4f} to {max(zs):.4f} DU, T from {min(ts):.4f} to "
              f"{max(ts):.4f} TU, last perilune {perilune_km:.0f} km")


def build_vertical(model: CR3BPModel, point: str,
                   planar: PeriodicOrbitFamily | None = None, *,
                   seed_z0: float = 1.0e-2, z_max: float = 0.5, n_steps: int = 200,
                   ds: float = 5.0e-3, time_budget: float | None = None
                   ) -> PeriodicOrbitFamily:
    """Vertical family about collinear ``point``: the xz corrector at the
    equilibrium with ``z0`` held at ``seed_z0`` and ``2 seed_z0`` (period
    guess ``2*pi/nu``), then pseudo-arclength in the growing-amplitude
    direction until ``|z0| > z_max``. A vertical orbit's two xz crossings
    are z-mirrors of each other (``(x0, -z0, vy0)``), so tracking the
    ``z0 > 0`` crossing in one direction lists each orbit once; continuing
    toward ``z0 -> 0`` would only reach the equilibrium, where every
    period solves the residual. ``planar`` is accepted for signature
    compatibility and unused."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-vertical"
    u_first, tangent = _xz_seed_pair(model, (lm["x"], 0.0, 0.0, 0.0, 0.0, 0.0),
                                     math.pi / lm["nu"], seed_z0, family)
    events: list = []
    members = _spatial_family(model, point, family, u_first, tangent,
                              ds=ds, n_steps=n_steps, z_min=0.5 * seed_z0,
                              time_budget=time_budget, events=events,
                              stop=lambda o, i: abs(o.state[2]) > z_max)
    zs = [abs(m.state[2]) for m in members]
    return PeriodicOrbitFamily(
        family=family, family_kind="vertical", point=point, members=tuple(members),
        events=tuple(events),
        method=_method(seed={"from": f"{point} equilibrium", "period_guess_tu":
                             2.0 * math.pi / lm["nu"], "z0_held": [seed_z0, 2.0 * seed_z0]},
                       arc_step_initial=ds, n_steps=n_steps, z0_min=0.5 * seed_z0,
                       stop={"z0_max_du": z_max}),
        notes=f"seeded at the {point} equilibrium (z0 = {seed_z0:g} DU), PALC with "
              f"growing amplitude; |z0| from {min(zs):.4f} to {max(zs):.4f} DU")


def _tangent_natural(res: _SymmetricResidual, u0: Sequence[float], fix_pos: int,
                     delta: float) -> tuple:
    """Initial continuation tangent for a symmetric family: one small
    natural-parameter move (component ``fix_pos`` shifted by ``delta``,
    corrector re-solved), tangent = change in the unknown vector. Coordinate
    directions are wrong guesses near bifurcations; this one is measured."""
    u1, norm, _ = _newton(res.residual, u0, DEFAULT_NEWTON_TOL, fix=(fix_pos, delta))
    if norm > 1.0e-6:
        raise PeriodicOrbitFamilyError("initial natural step failed")
    np = _require_numpy()
    t = np.array(u1, dtype=float) - np.array(u0, dtype=float)
    return tuple(float(v) for v in (t / float(np.linalg.norm(t)))), tuple(u1)


def _scan_planar_seed(model: CR3BPModel, x0_grid: Sequence[float],
                      vy0_grid: Sequence[float], period_grid: Sequence[float],
                      family: str, max_iter: int = 12, accept=None,
                      budget: float = 240.0) -> PeriodicOrbit:
    """Brute-seed a planar orbit from a coarse physical grid (a DRO apolune
    crossing: x beyond the Moon, retrograde vy, period near lunar resonance):
    short-circuited symmetric corrector runs, first closure that also passes
    the physical ``accept`` filter wins. Each try is bounded (``max_iter``
    Newton steps, abort above 1e3 residual, wall-clock ``budget``). Without
    ``accept`` the search converges on whatever orbit is closest -- for a DRO
    grid that is usually an Earth satellite orbit, so the filter is the point."""
    np = _require_numpy()
    res = _SymmetricResidual(model, "planar")
    best = None
    t_wall = time.monotonic()
    for x0 in x0_grid:
        for vy0 in vy0_grid:
            for period in period_grid:
                if time.monotonic() - t_wall > budget:
                    break
                u0 = np.array([float(x0), float(vy0), float(period) / 2.0])
                u, norm, iters = _newton(res.residual, u0, DEFAULT_NEWTON_TOL,
                                         max_iter=max_iter, diverge_abort=1.0e3,
                                         fix=(res.n - 1, float(period) / 2.0))
                if norm <= 100.0 * DEFAULT_NEWTON_TOL:
                    full, tau = res.unpack(u)
                    orb = characterize(model, full, 2.0 * tau, family=family,
                                       corrector="planar-symmetric-single-shooting(grid-seed)",
                                       iterations=iters)
                    if accept is None or accept(orb):
                        return orb
                if best is None or norm < best[0]:
                    best = (norm, x0, vy0, period)
    raise PeriodicOrbitFamilyError(
        f"{family}: grid seed found no acceptable closure (closest residual "
        f"{best[0]:.3g} at x0={best[1]}, vy0={best[2]}, T={best[3]})")


def build_dro(model: CR3BPModel, *, n_steps: int = 36, ds: float = 4.0e-3,
              x0_grid: Sequence[float] = (1.25, 1.35, 1.45, 1.55, 1.70),
              vy0_grid: Sequence[float] = (-0.55, -0.35, -0.18, 0.18, 0.35, 0.55),
              period_grid: Sequence[float] = (0.45, 0.52, 0.60, 0.70, 0.85, 1.00),
              budget: float = 220.0) -> PeriodicOrbitFamily:
    """Distant Retrograde Orbit family (planar, Moon-centred, crossing the
    +x axis beyond the Moon with |winding| = 1 about the Moon -- the
    rotating-frame signature of the inertially retrograde orbit; the frame
    reverses its sense, hence the synodic period near half a lunar month):
    seeded by grid search with the fixed-period planar corrector UNDER a
    physical filter (Moon-centred annulus 0.18..0.85 DU, no Earth clip,
    |winding| = 1 -- an unfiltered fixed-period scan converges on whatever
    closes, typically an Earth satellite orbit), then traced both ways in
    arclength until the orbit clips the Moon or leaves the cislunar volume."""
    family = "DRO"
    moon = 1.0 - model.mu

    def _accept(orb) -> bool:
        if abs(orb.winding) != 1:
            return False
        traj = CR3BPIntegrator(rtol=CORRECTOR_RTOL, atol=CORRECTOR_ATOL,
                               nodes=91).propagate(model, orb.state, 0.0,
                                                   orb.period_tu)
        r_moon = [math.hypot(s[0] - moon, s[1]) for s in traj.states]
        r_earth = [math.hypot(s[0], s[1]) for s in traj.states]
        return (min(r_moon) > 0.18 and max(r_moon) < 0.85
                and min(r_earth) > 0.08 and max(r_earth) < 2.2)

    seed = _scan_planar_seed(model, x0_grid, vy0_grid, period_grid, family,
                             accept=_accept, budget=budget)
    res = _SymmetricResidual(model, "planar")
    u0 = res.pack(seed.state, seed.period_tu / 2.0)
    tangent, u1 = _tangent_natural(res, u0, 2, float(u0[2]) + 0.001)
    seed2 = correct_planar(model, res.unpack(u1)[0], 2.0 * u1[-1], family=family)
    events: list = []
    stop = lambda o, i: (abs(o.winding) != 1 or o.state[0] > 2.4
                         or o.state[0] < moon - 0.2)
    fwd = continue_symmetric(model, "planar", seed2, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family, planar=True,
                             label_prefix=f"{family}:fwd",
                             wind_about=(moon, 0.0), events=events, stop=stop,
                             time_budget=budget / 2)
    back = continue_symmetric(model, "planar", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family, planar=True,
                              label_prefix=f"{family}:bwd",
                              wind_about=(moon, 0.0), events=events, stop=stop,
                             time_budget=budget / 2)
    members = sorted({m.state[0]: m for m in back + [seed2] + fwd}.values(),
                     key=lambda m: m.state[0])
    return PeriodicOrbitFamily(family=family, family_kind="distant_retrograde",
                               point="Earth-Moon L2 vicinity",
                               members=tuple(members), events=tuple(events),
                               method=_method(),
                               notes="grid-seeded apolune crossing, PALC both ways; "
                                     "|winding| = 1 about the Moon")


def build_axial(model: CR3BPModel, point: str, *, n_steps: int = 24,
                ds: float = 2.5e-3) -> PeriodicOrbitFamily:
    """Axial family about collinear ``point`` (orbits encircling the line of
    syzygies once per period, xz-symmetric crossing form): seeded by a grid
    of fixed-period xz corrector runs around the linear axial frequency
    ``T = 2*pi`` (axial orbits librate once per synodic revolution), then
    pseudo-arclength in both directions. Every member carries ``winding``
    about the libration point; |w| = 1 is the axial signature and is checked
    at characterization time, not assumed."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-axial"
    seed = None
    errs = []
    t_wall = time.monotonic()
    for z0 in (0.08, 0.15, 0.05, 0.25):
        for vy0 in (0.0, 0.05, -0.05):
            if time.monotonic() - t_wall > 150.0:
                break
            for fix in ("z0", "x0"):
                try:
                    seed = correct_xz(model, (lm["x"] + 0.01, 0.0, z0, 0.0, vy0, 0.0),
                                      2.0 * math.pi, fix=fix, family=family)
                    break
                except PeriodicOrbitFamilyError as exc:
                    errs.append(str(exc).splitlines()[0])
            if seed is not None:
                break
        if seed is not None:
            break
    if seed is None:
        raise PeriodicOrbitFamilyError(
            f"{family}: no axial member found near the point: " + " || ".join(errs[-2:]))
    res = _SymmetricResidual(model, "xz")
    u0 = res.pack(seed.state, seed.period_tu / 2.0)
    tangent, u1 = _tangent_natural(res, u0, 2, float(seed.state[4]) + 0.002)
    seed2 = correct_xz(model, res.unpack(u1)[0], 2.0 * u1[-1], family=family)
    events: list = []
    fwd = continue_symmetric(model, "xz", seed2, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family, label_prefix=f"{family}:fwd",
                             wind_about=(lm["x"], 0.0), events=events)
    back = continue_symmetric(model, "xz", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family, label_prefix=f"{family}:bwd",
                              wind_about=(lm["x"], 0.0), events=events)
    members = sorted({m.state[2]: m for m in back + [seed2] + fwd}.values(),
                     key=lambda m: abs(m.state[2]))
    return PeriodicOrbitFamily(family=family, family_kind="axial", point=point,
                               members=tuple(members), events=tuple(events),
                               method=_method(),
                               notes="xz-symmetric short-period/axial branch: grid seed at T ~ 2*pi with "
                                     "free period, z0 or x0 held; PALC both ways")


def generate_family_catalog(model: CR3BPModel, *,
                            families: Sequence[str] = ("planar", "halo", "vertical",
                                                        "dro"),
                            points: Sequence[str] = ("L1", "L2"),
                            budget: float = 220.0) -> dict:
    """Build every named family catalog for ``model`` (Earth-Moon by default)
    and return ``{family_name: PeriodicOrbitFamily}`` plus a ``"__summary__"``
    ledger keyed by family. Planar families are built first -- the halo and
    vertical builders seed from their bifurcation events, which is the
    physical way in (and the reason a continuation code earns the word
    'family' rather than 'orbit').

    A family whose seeding fails is reported under ``"__<name>_error__"``
    with the reason rather than aborting the catalog: an honest gap in the
    ledger beats a missing family. The DRO grid search is the fragile one
    (a fixed-period corrector seeded in the cislunar volume drifts to the
    nearest equilibrium, and the filter rejects that); ``axial`` is opt-in
    -- the builder converges to long-period xz-symmetric members, not the
    short-period axial branch of the literature, and is labeled as such."""
    want = set(families)
    out: dict = {}
    planar: dict = {}
    for point in points:
        if "planar" in want:
            fam = build_planar_lyapunov(model, point)
            planar[point] = out[fam.family] = fam
    for point in points:
        if "halo" in want:
            for north in (True, False):
                fam = build_halo(model, point, planar[point], north=north)
                out[fam.family] = fam
        if "vertical" in want:
            fam = build_vertical(model, point)
            out[fam.family] = fam
        if "axial" in want:
            fam = build_axial(model, point)
            out[fam.family] = fam
    if "dro" in want:
        try:
            fam = build_dro(model, budget=budget)
            out[fam.family] = fam
        except PeriodicOrbitFamilyError as exc:
            out["__dro_error__"] = str(exc)
    out["__summary__"] = {name: fam.summary() for name, fam in out.items()
                          if isinstance(fam, PeriodicOrbitFamily)}
    return out


__all__ = [
    "CATALOG_ATOL",
    "CATALOG_RTOL",
    "CLOSURE_CONTRACT",
    "CORRECTOR_ATOL",
    "CORRECTOR_RTOL",
    "CROSSING_CLASSES",
    "DEFAULT_ARC_STEP",
    "DEFAULT_NEWTON_TOL",
    "MIN_ARC_STEP",
    "MAX_ARC_STEP",
    "FamilyEvent",
    "PeriodicOrbit",
    "PeriodicOrbitFamily",
    "PeriodicOrbitFamilyError",
    "build_axial",
    "build_dro",
    "build_halo",
    "build_planar_lyapunov",
    "build_vertical",
    "characterize",
    "collinear_x",
    "continue_symmetric",
    "correct_general_multiple_shooting",
    "correct_general_single_shooting",
    "correct_planar",
    "correct_with_natural_parameter",
    "correct_xz",
    "generate_family_catalog",
    "linear_modes",
    "locate_vertical_critical",
    "planar_lyapunov_seed",
    "validate_family_document",
]
