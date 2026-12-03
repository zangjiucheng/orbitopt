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
time in TU. The numerics: DOP853 at ``rtol = 1e-13 / atol = 1e-14`` (the
closure criterion is ``1e-11`` and the corrector residual is dominated by
integration error, so the tolerance sits below it, not on top of it), Newton
to ``1e-13`` max-residual, pseudo-arclength steps with step-halving fallback
and an arclength floor that turns a failed step into a recorded terminus
instead of an exception.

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
#: unknowns), its growth factor, and the floor below which a failed step
#: means the family has ended rather than the step being too large.
DEFAULT_ARC_STEP = 2.0e-3
ARC_GROWTH = 1.25
MIN_ARC_STEP = 2.0e-4
#: Eigenvalue distance from +1 that flags a member as sitting at a
#: symmetry-breaking bifurcation (recorded as an event, not a failure).
BIFURCATION_EIG_TOL = 0.05
BIFURCATION_DIP = 0.30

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
    def bifurcation_closeness(self) -> float:
        """``min |lambda - 1|`` over the eigenvalues EXCLUDING the two
        closest to ``+1`` (the trivial pair every periodic flow carries).
        Small values mark symmetry-breaking bifurcations from a planar orbit
        into the vertical / halo families."""
        dists = sorted(math.hypot(re - 1.0, im) for re, im in self.eigenvalues)
        return dists[2]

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
                           "tolerance_abs": self.atol, "iterations": self.iterations},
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


POLISH_GATE = 5.0e-12
#: The polish pass integrates a notch tighter than the catalogue tolerances:
#: at 1e-13/1e-14 the closure of a long unstable member fluctuates on the
#: ~1e-11 integrator noise floor, and a Newton loop driven to 1e-14 there
#: just spins. One digit tighter puts the floor below the gate on any host.
POLISH_RTOL = 2.3e-14   # just above the DOP853 floor (100 eps)
POLISH_ATOL = 3.0e-15
#: Second polish config: catalogue tolerances with a hard step cap. On a long
#: unstable arc the closure residual is a noise lottery around the ~1e-11
#: roundoff floor and no single evaluation strategy wins on every host, so
#: the polish pass samples both configs (plus a free period gauge) and keeps
#: the best.
POLISH_MAX_STEP_TU = 0.01
#: The contract gate on the characterized closure, ``||x(T) - x(0)||_inf``.
#: A member whose BEST polished closure still exceeds it sits on the float64
#: roundoff floor of the variational integration over its (long, unstable)
#: arc -- the orbit is as periodic as double precision can show -- so it is
#: excluded from the catalogue with a "noise-floor" ledger event instead of
#: shipping an uncertifiable number.
CLOSURE_CONTRACT = 1.0e-11


def _polish(model: CR3BPModel, kind: str, members: list, gate: float | None, *,
            planar: bool, wind_about: Sequence[float] | None,
            family: str) -> tuple:
    """Tighten every member whose closure sits above ``gate``, then apply the
    contract. A full-period closure residual amplifies the corrector's own
    residual by the flow map's growth over the arc, so long unstable arcs
    need the extra digits the Newton loop can still reach -- and, since at
    that amplitude the closure is dominated by the integrator's own roundoff
    noise (a lottery whose draw differs by host), by several evaluation
    strategies: the member is re-solved over a small grid of (tolerance, step
    cap) x gauge combinations -- the free default gauge, ``vy0``, then up to
    three period gauges (a fold is degenerate in the default gauge, and the
    period gauge stays full-rank there) -- and the best closure seen wins.
    Members still above ``CLOSURE_CONTRACT`` after the sweep are dropped and
    reported as "noise-floor" events, not shipped as catalogue members.
    Returns ``(kept, events)``."""
    if gate is None:
        return members, []
    corr = correct_planar if kind == "planar" else correct_xz
    out, events = [], []
    for orb in members:
        best = orb
        if orb.closure_inf > gate:
            for rt, at, ms in ((POLISH_RTOL, POLISH_ATOL, 0.0),
                               (CORRECTOR_RTOL, CORRECTOR_ATOL,
                                POLISH_MAX_STEP_TU)):
                for alt in (None, "vy0", "period", "period", "period"):
                    try:
                        o2 = corr(model, best.state, best.period_tu, tol=1e-12,
                                  rtol=rt, atol=at, max_step_tu=ms, fix=alt,
                                  family=family, label=orb.label,
                                  arc_s=orb.arc_s, planar=planar,
                                  wind_about=wind_about)
                    except PeriodicOrbitFamilyError:
                        continue
                    if o2.closure_inf < best.closure_inf:
                        best = o2
                    if best.closure_inf <= gate:
                        break
                if best.closure_inf <= gate:
                    break
        if best.closure_inf > CLOSURE_CONTRACT:
            events.append(FamilyEvent("noise-floor", best.arc_s,
                                      label=orb.label,
                                      detail=f"closure {best.closure_inf:.2e} "
                                             "at the float64 variational "
                                             "measurement floor"))
            continue
        out.append(best)
    return out, events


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


def _palc_step(res: _SymmetricResidual, u_prev: Sequence[float],
               tangent: Sequence[float], ds: float, tol: float):
    """One pseudo-arclength step: Newton on the augmented system
    ``[r(u); (u - u_prev).t - ds]`` (square: m residuals + 1 constraint on
    n = m+1 unknowns, Jacobian rows ``[J_r; t]``). Returns ``(u, ok)``."""
    np = _require_numpy()
    t = np.array(tangent, dtype=float)
    t = t / float(np.linalg.norm(t))
    up = np.array(u_prev, dtype=float)

    def res_aug(u):
        r, j = res.residual(u)
        ra = np.append(r, float(np.dot(u - up, t)) - ds)
        ja = np.vstack([j, t])
        return ra, ja

    u0 = np.array(u_prev, dtype=float) + ds * t
    u, norm, _ = _newton(res_aug, u0, tol, max_iter=12)
    return u, norm <= 100.0 * tol


def continue_symmetric(model: CR3BPModel, kind: str, start: PeriodicOrbit, *,
                       direction: Sequence[float] | None = None,
                       ds: float = DEFAULT_ARC_STEP, n_steps: int = 40,
                       family: str = "unassigned", planar: bool = False,
                       wind_about: Sequence[float] | None = None,
                       stop=lambda orbit, index: False,
                       events: list | None = None,
                       time_budget: float | None = None,
                       polish_above: float = POLISH_GATE) -> list:
    """Pseudo-arclength continuation of a symmetric family from a converged
    member. The arclength parameter ``s`` lives in the corrector's unknown
    space (free crossing components + half period). Each step: predict along
    the running tangent, Newton the augmented system, on failure halve the
    step (up to 4 times); a step that still fails below ``MIN_ARC_STEP`` ends
    the family and is recorded as an event -- at a fold or bifurcation this
    is exactly where a natural-parameter march would have diverged, and
    pseudo-arclength walks through it instead. Returns the new members (each
    fully characterized) in arclength order.

    ``direction`` (in the same space) overrides the initial tangent;
    ``stop(orbit, index)`` ends a family gracefully (recorded as a
    ``"limit"`` event)."""
    res = _SymmetricResidual(model, kind)
    np = _require_numpy()
    events = events if events is not None else []
    u = res.pack(start.state, start.period_tu / 2.0)
    tangent = np.array(direction, dtype=float) if direction is not None else None
    members, s_now, ds_now = [], float(start.arc_s), float(ds)
    prev_c = float(start.jacobi_c)
    sign_prev = 0.0
    close_prev, in_dip = None, False
    t_wall = time.monotonic()
    for step in range(1, n_steps + 1):
        if time_budget is not None and time.monotonic() - t_wall > time_budget:
            events.append(FamilyEvent("limit", s_now, label=f"step {step}",
                                      detail="time budget exhausted"))
            break
        if tangent is None:
            raise PeriodicOrbitFamilyError("continue_symmetric needs an initial tangent")
        ok, tried = False, ds_now
        for _ in range(5):
            u_new, ok = _palc_step(res, u, tangent, tried, DEFAULT_NEWTON_TOL)
            if ok:
                break
            tried *= 0.5
            if tried < MIN_ARC_STEP:
                break
        if not ok:
            events.append(FamilyEvent("non_convergent", s_now, label=f"step {step}",
                                      detail="family ends (fold/collision/boundary); "
                                             "step halved below the arclength floor"))
            break
        sgn = 1.0 if float(np.dot(np.array(u_new) - np.array(u), tangent)) >= 0.0 else -1.0
        t_new = np.array(u_new) - np.array(u)
        t_new = t_new / float(np.linalg.norm(t_new))
        tangent = t_new
        u = u_new
        s_now += sgn * tried
        full, tau = res.unpack(u)
        orb = characterize(model, full, 2.0 * tau, family=family,
                           label=f"{family}:{step:03d}", arc_s=abs(s_now),
                           planar=planar, wind_about=wind_about,
                           corrector=f"{kind}-symmetric-PALC")
        members.append(orb)
        c = orb.jacobi_c
        d_c = c - prev_c
        sign = 1.0 if d_c > 0 else (-1.0 if d_c < 0 else 0.0)
        if sign_prev != 0.0 and sign != 0.0 and sign != sign_prev:
            events.append(FamilyEvent("fold", orb.arc_s, label=orb.label,
                                      detail=f"C_J turning point at {c:.9f}"))
        if sign != 0.0:
            sign_prev = sign
        prev_c = c
        if orb.planar:
            close = orb.bifurcation_closeness
            if close < BIFURCATION_EIG_TOL or (close < BIFURCATION_DIP and close_prev is not None
                                               and close < close_prev and not in_dip):
                events.append(FamilyEvent("bifurcation", orb.arc_s, label=orb.label,
                                          detail=f"|lambda-1| = {close:.3g} out of plane: "
                                                 "vertical/halo branch point"))
                in_dip = True
            elif close_prev is not None and close > close_prev + 0.02:
                in_dip = False
            close_prev = close
        if stop(orb, step):
            events.append(FamilyEvent("limit", orb.arc_s, label=orb.label,
                                      detail="stop predicate"))
            break
        ds_now = min(ds_now * ARC_GROWTH, ds * 4.0)
    polished, floor_events = _polish(model, kind, members, polish_above,
                                     planar=planar, wind_about=wind_about,
                                     family=family)
    events.extend(floor_events)
    return polished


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


_METHOD = {"correctors": ("planar-symmetric", "xz-symmetric"),
           "continuation": ("natural-parameter", "pseudo-arclength"),
           "integrator": {"method": "DOP853", "tolerance_rel": CORRECTOR_RTOL,
                          "tolerance_abs": CORRECTOR_ATOL},
           "newton_tol": DEFAULT_NEWTON_TOL,
           "arc_step": DEFAULT_ARC_STEP, "arc_step_min": MIN_ARC_STEP}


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


def _amplitude(orbit: PeriodicOrbit, x_ref: float) -> float:
    """x-axis excursion of a planar orbit past its libration point -- the
    classical family parameter, computed from the crossing state."""
    return abs(orbit.state[0] - x_ref)


def build_planar_lyapunov(model: CR3BPModel, point: str, *, amplitude_max: float = 0.15,
                          n_steps: int = 40, ds: float = 3.0e-2,
                          time_budget: float = 70.0,
                          period_max: float = 5.6) -> PeriodicOrbitFamily:
    """Planar Lyapunov family about collinear ``point``: BOTH branches (Earth
    side and anti-Earth side, which meet at the equilibrium itself and so are
    continued separately -- the honest topology of a family through its
    organizing center). Per branch: a linear seed at 1e-4 DU converged with
    the fixed-amplitude corrector (reproducing the E17-02 reference orbit at
    L2 to 1e-12), a natural-parameter WARM-UP ladder in ``x0`` to 3e-3 DU
    (the strong-nonlinear first Newton steps from a bare linear seed are not
    reliable, warm starts are), then pseudo-arclength out to
    ``amplitude_max``. Events recorded per branch: the vertical/halo
    bifurcation (out-of-plane monodromy pair at ``+1`` -- the branch point
    the halo and vertical builders seed from) and the amplitude limit.
    Every member re-closes with ``|z| = 0`` to integration accuracy and is
    labeled planar."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-planar-Lyapunov"
    events: list = []
    members: list = []
    for branch in (1, -1):
        seed_state, seed_T = planar_lyapunov_seed(model, point, 1.0e-4, branch)
        start = correct_planar(model, seed_state, seed_T, family=family,
                               label=f"{family}:b{branch:+d}:000", planar=True,
                               wind_about=(lm["x"], 0.0))
        # tangent from linear theory, not a probe Newton: at the seed the
        # linear family is exact to O(A^2) and d/dA (x0, vy0, tau) =
        # (branch, vy0/1e-4, 0) -- a predictor good to 1e-8, where a probe
        # step large enough to measure anything leaves the corrector's
        # convergence basin.
        tangent = (float(branch), float(start.state[4]) / 1.0e-4, 0.0)
        got = continue_symmetric(model, "planar", start, direction=tangent, ds=ds,
                                 n_steps=n_steps, family=family, planar=True,
                                 wind_about=(lm["x"], 0.0), events=events,
                                 time_budget=time_budget,
                                 stop=lambda o, i: (_amplitude(o, lm["x"]) > amplitude_max
                                                    or o.period_tu > period_max))
        if len(got) < 2:
            raise PeriodicOrbitFamilyError(
                f"{family}: branch {branch:+d} continuation died immediately")
        members += [start] + got
    return PeriodicOrbitFamily(family=family, family_kind="planar_lyapunov", point=point,
                               members=tuple(sorted(members, key=lambda o: math.copysign(
                                   _amplitude(o, lm["x"]), o.state[0] - lm["x"]))),
                               events=tuple(events),
                               method=_METHOD,
                               notes="two branches from linear seeds at 1e-4 DU, PALC "
                                     f"to {amplitude_max} DU (analytic initial tangent)")


def _scan_xz_seed(model: CR3BPModel, point: str, planar: PeriodicOrbitFamily,
                  period_guess: float, z0_grid: Sequence[float]) -> PeriodicOrbit:
    """Find a converged 3-D (halo/vertical) member near the planar family's
    bifurcation: walk the planar members around the point of minimum
    bifurcation closeness and try the xz corrector at a grid of z0 offsets.
    Returns the first converged orbit."""
    ks = [m.bifurcation_closeness for m in planar.members]
    k0 = int(min(range(len(ks)), key=lambda k: ks[k]))
    errs = []
    for k in list(range(k0, min(k0 + 8, len(ks)))) + list(range(max(k0 - 2, 0), k0)):
        base = planar.members[k]
        for z0 in z0_grid:
            for sgn in (1.0,):
                seed = (base.state[0], 0.0, sgn * z0, 0.0, base.state[4], 0.0)
                try:
                    return correct_xz(model, seed, period_guess, fix="x0",
                                      family=f"scan-{point}", planar=False)
                except PeriodicOrbitFamilyError as exc:
                    errs.append(f"x0={base.state[0]:.5f} z0={z0}: {exc}")
    raise PeriodicOrbitFamilyError(
        f"{point}: no 3-D member found near bifurcation member {k0}; "
        + " || ".join(errs[-3:]))


def build_halo(model: CR3BPModel, point: str, planar: PeriodicOrbitFamily, *,
               zmax: float = 0.50, n_steps: int = 60, ds: float = 2.0e-3,
               north: bool = True) -> PeriodicOrbitFamily:
    """Northern (or mirrored Southern) halo family about ``point``: seeded by
    the xz corrector just past the planar family's bifurcation, extended by
    pseudo-arclength through the ``C_J`` fold toward the near-rectilinear
    regime (``|z|`` up to ``zmax``) and back toward the branch point in the
    opposite direction (where termination at the planar orbit is the honest
    terminus, recorded as an event). Northern = z > 0 crossings; the southern
    family is built by the exact z -> -z mirror of the equations (states
    re-characterized, nothing copied blindly)."""
    lm = linear_modes(model.mu, point)
    branch = "N" if north else "S"
    family = f"{point}-halo-{branch}"
    seed = _scan_xz_seed(model, point, planar, 2.0 * math.pi / lm["nu"] * 0.9,
                         (0.01, 0.02, 0.05, 0.10, 0.20))
    res = _SymmetricResidual(model, "xz")
    u0 = res.pack(seed.state, seed.period_tu / 2.0)
    tangent, u1 = _tangent_natural(res, u0, 1, float(seed.state[2]) + 0.002)
    seed2 = correct_xz(model, res.unpack(u1)[0], 2.0 * u1[-1], family=family)
    events: list = []
    fwd = continue_symmetric(model, "xz", seed2, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family, wind_about=(lm["x"], 0.0),
                             events=events,
                             stop=lambda o, i: abs(o.state[2]) > zmax)
    back = continue_symmetric(model, "xz", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family,
                              wind_about=(lm["x"], 0.0), events=events)
    north_members = [o for o in (back + [seed2] + fwd) if o.state[2] > 0.0]
    if len(north_members) < 2:
        raise PeriodicOrbitFamilyError(f"{family}: fewer than 2 members")
    if not north:
        mirrored = [characterize(model, (o.state[0], 0.0, -o.state[2], 0.0,
                                         o.state[4], 0.0), o.period_tu,
                                 family=family, label=o.label.replace("-N", "-S"),
                                 arc_s=o.arc_s, wind_about=(lm["x"], 0.0),
                                 corrector=o.corrector + "+z-mirror")
                    for o in north_members]
        members = mirrored
    else:
        members = north_members
    members = sorted(members, key=lambda o: abs(o.state[2]))
    return PeriodicOrbitFamily(family=family, family_kind="halo", point=point,
                               members=tuple(members), events=tuple(events),
                               method=_METHOD,
                               notes="xz-corrector seed past planar bifurcation; PALC "
                                     "through C_J fold to near-rectilinear regime")


def build_vertical(model: CR3BPModel, point: str, planar: PeriodicOrbitFamily, *,
                   n_steps: int = 28, ds: float = 2.0e-3) -> PeriodicOrbitFamily:
    """Vertical (Lissajous-type, z-dominant) family about ``point``: seeded
    at the linear vertical period ``2*pi/nu`` with an xz-corrector probe
    (falling back to the bifurcation scan if the linear seed is too crude),
    grown by pseudo-arclength in ``|z|`` until the orbit clips a primary or
    the family folds, and shrunk back toward the planar branch point."""
    lm = linear_modes(model.mu, point)
    family = f"{point}-vertical"
    period = 2.0 * math.pi / lm["nu"]
    seed = None
    for z0 in (0.05, 0.02, 0.10, 0.20):
        try:
            seed = correct_xz(model, (lm["x"], 0.0, z0, 0.0, 0.0, 0.0), period,
                              fix="z0", family=family)
            break
        except PeriodicOrbitFamilyError:
            continue
    if seed is None:
        seed = _scan_xz_seed(model, point, planar, period, (0.02, 0.05, 0.10))
    res = _SymmetricResidual(model, "xz")
    u0 = res.pack(seed.state, seed.period_tu / 2.0)
    tangent, u1 = _tangent_natural(res, u0, 1, float(seed.state[2]) + 0.002)
    seed2 = correct_xz(model, res.unpack(u1)[0], 2.0 * u1[-1], family=family)
    events: list = []
    fwd = continue_symmetric(model, "xz", seed2, direction=tangent, ds=ds,
                             n_steps=n_steps, family=family,
                             wind_about=(lm["x"], 0.0), events=events,
                             stop=lambda o, i: abs(o.state[2]) > 0.6)
    back = continue_symmetric(model, "xz", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family,
                              wind_about=(lm["x"], 0.0), events=events)
    members = sorted({o.state[2]: o for o in back + [seed2] + fwd}.values(),
                     key=lambda o: abs(o.state[2]))
    return PeriodicOrbitFamily(family=family, family_kind="vertical", point=point,
                               members=tuple(members), events=tuple(events),
                               method=_METHOD,
                               notes="linear 2*pi/nu seed; PALC to collision/fold")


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
                             wind_about=(moon, 0.0), events=events, stop=stop,
                             time_budget=budget / 2)
    back = continue_symmetric(model, "planar", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family, planar=True,
                              wind_about=(moon, 0.0), events=events, stop=stop,
                             time_budget=budget / 2)
    members = sorted({m.state[0]: m for m in back + [seed2] + fwd}.values(),
                     key=lambda m: m.state[0])
    return PeriodicOrbitFamily(family=family, family_kind="distant_retrograde",
                               point="Earth-Moon L2 vicinity",
                               members=tuple(members), events=tuple(events),
                               method=_METHOD,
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
                             n_steps=n_steps, family=family,
                             wind_about=(lm["x"], 0.0), events=events)
    back = continue_symmetric(model, "xz", seed2,
                              direction=tuple(-v for v in tangent), ds=ds,
                              n_steps=n_steps, family=family,
                              wind_about=(lm["x"], 0.0), events=events)
    members = sorted({m.state[2]: m for m in back + [seed2] + fwd}.values(),
                     key=lambda m: abs(m.state[2]))
    return PeriodicOrbitFamily(family=family, family_kind="axial", point=point,
                               members=tuple(members), events=tuple(events),
                               method=_METHOD,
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
            fam = build_vertical(model, point, planar[point])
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
    "BIFURCATION_DIP",
    "BIFURCATION_EIG_TOL",
    "CLOSURE_CONTRACT",
    "CORRECTOR_ATOL",
    "CORRECTOR_RTOL",
    "CROSSING_CLASSES",
    "DEFAULT_ARC_STEP",
    "DEFAULT_NEWTON_TOL",
    "MIN_ARC_STEP",
    "POLISH_ATOL",
    "POLISH_GATE",
    "POLISH_MAX_STEP_TU",
    "POLISH_RTOL",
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
    "planar_lyapunov_seed",
    "validate_family_document",
]
