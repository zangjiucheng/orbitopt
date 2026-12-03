"""Linear (Floquet / monodromy) stability analysis of CR3BP periodic orbits
and their invariant manifolds (E17-07).

Every stability number here comes from the state-transition matrix, i.e.
the flow linearised along an orbit: Floquet multipliers, Broucke indices
and finite-time Lyapunov exponents. Nothing in this module establishes
nonlinear (Lyapunov or KAM) stability; only the manifold legs are
nonlinear trajectories, integrated through the full equations from
linear eigenvector seeds.

The contract (``orbitopt.astro.multibody``) already carries the
:class:`~orbitopt.astro.multibody.StabilityCertificate` artifact and
:func:`~orbitopt.astro.multibody.classify_monodromy`; this module is the
numerics that produce them from a propagated monodromy matrix, plus the
analyses the epic's stability story needs:

* :func:`monodromy_analysis` -- Floquet multipliers of ``M = Phi(T, 0)``,
  Broucke stability indices ``(k1, k2)``, and the symplectic evidence
  (``det M = 1``, ``M^T S M = S``, reciprocal pairing
  ``lambda -> 1/lambda``, palindromic characteristic polynomial) reported
  as residuals, never asserted. The eigenvalues come through the Broucke
  factorisation ``det(M - lambda I) = (lambda-1)^2 (lambda^2 - k1 lambda
  + 1)(lambda^2 - k2 lambda + 1)``, exact for the period map of an
  autonomous Hamiltonian flow on an energy surface -- and the
  factorisation is itself tested against the characteristic coefficients
  computed independently from ``trace(M^k)``.
* :func:`bifurcation_scan` / :func:`refine_bifurcation` -- tangent,
  period-doubling (flip), pitchfork (vertical-critical, the planar ->
  spatial branching of the Deprit-Henrion criteria) and Neimark-Sacker
  detection along continued families, given the family samples. This
  module analyses families; it does not continue them (that is E17-06).
* :func:`invariant_manifolds` -- hyperbolic stable/unstable manifold
  legs with the parent Jacobi constant tracked as acceptance evidence,
  and :func:`cauchy_green` / :func:`ftle`, finite-time Lyapunov
  exponents of the linearised flow (the STM) along an arc (over one period the FTLE of the period map
  reproduces ``ln|lambda_max| / T`` -- checked, not assumed).

Pure Python like the rest of ``astro``: only ``math``/``cmath`` and the
integrator's own optional SciPy. Backward arcs for stable legs are
integrated by :func:`propagate_back`, which mirrors the E17-02 integrator
discipline (DOP853 at the integrator's tolerances, singularity guard
enforced and terminal) for time spans the contract's non-decreasing time
axis forbids.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    SingularityGuardTrip,
    equations_of_motion,
    jacobi_constant,
    stm_determinant,
    symplectic_defect,
)
from orbitopt.astro.multibody import (
    DEFAULT_STABILITY_TOL,
    Provenance,
    StabilityCertificate,
    classify_monodromy,
)

#: Bifurcation kinds :func:`classify_bifurcation` and
#: :func:`bifurcation_scan` report.
BIFURCATION_TYPES = ("pitchfork", "period_doubling", "tangent", "neimark_sacker")

#: Stability index labels along a planar family: the index of the
#: in-plane (horizontal) subspace and of the out-of-plane (vertical)
#: one.
INDEX_KINDS = ("horizontal", "vertical")


class StabilityError(ValueError):
    """A monodromy matrix, family sample or manifold configuration is
    malformed, or an analysis precondition (hyperbolicity, bracketing)
    is not met."""


def _mat(rows: Any, name: str) -> tuple:
    if isinstance(rows, (str, bytes)):
        raise StabilityError(f"{name}: expected a square matrix, got {rows!r}")
    try:
        m = tuple(tuple(float(v) for v in row) for row in rows)
    except TypeError as exc:
        raise StabilityError(f"{name}: expected a square matrix") from exc
    n = len(m)
    if n < 2 or any(len(r) != n for r in m):
        raise StabilityError(f"{name}: expected a square matrix, got {len(m)} rows")
    return m


def _matmul(a: tuple, b: tuple) -> tuple:
    n = len(a)
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n))
                 for i in range(n))


# ---------------------------------------------------------------------------
# characteristic coefficients and Broucke indices
# ---------------------------------------------------------------------------


def char_poly_coeffs(monodromy: Any) -> tuple:
    """Characteristic coefficients ``[1, c1, ..., cn]`` of a square
    matrix: ``det(lambda I - M) = lambda^n - c1 lambda^(n-1) + c2
    lambda^(n-2) - ... + (-1)^n cn``.

    Computed with Newton's identities from ``p_k = trace(M^k)``, so the
    coefficients are independent of any eigenvalue extraction -- that
    independence is what makes the palindromic and factorisation checks
    in :func:`monodromy_analysis` tests rather than tautologies.
    """
    m = _mat(monodromy, "monodromy")
    n = len(m)
    c = [1.0]
    power = tuple(tuple(1.0 if i == j else 0.0 for j in range(n))
                  for i in range(n))
    traces = []
    for _ in range(n):
        power = _matmul(power, m)
        traces.append(sum(power[i][i] for i in range(n)))
    e = [1.0]
    for k in range(1, n + 1):
        acc = 0.0
        for i in range(1, k + 1):
            acc += (-1.0) ** (i - 1) * e[k - i] * traces[i - 1]
        e.append(acc / k)
        c.append(e[k])
    return tuple(c)


def broucke_indices(monodromy: Any) -> tuple:
    """The two Broucke stability indices of a 6x6 CR3BP monodromy
    matrix, sorted ascending for real values.

    For a periodic orbit of an autonomous Hamiltonian system the period
    map is symplectic, unimodular and carries the identity pair, so the
    characteristic polynomial factors as ``(lambda-1)^2 (lambda^2 - k1
    lambda + 1)(lambda^2 - k2 lambda + 1)`` and Broucke (1969) showed
    the indices follow from the first three characteristic coefficients
    (see :func:`char_poly_coeffs`, computed here from ``trace(M^k)``):
    ``k1 + k2 = c1 - 2``, ``k1 k2 = c2 - 2 c1 + 1``. Complex-conjugate
    indices (negative discriminant) are the Neimark-Sacker regime of
    the 4D reduced map; they are returned as ``((re, im), (re, -im))``
    rather than hidden.
    """
    c = char_poly_coeffs(_mat(monodromy, "monodromy"))
    if len(c) != 7:
        raise StabilityError("broucke_indices: monodromy must be 6x6")
    s1 = c[1] - 2.0
    p = c[2] - 2.0 * c[1] + 1.0
    disc = s1 * s1 - 4.0 * p
    if disc >= 0.0:
        r = math.sqrt(disc)
        return (0.5 * (s1 - r), 0.5 * (s1 + r))
    re = 0.5 * s1
    im = 0.5 * math.sqrt(-disc)
    return ((re, im), (re, -im))


def planar_index(monodromy: Any) -> float:
    """Horizontal stability index of a PLANAR orbit's monodromy read
    directly off its 4x4 in-plane block: ``trace - 2`` (the identity
    pair belongs to that block). Exact for any orbit that is block
    triangular in the ``(x, y, vx, vy) / (z, vz)`` split -- which every
    x-axis-symmetric planar orbit is."""
    m = _mat(monodromy, "planar monodromy")
    return (m[0][0] + m[1][1] + m[3][3] + m[4][4]) - 2.0


def vertical_index(monodromy: Any) -> float:
    """Vertical stability index of a planar orbit's monodromy: the trace
    of its ``(z, vz)`` block ``M[2,2] + M[5,5]`` (block determinant 1,
    so the vertical multipliers are the roots of ``lambda^2 - k_v
    lambda + 1``). Same block-triangular validity as
    :func:`planar_index`."""
    m = _mat(monodromy, "vertical monodromy")
    return m[2][2] + m[5][5]


def _quad_roots(k: Any) -> tuple:
    """The two roots of ``lambda^2 - k lambda + 1`` for a real or
    complex index value, as ``((re1, im1), (re2, im2))`` in a stable
    order (positive imaginary first when the pair is complex). The
    dominant root is computed by the quadratic formula and the other
    taken as its reciprocal, so the product is 1 to one ulp even for
    index values far outside the unit-circle regime."""
    kc = complex(k[0], k[1]) if isinstance(k, tuple) else complex(float(k), 0.0)
    d = cmath.sqrt(kc * kc - 4.0)
    if abs(kc + d) < abs(kc - d):
        d = -d
    r1 = 0.5 * (kc + d)
    r2 = 1.0 / r1
    if r1.imag < r2.imag:
        r1, r2 = r2, r1
    return ((r1.real, r1.imag), (r2.real, r2.imag))


def floquet_multipliers(k_indices: Sequence) -> tuple:
    """The six Floquet multipliers ``[(re, im), ...]`` implied by the
    identity pair and two Broucke index values ``[k1, k2]`` (real, or a
    complex-conjugate pair given as ``((re, im), (re, -im))``).

    Each index contributes ``lambda^2 - k lambda + 1 = 0``: a conjugate
    pair on the unit circle for real ``|k| < 2``, a positive real pair
    for ``k > 2``, a negative real pair for ``k < -2``."""
    if len(k_indices) != 2:
        raise StabilityError("floquet_multipliers: expected (k1, k2)")
    out = [(1.0, 0.0), (1.0, 0.0)]
    for k in k_indices:
        r1, r2 = _quad_roots(k)
        out.append(r1)
        out.append(r2)
    return tuple(out)


# ---------------------------------------------------------------------------
# monodromy analysis
# ---------------------------------------------------------------------------


def _power_sum_residual(monodromy: Any, k_indices: Sequence) -> float:
    """Relative disagreement between the directly computed traces
    ``tr(M^i)``, ``i = 3..6``, and the values the Broucke factorisation
    ``char(lambda) = (lambda-1)^2 (lambda^2 - k1 lambda + 1)
    (lambda^2 - k2 lambda + 1)`` predicts for them.

    Newton's identities recover coefficients from traces in the
    ill-conditioned direction when ``|k1|`` is large, so the palindromic
    ``c_k = c_(6-k)`` symmetry read off the coefficients is round-off
    noise, not evidence. Predicting the traces forward from the solved
    indices is the well-conditioned form of the same test: it validates
    both the recovered indices and the reciprocal pairing against the
    matrix itself, with no cancellation."""
    m = _mat(monodromy, "monodromy")
    ks = []
    for k in k_indices:
        ks.append(complex(*k) if isinstance(k, (tuple, list)) else complex(k))
    powers = []
    cur = m
    for _ in range(6):
        powers.append(sum(cur[j][j] for j in range(6)))
        cur = _matmul(cur, m)
    worst = 0.0
    for i in range(3, 7):
        # s_j = lambda^j + lambda'^j for one quadratic factor, summed over
        # both factors, built by the stable two-term recurrence.
        total = 0.0 + 0.0j
        for kc in ks:
            a, b = 2.0 + 0.0j, kc
            for _ in range(i - 1):
                a, b = b, kc * b - a
            total += b
        pred = 2.0 + total.real
        err = abs(powers[i - 1] - pred)
        worst = max(worst, err / max(1.0, abs(powers[i - 1])))
    return worst


def monodromy_matrix(integrator: CR3BPIntegrator, model: CR3BPModel,
                     initial_state: Sequence[float],
                     period_tu: float) -> tuple:
    """``M = Phi(T, 0)`` over one full period of a periodic orbit, via
    the E17-02 42-state variational propagation. Returns ``(M, gap)``
    with the closure gap ``|s(T) - s(0)|`` -- a "periodic orbit" that
    does not close does not get a stability certificate."""
    traj = integrator.propagate_variational(model, initial_state, 0.0,
                                            float(period_tu))
    gap = math.sqrt(sum((traj.states[-1][i] - traj.states[0][i]) ** 2
                        for i in range(6)))
    return traj.stm(len(traj.times_tu) - 1), gap


@dataclass(frozen=True)
class FloquetAnalysis:
    """One periodic orbit's linear-stability evidence, everything derived
    from the stored monodromy matrix: multipliers, Broucke indices, the
    symplectic / unimodular / pairing residuals, the contract
    classification at the requested tolerance, and the growth rate per
    canonical time. ``broucke_k`` holds floats, or the ``(re, -im)``
    index pair in the Neimark-Sacker regime."""

    monodromy: tuple
    eigenvalues: tuple
    broucke_k: tuple
    det_m: float
    symplectic_defect: float
    power_sum_residual: float
    factorisation_residual: float
    pair_residual: float
    period_tu: float
    closure_gap: float
    classification: str
    lyapunov_exponent: float
    tolerance: float = DEFAULT_STABILITY_TOL
    family_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def max_multiplier(self) -> float:
        """``max |lambda|`` over the recovered Floquet multipliers."""
        return max(math.hypot(re, im) for (re, im) in self.eigenvalues)

    def stability_certificate(self, artifact_id: str, system_id: str,
                              mu: float,
                              target_artifact_id: str) -> StabilityCertificate:
        """Seal as the contract ``stability_certificate`` artifact: the
        multipliers as ``[re, im]`` pairs, the classification re-derived
        by the certificate itself, and the analysis residuals in the
        metadata."""
        meta = {
            "broucke_k1": self.broucke_k[0], "broucke_k2": self.broucke_k[1],
            "det_m": self.det_m, "symplectic_defect": self.symplectic_defect,
            "power_sum_residual": self.power_sum_residual,
            "factorisation_residual": self.factorisation_residual,
            "pair_residual": self.pair_residual,
            "closure_gap": self.closure_gap, "period_tu": self.period_tu,
            "family_id": self.family_id,
        }
        meta.update(self.metadata)
        return StabilityCertificate(
            artifact_id=artifact_id, system_id=system_id, mu=mu,
            target_kind="periodic_orbit", target_artifact_id=target_artifact_id,
            eigenvalues=[[re, im] for (re, im) in self.eigenvalues],
            classification=self.classification, method="floquet",
            tolerance=self.tolerance,
            provenance=Provenance("orbitopt.astro.stability"),
            metadata=meta)


def monodromy_analysis(model: CR3BPModel, initial_state: Sequence[float],
                       period_tu: float, integrator: CR3BPIntegrator,
                       tolerance: float = DEFAULT_STABILITY_TOL,
                       family_id: str = "",
                       metadata: Mapping[str, Any] | None = None
                       ) -> FloquetAnalysis:
    """Floquet multipliers, Broucke indices and stability evidence of one
    CR3BP periodic orbit given as a state on it plus its period.

    Residual diagnostics (all relative to the characteristic-polynomial
    scale where meaningful):

    * ``det_m`` -- must be 1 (Liouville);
    * ``symplectic_defect`` -- ``|| M^T S M - S ||_inf``;
    * ``power_sum_residual`` -- ``max |tr(M^i) - tr_pred(i)| /
      max(1, |tr(M^i)|)`` for ``i = 3..6``, validating the recovered
      Broucke indices (hence the reciprocal pairing) against the
      matrix's own power sums;
    * ``factorisation_residual`` -- agreement of the Broucke factorised
      ``c3 = 2(k1 + k2) + 2 k1 k2 + 4`` with the independent ``c3``
      (``k1 + k2`` and ``k1 k2`` are real for a complex-conjugate index
      pair too, so the residual is computed in both regimes);
    * ``pair_residual`` -- ``max |lambda_a lambda_b - 1|`` over the
      recovered reciprocal multiplier pairs (complex product).
    """
    state = tuple(float(v) for v in initial_state)
    if len(state) != 6:
        raise StabilityError("initial_state must be a canonical 6-state")
    period = float(period_tu)
    if not math.isfinite(period) or period <= 0.0:
        raise StabilityError(f"period_tu must be positive, got {period_tu!r}")
    m, gap = monodromy_matrix(integrator, model, state, period)
    c = char_poly_coeffs(m)
    scale = max(1.0, max(abs(v) for v in c))
    k_idx = broucke_indices(m)
    pal = _power_sum_residual(m, k_idx)
    eigs = floquet_multipliers(k_idx)
    ka, kb = (complex(*k) if isinstance(k, tuple) else complex(k) for k in k_idx)
    s1, p = (ka + kb).real, (ka * kb).real
    fact_res = abs((2.0 * s1 + 2.0 * p + 4.0) - c[3]) / scale
    pair_res = 0.0
    for t in (0, 1):
        a, b = eigs[2 + 2 * t], eigs[3 + 2 * t]
        prod_re = a[0] * b[0] - a[1] * b[1]
        prod_im = a[0] * b[1] + a[1] * b[0]
        pair_res = max(pair_res, math.hypot(prod_re - 1.0, prod_im))
    lyap = math.log(max(1.0, max(h for h in
                                 (math.hypot(re, im) for (re, im) in eigs)))) / period
    return FloquetAnalysis(
        monodromy=m, eigenvalues=eigs, broucke_k=k_idx,
        det_m=stm_determinant(m), symplectic_defect=symplectic_defect(m),
        power_sum_residual=pal, factorisation_residual=fact_res,
        pair_residual=pair_res, period_tu=period, closure_gap=gap,
        classification=classify_monodromy(eigs, tolerance),
        lyapunov_exponent=lyap, tolerance=tolerance, family_id=family_id,
        metadata=dict(metadata or {}))


# ---------------------------------------------------------------------------
# bifurcation detection along continued families
# ---------------------------------------------------------------------------


def classify_bifurcation(index_kind: str, k_before: float, k_after: float,
                         target: float = 2.0) -> str | None:
    """Bifurcation kind implied by a stability index moving through
    ``target`` between two family samples (the Deprit-Henrion /
    Breakwell-Brown criteria):

    * ``"pitchfork"`` -- a *vertical* index through ``+2``: the planar
      family is at a vertical critical orbit and a spatial (halo-type)
      family branches off it.
    * ``"tangent"`` -- a *horizontal* index through ``+2`` between the
      hyperbolic side (``k > 2``) and the elliptic side (``|k| < 2``):
      the real pair collides at ``+1``, leaves as a unit-circle pair,
      and the family folds in its continuation parameter.
    * ``"period_doubling"`` -- any index through ``-2`` (flip: the
      negative double multiplier spawns a period-2 family).

    ``None`` when no classified crossing lies between the samples.
    Neimark-Sacker needs the multipliers themselves and is detected by
    :func:`neimark_sacker_scan`.
    """
    if index_kind not in INDEX_KINDS:
        raise StabilityError(f"index_kind {index_kind!r} not in {INDEX_KINDS}")
    if target == 2.0:
        if (k_before - 2.0) * (k_after - 2.0) >= 0.0:
            return None
        if index_kind == "vertical":
            return "pitchfork"
        if abs(k_before) < 2.0 or abs(k_after) < 2.0:
            return "tangent"
        return None
    if target == -2.0:
        if (k_before + 2.0) * (k_after + 2.0) < 0.0:
            return "period_doubling"
        return None
    raise StabilityError(f"target {target!r} not in (2.0, -2.0)")


@dataclass(frozen=True)
class BifurcationEvent:
    """A detected bifurcation: kind, the family-parameter bracket it
    lies in, and the index values on either side."""

    kind: str
    param_before: float
    param_after: float
    k_before: float
    k_after: float
    index_kind: str


def bifurcation_scan(samples: Sequence[Sequence[float]],
                     index: str = "vertical") -> tuple:
    """Scan continued-family samples ``[(param, k_horizontal,
    k_vertical), ...]`` (one :func:`monodromy_analysis` per member) for
    classified crossings of ``+2`` and ``-2`` in the chosen ``index``,
    returning :class:`BifurcationEvent` records in sample order.
    Analysing families is this module's job; continuing them is
    E17-06's -- the samples are inputs, not produced here."""
    if index not in INDEX_KINDS:
        raise StabilityError(f"index {index!r} not in {INDEX_KINDS}")
    slot = 1 if index == "horizontal" else 2
    events = []
    prev = None
    for sample in samples:
        if len(sample) != 3:
            raise StabilityError("samples: (param, k_horizontal, k_vertical)")
        cur = (float(sample[0]), float(sample[1]), float(sample[2]))
        if prev is not None:
            for tgt in (2.0, -2.0):
                kind = classify_bifurcation(index, prev[slot], cur[slot], tgt)
                if kind is not None:
                    events.append(BifurcationEvent(
                        kind=kind, param_before=prev[0], param_after=cur[0],
                        k_before=prev[slot], k_after=cur[slot],
                        index_kind=index))
                    break
        prev = cur
    return tuple(events)


def refine_bifurcation(k_of_param: Callable[[float], float],
                       param_a: float, param_b: float,
                       target: float = 2.0, tol: float = 1.0e-9,
                       max_iter: int = 60) -> float:
    """Bisect a bracketing interval (e.g. from a
    :class:`BifurcationEvent`) until ``|k(param) - target| <= tol``.
    ``k_of_param`` must be the index the bracket was detected in; it
    must exist for every interior point (a corrector that recomputes the
    orbit at the trial parameter)."""
    fa, fb = k_of_param(param_a) - target, k_of_param(param_b) - target
    if fa == 0.0:
        return float(param_a)
    if fb == 0.0:
        return float(param_b)
    if fa * fb > 0.0:
        raise StabilityError("refine_bifurcation: bracket does not bracket "
                             f"target {target} (f(a)={fa:g}, f(b)={fb:g})")
    a, b = float(param_a), float(param_b)
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = k_of_param(mid) - target
        if abs(fm) <= tol or (b - a) < 1.0e-15 * max(1.0, abs(mid)):
            return mid
        if fa * fm < 0.0:
            b = mid
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)


def neimark_sacker_scan(samples: Sequence, tol: float = 1.0e-8) -> tuple:
    """Neimark-Sacker (torus) bifurcations along a family: samples
    ``[(param, eigenvalues), ...]``, ``eigenvalues`` being the Floquet
    multipliers ``[(re, im), ...]`` of :func:`monodromy_analysis`. A
    sign change of ``max|lambda| - 1`` over the *complex* non-identity
    multipliers between consecutive samples is a
    ``"neimark_sacker"`` :class:`BifurcationEvent`; identity or real
    pairs crossing the circle belong to the other three kinds."""
    events = []
    prev_m, prev_p = None, None
    for param, eigenvalues in samples:
        mods = [math.hypot(re, im) for (re, im) in eigenvalues
                if abs(im) > tol]
        m = max(mods) if mods else 1.0
        if prev_m is not None and (prev_m - 1.0) * (m - 1.0) < 0.0:
            events.append(BifurcationEvent(
                kind="neimark_sacker", param_before=prev_p,
                param_after=float(param), k_before=prev_m, k_after=m,
                index_kind="complex"))
        prev_m, prev_p = m, float(param)
    return tuple(events)


# ---------------------------------------------------------------------------
# invariant manifolds
# ---------------------------------------------------------------------------


def _nullspace(m: tuple) -> tuple:
    """Unit null vector of a rank ``(n-1)`` square matrix by Gauss-Jordan
    with partial pivoting; the single free column gives the null
    direction."""
    n = len(m)
    a = [list(row) for row in m]
    pivot_row = 0
    pivots = []
    for col in range(n):
        p = max(range(pivot_row, n), key=lambda r: abs(a[r][col]))
        if abs(a[p][col]) < 1.0e-12:
            continue
        a[pivot_row], a[p] = a[p], a[pivot_row]
        piv = a[pivot_row][col]
        a[pivot_row] = [v / piv for v in a[pivot_row]]
        for r in range(n):
            if r != pivot_row and a[r][col] != 0.0:
                f = a[r][col]
                a[r] = [a[r][j] - f * a[pivot_row][j] for j in range(n)]
        pivots.append((pivot_row, col))
        pivot_row += 1
        if pivot_row == n:
            break
    if len(pivots) != n - 1:
        raise StabilityError(f"null vector needs rank n-1, got rank {len(pivots)}")
    used = {c for _, c in pivots}
    free = next(c for c in range(n) if c not in used)
    v = [0.0] * n
    v[free] = 1.0
    for prow, pcol in pivots:
        v[pcol] = -a[prow][free]
    norm = math.sqrt(sum(vv * vv for vv in v))
    if norm < 1.0e-300:
        raise StabilityError("degenerate null vector")
    return tuple(vv / norm for vv in v)


def eigenvector(monodromy: Any, multiplier_re: float) -> tuple:
    """Unit eigenvector of a real monodromy matrix for a real SIMPLE
    multiplier: the null vector of ``M - lambda I`` (rank ``n-1``). The
    identity pair's multiplier ``+1`` is a double with a Jordan block
    and is not obtainable this way -- nor wanted: manifold directions
    are the off-circle multipliers."""
    m = _mat(monodromy, "monodromy")
    n = len(m)
    shifted = tuple(tuple(m[i][j] - (float(multiplier_re) if i == j else 0.0)
                          for j in range(n)) for i in range(n))
    return _nullspace(shifted)


def propagate_back(model: CR3BPModel, integrator: CR3BPIntegrator,
                   state: Sequence[float], duration_tu: float) -> tuple:
    """Integrate a backward arc ``[0, -duration_tu]`` of the CR3BP: the
    same field, tolerances (DOP853 at the integrator's ``rtol/atol``)
    and singularity guard as the E17-02 integrator enforces, walking
    time backwards -- which the integrator itself refuses because the
    contract time axis is non-decreasing. Returns
    ``(times_tu, states)`` on the solver's nodes with real (negative)
    times. Stable manifold legs are backward arcs."""
    from scipy.integrate import solve_ivp

    s0 = tuple(float(v) for v in state)
    if len(s0) != 6:
        raise StabilityError("state must be a canonical 6-state")
    dur = float(duration_tu)
    if not math.isfinite(dur) or dur <= 0.0:
        raise StabilityError(f"duration_tu must be positive, got {duration_tu!r}")
    guard = (model.singularity_guard_du
             if integrator.singularity_guard_du is None
             else integrator.singularity_guard_du)
    r0 = min(model.primary_distances(s0[:3]))
    if guard > 0.0 and r0 < guard:
        raise SingularityGuardTrip(
            f"backward arc starts {r0:.6g} DU from a primary, inside the "
            f"{guard:.6g} DU guard", time_tu=0.0, r_min_du=r0, guard_du=guard)
    mu = model.mu

    def rhs(_t, s):
        d = equations_of_motion(s, mu)
        return tuple(-v for v in d)

    def guard_event(_t, s):
        return min(model.primary_distances(s[:3])) - guard

    guard_event.terminal = True
    guard_event.direction = -1.0
    sol = solve_ivp(rhs, (0.0, dur), s0, method="DOP853",
                    rtol=integrator.rtol, atol=integrator.atol,
                    events=(guard_event,), dense_output=False)
    if not sol.success:
        raise StabilityError(f"backward arc failed: {sol.message}")
    if sol.t_events and sol.t_events[0].size:
        raise SingularityGuardTrip(
            f"backward arc tripped the {guard:.6g} DU guard",
            time_tu=-float(sol.t_events[0][0]), r_min_du=guard,
            guard_du=guard)
    times = tuple(-t for t in reversed(sol.t))
    states = tuple(tuple(sol.y[:, i]) for i in range(sol.y.shape[1] - 1, -1, -1))
    return times, states


@dataclass(frozen=True)
class InvariantManifold:
    """One globalization leg: the parent orbit's Jacobi constant (the
    quantity the leg must preserve), the integrated samples with real
    times (negative on stable legs), and the observed Jacobi evidence:
    ``max_jacobi_drift`` (``max |C(s(t)) - C(s(0))|`` -- pure
    integration error; this is the acceptance-bound one) and
    ``max_jacobi_deviation`` (``max |C(s(t)) - C_parent|`` -- fixed at
    seeding by the second-order displacement along the eigenvector)."""

    direction: str
    multiplier: float
    epsilon: float
    duration_tu: float
    parent_jacobi: float
    times_tu: tuple
    states: tuple
    max_jacobi_drift: float
    max_jacobi_deviation: float

    def to_document(self) -> dict:
        return {
            "kind": "invariant_manifold",
            "direction": self.direction,
            "multiplier": self.multiplier,
            "epsilon": self.epsilon,
            "duration_tu": self.duration_tu,
            "parent_jacobi": self.parent_jacobi,
            "max_jacobi_drift": self.max_jacobi_drift,
            "max_jacobi_deviation": self.max_jacobi_deviation,
            "times_tu": list(self.times_tu),
            "states": [list(s) for s in self.states],
        }


def invariant_manifolds(model: CR3BPModel, periodic_state: Sequence[float],
                        period_tu: float, integrator: CR3BPIntegrator,
                        epsilon: float = 1.0e-6,
                        duration_tu: float | None = None,
                        directions: Sequence[str] = ("unstable", "stable"),
                        ) -> tuple:
    """Hyperbolic invariant-manifold legs of a periodic orbit: displace
    the orbit point by ``epsilon`` along the eigenvector of the off-unit
    real multiplier (the dominant unstable / stable one) and integrate
    ``duration_tu`` (default one period) -- unstable legs forward,
    stable legs backward via :func:`propagate_back`. Returns one
    :class:`InvariantManifold` per requested direction.

    The parent orbit's monodromy comes from one variational propagation
    of its own period, so a non-closed "orbit" reports through the
    closure gap here too."""
    s0 = tuple(float(v) for v in periodic_state)
    if len(s0) != 6:
        raise StabilityError("periodic_state must be a canonical 6-state")
    eps = float(epsilon)
    if not (0.0 < eps < 1.0):
        raise StabilityError(f"epsilon must be in (0, 1), got {epsilon!r}")
    dur = float(period_tu) if duration_tu is None else float(duration_tu)
    if dur <= 0.0:
        raise StabilityError("duration_tu must be positive")
    for d in directions:
        if d not in ("unstable", "stable"):
            raise StabilityError(f"direction {d!r} not in (unstable, stable)")
    m, _gap = monodromy_matrix(integrator, model, s0, period_tu)
    k_idx = broucke_indices(m)
    multipliers = floquet_multipliers(k_idx)
    reals = [(re, 0.0) for (re, im) in multipliers if im == 0.0]
    parent_c = jacobi_constant(s0, model.mu)
    unstable = [r for r in reals if abs(r[0]) > 1.0 + 1.0e-8]
    stable = [r for r in reals if abs(r[0]) < 1.0 - 1.0e-8]
    plan = []
    if "unstable" in directions:
        if not unstable:
            raise StabilityError("orbit is not hyperbolic: no unstable multiplier")
        plan.append(("unstable", max(unstable, key=lambda r: abs(r[0]))[0]))
    if "stable" in directions:
        if not stable:
            raise StabilityError("orbit is not hyperbolic: no stable multiplier")
        plan.append(("stable", min(stable, key=lambda r: abs(r[0]))[0]))
    out = []
    for direction, lam in plan:
        vec = eigenvector(m, lam)
        seeded = tuple(s0[i] + eps * vec[i] for i in range(6))
        c_seed = jacobi_constant(seeded, model.mu)
        if direction == "unstable":
            traj = integrator.propagate(model, seeded, 0.0, dur)
            times, states = tuple(traj.times_tu), tuple(tuple(s)
                                                        for s in traj.states)
        else:
            times, states = propagate_back(model, integrator, seeded, dur)
        cs = [jacobi_constant(s, model.mu) for s in states]
        out.append(InvariantManifold(
            direction=direction, multiplier=lam, epsilon=eps,
            duration_tu=dur, parent_jacobi=parent_c,
            times_tu=times, states=states,
            max_jacobi_drift=max(abs(v - c_seed) for v in cs),
            max_jacobi_deviation=max(abs(v - parent_c) for v in cs)))
    return tuple(out)


# ---------------------------------------------------------------------------
# FTLE / Cauchy-Green sensitivity indicators
# ---------------------------------------------------------------------------


def cauchy_green(stm: Any) -> tuple:
    """The right Cauchy-Green strain tensor ``C = Phi^T Phi`` of a flow
    map Jacobian (the linearisation: the STM). The square root of its
    largest eigenvalue is the maximum stretch the arc applies to an
    infinitesimal separation."""
    m = _mat(stm, "stm")
    n = len(m)
    mt = tuple(tuple(m[j][i] for j in range(n)) for i in range(n))
    return _matmul(mt, m)


def _jacobi_eigs_symmetric(m: tuple, sweeps: int = 80) -> tuple:
    """Eigenvalues of a real symmetric matrix, ascending, by cyclic
    Jacobi rotations with the Numerical-Recipes symmetric update (a
    plain half-rotation corrupts the diagonal twice otherwise)."""
    n = len(m)
    a = [list(row) for row in m]
    for _ in range(sweeps):
        off = sum(a[i][j] * a[i][j] for i in range(n)
                  for j in range(i + 1, n))
        if off < 1.0e-30:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1.0e-30:
                    continue
                app, aqq = a[p][p], a[q][q]
                theta = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0, theta) / (abs(theta)
                                                 + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                a[p][p], a[q][q] = app - t * apq, aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = c * akp - s * akq
                    a[k][q] = a[q][k] = s * akp + c * akq
    return sorted(a[i][i] for i in range(n))


def ftle(stm: Any, delta_tu: float) -> tuple:
    """Finite-time Lyapunov triple ``(ftle, c_max, stretch)`` of an arc
    with flow-map Jacobian ``stm`` spanning ``delta_tu``:
    ``ftle = ln sqrt(c_max) / delta_tu`` from the Cauchy-Green tensor,
    ``c_max`` its largest eigenvalue and ``stretch = sqrt(c_max)``.

    Over a full period of a periodic orbit this equals
    ``ln|lambda_max(M)| / T`` -- but only because the dominant
    multiplier is real, simple and separated; the equality is a checked
    cross-identity in the acceptance evidence, not a definition."""
    c = cauchy_green(stm)
    dt = float(delta_tu)
    if not math.isfinite(dt) or dt <= 0.0:
        raise StabilityError(f"delta_tu must be positive, got {delta_tu!r}")
    c_max = _jacobi_eigs_symmetric(c)[-1]
    if c_max <= 1.0:
        return (0.0, c_max, math.sqrt(max(0.0, c_max)))
    return (0.5 * math.log(c_max) / dt, c_max, math.sqrt(c_max))
