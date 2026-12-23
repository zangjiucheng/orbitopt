"""E17-08: Poincaré return maps of the CR3BP flow.

A Poincaré section turns the continuous CR3BP flow into a discrete map:
every crossing of a chosen plane by the flow is one return, and the
crossing state is one point of the return map. This module computes those
returns event-driven -- the crossing is located by the integrator's root
finder on the dense-output interpolant, never by stepping until a sign
flips -- and seals the result as a strict-JSON dataset artifact for
workspace replay.

The physics conventions, and why each choice is what it is:

* PLANE SECTIONS. A :class:`SectionPlane` is an axis-aligned hyperplane
  ``axis = offset`` crossed in a fixed velocity direction (``direction``
  times the sign of the plane-normal velocity at the crossing). The
  direction is not cosmetic: a section without a direction rule counts a
  back-and-forth transit as two returns, and the map stops being a map of
  first returns. ``axis="y", offset=0, direction=+1`` is the task's
  ``y = 0, ydot > 0``; ``axis="x", offset=x0`` covers ``x = x0``.
* FIXED C. The section of a 3-DOF natural flow at fixed Jacobi constant
  is one dimension lower, and the planar ``z = 0, vz = 0`` slice of a
  ``y = 0`` section is two dimensions: the return point is ``(x, xdot)``
  and the initial condition is built from ``(x, xdot)`` by solving the
  plane-normal velocity out of ``C = 2*Omega - |v|^2``
  (:func:`fixed_c_state`). Every point of a fixed-C dataset therefore
  shares one C by construction, and the per-point Jacobi ledger records
  what the integration did to it afterwards.
* EVENT-DRIVEN PRECISION. Crossing states come from
  ``scipy.integrate.solve_ivp`` event location (Brent root-finding on the
  DOP853 dense output), so the plane residual of a reported state is
  root-finder-exact -- the acceptance bound is ``1e-12`` and the ledger
  reports the observed maximum, in the spirit of the contract's "evidence,
  not aspiration".
* ONE TANGENT VECTOR, RESCALED AT EVERY RETURN. Colouring the section by
  stability uses the finite-time Lyapunov growth of a single deviation
  vector under the RETURN MAP: the 12-state tangent system is integrated
  along the arc, its norm is recorded and renormalised at every return.
  The recorded per-return ``log10`` growth is the map's own local
  exponent, not the flow's -- which is exactly the stability quantity a
  section picture is drawn to show (KAM islands stay flat, the chaotic
  sea lights up). The seed direction is a deterministic function of the
  trajectory index (no RNG anywhere in this module): the leading tangent
  direction is independent of the seed, so a fixed deterministic seed is
  all the reproducibility the benchmark needs.
* FORWARD ONLY, LIKE THE CONTRACT. ``CR3BPIntegrator`` refuses backward
  propagation, and so does this module. The stable manifold of a
  SYMMETRIC periodic orbit (every CR3BP planar Lyapunov orbit is
  symmetric under ``R = (x, -y, z, -vx, vy, -vz)`` with ``t -> -t``) is
  the time-reversed mirror of its unstable manifold: if ``u(t)`` is an
  unstable leg, ``R u(-t)`` is a stable leg, which reaches the orbit as
  ``t -> +inf``. :func:`manifold_section_dataset` therefore integrates
  only forward arcs and maps each crossing ``(t, s)`` to ``(-t, R s)``;
  the stable legs' crossings carry negative epochs. Propagating the
  mirrored seed FORWARD instead covers only the last ``epsilon`` of the
  stable leg: it falls onto the orbit and leaves along the unstable
  direction.

Strict JSON: :meth:`PoincareSectionDataset.to_document` emits finite
numbers only, and the point payloads are base64 float64 arrays -- a
section point cloud is dense numeric data, base64 float64 round-trips
BIT-exactly (so the loader's recomputed Jacobi ledger is the generator's,
not an approximation) and costs ~60 bytes per return instead of ~200 of
text. The loader recomputes every derived quantity from the states; the
stored ledgers are checked against it and a mismatch is a refusal, not a
warning -- the same "derived quantities are recomputed, not carried"
rule the multibody contract enforces on trajectory artifacts.
"""
from __future__ import annotations

import base64
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from orbitopt.astro.cr3bp import (
    DEFAULT_RTOL,
    CR3BPIntegrator,
    CR3BPModel,
    eom_jacobian,
    equations_of_motion,
    jacobi_constant,
    pseudo_potential,
)
from orbitopt.astro.multibody import (
    IntegratorSpec,
    Provenance,
)

POINCARE_SCHEMA_FILE = "poincare-section-1.0.json"
POINCARE_SCHEMA_VERSION = "1.0"

#: every trajectory in a dataset terminates one of these ways.
TERMINATIONS = ("returns_complete", "max_time", "escape", "guard_trip")

#: the payload encodings one dataset document may carry per trajectory.
ENCODING_FLOAT64LE_B64 = "float64le_base64"

#: plane residual bound the acceptance criteria set, in DU.
PLANE_RESIDUAL_BOUND = 1.0e-12


class PoincareSectionError(ValueError):
    """Raised for any violation of this module's conventions."""


# ---------------------------------------------------------------------------
# the section plane
# ---------------------------------------------------------------------------

_AXIS_INDEX = {"x": 0, "y": 1, "z": 2}
_INDEX_AXIS = {0: "x", 1: "y", 2: "z"}


@dataclass(frozen=True)
class SectionPlane:
    """The hyperplane ``axis == offset_du`` of the synodic frame, crossed
    with ``direction * v_axis > 0``.

    ``offset_du`` is a canonical distance; the axis-aligned planes through
    the origin (``offset_du = 0``) are the primaries' orbital plane and
    the two symmetry planes of the problem, and any other offset is a
    transverse ``x = x0`` (or ``y = y0``) cut of the type the escape and
    capture literature sections on."""

    axis: str = "y"
    offset_du: float = 0.0
    direction: int = 1

    def __post_init__(self):
        if self.axis not in _AXIS_INDEX:
            raise PoincareSectionError(f"SectionPlane.axis {self.axis!r} not in "
                                       f"{tuple(_AXIS_INDEX)}")
        off = float(self.offset_du)
        if not math.isfinite(off):
            raise PoincareSectionError(f"SectionPlane.offset_du must be finite, got "
                                       f"{self.offset_du!r}")
        if self.direction not in (1, -1):
            raise PoincareSectionError("SectionPlane.direction must be +1 or -1, "
                                       f"got {self.direction!r}: a section needs a "
                                       "direction rule to be a first-return map")
        object.__setattr__(self, "offset_du", off)
        object.__setattr__(self, "direction", int(self.direction))

    @property
    def axis_index(self) -> int:
        return _AXIS_INDEX[self.axis]

    def residual(self, state: Sequence[float]) -> float:
        """``state[axis] - offset``: zero exactly on the section plane."""
        return float(state[self.axis_index]) - self.offset_du

    def rate(self, state: Sequence[float]) -> float:
        """The plane-normal velocity ``v_axis``: the sign of the crossing."""
        return float(state[3 + self.axis_index])

    def to_document(self) -> dict:
        """Strict-JSON fragment."""
        return {"axis": self.axis, "offset_du": self.offset_du,
                "direction": self.direction}

    @classmethod
    def from_document(cls, doc: Any, where: str) -> "SectionPlane":
        if not isinstance(doc, Mapping):
            raise PoincareSectionError(f"{where}: expected a mapping, got "
                                       f"{type(doc).__name__}")
        return cls(axis=doc.get("axis"), offset_du=doc.get("offset_du"),
                   direction=doc.get("direction"))


# ---------------------------------------------------------------------------
# one trajectory's return sequence
# ---------------------------------------------------------------------------


def _finite_tuple(values: Iterable[float], where: str) -> tuple:
    out = []
    for i, v in enumerate(values):
        f = float(v)
        if not math.isfinite(f):
            raise PoincareSectionError(f"{where}[{i}]: not finite ({v!r})")
        out.append(f)
    return tuple(out)


def _six(value: Any, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise PoincareSectionError(f"{where}: expected 6 numbers, got {value!r}")
    if len(value) != 6:
        raise PoincareSectionError(f"{where}: expected 6 numbers, got {len(value)}")
    return _finite_tuple(value, where)


@dataclass(frozen=True)
class SectionTrajectory:
    """The returns of one initial condition on one section plane, plus the
    bookkeeping that colours it: the per-return plane residual and Jacobi
    ledger (the conservation evidence), the per-return tangent growth
    (the stability colour), and the termination/escape record (the escape-
    time colour)."""

    trajectory_id: str
    group: str
    ic_state: tuple
    plane: SectionPlane
    times_tu: tuple
    states: tuple
    jacobi_c: tuple
    plane_residual: tuple
    deviation_log10: "tuple | None" = None
    branch: "str | None" = None
    terminate: str = "max_time"
    escape_time_tu: "float | None" = None

    def __post_init__(self):
        if not isinstance(self.trajectory_id, str) or not self.trajectory_id:
            raise PoincareSectionError("SectionTrajectory.trajectory_id must be a "
                                       "non-empty string")
        if not isinstance(self.group, str) or not self.group:
            raise PoincareSectionError("SectionTrajectory.group must be a non-empty "
                                       f"string, got {self.group!r}")
        if not isinstance(self.plane, SectionPlane):
            raise PoincareSectionError("SectionTrajectory.plane must be a SectionPlane")
        if self.branch is not None and not isinstance(self.branch, str):
            raise PoincareSectionError("SectionTrajectory.branch must be None or a str")
        if self.terminate not in TERMINATIONS:
            raise PoincareSectionError(f"SectionTrajectory.terminate {self.terminate!r} "
                                       f"not in {TERMINATIONS}")
        object.__setattr__(self, "ic_state", _six(self.ic_state, "ic_state"))
        times = _finite_tuple(self.times_tu, "times_tu")
        states = tuple(_six(s, f"states[{i}]") for i, s in enumerate(self.states))
        if len(times) != len(states):
            raise PoincareSectionError(f"SectionTrajectory: {len(times)} times vs "
                                       f"{len(states)} states")
        for i in range(1, len(times)):
            if times[i] < times[i - 1]:
                raise PoincareSectionError("SectionTrajectory: times_tu decreases at "
                                           f"index {i}")
        jacobi = _finite_tuple(self.jacobi_c, "jacobi_c")
        if len(jacobi) != len(times):
            raise PoincareSectionError(f"SectionTrajectory: {len(times)} times vs "
                                       f"{len(jacobi)} jacobi_c")
        residual = _finite_tuple(self.plane_residual, "plane_residual")
        if len(residual) != len(times):
            raise PoincareSectionError(f"SectionTrajectory: {len(times)} times vs "
                                       f"{len(residual)} plane_residual")
        if self.deviation_log10 is not None:
            dev = _finite_tuple(self.deviation_log10, "deviation_log10")
            if len(dev) != len(times):
                raise PoincareSectionError(f"SectionTrajectory: {len(times)} times vs "
                                          f"{len(dev)} deviation_log10")
            object.__setattr__(self, "deviation_log10", dev)
        if self.escape_time_tu is not None:
            esc = float(self.escape_time_tu)
            if not math.isfinite(esc):
                raise PoincareSectionError("escape_time_tu must be finite when set")
            object.__setattr__(self, "escape_time_tu", esc)
        object.__setattr__(self, "times_tu", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "jacobi_c", jacobi)
        object.__setattr__(self, "plane_residual", residual)

    @property
    def n_returns(self) -> int:
        return len(self.times_tu)

    @property
    def max_plane_residual(self) -> float:
        """``max |plane residual|`` over the returns -- the acceptance
        quantity, recomputed from the stored residuals (which the engine
        recomputed from the stored states)."""
        return max(abs(r) for r in self.plane_residual) if self.plane_residual else 0.0

    @property
    def max_jacobi_deviation(self) -> float:
        """``max_j |C_j - C_0|`` over the return ledger."""
        c0 = self.jacobi_c[0]
        return max(abs(c - c0) for c in self.jacobi_c) if self.jacobi_c else 0.0

    def section_point(self, index: int) -> tuple:
        """The return point drawn on the section chart: ``(c1, c1_dot)``,
        the in-plane position/velocity pair the plane's plot convention
        fixes (see :func:`plot_axes`)."""
        s = self.states[index]
        c1, _v1, _p2, _v2 = plot_axes(self.plane)
        return (s[_AXIS_INDEX[c1]], s[3 + _AXIS_INDEX[c1]])

    def section_points(self):
        """``section_point`` over every return, chart order."""
        return [self.section_point(k) for k in range(self.n_returns)]

    def to_document(self) -> dict:
        """Strict-JSON fragment: the numbers the charts read, with the
        point payload base64 float64."""
        payload: dict = {
            ENCODING_FLOAT64LE_B64: {
                "times_tu": _b64(self.times_tu),
                "states": _b64(v for s in self.states for v in s),
                "jacobi_c": _b64(self.jacobi_c),
                "plane_residual": _b64(self.plane_residual),
            }
        }
        if self.deviation_log10 is not None:
            payload[ENCODING_FLOAT64LE_B64]["deviation_log10"] = _b64(self.deviation_log10)
        doc = {
            "trajectory_id": self.trajectory_id,
            "group": self.group,
            "ic_state": list(self.ic_state),
            "terminate": self.terminate,
            "escape_time_tu": self.escape_time_tu,
            "n_returns": self.n_returns,
            "payload": payload,
        }
        if self.branch is not None:
            doc["branch"] = self.branch
        return doc


def _b64(values: Iterable[float]) -> str:
    vals = tuple(float(v) for v in values)
    return base64.b64encode(struct.pack(f"<{len(vals)}d", *vals)).decode("ascii")


def _un_b64(text: str, where: str) -> tuple:
    if not isinstance(text, str):
        raise PoincareSectionError(f"{where}: expected a base64 string, got "
                                   f"{type(text).__name__}")
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise PoincareSectionError(f"{where}: not valid base64 ({exc})") from None
    if len(raw) % 8:
        raise PoincareSectionError(f"{where}: base64 payload is not a whole number "
                                   "of float64 values")
    return _finite_tuple(struct.unpack(f"<{len(raw) // 8}d", raw), where)


# ---------------------------------------------------------------------------
# the section-return engine
# ---------------------------------------------------------------------------


def _tangent_rhs(t: float, y: list, mu: float) -> list:
    """12-state tangent-system right-hand side: the flow on the first 6
    components, ``J(s) @ dv`` on the deviation vector. Row-tuple Jacobian
    from :func:`~orbitopt.astro.cr3bp.eom_jacobian`, applied with a plain
    matvec so the module stays dependency-light outside scipy."""
    s = y[:6]
    f = equations_of_motion(s, mu)
    j = eom_jacobian(s, mu)
    dv = y[6:]
    return list(f) + [sum(row[k] * dv[k] for k in range(6)) for row in j]


def _deviation_seed(index: int) -> tuple:
    """Deterministic unit seed deviation vector for trajectory ``index``:
    rotations by the golden angle -- no RNG, bit-stable, and generic
    (no zero components) so it has leading-Lyapunov content whatever the
    orbit's unstable direction happens to be."""
    theta = (index * 2.399963229728653) % (2.0 * math.pi)
    v = [math.cos(theta), math.sin(theta), 0.1 * math.cos(2.0 * theta),
         math.sin(theta), math.cos(theta), 0.1 * math.sin(2.0 * theta)]
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def integrate_section_map(
    model: CR3BPModel,
    initial_state: Sequence[float],
    plane: SectionPlane | None = None,
    *,
    integrator: "CR3BPIntegrator | None" = None,
    max_returns: int = 200,
    max_time_tu: float = 60.0,
    t0_tu: float = 0.0,
    track_deviation: bool = True,
    deviation_index: int = 0,
    escape_radius_du: "float | None" = None,
    trajectory_id: str = "traj",
    group: str = "grid",
    branch: "str | None" = None,
) -> SectionTrajectory:
    """Propagate one initial condition and return its first ``max_returns``
    crossings of ``plane``, each located by the integrator's root finder
    (never by a detected-after-the-fact sign flip).

    ONE ``solve_ivp`` call per trajectory: the section event is
    NON-terminal (the guard and the optional escape radius
    ``|r| > escape_radius_du`` about the barycentre are terminal, and they
    outrank the section -- a crossing past a guard trip is not evidence).
    A non-terminal event is the only formulation whose restart semantics
    are right: a terminal one fires instantly on the zero of a restart
    epoch, double-counting every crossing, and a per-return restart would
    also cost O(n^2) re-integration of the shared tail. The tangent
    system rides the same payload, and the per-return Lyapunov growth is
    recovered from the ratio of consecutive tangent norms at successive
    crossings -- the tangent flow is LINEAR, so that ratio is exactly the
    growth a crossings-at-a-time renormalisation would have recorded,
    without the restart. A tracked deviation vector may overflow if the
    arc is long (growth ~ exp(2*tu) near the libration points), so
    ``track_deviation`` is bounded to arcs of 400 TU -- raise the cap
    only with a variational renormalisation scheme, which is E17-06/07
    machinery, not this module's job.

    Termination: ``returns_complete`` (the cap was reached), ``max_time``
    (the arc ran out before the cap), ``escape`` / ``guard_trip`` (the
    orbit left the scene or crashed; ``escape_time_tu`` records the epoch
    for the escape-time colouring). No exception is raised for a grid
    member that escapes -- that is a legitimate dataset point."""
    from scipy.integrate import solve_ivp  # optional dependency, lazily bound

    if not isinstance(model, CR3BPModel):
        raise PoincareSectionError("integrate_section_map propagates a CR3BPModel, got "
                                   f"{type(model).__name__}")
    plane = SectionPlane() if plane is None else plane
    if not isinstance(plane, SectionPlane):
        raise PoincareSectionError("plane must be a SectionPlane")
    integrator = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14) if integrator is None \
        else integrator
    if not isinstance(integrator, CR3BPIntegrator):
        raise PoincareSectionError("integrator must be a CR3BPIntegrator")
    max_returns = int(max_returns)
    if max_returns < 1:
        raise PoincareSectionError(f"max_returns must be >= 1, got {max_returns}")
    t_cap_total = float(max_time_tu)
    if not (math.isfinite(t_cap_total) and t_cap_total > 0.0):
        raise PoincareSectionError(f"max_time_tu must be finite and > 0, got "
                                   f"{max_time_tu!r}")
    t_now = float(t0_tu)
    t_end = t_now + t_cap_total
    if not (math.isfinite(t_now) and math.isfinite(t_end)):
        raise PoincareSectionError("t0_tu/max_time_tu overflow the finite time axis")
    escape_r = None
    if escape_radius_du is not None:
        escape_r = float(escape_radius_du)
        if not (math.isfinite(escape_r) and escape_r > 0.0):
            raise PoincareSectionError(f"escape_radius_du must be finite and > 0, got "
                                       f"{escape_radius_du!r}")
    track = bool(track_deviation)
    if track and t_cap_total > 400.0:
        raise PoincareSectionError("track_deviation arcs are capped at 400 TU: the "
                                   "unrenormalised tangent norm can overflow beyond it")

    s0 = _six(list(initial_state), "initial_state")
    guard = integrator.singularity_guard_du
    guard = model.singularity_guard_du if guard is None else guard
    r_min = min(math.hypot(math.hypot(s0[0] + model.mu, s0[1]), s0[2]),
                math.hypot(math.hypot(s0[0] - 1.0 + model.mu, s0[1]), s0[2]))
    if guard > 0.0 and r_min < guard:
        raise PoincareSectionError(f"initial state is {r_min:.6g} DU from a primary, "
                                   f"inside the {guard:.6g} DU guard")

    y0 = list(s0) + (list(_deviation_seed(int(deviation_index))) if track else [])

    def rhs(t, s):
        return _tangent_rhs(t, s, model.mu) if track \
            else equations_of_motion(s[:6], model.mu)

    def guard_event(t, s):
        r1 = math.hypot(math.hypot(s[0] + model.mu, s[1]), s[2])
        r2 = math.hypot(math.hypot(s[0] - 1.0 + model.mu, s[1]), s[2])
        return (r1 if r1 < r2 else r2) - guard

    def escape_event(t, s):
        return math.hypot(math.hypot(s[0], s[1]), s[2]) - escape_r

    def plane_event(t, s):
        return s[plane.axis_index] - plane.offset_du

    guard_event.terminal = True
    guard_event.direction = -1.0
    escape_event.terminal = True
    escape_event.direction = 1.0
    plane_event.terminal = False
    plane_event.direction = float(plane.direction)
    # slot order IS priority: guard, escape, section (a guard trip outranks
    # a crossing on the same arc, as everywhere in E17)
    funs, names = [], []
    if guard > 0.0:
        funs.append(guard_event)
        names.append("guard_trip")
    if escape_r is not None:
        funs.append(escape_event)
        names.append("escape")
    funs.append(plane_event)
    names.append("plane")

    kwargs = {"method": integrator.method, "rtol": integrator.rtol,
              "atol": integrator.atol, "events": funs, "dense_output": False}
    if integrator.max_step_tu > 0.0:
        kwargs["max_step"] = integrator.max_step_tu
    sol = solve_ivp(rhs, (t_now, t_end), y0, **kwargs)
    if sol.status not in (0, 1):
        raise PoincareSectionError(f"{integrator.method} could not integrate "
                                   f"[{t_now:.9g}, {t_end:.9g}] TU: {sol.message}")

    plane_slot = len(funs) - 1
    terminate = "max_time"
    escape_time = None
    if sol.status == 1:
        # only TERMINAL slots can end the arc: the section event fires
        # non-terminal, and its root at the start epoch is a legitimate
        # return point, not a termination
        hits = [(float(sol.t_events[i][0]), i) for i in range(len(funs))
                if funs[i].terminal and len(sol.t_events[i])]
        if hits:
            t_hit, slot = min(hits)
            if names[slot] == "guard_trip":
                terminate = "guard_trip"
            else:
                terminate = "escape"
                escape_time = t_hit

    times = tuple(float(v) for v in sol.t_events[plane_slot][:max_returns])
    crossing = sol.y_events[plane_slot][:max_returns]
    if len(sol.t_events[plane_slot]) >= max_returns:
        terminate = "returns_complete"
    states = tuple(tuple(float(v) for v in s[:6]) for s in crossing)
    residuals = tuple(plane.residual(s) for s in states)
    jacobi = tuple(jacobi_constant(s, model.mu) for s in states)
    deviations = None
    if track:
        norms = [math.log10(math.sqrt(sum(float(c) * float(c) for c in s[6:12])))
                 for s in crossing]
        for k, nk in enumerate(norms):
            if not math.isfinite(nk):
                raise PoincareSectionError("tangent norm overflowed the finite range; "
                                          "shorten the arc or seed smaller")
        deviations = tuple(nk - (norms[k - 1] if k else 0.0)
                           for k, nk in enumerate(norms))

    return SectionTrajectory(
        trajectory_id=trajectory_id, group=group, ic_state=s0, plane=plane,
        times_tu=times, states=states, jacobi_c=jacobi,
        plane_residual=residuals, deviation_log10=deviations,
        branch=branch, terminate=terminate, escape_time_tu=escape_time)


def plot_axes(plane: SectionPlane) -> tuple:
    """The section chart's conventions for ``plane``:
    ``(coord1, coord1_velocity, fixed_position2, fixed_velocity2)``.

    The 2D picture of a fixed-C plane section is the in-plane position
    and its own velocity -- the task's ``(x, xdot)`` on the ``y = 0``
    plane -- with the remaining in-plane pair frozen at zero: that slice
    is the classical one (Hénon's sections, the Mars/L1 studies) because
    it contains every planar orbit and still shows the full 3D dynamics
    folded onto it. On the ``y = 0`` plane the pair is ``(x, vx)``; on
    ``x = x0`` it is ``(y, vy)``; on ``z = 0`` it is ``(x, vx)``."""
    if plane.axis == "y":
        return ("x", "vx", "z", "vz")
    if plane.axis == "x":
        return ("y", "vy", "z", "vz")
    return ("x", "vx", "y", "vy")


def fixed_c_state(model: CR3BPModel, plane: SectionPlane, jacobi_c: float,
                  coord1: float, coord1_dot: float, *,
                  position2: float = 0.0,
                  velocity2: float = 0.0) -> "tuple | None":
    """The canonical state on ``plane`` whose return point is
    ``(coord1, coord1_dot)`` at Jacobi constant ``jacobi_c``, or ``None``
    when that point is evanescent (inside a forbidden region at this C --
    the radicand below is negative, no real plane-normal velocity exists).

    ``C = 2*Omega - |v|^2`` is solved for the plane-normal velocity with
    the sign of ``plane.direction``: at an incoming-side seed one wants
    the crossing convention, and the section direction rule selects the
    root uniquely. ``position2``/``velocity2`` freeze the other in-plane
    pair (both ``0.0`` gives the classical planar slice)."""
    c1, v1, p2, v2 = plot_axes(plane)
    pos = {"x": 0.0, "y": 0.0, "z": 0.0}
    vel = {"x": 0.0, "y": 0.0, "z": 0.0}
    pos[c1] = float(coord1)
    vel[c1] = float(coord1_dot)
    pos[p2] = float(position2)
    vel[v2] = float(velocity2)
    pos[plane.axis] = plane.offset_du
    omega = pseudo_potential(pos["x"], pos["y"], pos["z"], model.mu)
    v2sq = (vel["x"] * vel["x"] + vel["y"] * vel["y"] + vel["z"] * vel["z"])
    radicand = 2.0 * omega - float(jacobi_c) - v2sq
    if radicand < 0.0:
        return None
    vn = math.sqrt(radicand) if plane.direction > 0 else -math.sqrt(radicand)
    vel[plane.axis] = vn
    s = (pos["x"], pos["y"], pos["z"], vel["x"], vel["y"], vel["z"])
    guard = model.singularity_guard_du
    if guard > 0.0 and min(math.hypot(math.hypot(s[0] + model.mu, s[1]), s[2]),
                           math.hypot(math.hypot(s[0] - 1.0 + model.mu, s[1]), s[2])) \
            < guard:
        return None
    return s


def planar_grid(model: CR3BPModel, jacobi_c: float, plane: SectionPlane,
                coord1_values: Sequence[float], coord2_values: Sequence[float],
                *, position2: float = 0.0,
                velocity2: float = 0.0) -> list:
    """The structured initial-condition grid for a fixed-C section:
    ``len(coord1) x len(coord2)`` states, one per grid cell, every one at
    exactly ``jacobi_c`` (constructed, not filtered), evanescent cells
    dropped -- the returned list is what a section dataset is built from."""
    ics = []
    for c1 in coord1_values:
        for c2 in coord2_values:
            s = fixed_c_state(model, plane, jacobi_c, c1, c2,
                              position2=position2, velocity2=velocity2)
            if s is not None:
                ics.append(s)
    return ics


# ---------------------------------------------------------------------------
# invariant-manifold sections (the homoclinic tangle layer)
# ---------------------------------------------------------------------------


def symmetric_mirror(state: Sequence[float]) -> tuple:
    """The time-reversal symmetry ``R`` of the CR3BP flow: if ``u(t)`` is a
    solution, so is ``R u(-t)`` with ``R = (x, -y, z, -vx, vy, -vz)``.
    Mirroring alone does not reverse time: propagating ``R u(t0)`` forward
    draws ``R u(t0 - t)``, i.e. walks ``u`` BACKWARD from ``t0``."""
    s = _six(list(state), "symmetric_mirror state")
    return (s[0], -s[1], s[2], -s[3], s[4], -s[5])


def _mirror_plane(plane: SectionPlane) -> SectionPlane:
    """The plane whose crossings by ``u`` are the crossings of ``plane`` by
    ``s(t) = R u(-t)``. Along ``s`` the normal rates are
    ``d/dt s_y = +u_vy`` but ``d/dt s_x = -u_vx`` (and likewise ``z``): a
    ``y = c`` plane comes from ``y = -c`` with its direction kept, an
    ``x``/``z`` plane from itself with its direction flipped."""
    if plane.axis == "y":
        return SectionPlane("y", -plane.offset_du, plane.direction)
    return SectionPlane(plane.axis, plane.offset_du, -plane.direction)


def _time_reversed_mirror(mu: float, leg: SectionTrajectory, plane: SectionPlane,
                          branch: str, trajectory_id: str) -> SectionTrajectory:
    """``R u(-t)`` of a forward leg ``u`` integrated on ``_mirror_plane(plane)``:
    each crossing ``(t, s)`` becomes ``(-t, R s)`` on ``plane``, reordered so
    epochs ascend. The escape epoch negates with them: the reversed leg
    enters the escape sphere at ``-t_escape``."""
    states = tuple(symmetric_mirror(s) for s in reversed(leg.states))
    return SectionTrajectory(
        trajectory_id=trajectory_id, group=leg.group,
        ic_state=symmetric_mirror(leg.ic_state), plane=plane,
        times_tu=tuple(0.0 - t for t in reversed(leg.times_tu)), states=states,
        jacobi_c=tuple(jacobi_constant(s, mu) for s in states),
        plane_residual=tuple(plane.residual(s) for s in states),
        branch=branch, terminate=leg.terminate,
        escape_time_tu=None if leg.escape_time_tu is None
        else 0.0 - leg.escape_time_tu)


def monodromy(model: CR3BPModel, orbit_state: Sequence[float], period_tu: float, *,
              integrator: "CR3BPIntegrator | None" = None) -> tuple:
    """The monodromy matrix ``Phi(T, 0)`` of a periodic orbit, from the
    sanctioned variational machinery: one
    :meth:`~orbitopt.astro.cr3bp.CR3BPIntegrator.propagate_variational`
    over exactly one period with two nodes (start and end), returning the
    6x6 STM as a nested row tuple. Two nodes keep the dense-output
    interpolation out of the evidence (the E17-02 calibration: the
    interpolant degrades the STM ~30x versus accepted steps)."""
    integrator = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14, nodes=2) \
        if integrator is None else integrator
    if integrator.nodes not in (0, 2):
        raise PoincareSectionError("monodromy uses nodes=2 (endpoints only); "
                                   f"got nodes={integrator.nodes}")
    traj = integrator.propagate_variational(model, orbit_state, 0.0, float(period_tu))
    return traj.stm(len(traj.times_tu) - 1)


def monodromy_unstable_directions(monodromy_matrix: Sequence[Sequence[float]]) -> list:
    """The real expanding eigendirections of a monodromy matrix, ordered by
    log-stretch (most unstable first), as ``(eigenvalue, unit_direction6)``
    pairs. A planar Lyapunov orbit of the collinear families has a real
    unstable pair (hyperbolic); complex multipliers (the vertical mode at
    low amplitude) are skipped: they carry no manifold.

    A periodic orbit of the autonomous CR3BP always has the multiplier 1
    twice, in a Jordan block (the flow direction and the energy family). A
    perturbation ``d`` of the matrix splits that pair by ``~sqrt(d)``, so
    round-off alone moves it 1e-9..1e-8 off 1, onto the real axis or off it
    depending on the BLAS build. The two eigenvalues nearest 1 are therefore
    left out before the test for expansion. Pure linear algebra on the
    matrix -- numpy is imported lazily here and nowhere else."""
    import numpy as np

    m = np.asarray(tuple(tuple(float(v) for v in row) for row in monodromy_matrix),
                   dtype=float)
    if m.shape != (6, 6):
        raise PoincareSectionError(f"monodromy must be 6x6, got {m.shape}")
    eigvals, eigvecs = np.linalg.eig(m)
    out = []
    for k in np.argsort(np.abs(eigvals - 1.0))[2:]:
        lam = complex(eigvals[k])
        if abs(lam.imag) > 1.0e-8 * max(1.0, abs(lam)):
            continue
        lam_r = float(lam.real)
        if abs(lam_r) <= 1.0 + 1.0e-9:
            continue
        vec = np.real(eigvecs[:, k]).astype(float)
        n = float(np.linalg.norm(vec))
        if n <= 0.0:
            continue
        out.append((lam_r, tuple(float(v) / n for v in vec)))
    out.sort(key=lambda kv: math.log(abs(kv[0])), reverse=True)
    return out


def manifold_section_dataset(model: CR3BPModel, orbit_state: Sequence[float],
                             period_tu: float, *,
                             plane: SectionPlane | None = None,
                             epsilon: float = 1.0e-6, max_time_tu: float = 60.0,
                             escape_radius_du: "float | None" = None,
                             integrator: "CR3BPIntegrator | None" = None,
                             id_prefix: str = "manifold") -> list:
    """Section crossings of the four local manifold legs of a symmetric
    periodic orbit: unstable +/- (a perturbation ``ic +/- eps * xi_u``
    propagated forward over ``[0, max_time_tu]``) and stable +/- (the
    time-reversed mirror ``R u(-t)`` of those legs, so their crossings
    carry epochs in ``[-max_time_tu, 0]`` and the leg reaches the orbit as
    ``t -> 0``). Returns :class:`SectionTrajectory` objects with
    ``group="manifold"`` and ``branch`` in ``{unstable_plus,
    unstable_minus, stable_plus, stable_minus}``.

    ``orbit_state`` must be a fixed point of :func:`symmetric_mirror`
    (``y = vx = vz = 0``, the perpendicular crossing every symmetric
    Lyapunov/halo orbit has): then ``R`` maps the orbit onto itself and
    its unstable manifold onto its stable one, so the stable legs are
    exact images of forward arcs and no step runs backward.

    The legs are seeded on the most unstable real eigendirection of the
    monodromy (the planar branch): with the two signs this is where the
    homoclinic tangle of the section picture comes from, and the mirrored
    pair draws its stable dual. ``epsilon`` is a canonical distance and
    must stay in the linear regime of the seeding (1e-6 DU is ~1 m at
    Earth-Moon; the local exponential rate governs how fast the leg
    leaves the linearisation)."""
    plane = SectionPlane() if plane is None else plane
    eps = float(epsilon)
    if not (math.isfinite(eps) and 0.0 < eps < 1.0e-2):
        raise PoincareSectionError(f"epsilon must be in (0, 1e-2) DU, got {epsilon!r}")
    ic = _six(list(orbit_state), "orbit_state")
    if max(abs(a - b) for a, b in zip(symmetric_mirror(ic), ic)) > 1.0e-9:
        raise PoincareSectionError("orbit_state must be a perpendicular crossing "
                                   "(y = vx = vz = 0): the stable legs are the "
                                   "time-reversed mirror of the unstable ones")
    directions = monodromy_unstable_directions(
        monodromy(model, ic, period_tu, integrator=integrator))
    if not directions:
        raise PoincareSectionError("the orbit has no real unstable direction; "
                                   "a manifold section needs a hyperbolic orbit")
    _lam, xi = directions[0]

    def forward(seed, on_plane, name):
        return integrate_section_map(
            model, seed, on_plane, integrator=integrator,
            max_returns=100000, max_time_tu=max_time_tu,
            track_deviation=False, escape_radius_du=escape_radius_du,
            trajectory_id=f"{id_prefix}_{name}", group="manifold", branch=name)

    unstable, stable = [], []
    for sign, suffix in ((+1.0, "plus"), (-1.0, "minus")):
        seed = tuple(ic[i] + sign * eps * xi[i] for i in range(6))
        unstable.append(forward(seed, plane, f"unstable_{suffix}"))
        name = f"stable_{suffix}"
        stable.append(_time_reversed_mirror(
            model.mu, forward(seed, _mirror_plane(plane), name), plane, name,
            f"{id_prefix}_{name}"))
    return unstable + stable


# ---------------------------------------------------------------------------
# the dataset: strict-JSON artifact for workspace replay
# ---------------------------------------------------------------------------


def _version_gate(doc: Any, where: str) -> Mapping:
    if not isinstance(doc, Mapping):
        raise PoincareSectionError(f"{where}: expected an object, got "
                                   f"{type(doc).__name__}")
    if doc.get("schema_version") != POINCARE_SCHEMA_VERSION:
        raise PoincareSectionError(f"{where}: schema_version "
                                   f"{doc.get('schema_version')!r} is not "
                                   f"{POINCARE_SCHEMA_VERSION!r}")
    if doc.get("artifact_kind") != "poincare_section_dataset":
        raise PoincareSectionError(f"{where}: artifact_kind "
                                   f"{doc.get('artifact_kind')!r}")
    return doc


def _validate_against_schema(doc: Mapping) -> None:
    import jsonschema

    from importlib import resources
    try:
        text = (resources.files("orbitopt").joinpath("schemas", POINCARE_SCHEMA_FILE)
                .read_text(encoding="utf-8"))
    except OSError as exc:
        raise PoincareSectionError(f"schema file {POINCARE_SCHEMA_FILE} is missing "
                                   f"from the package: {exc}") from None
    schema = json.loads(text)
    try:
        jsonschema.validate(instance=dict(doc), schema=schema)
    except jsonschema.ValidationError as exc:
        raise PoincareSectionError(f"poincare dataset fails {POINCARE_SCHEMA_FILE}: "
                                   f"{exc.message} at {'/'.join(map(str, exc.path))}") \
            from None


@dataclass(frozen=True)
class PoincareSectionDataset:
    """One fixed-C section dataset: the trajectories, the plane, the
    integrator that produced them, and the observed quality ledger. Every
    quality number is RECOMPUTED at construction from the stored states --
    the plane residuals against the plane, the Jacobi ledger against
    :func:`~orbitopt.astro.cr3bp.jacobi_constant` at the dataset's mu --
    so "all plotted points preserve C" is a fact about the artifact that
    any loader can re-check, not a claim carried from the generator."""

    system_id: str
    mu: float
    plane: SectionPlane
    jacobi_c: float
    integrator: IntegratorSpec
    trajectories: tuple
    provenance: Provenance = Provenance("orbitopt.astro.poincare")
    escape_radius_du: "float | None" = None
    max_time_tu: float = 0.0
    max_returns: int = 0
    track_deviation: bool = True

    def __post_init__(self):
        if not isinstance(self.system_id, str) or not self.system_id:
            raise PoincareSectionError("PoincareSectionDataset.system_id must be a "
                                       "non-empty string")
        mu = float(self.mu)
        if not (math.isfinite(mu) and 0.0 < mu < 0.5):
            raise PoincareSectionError(f"mu must be in (0, 0.5), got {self.mu!r}")
        if not isinstance(self.plane, SectionPlane):
            raise PoincareSectionError("plane must be a SectionPlane")
        c = float(self.jacobi_c)
        if not math.isfinite(c):
            raise PoincareSectionError(f"jacobi_c must be finite, got {self.jacobi_c!r}")
        if not isinstance(self.integrator, IntegratorSpec):
            raise PoincareSectionError("integrator must be a contract IntegratorSpec")
        trajs = tuple(self.trajectories)
        if not trajs:
            raise PoincareSectionError("a Poincare dataset needs at least one "
                                       "trajectory")
        for i, t in enumerate(trajs):
            if not isinstance(t, SectionTrajectory):
                raise PoincareSectionError(f"trajectories[{i}] is not a "
                                          "SectionTrajectory")
            if t.plane != self.plane:
                raise PoincareSectionError(f"trajectories[{i}].plane disagrees with "
                                          "the dataset plane")
            if t.n_returns == 0:
                raise PoincareSectionError(f"trajectories[{i}]: no returns -- drop it "
                                          "or raise its arc; an empty orbit in a "
                                          "section dataset is a silent hole")
            for j, cj in enumerate(t.jacobi_c):
                recomputed = jacobi_constant(t.states[j], mu)
                if abs(cj - recomputed) > max(1.0e-12, 1.0e-9 * abs(recomputed)):
                    raise PoincareSectionError(
                        f"trajectories[{i}].jacobi_c[{j}]: stored {cj!r} disagrees "
                        f"with the recomputed {recomputed!r} -- derived quantities "
                        "are recomputed, not carried")
            for j, s in enumerate(t.states):
                res = self.plane.residual(s)
                if abs(t.plane_residual[j] - res) > 1.0e-15 * max(1.0, abs(res)):
                    raise PoincareSectionError(
                        f"trajectories[{i}].plane_residual[{j}]: stored "
                        f"{t.plane_residual[j]!r} disagrees with the plane's own "
                        f"residual {res!r}")
        ids = [t.trajectory_id for t in trajs]
        if len(set(ids)) != len(ids):
            raise PoincareSectionError("duplicate trajectory_id in dataset")
        if self.escape_radius_du is not None:
            esc = float(self.escape_radius_du)
            if not (math.isfinite(esc) and esc > 0.0):
                raise PoincareSectionError("escape_radius_du must be finite and > 0")
            object.__setattr__(self, "escape_radius_du", esc)
        if not isinstance(self.provenance, Provenance):
            raise PoincareSectionError("provenance must be a contract Provenance")
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "jacobi_c", c)
        object.__setattr__(self, "trajectories", trajs)

    # -- observed ledgers (recomputed from the states; the acceptance facts) --

    @property
    def n_points(self) -> int:
        return sum(t.n_returns for t in self.trajectories)

    @property
    def max_plane_residual(self) -> float:
        """The plane condition, worst observed over every point."""
        return max(t.max_plane_residual for t in self.trajectories)

    @property
    def max_jacobi_deviation(self) -> float:
        """``max`` over every point of ``|C_point - C_dataset|``: the
        fixed-C preservation acceptance quantity."""
        return max(max(abs(c - self.jacobi_c) for c in t.jacobi_c)
                   for t in self.trajectories)

    def to_document(self) -> dict:
        """Strict-JSON document (``json.dumps(..., allow_nan=False)`` can
        never fail it)."""
        return {
            "schema_version": POINCARE_SCHEMA_VERSION,
            "artifact_kind": "poincare_section_dataset",
            "system_id": self.system_id,
            "mu": self.mu,
            "plane": self.plane.to_document(),
            "jacobi_c": self.jacobi_c,
            "integrator": self.integrator.to_document(),
            "escape_radius_du": self.escape_radius_du,
            "max_time_tu": self.max_time_tu,
            "max_returns": self.max_returns,
            "track_deviation": bool(self.track_deviation),
            "observed": {
                "n_trajectories": len(self.trajectories),
                "n_points": self.n_points,
                "max_plane_residual": self.max_plane_residual,
                "max_jacobi_deviation": self.max_jacobi_deviation,
            },
            "provenance": self.provenance.to_document(),
            "trajectories": [t.to_document() for t in self.trajectories],
        }

    def to_json_text(self) -> str:
        """Strict JSON: ``allow_nan=False`` (a NaN would be a
        ``ValueError``, not a silent ``NaN`` token)."""
        return json.dumps(self.to_document(), allow_nan=False,
                          separators=(",", ":"))

    def write_json(self, path) -> None:
        """Seal :meth:`to_json_text` to ``path``."""
        Path(path).write_text(self.to_json_text(), encoding="utf-8")


def poincare_from_document(doc: Any, *, system: Any = None) -> PoincareSectionDataset:
    """Parse/validate a dataset document: schema-checked, base64 payloads
    decoded BIT-exactly to float64, and every stored ledger recomputed
    (construction re-checks Jacobi and residuals; here the observed
    summary is re-checked against the reconstructed dataset). With
    ``system`` (a contract ``MultiBodySystem``) the claim tightens: the
    document must name that system and its mu."""
    gated = _version_gate(doc, "poincare dataset")
    _validate_against_schema(gated)
    if system is not None:
        if gated["system_id"] != system.system_id:
            raise PoincareSectionError(f"dataset declares system_id "
                                       f"{gated['system_id']!r}, not {system.system_id!r}")
        mu_sys = float(system.mu)
        if abs(gated["mu"] - mu_sys) > 1.0e-12:
            raise PoincareSectionError("declared mu disagrees with the system's")
    plane = SectionPlane.from_document(gated["plane"], "dataset.plane")
    integ_doc = gated["integrator"]
    integrator = IntegratorSpec(method=integ_doc["method"],
                                tolerance_rel=float(integ_doc.get("tolerance_rel", 0.0)),
                                tolerance_abs=float(integ_doc.get("tolerance_abs", 0.0)))
    trajs = []
    for k, td in enumerate(gated["trajectories"]):
        payload = td["payload"][ENCODING_FLOAT64LE_B64]
        times = _un_b64(payload["times_tu"], f"trajectories[{k}].times_tu")
        flat = _un_b64(payload["states"], f"trajectories[{k}].states")
        if len(flat) != 6 * len(times):
            raise PoincareSectionError(f"trajectories[{k}]: states payload is "
                                       f"{len(flat)} floats, not 6 per return")
        states = tuple(flat[6 * i:6 * i + 6] for i in range(len(times)))
        jacobi = _un_b64(payload["jacobi_c"], f"trajectories[{k}].jacobi_c")
        residual = _un_b64(payload["plane_residual"],
                           f"trajectories[{k}].plane_residual")
        dev = payload.get("deviation_log10")
        trajs.append(SectionTrajectory(
            trajectory_id=td["trajectory_id"], group=td["group"],
            ic_state=_six(td["ic_state"], f"trajectories[{k}].ic_state"),
            plane=plane, times_tu=times, states=states, jacobi_c=jacobi,
            plane_residual=residual,
            deviation_log10=_un_b64(dev, f"trajectories[{k}].deviation_log10")
            if dev is not None else None,
            branch=td.get("branch"), terminate=td["terminate"],
            escape_time_tu=td.get("escape_time_tu")))
        if td["n_returns"] != len(times):
            raise PoincareSectionError(f"trajectories[{k}].n_returns disagrees with "
                                       "the payload length")
    obs = gated["observed"]
    dataset = PoincareSectionDataset(
        system_id=gated["system_id"], mu=gated["mu"], plane=plane,
        jacobi_c=gated["jacobi_c"], integrator=integrator,
        trajectories=tuple(trajs),
        provenance=Provenance.from_document(gated["provenance"], "dataset.provenance"),
        escape_radius_du=gated.get("escape_radius_du"),
        max_time_tu=float(gated["max_time_tu"]),
        max_returns=int(gated["max_returns"]),
        track_deviation=bool(gated["track_deviation"]))
    if obs["n_trajectories"] != len(dataset.trajectories) or \
            obs["n_points"] != dataset.n_points:
        raise PoincareSectionError("observed counts disagree with the payloads")
    for name, stored, recomputed in (
            ("max_plane_residual", obs["max_plane_residual"],
             dataset.max_plane_residual),
            ("max_jacobi_deviation", obs["max_jacobi_deviation"],
             dataset.max_jacobi_deviation)):
        if abs(stored - recomputed) > max(1.0e-15, 1.0e-6 * abs(recomputed)):
            raise PoincareSectionError(f"observed.{name}: stored {stored!r} disagrees "
                                       f"with the recomputed {recomputed!r}")
    return dataset


def read_json_dataset(path, *, system: Any = None) -> PoincareSectionDataset:
    """Read a dataset written by :meth:`PoincareSectionDataset.write_json`
    (the workspace replay entry point: parse, validate, re-check)."""
    with open(path, "r", encoding="utf-8") as fh:
        return poincare_from_document(json.load(fh), system=system)


def build_grid_dataset(model: CR3BPModel, plane: SectionPlane, jacobi_c: float,
                       coord1_values: Sequence[float], coord2_values: Sequence[float],
                       *, max_returns: int = 200, max_time_tu: float = 60.0,
                       integrator: "CR3BPIntegrator | None" = None,
                       escape_radius_du: "float | None" = None,
                       track_deviation: bool = True,
                       position2: float = 0.0, velocity2: float = 0.0,
                       run_batch=None,
                       id_prefix: str = "grid",
                       provenance: "Provenance | None" = None) -> PoincareSectionDataset:
    """The dataset builder the acceptance criteria describe: a structured
    grid of fixed-C initial conditions, each integrated through
    :func:`integrate_section_map`, assembled into a
    :class:`PoincareSectionDataset`.

    ``run_batch`` is the parallelisation seam: a callable mapping a list of
    ``(index, ic_state)`` pairs to a list of :class:`SectionTrajectory`,
    e.g. a benchmark's ``ProcessPoolExecutor.map`` wrapper. With ``None``
    the grid runs on this thread. The trajectories are deterministic in
    their index, so a worker pool changes the wall clock, never the
    artifact."""
    ics = planar_grid(model, jacobi_c, plane, coord1_values, coord2_values,
                      position2=position2, velocity2=velocity2)
    pairs = [(k, s) for k, s in enumerate(ics)]

    def _one(pair):
        k, s = pair
        return integrate_section_map(
            model, s, plane, integrator=integrator, max_returns=max_returns,
            max_time_tu=max_time_tu, track_deviation=track_deviation,
            deviation_index=k, escape_radius_du=escape_radius_du,
            trajectory_id=f"{id_prefix}_{k:05d}", group="grid")

    trajs = list(run_batch(pairs)) if run_batch is not None else [_one(p) for p in pairs]
    trajs.sort(key=lambda t: t.trajectory_id)
    n_dropped = sum(1 for t in trajs if t.n_returns == 0)
    if n_dropped:
        trajs = [t for t in trajs if t.n_returns > 0]
        base = provenance or Provenance("orbitopt.astro.poincare")
        provenance = Provenance(
            base.generated_by, base.run_id, base.source_artifact_id,
            (base.notes + "; " if base.notes else "")
            + f"{n_dropped} of {len(pairs)} grid cells returned no crossing")
    if not trajs:
        raise PoincareSectionError("the grid produced no crossings at all -- "
                                   "widen the cells or raise the arc/time cap")
    integ = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14) if integrator is None \
        else integrator
    return PoincareSectionDataset(
        system_id=model.system.system_id, mu=model.mu, plane=plane,
        jacobi_c=float(jacobi_c), integrator=integ.integrator_spec,
        trajectories=tuple(trajs),
        provenance=provenance or Provenance("orbitopt.astro.poincare"),
        escape_radius_du=escape_radius_du, max_time_tu=float(max_time_tu),
        max_returns=int(max_returns), track_deviation=track_deviation)


__all__ = [
    "POINCARE_SCHEMA_FILE", "POINCARE_SCHEMA_VERSION", "TERMINATIONS",
    "ENCODING_FLOAT64LE_B64", "PLANE_RESIDUAL_BOUND",
    "PoincareSectionError", "SectionPlane", "SectionTrajectory",
    "integrate_section_map", "plot_axes", "fixed_c_state", "planar_grid",
    "symmetric_mirror", "monodromy", "monodromy_unstable_directions",
    "manifold_section_dataset", "PoincareSectionDataset",
    "poincare_from_document", "read_json_dataset", "build_grid_dataset",
]
