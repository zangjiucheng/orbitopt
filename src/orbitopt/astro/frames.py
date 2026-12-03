"""Rotating and inertial reference frames for the CR3BP (E17-03).

Exact affine transformations -- position, velocity, acceleration,
state-transition matrices and covariances -- between the six frames a
CR3BP trajectory lives in:

* the barycentric **synodic** rotating frame (``FRAME_SYNODIC``, the
  contract frame of :mod:`orbitopt.astro.multibody`),
* the **primary-centred synodic** frames centred on primary 1 / 2
  (``FRAME_PRIMARY_SYNODIC``, rotating with the same angular rate),
* the **barycentric inertial** frame (``FRAME_BARYCENTRIC_INERTIAL``),
* the **primary-centred inertial** frames (``FRAME_PRIMARY_INERTIAL``)
  whose axes stay parallel to the barycentric inertial axes while the
  origin rides the primary's circular orbit.

The primaries on the rotating x-axis sit at ``(-mu, 0, 0)`` and
``(1 - mu, 0, 0)`` (DU), so the frame origin offset ``d`` is
``(0, 0, 0)``, ``(-mu, 0, 0)`` or ``(1 - mu, 0, 0)``. The synodic frame
rotates at exactly 1 rad/TU, so the attitude angle is the canonical
time, ``theta(t) = t_tu``, and ``R`` is the +z rotation. With ``W`` the
cross-product matrix of the unit spin axis (``W x = z ^ x``):

    r_inertial = R (r_rot + d)
    v_inertial = R (v_rot + W (r_rot + d))          (transport term)
    a_inertial = R (a_rot + 2 W v_rot + W W (r_rot + d))   (Coriolis + centrifugal)

The angular-rate factor is exactly 1 in canonical units; physical
payloads (km, km/s, s) are canonicalised through the system's own
DU/TU/VU, transformed, and rescaled, while the time axis stays the
contract's canonical TU.

Every state carries its :class:`Frame`, so operations between mismatched
frames fail closed at runtime with :class:`FrameMismatchError` rather
than silently mixing coordinate conventions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Sequence

from orbitopt.astro.multibody import (
    FRAME_SYNODIC,
    MultiBodyContractError,
    MultiBodySystem,
    STATE_REPRESENTATIONS,
)

FRAME_PRIMARY_SYNODIC = "PRIMARY_SYNODIC"
FRAME_BARYCENTRIC_INERTIAL = "CR3BP_INERTIAL"
FRAME_PRIMARY_INERTIAL = "PRIMARY_INERTIAL"

FRAME_KINDS = (FRAME_SYNODIC, FRAME_PRIMARY_SYNODIC,
               FRAME_BARYCENTRIC_INERTIAL, FRAME_PRIMARY_INERTIAL)
ROTATING_KINDS = (FRAME_SYNODIC, FRAME_PRIMARY_SYNODIC)
INERTIAL_KINDS = (FRAME_BARYCENTRIC_INERTIAL, FRAME_PRIMARY_INERTIAL)
PRIMARY_KINDS = (FRAME_PRIMARY_SYNODIC, FRAME_PRIMARY_INERTIAL)

#: compose_stm / state_difference accept epochs this close as "the same time".
EPOCH_MATCH_RTOL = 1.0e-12
EPOCH_MATCH_ATOL = 1.0e-12
#: transform_cov symmetry check on the incoming covariance, relative.
COV_SYMMETRY_RTOL = 1.0e-6


class FrameMismatchError(ValueError):
    """Raised when two operands' frame contracts disagree -- the
    fail-closed rule of this module: a transformation between mismatched
    frames is a bug, not a fallback."""


def _real(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise MultiBodyContractError(f"{where}: expected a real number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise MultiBodyContractError(f"{where}: expected a finite number, got {value!r}")
    return v


def _vec3(value: Any, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) \
            or len(value) != 3:
        raise MultiBodyContractError(f"{where}: expected a 3-vector, got {value!r}")
    return tuple(_real(c, f"{where}[{i}]") for i, c in enumerate(value))


def _matrix6(value: Any, where: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 6:
        raise MultiBodyContractError(f"{where}: expected a 6x6 matrix, got a {type(value).__name__}")
    rows = []
    for i, row in enumerate(value):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != 6:
            raise MultiBodyContractError(f"{where}[{i}]: expected a 6-row, got {row!r}")
        rows.append(tuple(_real(v, f"{where}[{i}][{j}]") for j, v in enumerate(row)))
    return tuple(rows)


# ---------------------------------------------------------------------------
# geometry: attitude, spin, offsets
# ---------------------------------------------------------------------------


def rotation_angle(t_tu: float) -> float:
    """The synodic attitude angle (rad) at canonical time ``t_tu``: the
    primaries revolve at exactly 1 rad/TU in canonical units, so the
    angle is the canonical time itself."""
    return _real(t_tu, "rotation_angle: t_tu")


def rotation_matrix(theta: float) -> tuple:
    """The 3x3 rotation ``R_z(theta)`` (rotating -> inertial axes, +z spin)."""
    th = _real(theta, "rotation_matrix: theta")
    c, s = math.cos(th), math.sin(th)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def _rot_T(m: tuple) -> tuple:
    return ((m[0][0], m[1][0], m[2][0]), (m[0][1], m[1][1], m[2][1]),
            (m[0][2], m[1][2], m[2][2]))


def _mat3_vec(m: tuple, v: tuple) -> tuple:
    return (m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
            m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
            m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2])


def _mat3(a: tuple, b: tuple) -> tuple:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def _wx(v: tuple) -> tuple:
    """``W v`` = z_hat x v -- the cross matrix applied to a vector."""
    return (-v[1], v[0], 0.0)


def _ww(v: tuple) -> tuple:
    """``W W v`` = z_hat x (z_hat x v)."""
    return (-v[0], -v[1], 0.0)


def _add3(a: tuple, b: tuple) -> tuple:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub3(a: tuple, b: tuple) -> tuple:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale3(a: tuple, s: float) -> tuple:
    return (a[0] * s, a[1] * s, a[2] * s)


@dataclass(frozen=True)
class Frame:
    """A typed frame contract: ``kind`` from :data:`FRAME_KINDS`, and for
    the two primary-centred kinds the ``primary`` (1 or 2) the frame is
    centred on. Construct through the classmethods
    (:meth:`Frame.synodic`, :meth:`Frame.barycentric_inertial`,
    :meth:`Frame.primary_synodic`, :meth:`Frame.primary_inertial`) for
    readable call sites; equality is the contract check used everywhere."""

    kind: str
    primary: "int | None" = None

    def __post_init__(self):
        if not isinstance(self.kind, str) or self.kind not in FRAME_KINDS:
            raise MultiBodyContractError(
                f"Frame.kind {self.kind!r}: expected one of {list(FRAME_KINDS)}")
        if self.kind in PRIMARY_KINDS:
            prim = self.primary
            if isinstance(prim, bool) or not isinstance(prim, Real) or int(prim) not in (1, 2):
                raise MultiBodyContractError(
                    f"Frame.primary: {self.kind} is primary-centred and needs primary 1 or 2, "
                    f"got {prim!r}")
            object.__setattr__(self, "primary", int(prim))
        else:
            if self.primary is not None:
                raise MultiBodyContractError(
                    f"Frame.primary: {self.kind} is not primary-centred, got primary={self.primary!r}")

    @classmethod
    def synodic(cls) -> "Frame":
        """The contract barycentric synodic frame."""
        return cls(FRAME_SYNODIC)

    @classmethod
    def barycentric_inertial(cls) -> "Frame":
        return cls(FRAME_BARYCENTRIC_INERTIAL)

    @classmethod
    def primary_synodic(cls, primary: int) -> "Frame":
        return cls(FRAME_PRIMARY_SYNODIC, int(primary))

    @classmethod
    def primary_inertial(cls, primary: int) -> "Frame":
        return cls(FRAME_PRIMARY_INERTIAL, int(primary))

    @property
    def rotating(self) -> bool:
        return self.kind in ROTATING_KINDS

    @property
    def barycentric(self) -> bool:
        return self.kind in (FRAME_SYNODIC, FRAME_BARYCENTRIC_INERTIAL)

    def offset(self, mu: float) -> tuple:
        """The frame origin's position relative to the barycentre, in
        synodic (rotating) coordinates (DU): ``(0,0,0)``, ``(-mu,0,0)``
        or ``(1-mu,0,0)``. For a primary-centred *inertial* frame this is
        the offset in rotating coordinates -- the inertial position is
        ``R(t) d``."""
        m = _real(mu, "Frame.offset: mu")
        if self.kind == FRAME_SYNODIC or self.kind == FRAME_BARYCENTRIC_INERTIAL:
            return (0.0, 0.0, 0.0)
        return (-m, 0.0, 0.0) if self.primary == 1 else (1.0 - m, 0.0, 0.0)

    def __str__(self) -> str:
        return f"{self.kind}(P{self.primary})" if self.primary else self.kind


# ---------------------------------------------------------------------------
# frame-tagged states
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameState:
    """A CR3BP state *with its frame contract attached*: the six canonical
    (or physical) Cartesian components, the canonical epoch ``t_tu`` (the
    contract time axis, TU, even for a ``physical_cartesian`` payload),
    the system that owns the units, and the :class:`Frame` the state is
    expressed in. ``transform`` moves it to another frame; anything that
    needs the two operands in one frame raises
    :class:`FrameMismatchError` if the contracts disagree."""

    frame: Frame
    system: MultiBodySystem
    state: tuple
    t_tu: float
    representation: str = "canonical_cartesian"

    def __post_init__(self):
        if not isinstance(self.frame, Frame):
            raise MultiBodyContractError(
                f"FrameState.frame must be an orbitopt.astro.frames.Frame, got {self.frame!r}")
        if not isinstance(self.system, MultiBodySystem):
            raise MultiBodyContractError(
                "FrameState.system must be an orbitopt.astro.multibody.MultiBodySystem")
        if self.representation not in STATE_REPRESENTATIONS:
            raise MultiBodyContractError(
                f"FrameState.representation {self.representation!r} not in {STATE_REPRESENTATIONS}")
        if isinstance(self.state, (str, bytes)) or not isinstance(self.state, Sequence) \
                or len(self.state) != 6:
            raise MultiBodyContractError(
                f"FrameState.state: expected a 6-vector, got {self.state!r}")
        object.__setattr__(self, "state",
                           tuple(_real(v, f"FrameState.state[{i}]")
                                 for i, v in enumerate(self.state)))
        object.__setattr__(self, "t_tu", _real(self.t_tu, "FrameState.t_tu"))

    @property
    def position(self) -> tuple:
        return self.state[:3]

    @property
    def velocity(self) -> tuple:
        return self.state[3:]

    def canonical(self) -> tuple:
        """The state in canonical DU / VU / TU on its own frame (identity
        for a ``canonical_cartesian`` payload)."""
        s = self.state
        if self.representation == "canonical_cartesian":
            return s
        sys = self.system
        return (s[0] / sys.du_km, s[1] / sys.du_km, s[2] / sys.du_km,
                s[3] / sys.vu_km_s, s[4] / sys.vu_km_s, s[5] / sys.vu_km_s)

    def _from_canonical(self, frame: "Frame", c: tuple) -> "FrameState":
        if self.representation == "canonical_cartesian":
            return FrameState(frame, self.system, c, self.t_tu)
        sys = self.system
        return FrameState(frame, self.system,
                          (c[0] * sys.du_km, c[1] * sys.du_km, c[2] * sys.du_km,
                           c[3] * sys.vu_km_s, c[4] * sys.vu_km_s, c[5] * sys.vu_km_s),
                          self.t_tu, "physical_cartesian")

    def transform(self, to: Frame) -> "FrameState":
        """This state expressed in frame ``to``, at the same epoch."""
        return transform_state(self, to)

    def equations_of_motion(self) -> tuple:
        """The 6-derivative ``(v, a_frame)`` of this state *in its own
        frame* (see :func:`frame_equations_of_motion`)."""
        return frame_equations_of_motion(self)


def _barycentric_inertial_canonical(frame: Frame, system: MultiBodySystem,
                                    c: tuple, t_tu: float) -> tuple:
    """Canonical barycentric-inertial ``(r, v)`` of the particle a
    canonical state in ``frame`` describes."""
    mu = system.mu
    r, v = c[:3], c[3:]
    if frame.kind == FRAME_BARYCENTRIC_INERTIAL:
        return c
    if frame.kind == FRAME_SYNODIC or frame.kind == FRAME_PRIMARY_SYNODIC:
        R = rotation_matrix(rotation_angle(t_tu))
        q = _add3(r, frame.offset(mu))
        return _mat3_vec(R, q) + _mat3_vec(R, _add3(v, _wx(q)))
    d = _mat3_vec(rotation_matrix(rotation_angle(t_tu)), frame.offset(mu))
    return _add3(r, d) + _add3(v, _wx(d))


def transform_state(state: FrameState, to: Frame) -> FrameState:
    """``state`` re-expressed in frame ``to`` at the same epoch. Exact for
    every epoch, mass ratio and both payload representations; a
    same-to-same transformation returns the state itself."""
    if not isinstance(to, Frame):
        raise MultiBodyContractError(f"transform_state: `to` must be a Frame, got {to!r}")
    frm = state.frame
    if frm == to:
        return state
    c = state.canonical()
    mu = state.system.mu
    theta = rotation_angle(state.t_tu)
    R = rotation_matrix(theta)
    Rt = _rot_T(R)
    df, dg = frm.offset(mu), to.offset(mu)
    r, v = c[:3], c[3:]
    if frm.rotating and to.rotating:
        r_g, v_g = _add3(r, _sub3(df, dg)), v
    elif frm.rotating:
        q = _add3(r, df)
        r_i = _mat3_vec(R, q)
        v_i = _mat3_vec(R, _add3(v, _wx(q)))
        if to.primary:
            d = _mat3_vec(R, dg)
            r_g, v_g = _sub3(r_i, d), _sub3(v_i, _wx(d))
        else:
            r_g, v_g = r_i, v_i
    elif to.rotating:
        q_i = r if frm.barycentric else _add3(r, _mat3_vec(R, df))
        v_i = v if frm.barycentric else _add3(v, _wx(_mat3_vec(R, df)))
        r_g = _sub3(_mat3_vec(Rt, q_i), dg)
        v_g = _sub3(_mat3_vec(Rt, v_i), _wx(_mat3_vec(Rt, q_i)))
    else:
        dd = _mat3_vec(R, _sub3(df, dg))
        r_g, v_g = _add3(r, dd), _add3(v, _wx(dd))
    return state._from_canonical(to, r_g + v_g)


def transform_acceleration(state: FrameState, acceleration: Sequence[float],
                           to: Frame) -> tuple:
    """The ``state``'s acceleration (same frame and payload units as
    ``state``) re-expressed in frame ``to`` at the same epoch, with the
    Coriolis and transport terms applied exactly. The returned 3-vector is
    in the payload units of ``state`` (canonical VU/TU or physical km/s^2).

    Acceleration is the one quantity whose transform needs the *velocity*
    too -- the transport theorem is ``a_I = R (a_r + 2 W v_r + W W (r_r + d))``
    -- so the carrier ``state`` is an argument, not an afterthought."""
    if not isinstance(to, Frame):
        raise MultiBodyContractError(f"transform_acceleration: `to` must be a Frame, got {to!r}")
    frm = state.frame
    a = _vec3(acceleration, "transform_acceleration: acceleration")
    if frm == to:
        return a
    phys = state.representation == "physical_cartesian"
    sys = state.system
    if phys:
        a = (a[0] / sys.du_km * sys.tu_s ** 2, a[1] / sys.du_km * sys.tu_s ** 2,
             a[2] / sys.du_km * sys.tu_s ** 2)
    c = state.canonical()
    r, v = c[:3], c[3:]
    mu = sys.mu
    R = rotation_matrix(rotation_angle(state.t_tu))
    Rt = _rot_T(R)
    df, dg = frm.offset(mu), to.offset(mu)
    if to.rotating == frm.rotating:
        if frm.rotating:
            a_g = a
        else:
            a_g = _add3(a, _ww(_mat3_vec(R, _sub3(df, dg))))
    else:
        if frm.rotating:
            q = _add3(r, df)
            a_i = _mat3_vec(R, _add3(_add3(a, _scale3(_wx(v), 2.0)), _ww(q)))
        else:
            a_i = _add3(a, _ww(_mat3_vec(R, df)))
        if to.rotating:
            bi = _barycentric_inertial_canonical(frm, sys, c, state.t_tu)
            q_i, v_i = bi[:3], bi[3:]
            r_g = _sub3(_mat3_vec(Rt, q_i), dg)
            v_g = _sub3(_mat3_vec(Rt, v_i), _wx(_mat3_vec(Rt, q_i)))
            a_g = _sub3(_sub3(_mat3_vec(Rt, a_i), _scale3(_wx(v_g), 2.0)), _ww(_add3(r_g, dg)))
        else:
            a_g = _sub3(a_i, _ww(_mat3_vec(R, dg)))
    if phys:
        k = sys.du_km / sys.tu_s ** 2
        a_g = (a_g[0] * k, a_g[1] * k, a_g[2] * k)
    return a_g


# ---------------------------------------------------------------------------
# frame-tagged STM and covariance
# ---------------------------------------------------------------------------


def _mat6_eye() -> tuple:
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))


def _mat6(a: tuple, b: tuple) -> tuple:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(6)) for j in range(6))
                 for i in range(6))


def _mat6_T(a: tuple) -> tuple:
    return tuple(tuple(a[j][i] for j in range(6)) for i in range(6))


def _block6(a: tuple, b: tuple, c: tuple, d: tuple) -> tuple:
    """[[a b],[c d]] assembled from four 3x3 row-tuples."""
    return (tuple(tuple(a[i][j] for j in range(3)) + tuple(b[i][j] for j in range(3))
                  for i in range(3))
            + tuple(tuple(c[i][j] for j in range(3)) + tuple(d[i][j] for j in range(3))
                    for i in range(3)))


def _z3m() -> tuple:
    return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _jacobian6(to: Frame, frm: Frame, mu: float, t_tu: float) -> tuple:
    """d(state_in_to) / d(state_in_frm) at epoch ``t_tu``: a 6x6 matrix that
    depends on the frame pair and the epoch only (the transformations are
    affine-linear, so it is state-independent). The attitude change enters
    through ``R``; a rotating *source* adds the ``R W`` velocity-coupling
    block, a rotating *target* its ``-W R^T`` counterpart."""
    if to.kind == frm.kind and to.primary == frm.primary:
        return _mat6_eye()
    R = rotation_matrix(rotation_angle(t_tu))
    Rt = _rot_T(R)
    rw = _mat3(R, ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    wrt = _mat3(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)), Rt)
    if frm.rotating and not to.rotating:
        return _block6(R, _z3m(), rw, R)
    if not frm.rotating and to.rotating:
        return _block6(Rt, _z3m(), _neg3m(wrt), Rt)
    return _mat6_eye()


def _neg3m(m: tuple) -> tuple:
    return tuple(tuple(-c for c in row) for row in m)


def _inv_jacobian6(j: tuple) -> tuple:
    """Closed-form inverse of :func:`_jacobian6` output: block-lower-triangular
    with orthogonal 3x3 diagonal blocks (or the identity)."""
    a = tuple(row[:3] for row in j[:3])
    c = tuple(row[:3] for row in j[3:])
    b = tuple(row[3:] for row in j[3:])
    at, bt = _rot_T(a), _rot_T(b)
    lower = _neg3m(_mat3(_mat3(bt, c), at))
    return _block6(at, _z3m(), lower, bt)


@dataclass(frozen=True)
class FrameStm:
    """A 6x6 state-transition matrix ``Phi(t1, t0)`` *bound to its frame*:
    the frame, the system, and both epochs are part of the contract, so
    composing or transforming mismatches fails closed."""

    phi: tuple
    frame: Frame
    system: MultiBodySystem
    t0_tu: float
    t1_tu: float

    def __post_init__(self):
        if not isinstance(self.frame, Frame):
            raise MultiBodyContractError("FrameStm.frame must be an orbitopt.astro.frames.Frame")
        if not isinstance(self.system, MultiBodySystem):
            raise MultiBodyContractError(
                "FrameStm.system must be an orbitopt.astro.multibody.MultiBodySystem")
        object.__setattr__(self, "phi", _matrix6(self.phi, "FrameStm.phi"))
        t0 = _real(self.t0_tu, "FrameStm.t0_tu")
        t1 = _real(self.t1_tu, "FrameStm.t1_tu")
        if t1 < t0:
            raise MultiBodyContractError(
                f"FrameStm: t1_tu {t1} < t0_tu {t0}: the contract time axis is non-decreasing")
        object.__setattr__(self, "t0_tu", t0)
        object.__setattr__(self, "t1_tu", t1)

    def transform(self, to: Frame) -> "FrameStm":
        """This STM re-expressed in frame ``to``."""
        return transform_stm(self, to)

    def compose(self, later: "FrameStm") -> "FrameStm":
        """``later`` after ``self``: ``Phi_combined = Phi_later @ Phi_self``."""
        return compose_stm(self, later)


@dataclass(frozen=True)
class FrameCov:
    """A 6x6 state covariance *bound to its frame and epoch*."""

    cov: tuple
    frame: Frame
    system: MultiBodySystem
    t_tu: float

    def __post_init__(self):
        if not isinstance(self.frame, Frame):
            raise MultiBodyContractError("FrameCov.frame must be an orbitopt.astro.frames.Frame")
        if not isinstance(self.system, MultiBodySystem):
            raise MultiBodyContractError(
                "FrameCov.system must be an orbitopt.astro.multibody.MultiBodySystem")
        cov = _matrix6(self.cov, "FrameCov.cov")
        object.__setattr__(self, "cov", cov)
        object.__setattr__(self, "t_tu", _real(self.t_tu, "FrameCov.t_tu"))

    def transform(self, to: Frame) -> "FrameCov":
        return transform_cov(self, to)


def transform_stm(stm: FrameStm, to: Frame) -> FrameStm:
    """``stm`` re-expressed in frame ``to``: ``Phi_to = J(t1) Phi_frm J(t0)^-1``
    with ``J`` the epoch-dependent frame Jacobian. The Jacobian is the same
    whether or not the frames are primary-centred (offsets are constant),
    so centring never changes the linear map -- only attitude does."""
    if not isinstance(to, Frame):
        raise MultiBodyContractError(f"transform_stm: `to` must be a Frame, got {to!r}")
    if stm.frame == to:
        return stm
    mu = stm.system.mu
    j1 = _jacobian6(to, stm.frame, mu, stm.t1_tu)
    j0 = _jacobian6(to, stm.frame, mu, stm.t0_tu)
    return FrameStm(_mat6(_mat6(j1, stm.phi), _inv_jacobian6(j0)),
                    to, stm.system, stm.t0_tu, stm.t1_tu)


def compose_stm(earlier: FrameStm, later: FrameStm) -> FrameStm:
    """Chain two STMs, ``Phi = Phi_later @ Phi_earlier``. Fails closed
    (``FrameMismatchError``) on frame or system disagreement and on a
    broken chain (``earlier.t1`` != ``later.t0``, beyond
    :data:`EPOCH_MATCH_RTOL`)."""
    if not isinstance(earlier, FrameStm) or not isinstance(later, FrameStm):
        raise MultiBodyContractError("compose_stm: both operands must be FrameStm")
    if earlier.frame != later.frame:
        raise FrameMismatchError(
            f"compose_stm: frame mismatch: {earlier.frame} vs {later.frame}")
    if earlier.system.system_id != later.system.system_id:
        raise FrameMismatchError(
            f"compose_stm: system mismatch: {earlier.system.system_id!r} vs "
            f"{later.system.system_id!r}")
    if not math.isclose(earlier.t1_tu, later.t0_tu,
                        rel_tol=EPOCH_MATCH_RTOL, abs_tol=EPOCH_MATCH_ATOL):
        raise MultiBodyContractError(
            f"compose_stm: epoch chain broken: earlier.t1_tu={earlier.t1_tu!r} vs "
            f"later.t0_tu={later.t0_tu!r}")
    return FrameStm(_mat6(later.phi, earlier.phi), earlier.frame, earlier.system,
                    earlier.t0_tu, later.t1_tu)


def transform_cov(cov: FrameCov, to: Frame) -> FrameCov:
    """``cov`` re-expressed in frame ``to``: ``P_to = J P J^T`` at ``cov.t_tu``.
    The incoming covariance must be symmetric to :data:`COV_SYMMETRY_RTOL` --
    a covariance that is not is a bug upstream, and this is where it is caught."""
    if not isinstance(to, Frame):
        raise MultiBodyContractError(f"transform_cov: `to` must be a Frame, got {to!r}")
    c = cov.cov
    for i in range(6):
        for j in range(i + 1, 6):
            scale = max(abs(c[i][j]), abs(c[j][i]), 1e-300)
            if abs(c[i][j] - c[j][i]) > COV_SYMMETRY_RTOL * scale:
                raise MultiBodyContractError(
                    f"transform_cov: covariance not symmetric at ({i},{j}): "
                    f"{c[i][j]!r} vs {c[j][i]!r}")
    if cov.frame == to:
        return cov
    j = _jacobian6(to, cov.frame, cov.system.mu, cov.t_tu)
    return FrameCov(_mat6(_mat6(j, cov.cov), _mat6_T(j)), to, cov.system, cov.t_tu)


def state_difference(a: FrameState, b: FrameState) -> tuple:
    """``a - b`` in canonical units (DU, VU). Both states must describe the
    same system at the same canonical epoch on the same frame -- the
    fail-closed contract -- or this raises. States given in physical units
    are canonicalised first."""
    if not isinstance(a, FrameState) or not isinstance(b, FrameState):
        raise MultiBodyContractError("state_difference: both operands must be FrameState")
    if a.frame != b.frame:
        raise FrameMismatchError(f"state_difference: frame mismatch: {a.frame} vs {b.frame}")
    if a.system.system_id != b.system.system_id:
        raise FrameMismatchError(
            f"state_difference: system mismatch: {a.system.system_id!r} vs "
            f"{b.system.system_id!r}")
    if not math.isclose(a.t_tu, b.t_tu, rel_tol=EPOCH_MATCH_RTOL, abs_tol=EPOCH_MATCH_ATOL):
        raise MultiBodyContractError(
            f"state_difference: epoch mismatch: {a.t_tu!r} vs {b.t_tu!r}")
    ca, cb = a.canonical(), b.canonical()
    return tuple(ca[i] - cb[i] for i in range(6))


# ---------------------------------------------------------------------------
# equations of motion in any frame
# ---------------------------------------------------------------------------


def _gravity_synodic(q: tuple, mu: float) -> tuple:
    """Newtonian gravity of the two primaries at the barycentric position
    ``q`` (DU, synodic coordinates): ``sum c_i (p_i - q) / |p_i - q|^3``."""
    d1 = _sub3((-mu, 0.0, 0.0), q)
    d2 = _sub3((1.0 - mu, 0.0, 0.0), q)
    r1 = math.sqrt(d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2])
    r2 = math.sqrt(d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2])
    if r1 == 0.0 or r2 == 0.0:
        raise MultiBodyContractError("_gravity_synodic: evaluation at a primary (singularity)")
    c1 = (1.0 - mu) / r1 ** 3
    c2 = mu / r2 ** 3
    return (c1 * d1[0] + c2 * d2[0], c1 * d1[1] + c2 * d2[1], c1 * d1[2] + c2 * d2[2])


def frame_equations_of_motion(state: FrameState) -> tuple:
    """The 6-derivative ``(dx/dt, dv_frame/dt)`` of ``state`` **in its own
    frame**, on the canonical time axis (scaled for a physical payload).

    * rotating frames: ``a = g(r + d) - W W (r + d) - 2 W v`` -- gravity at
      the barycentric position, centrifugal about the barycentre, Coriolis.
      For the contract synodic frame (``d = 0``) this reduces exactly to
      :func:`orbitopt.astro.cr3bp.equations_of_motion`.
    * barycentric inertial: ``a = g(r)``.
    * primary-centred inertial: ``a = g(r + R d) - W W (R d)`` -- gravity
      at the barycentric position minus the origin's centripetal
      acceleration (the primary itself free-falls)."""
    c = state.canonical()
    r, v = c[:3], c[3:]
    mu = state.system.mu
    frame = state.frame
    if frame.rotating:
        d = frame.offset(mu)
        q = _add3(r, d)
        a = _sub3(_sub3(_gravity_synodic(q, mu), _ww(q)), _scale3(_wx(v), 2.0))
    else:
        R = rotation_matrix(rotation_angle(state.t_tu))
        d = frame.offset(mu)
        q = _mat3_vec(_rot_T(R), r) if frame.kind == FRAME_BARYCENTRIC_INERTIAL \
            else _add3(_mat3_vec(_rot_T(R), r), d)
        g = _gravity_synodic(q, mu)
        a = _mat3_vec(R, g) if frame.barycentric else _mat3_vec(R, _sub3(g, _ww(d)))
    deriv = v + a
    if state.representation == "physical_cartesian":
        sys = state.system
        k = 1.0 / sys.tu_s
        deriv = (deriv[0] * sys.du_km * k, deriv[1] * sys.du_km * k, deriv[2] * sys.du_km * k,
                 deriv[3] * sys.vu_km_s * k, deriv[4] * sys.vu_km_s * k, deriv[5] * sys.vu_km_s * k)
    return deriv


__all__ = [
    "FRAME_SYNODIC", "FRAME_PRIMARY_SYNODIC", "FRAME_BARYCENTRIC_INERTIAL",
    "FRAME_PRIMARY_INERTIAL", "FRAME_KINDS", "ROTATING_KINDS", "INERTIAL_KINDS",
    "PRIMARY_KINDS", "EPOCH_MATCH_RTOL", "EPOCH_MATCH_ATOL", "COV_SYMMETRY_RTOL",
    "FrameMismatchError", "Frame", "FrameState", "FrameStm", "FrameCov",
    "rotation_angle", "rotation_matrix", "transform_state",
    "transform_acceleration", "transform_stm", "transform_cov", "compose_stm",
    "state_difference", "frame_equations_of_motion",
]



