"""E17-08: Poincare return maps -- event-driven sections, fixed-C datasets.

The acceptance quantities this file is written against:

* every section crossing satisfies the plane condition to ``< 1e-12`` and
  is located by the integrator's own root finder (a non-terminal event,
  never a sign flip detected after the fact);
* every plotted point preserves the dataset's Jacobi constant -- the
  spread is a measured ledger recorded in the artifact, not an assertion
  of exactness;
* the strict-JSON artifact round-trips bit-exactly and a loader
  recomputes the ledger instead of trusting the stored one;
* the invariant-manifold legs of the certified E17-02 L2 Lyapunov orbit
  cross the same section -- the forward flow carries every stable-leg
  crossing onto the orbit, the unstable legs leave it.

Grid constants: C = 3.1 sits between C(L2) = 3.1842 and C(L3) = 3.0242
(the E17-05 critical values), where the y = 0 section shows KAM islands
inside a chaotic sea; the Lyapunov orbit is the 1e-4-amplitude planar
orbit certified in ``test_e17_02_cr3bp_model.py`` (closes to 5.1e-13).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from orbitopt.astro.cr3bp import CR3BPIntegrator, CR3BPModel, jacobi_constant
from orbitopt.astro.hill_regions import critical_jacobi_values
from orbitopt.astro.multibody import Provenance, system_from_preset
from orbitopt.astro.poincare import (
    PLANE_RESIDUAL_BOUND,
    TERMINATIONS,
    PoincareSectionDataset,
    PoincareSectionError,
    SectionPlane,
    build_grid_dataset,
    fixed_c_state,
    integrate_section_map,
    manifold_section_dataset,
    monodromy,
    monodromy_unstable_directions,
    planar_grid,
    plot_axes,
    poincare_from_document,
    read_json_dataset,
    symmetric_mirror,
)

C_ORBIT = 3.184163177674
LYAPUNOV_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
LYAPUNOV_PERIOD_TU = 3.373258537923
C_GRID = 3.1


@pytest.fixture(scope="module")
def model():
    return CR3BPModel(system_from_preset("earth-moon"))


@pytest.fixture(scope="module")
def grid_dataset(model):
    """One small benchmark grid, built once for the whole module: a 6x4
    grid of fixed-C return maps over (x, vx) on y = 0, 30 returns /
    40 TU, escape sphere at 20 DU."""
    plane = SectionPlane("y", 0.0, 1)
    return build_grid_dataset(
        model, plane, C_GRID,
        [0.30 + 0.04 * i for i in range(6)], [-0.60 + 0.30 * i for i in range(4)],
        max_returns=30, max_time_tu=40.0, escape_radius_du=20.0)


# -- plane and convention --------------------------------------------------

def test_plane_validation():
    assert SectionPlane() == SectionPlane("y", 0.0, 1)
    with pytest.raises(PoincareSectionError, match="axis"):
        SectionPlane("t", 0.0, 1)
    with pytest.raises(PoincareSectionError, match="direction"):
        SectionPlane("y", 0.0, 0)
    with pytest.raises(PoincareSectionError, match="offset"):
        SectionPlane("y", float("nan"), 1)
    p = SectionPlane("x", 0.5, -1)
    assert SectionPlane.from_document(p.to_document(), "test") == p
    s = (0.55, 0.3, 0.1, 0.2, -0.4, 0.05)
    assert p.residual(s) == pytest.approx(0.05, abs=1e-15)


def test_plane_residual_is_axis_shift(model):
    p = SectionPlane("y", 0.25, 1)
    s = (0.4, 0.25 + 3e-13, 0.0, 0.1, 0.2, 0.0)
    assert p.residual(s) == pytest.approx(3e-13, rel=1e-4)
    assert p.rate(s) == pytest.approx(0.2)


def test_plot_axes_conventions():
    assert plot_axes(SectionPlane("y")) == ("x", "vx", "z", "vz")
    assert plot_axes(SectionPlane("x", 0.5)) == ("y", "vy", "z", "vz")
    assert plot_axes(SectionPlane("z")) == ("x", "vx", "y", "vy")


# -- fixed-C construction ----------------------------------------------------

def test_fixed_c_is_exact_and_signed(model):
    plane = SectionPlane("y", 0.0, 1)
    s = fixed_c_state(model, plane, C_GRID, 0.35, 0.0)
    assert s is not None
    assert jacobi_constant(s, model.mu) == pytest.approx(C_GRID, rel=1e-15)
    assert s[1] == 0.0 and s[4] > 0.0
    sn = fixed_c_state(model, SectionPlane("y", 0.0, -1), C_GRID, 0.35, 0.0)
    assert sn is not None and sn[4] < 0.0
    assert jacobi_constant(sn, model.mu) == pytest.approx(C_GRID, rel=1e-15)
    # C above 2*Omega at that point: evanescent, no real normal velocity
    assert fixed_c_state(model, plane, 4.5, 0.5, 0.0) is None


def test_planar_grid_all_at_one_c(model):
    plane = SectionPlane("y", 0.0, 1)
    ics = planar_grid(model, C_GRID, plane, [0.3, 0.4, 0.5], [-0.5, 0.0])
    assert 2 <= len(ics) <= 6
    for s in ics:
        assert jacobi_constant(s, model.mu) == pytest.approx(C_GRID, rel=1e-15)
        assert s[1] == 0.0 and s[4] > 0.0


# -- the engine: what the acceptance criteria measure ------------------------

def test_crossings_located_and_c_preserved(model, grid_dataset):
    assert grid_dataset.n_points > 100
    assert grid_dataset.max_plane_residual < PLANE_RESIDUAL_BOUND
    assert grid_dataset.max_jacobi_deviation < 1e-9
    for traj in grid_dataset.trajectories:
        assert traj.terminate in TERMINATIONS
        assert traj.n_returns >= 1
        for k in range(1, traj.n_returns):
            # strictly increasing epochs, no double-count of a restart
            assert traj.times_tu[k] - traj.times_tu[k - 1] > 1e-3
        assert len(set(traj.times_tu)) == traj.n_returns
    # crossing-side rule: the section is crossed with the plane's sign
    plane = grid_dataset.plane
    for traj in grid_dataset.trajectories:
        for s in traj.states:
            assert plane.rate(s) > 0.0


def test_escape_and_guard_terminate(model):
    plane = SectionPlane("y", 0.0, 1)
    flyby = (-model.mu + 2.0e-3, 0.0, 0.0, 0.0, 0.5, 0.0)
    out = integrate_section_map(model, flyby, plane, max_time_tu=1.0)
    assert out.terminate == "guard_trip"
    wild = fixed_c_state(model, SectionPlane("y", 0.0, 1), 3.05, 2.4, 0.9)
    assert wild is not None
    esc = integrate_section_map(model, wild, plane, max_time_tu=60.0,
                                escape_radius_du=4.0)
    assert esc.terminate == "escape"
    assert 0.0 < esc.escape_time_tu <= 60.0
    # the escape ledger is bounded by the arc, the residual bound holds
    for r in esc.plane_residual:
        assert abs(r) < PLANE_RESIDUAL_BOUND


def test_returns_complete_and_cap(model):
    plane = SectionPlane("y", 0.0, 1)
    s = fixed_c_state(model, plane, C_GRID, 0.3, -0.2)
    capped = integrate_section_map(model, s, plane, max_returns=3,
                                   max_time_tu=60.0)
    assert capped.n_returns == 3 and capped.terminate == "returns_complete"
    short = integrate_section_map(model, s, plane, max_returns=100000,
                                  max_time_tu=6.0)
    assert short.terminate in ("max_time", "returns_complete")


def test_determinism_and_seed_independence(model):
    plane = SectionPlane("y", 0.0, 1)
    s = fixed_c_state(model, plane, C_GRID, 0.3, -0.2)
    a = integrate_section_map(model, s, plane, max_time_tu=20.0)
    b = integrate_section_map(model, s, plane, max_time_tu=20.0)
    assert a.times_tu == b.times_tu and a.states == b.states
    c = integrate_section_map(model, s, plane, max_time_tu=20.0,
                              deviation_index=5)
    # same crossings regardless of the tangent seed; different exponents
    # the tangent payload perturbs step control, not the trajectory:
    assert len(c.times_tu) == len(a.times_tu)
    for ta, tb, sa, sb in zip(c.times_tu, a.times_tu, c.states, a.states):
        assert ta == pytest.approx(tb, abs=1e-9)
        assert sa == pytest.approx(sb, abs=1e-9)
    assert c.deviation_log10 != a.deviation_log10
    with pytest.raises(PoincareSectionError, match="400"):
        integrate_section_map(model, s, plane, max_time_tu=500.0)


def test_deviation_is_per_return_growth(model):
    plane = SectionPlane("y", 0.0, 1)
    # a linearly-unstable leg: exponents grow with time for an escaping IC
    s = fixed_c_state(model, plane, 3.05, 0.9, 0.0)
    traj = integrate_section_map(model, s, plane, max_time_tu=25.0)
    assert traj.deviation_log10 is not None and len(traj.deviation_log10) \
        == traj.n_returns


def test_symmetric_mirror_is_a_flow_symmetry(model):
    # a REGULAR orbit (a torus around the certified L2 Lyapunov orbit --
    # on a chaotic member the two adaptive step sequences separate
    # exponentially and the symmetry is only exact for the exact flow)
    plane = SectionPlane("y", 0.0, 1)
    s = fixed_c_state(model, plane, C_ORBIT, LYAPUNOV_STATE[0] - 3.0e-4, 0.0)
    assert s is not None
    # one period: symmetry is exact for the flow; adaptive-phase drift
    # on the torus grows linearly with the arc, so keep this short
    direct = integrate_section_map(model, s, plane, max_returns=2,
                                   max_time_tu=3.6)
    mirrored = integrate_section_map(model, symmetric_mirror(s), plane,
                                     max_returns=2, max_time_tu=3.6)
    # the CR3BP flow commutes with (x,-y,z,-vx,vy,-vz): the mirrored IC
    # returns with the mirrored states, at the same epochs
    assert len(mirrored.times_tu) == len(direct.times_tu)
    for tm, td in zip(mirrored.times_tu, direct.times_tu):
        assert tm == pytest.approx(td, abs=1e-9)
    for a, b in zip(direct.states, mirrored.states):
        assert b == pytest.approx(symmetric_mirror(a), abs=1e-9)


# -- the manifold layer -------------------------------------------------------

def test_monodromy_hyperbolicity(model):
    M = monodromy(model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU)
    dirs = monodromy_unstable_directions(M)
    assert len(dirs) == 1
    lam, xi = dirs[0]
    assert lam > 1.0
    assert math.isclose(math.sqrt(sum(c * c for c in xi)), 1.0, rel_tol=1e-12)


def test_unstable_directions_ignore_the_split_identity_pair(model):
    # Round-off splits the double multiplier 1 into 1 +/- ~1e-9, real or
    # complex depending on the BLAS build. Relative noise of 1e-13 (the
    # integrator's rtol) produces both cases on any build.
    M = np.array(monodromy(model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU))
    rng = np.random.default_rng(0)
    for _ in range(50):
        noisy = M * (1.0 + 1.0e-13 * rng.standard_normal((6, 6)))
        dirs = monodromy_unstable_directions(noisy)
        assert [lam for lam, _xi in dirs] == [pytest.approx(1453.5495, rel=1e-6)]


def test_unstable_directions_keep_every_real_expanding_pair():
    # identity Jordan block + two reciprocal real pairs, the second one weak
    M = np.diag([1.0, 1.0, 1.0 + 1.0e-4, 1.0 / (1.0 + 1.0e-4), -2.0, -0.5])
    M[0, 1] = 30.0
    dirs = monodromy_unstable_directions(M)
    assert [lam for lam, _xi in dirs] == pytest.approx([-2.0, 1.0 + 1.0e-4], rel=1e-12)
    assert [abs(xi[k]) for (_lam, xi), k in zip(dirs, (4, 2))] == pytest.approx([1.0, 1.0])


def test_manifold_legs_cross(model):
    plane = SectionPlane("y", 0.0, 1)
    legs = manifold_section_dataset(model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU,
                                    plane=plane, epsilon=1e-6,
                                    max_time_tu=60.0, escape_radius_du=20.0)
    assert {L.branch for L in legs} == {"unstable_plus", "unstable_minus",
                                        "stable_plus", "stable_minus"}
    for L in legs:
        assert L.group == "manifold"
        assert L.n_returns >= 1
        assert max(abs(r) for r in L.plane_residual) < PLANE_RESIDUAL_BOUND
    x_orbit = LYAPUNOV_STATE[0]
    for L in legs:
        if L.branch.startswith("unstable"):
            assert abs(L.states[-1][0] - x_orbit) > 1.0e-3


def _orbit_distance(model):
    """Distance from a state to the Lyapunov orbit, over 4001 samples of one
    period (sample spacing ~1e-7 DU, far below the 1e-5 bound below)."""
    import numpy as np
    from scipy.integrate import solve_ivp

    from orbitopt.astro.cr3bp import equations_of_motion
    orbit = solve_ivp(lambda _t, s: equations_of_motion(s, model.mu),
                      (0.0, LYAPUNOV_PERIOD_TU), LYAPUNOV_STATE, method="DOP853",
                      rtol=1e-13, atol=1e-14,
                      t_eval=np.linspace(0.0, LYAPUNOV_PERIOD_TU, 4001)).y.T
    return lambda s: float(np.min(np.linalg.norm(orbit - np.asarray(s), axis=1)))


def test_stable_legs_flow_forward_onto_the_orbit(model):
    """The defining property of W^s: the FORWARD flow of a stable-leg
    crossing reaches the orbit. A crossing at epoch ``t_k`` (on the leg's
    own time axis, where the seed sits at ``t = 0``) is propagated forward
    by ``|t_k|`` and must land within 10 * epsilon of the orbit, from a
    crossing 1e-2 DU or more away. Crossings up to 30 TU back keep the
    integration error of that forward arc well under the bound; further
    back the chaotic transit amplifies it."""
    eps = 1e-6
    legs = manifold_section_dataset(model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU,
                                    plane=SectionPlane("y", 0.0, 1), epsilon=eps,
                                    max_time_tu=40.0, escape_radius_du=20.0)
    dist = _orbit_distance(model)
    integ = CR3BPIntegrator(rtol=1e-13, atol=1e-14)
    for L in (L for L in legs if L.branch.startswith("stable")):
        far = [(t, s) for t, s in zip(L.times_tu, L.states)
               if abs(t) <= 30.0 and dist(s) > 1e-2]
        assert len(far) >= 2, L.branch
        for t, s in far:
            end = integ.propagate(model, s, t, t + abs(t)).states[-1]
            assert dist(end) < 10.0 * eps, (L.branch, t, dist(s), dist(end))
        # the seed epoch closes the leg: every crossing precedes it
        assert L.times_tu[-1] <= 0.0


def test_manifold_needs_a_perpendicular_crossing(model):
    # off the symmetry plane R(orbit) need not be the orbit, so the
    # mirrored legs would not be its stable manifold
    off = (LYAPUNOV_STATE[0], 0.0, 0.0, 1e-6, LYAPUNOV_STATE[4], 0.0)
    with pytest.raises(PoincareSectionError):
        manifold_section_dataset(model, off, LYAPUNOV_PERIOD_TU)


def test_manifold_dataset_roundtrip(model):
    plane = SectionPlane("y", 0.0, 1)
    legs = manifold_section_dataset(model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU,
                                    plane=plane, max_time_tu=30.0)
    ds = PoincareSectionDataset(
        system_id="earth-moon", mu=model.mu, plane=plane, jacobi_c=C_ORBIT,
        integrator=CR3BPIntegrator(rtol=1e-13, atol=1e-14).integrator_spec,
        trajectories=tuple(legs), max_time_tu=30.0, max_returns=100000,
        track_deviation=False, provenance=Provenance("pytest"))
    doc = json.loads(ds.to_json_text())
    back = poincare_from_document(doc)
    assert back.n_points == ds.n_points
    assert back.max_plane_residual == ds.max_plane_residual


# -- strict-JSON artifact ------------------------------------------------------

def test_artifact_is_strict_json_and_roundtrips(grid_dataset, tmp_path):
    text = grid_dataset.to_json_text()
    assert "NaN" not in text and "Infinity" not in text
    path = tmp_path / "section.json"
    path.write_text(text, encoding="utf-8")
    back = read_json_dataset(path)
    assert back.n_points == grid_dataset.n_points
    assert back.max_plane_residual == grid_dataset.max_plane_residual
    assert back.max_jacobi_deviation == grid_dataset.max_jacobi_deviation
    for a, b in zip(sorted(grid_dataset.trajectories, key=lambda t: t.trajectory_id),
                    sorted(back.trajectories, key=lambda t: t.trajectory_id)):
        assert a.states == b.states and a.times_tu == b.times_tu


def test_artifact_validates_against_schema(grid_dataset):
    # the loader runs the same schema; this pins the artifact against it
    # directly so a schema edit that rejects a good artifact fails here
    import jsonschema
    from importlib import resources
    from orbitopt.astro.poincare import POINCARE_SCHEMA_FILE
    schema = json.loads(resources.files("orbitopt").joinpath(
        "schemas", POINCARE_SCHEMA_FILE).read_text(encoding="utf-8"))
    jsonschema.validate(json.loads(grid_dataset.to_json_text()), schema)


def test_loader_recomputes_not_trusts(grid_dataset):
    doc = json.loads(grid_dataset.to_json_text())
    tampered = json.loads(grid_dataset.to_json_text())
    traj0 = tampered["trajectories"][0]
    import base64
    import struct
    pay = traj0["payload"]["float64le_base64"]
    states = base64.b64decode(pay["states"])
    words = list(struct.unpack("<12d", states[:96]))
    words[3] += 1e-6  # nudge one state's vx: C and residual both move
    traj0["payload"]["float64le_base64"]["states"] = base64.b64encode(
        struct.pack("<12d", *words) + states[96:]).decode()
    with pytest.raises(PoincareSectionError, match="jacobi"):
        poincare_from_document(tampered)
    assert doc is not None


def test_observed_ledger_must_match(grid_dataset):
    doc = json.loads(grid_dataset.to_json_text())
    doc["observed"]["n_points"] += 1
    with pytest.raises(PoincareSectionError, match="observed"):
        poincare_from_document(doc)


def test_provenance_and_terminations_present(grid_dataset):
    doc = json.loads(grid_dataset.to_json_text())
    assert doc["provenance"]["generated_by"]
    assert {t.terminate for t in grid_dataset.trajectories} <= set(TERMINATIONS)


# -- the chart layer, offscreen ----------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_charts_render_from_dataset(qapp, grid_dataset):
    from orbitopt.viz.poincare import PoincareSectionChart, PoincareSectionChart3D
    w = PoincareSectionChart(grid_dataset, color_mode="deviation")
    w.resize(900, 620)
    img = w.grab().toImage()
    assert (img.width(), img.height()) == (900, 620)
    # some plotted ink: at least one pixel is a ramp colour, not background
    seen = set()
    for x in range(0, 900, 7):
        for y in range(0, 620, 7):
            seen.add(img.pixelColor(x, y).name())
    assert len(seen) >= 3  # background, grid line/ink, ramp or ink points
    w.set_color_mode("escape_time")
    w.grab()
    w3 = PoincareSectionChart3D(grid_dataset)
    w3.resize(700, 500)
    assert w3.grab().toImage().width() == 700


def test_chart_argument_validation(qapp, grid_dataset):
    from orbitopt.viz.poincare import PoincareSectionChart
    with pytest.raises(ValueError, match="colour mode"):
        PoincareSectionChart(grid_dataset, color_mode="hue")
    with pytest.raises(ValueError, match="non-empty"):
        PoincareSectionChart(grid_dataset).set_dataset(None)
