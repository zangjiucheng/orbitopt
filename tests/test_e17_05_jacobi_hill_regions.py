"""E17-05: Jacobi integral conservation, zero-velocity boundaries, Hill regions.

The acceptance criteria this file is written against: the regime
classification must match the L1-L5 critical Jacobi thresholds exactly, the
extracted zero-velocity boundary must satisfy ``|2*Omega - C| < 1e-12`` at
every vertex, and a propagated trajectory must never intrude into the
forbidden region while the conservation drift is recorded in a sealed
artifact.

Three calibrations behind the constants below (Earth-Moon mass ratio):

* The critical values were solved here, not copied: collinear libration
  points to machine precision by bracketed Newton, so the thresholds are
  bit-identical to the literals below. ``C(L4/L5)`` is exactly 3 by the
  analytic geometry of the equilateral points.
* ``2*Omega`` on the plane has its global minimum ``3.0`` at the
  triangular points, not at L3: between ``C = 3`` and ``C(L3)`` the only
  forbidden pockets on the plane are the two around L4/L5, and they
  connect nothing -- the plane stays one realm below ``C(L3)``, which is
  what the flood-fill test checks independently of the classification.
* The realm counts 3/2/1/1/1 were flood-filled over the sign grid at
  every ladder energy; the test re-derives them from the grid, so the
  classification is verified against geometry rather than asserted twice.
"""
from __future__ import annotations

import pytest

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    jacobi_constant,
    jacobi_drift as cr3bp_jacobi_drift,
    pseudo_potential,
    pseudo_potential_gradient,
)
from orbitopt.astro.hill_regions import (
    HILL_REGIMES,
    HillRegionError,
    classify_hill_region,
    collinear_libration_x,
    critical_jacobi_values,
    equilibrium_artifacts,
    forbidden_intrusion,
    jacobi_drift_report,
    libration_point_coordinates,
    pseudo_potential_residual,
    sign_grid_plane,
    zero_velocity_curves,
    zero_velocity_surface,
)
from orbitopt.astro.multibody import (
    EquilibriumArtifact,
    Provenance,
    system_from_preset,
)

EARTH_MOON = system_from_preset("earth-moon")
MODEL = CR3BPModel(EARTH_MOON)
MU = MODEL.mu
assert MU == 0.01215058426722356

C_L1 = 3.200344052939564
C_L2 = 3.1841633979425685
C_L3 = 3.0241500969080914
C_L45 = 3.0

LYAPUNOV_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
LYAPUNOV_PERIOD_TU = 3.373258537923

VERTICAL_TOL = 1.0e-12


def _flood_realms(signs) -> int:
    """4-connected components of the allowed cells (1) of a sign grid."""
    nx = len(signs)
    ny = len(signs[0])
    seen = [[False] * ny for _ in range(nx)]
    count = 0
    for i0 in range(nx):
        for j0 in range(ny):
            if signs[i0][j0] != 1 or seen[i0][j0]:
                continue
            count += 1
            stack = [(i0, j0)]
            seen[i0][j0] = True
            while stack:
                i, j = stack.pop()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if 0 <= a < nx and 0 <= b < ny and signs[a][b] == 1 \
                            and not seen[a][b]:
                        seen[a][b] = True
                        stack.append((a, b))
    return count


@pytest.fixture(scope="module")
def critical() -> "critical_jacobi_values":
    return critical_jacobi_values(MU)


# -- acceptance criterion 1: thresholds and regimes ------------------------


def test_critical_thresholds_are_the_calibrated_constants(critical):
    assert critical.c_l1 == C_L1
    assert critical.c_l2 == C_L2
    assert critical.c_l3 == C_L3
    assert critical.c_l45 == C_L45
    assert critical.c_l1 > critical.c_l2 > critical.c_l3 > critical.c_l45


def test_libration_points_equilibrate_and_match_geometry(critical):
    for point in ("L1", "L2", "L3"):
        x = collinear_libration_x(point, MU)
        assert x == getattr(critical, "x_" + point.lower())
        gx, gy, gz = pseudo_potential_gradient(x, 0.0, 0.0, MU)
        assert abs(gx) < 1.0e-14 and abs(gy) < 1.0e-15 and abs(gz) < 1.0e-15
    pts = libration_point_coordinates(MU)
    for point in ("L1", "L2", "L3"):
        assert pts[point] == (getattr(critical, "x_" + point.lower()), 0.0, 0.0)
    for point in ("L4", "L5"):
        p = pts[point]
        assert p[0] == 0.5 - MU
        assert abs(abs(p[1]) - 0.75 ** 0.5) < 1.0e-16 and p[2] == 0.0
        assert abs(pseudo_potential(p[0], p[1], 0.0, MU) - 1.5) < 1.0e-15


def test_equilibrium_artifacts_seal_with_critical_values(critical):
    arts = equilibrium_artifacts(critical, "e17-05-librations", "earth-moon")
    assert sorted(arts) == ["L1", "L2", "L3", "L4", "L5"]
    for point, art in arts.items():
        assert isinstance(art, EquilibriumArtifact)
        assert art.artifact_id == f"e17-05-librations-{point.lower()}"
        assert art.jacobi_c == (critical.c_l1 if point == "L1" else
                               critical.c_l2 if point == "L2" else
                               critical.c_l3 if point == "L3" else critical.c_l45)
        assert art.residual_norm < 1.0e-12


@pytest.mark.parametrize("c,regime,realms", (
    (3.25, "realm_three", 3),
    (3.19, "l1_neck_open", 2),
    (3.10, "l2_neck_open", 1),
    (3.02, "l3_neck_open", 1),
    (2.90, "l45_neck_open", 1),
))
def test_regime_ladder(c, regime, realms):
    cls = classify_hill_region(c, MU)
    assert cls.regime == regime
    assert cls.planar_realms == realms
    assert cls.regime in HILL_REGIMES
    ladder = [cls.l1_open, cls.l2_open, cls.l3_open, cls.l45_open]
    assert ladder == sorted(ladder, reverse=True)
    assert cls.gateway_l1 == cls.l1_open
    assert cls.gateway_l2 == cls.l2_open
    assert cls.to_document()["planar_realms"] == realms


@pytest.mark.parametrize("c", (3.25, 3.19, 3.10, 3.02, 2.90))
def test_flood_fill_realms_match_classification(c):
    signs = sign_grid_plane((-2.6, 2.6), (-2.6, 2.6), 201, 201, MU, c)
    assert _flood_realms(signs) == classify_hill_region(c, MU).planar_realms


@pytest.mark.parametrize("c, regime, realms", ((3.9, "l1_neck_open", 2), (3.6, "l3_neck_open", 1)))
def test_equal_mass_system_classifies(c, regime, realms):
    """mu = 0.5 (the Copenhagen problem) is inside the accepted (0, 0.5]:
    by symmetry C(L2) == C(L3), so the L2 and L3 necks open together."""
    critical = critical_jacobi_values(0.5)
    assert critical.c_l2 == pytest.approx(critical.c_l3, abs=1e-15)
    assert critical.to_document()["ordering_verified"]
    cls = classify_hill_region(c, 0.5)
    assert (cls.regime, cls.planar_realms) == (regime, realms)
    signs = sign_grid_plane((-2.6, 2.6), (-2.6, 2.6), 201, 201, 0.5, c)
    assert _flood_realms(signs) == realms


def test_thresholds_are_classified_at_the_threshold(critical):
    for c_crit, regime, name, attr in ((C_L1, "l1_neck_open", "L1", "c_l1"),
                                        (C_L2, "l2_neck_open", "L2", "c_l2"),
                                        (C_L3, "l3_neck_open", "L3", "c_l3"),
                                        (C_L45, "l45_neck_open", "L4/L5", "c_l45")):
        assert c_crit == getattr(critical, attr)
        cls = classify_hill_region(c_crit, MU)
        assert cls.regime == regime
        assert cls.at_threshold == (name,)


# -- acceptance criterion 2: zero-velocity boundaries to 1e-12 --------------


@pytest.fixture(scope="module")
def curves():
    return {c: zero_velocity_curves(MU, c, nx=401, ny=401)
            for c in (3.25, 3.19, 3.10)}


@pytest.mark.parametrize("c,loops", ((3.25, 3), (3.19, 2), (3.10, 1)))
def test_zvc_counts_and_residual(curves, c, loops):
    zvc = curves[c]
    assert zvc.n_loops == loops
    assert zvc.max_boundary_residual < VERTICAL_TOL
    for loop in zvc.loops:
        assert loop[0] == loop[-1]
        assert len(loop) >= 5
        for x, y in loop:
            assert abs(pseudo_potential_residual(x, y, 0.0, MU, c)) < VERTICAL_TOL


def test_zvc_window_cut_is_refused():
    with pytest.raises(HillRegionError, match="window"):
        zero_velocity_curves(MU, 3.10, x_range=(-1.0, -0.4), y_range=(-0.8, 0.8))


def test_zvc_rejects_bad_arguments():
    with pytest.raises(HillRegionError):
        zero_velocity_curves(0.6, 3.1)
    with pytest.raises(HillRegionError):
        zero_velocity_curves(MU, 3.1, nx=1, ny=401)


def test_zvs_l3_blob_residual_and_closed_mesh():
    surf = zero_velocity_surface(MU, 3.10, x_range=(-1.6, -0.2), y_range=(-1.0, 1.0),
                                 z_range=(-0.8, 0.8), nx=41, ny=41, nz=33)
    assert surf.n_triangles > 100
    assert surf.max_boundary_residual < VERTICAL_TOL
    for x, y, z in surf.vertices:
        assert abs(pseudo_potential_residual(x, y, z, MU, 3.10)) < VERTICAL_TOL
    # a manifold-with-boundary mesh: every edge in at most two triangles,
    # and every boundary edge lies flat on one face of the extraction box
    edge_counts = {}
    for a, b, cc in surf.triangles:
        for e in ((a, b), (b, cc), (cc, a)):
            key = tuple(sorted(e))
            edge_counts[key] = edge_counts.get(key, 0) + 1
    lo_hi = [surf.x_range, surf.y_range, surf.z_range]
    for (a, b), k in edge_counts.items():
        assert k in (1, 2)
        if k == 1:
            for v in (a, b):
                assert any(abs(surf.vertices[v][q] - lo_hi[q][s]) < 1.0e-15
                           for q in range(3) for s in (0, 1))


def test_zvs_rejects_bad_arguments():
    with pytest.raises(HillRegionError):
        zero_velocity_surface(MU, 3.10, nx=1)


# -- acceptance criterion 3: no forbidden crossings, drift in the artifact --


def test_period_arc_never_enters_forbidden_region_and_drift_seals():
    integrator = CR3BPIntegrator(method="DOP853", rtol=1.0e-12, atol=1.0e-12,
                                 nodes=400)
    traj = integrator.propagate(MODEL, LYAPUNOV_STATE, 0.0, LYAPUNOV_PERIOD_TU)
    report = jacobi_drift_report(traj.states, MU)
    assert report.max_abs_drift < VERTICAL_TOL
    assert report.max_abs_drift == cr3bp_jacobi_drift(traj.states, MU)
    assert report.max_relative_drift == report.max_abs_drift / abs(report.c_reference)
    assert forbidden_intrusion(traj.states, MU) < VERTICAL_TOL
    artifact = traj.to_artifact("e17-05-period-arc", MODEL,
                                Provenance(generated_by="test_e17_05"))
    assert artifact.jacobi_drift == report.max_abs_drift
    assert artifact.jacobi_drift < VERTICAL_TOL
    assert artifact.jacobi_c[0] == report.c_reference


def test_fabricated_state_inside_the_hill_forbiddens_is_caught():
    fabricated = [(1.1556821602818914, 0.0, 1.0, 0.0, 0.0, 0.0)]
    assert forbidden_intrusion(fabricated, MU, c_reference=C_L2) > 0.1


def test_drift_report_rejects_short_history():
    with pytest.raises(HillRegionError):
        jacobi_drift_report([LYAPUNOV_STATE], MU)
