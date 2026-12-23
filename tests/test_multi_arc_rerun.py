"""``PropagationResult.rerun`` repeats the propagation it belongs to, so the
report's step-convergence check compares two runs of the same dynamics."""
from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("tudatpy")

from orbitopt.hifi.tudat_propagate import (  # noqa: E402
    propagate_multi_arc, propagate_two_body_leg, propagation_report_section)

MU = 3.986004418e14
R_E = 6378137.0
R0 = R_E + 400e3
V0 = math.sqrt(MU / R0)
GRAVITY = {"gravitational_parameter": MU, "reference_radius": R_E, "j2": 1.08262668e-3}
DRAG = {"atmosphere": {"surface_density_kg_m3": 2.803e-12 * math.exp(400.0 / 58.5),
                       "scale_height_m": 58.5e3, "body_radius_m": R_E},
        "ballistic_coefficient_m2_per_kg": 0.02}


def leo_run(**overrides):
    kw = dict(perturbing_bodies=("Earth",), earth_spherical_harmonic=(2, 0),
              central_gravity=GRAVITY, drag=DRAG)
    kw.update(overrides)
    return propagate_multi_arc((R0, 0.0, 0.0), (0.0, 0.6 * V0, 0.8 * V0), 0.0,
                               [{"type": "coast", "duration": 21600.0}], **kw)


def miss_m(a, b):
    return float(np.linalg.norm(a.final_state[:3] - b.final_state[:3]))


@pytest.mark.parametrize("setting", [
    {}, {"drag": None}, {"earth_spherical_harmonic": None}, {"central_gravity": None},
    {"perturbing_bodies": ("Earth", "Moon")}, {"frame": "J2000"}, {"integrator": "rk4"},
    {"step_size": 20.0, "integrator": "rk4"}, {"rtol": 1e-7, "atol": 1.0},
], ids=str)
def test_rerun_without_overrides_repeats_the_run(setting):
    run = leo_run(**setting)
    assert np.array_equal(run.rerun().final_state, run.final_state)


def test_two_body_leg_rerun_repeats_the_run():
    run = propagate_two_body_leg((1.5e11, 0.0, 0.0), (0.0, 3.0e4, 0.0), 86400.0 * 30,
                                 perturbing_bodies=("Sun", "Jupiter"), step_size=7200.0,
                                 departure_epoch_ephemeris_seconds=7.0e8, integrator="rk4")
    assert np.array_equal(run.rerun().final_state, run.final_state)


def test_drag_run_report_converges_and_keeps_a_drag_free_two_body_reference():
    run = leo_run()
    assert miss_m(run, leo_run(drag=None)) > 500.0  # drag matters on this arc
    assert miss_m(run, run.rerun(rtol=1e-14, atol=1e-9)) < 1.0
    section = propagation_report_section(run, "leo")
    assert section["integrator"]["convergence"]["converged"]
    assert section["conservation"]["two_body_reference"]["within_tolerance"]
