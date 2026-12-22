"""Export a scrubbable SceneData document (see orbitopt.viz.scene) for the
GOES-style launch-to-GEO campaign: the real Atlas V/Centaur launch-to-GTO
profile (docs/goes_gto_geo_mission_plan.md Section 2), followed by the
apogee-raising campaign optimized by
orbitopt.problems.geo_raising.GeoRaisingProblem -- the Earth-centered analog of
mission_timeline.py, and a new mission in the Mission Control app.

The screening optimizer produces an impulsive burn *schedule* (target
perigee/inclination after each burn), not a propagated state history, so
this module turns that schedule into an actual trajectory by real
numerical integration (tudatpy, via verify.tudat_propagate.ReusableCoastPropagator,
Earth point-mass gravity only -- matching the optimizer's own idealized
two-body physics, so the flown (a, e, i) at each burn matches the schedule
exactly) rather than hand-assembling idealized Keplerian arcs and hoping
consecutive ones land on the same point. Position is therefore exactly
continuous everywhere (only velocity jumps, at the instant of each
impulsive burn) -- including through the prepended launch segment, which
an earlier version of this module got wrong in three successive ways
(flying through Earth between arcs; landing on the same side but at the
wrong radius; landing at the right radius but the wrong angle) before
switching to this real-propagation approach.

Every burn here is *apsis-preserving*: it fires exactly at one apsis
(perigee or apogee) of the current orbit, changes only the OTHER apsis'
radius plus inclination, and leaves the current apsis' radius (hence its
position, on the shared x-axis by this module's own perigee/apogee
convention) untouched. This isn't just convenient -- it's load-bearing:
a single-impulse inclination change only cleanly maps to a *global*
(equator-referenced) inclination if it fires at a node (an equatorial
crossing -- see docs/goes_gto_geo_mission_plan.md Section 6, open
question #1, which flags this as the screening model's own assumption).
Every orbit here has its apse line on the x axis, so its only two nodes
ARE its two apsides -- apsis-preserving burns keep the untouched apsis
(hence the line of nodes itself) fixed, so every later burn is still
firing at a real node too. An earlier version of this module used a more
general (non-apsis-preserving) burn formula for burn 3 -- it hit the
right terminal (a, e, i) for that one burn, but the resulting orbit's
apogee (where the *next* burn fires) was no longer a node, so every LAE
burn after it silently missed its target inclination by a growing amount.
Confirmed by direct comparison against the optimizer's own schedule, not
assumed correct.

Positions are Earth-centered km. Every coast targets the next apsis
exactly (a full or half Kepler period, not each burn's own real
documented elapsed time -- e.g. burn 2 really fires ~32 min after
insertion, not one full ~91.6-minute parking-orbit lap later), which is
what apsis-preserving burns require -- narrated in each event's own note,
not silently different from the mission plan's own timeline. The LAE
campaign's timeline is still the *consecutive-apogee* lower bound (each
orbit flown back-to-back, no
skipped apogees for orbit determination) -- noted in the subtitle.
"""
from __future__ import annotations

import time

import numpy as np

from orbitopt.bodies import (
    body_fixed_to_eclipj2000_matrix,
    earth_body_fixed_to_eclipj2000,
    mjd2000_from_date,
)
from orbitopt.model_fidelity import (
    NOT_MODELLED_DRAG,
    NOT_MODELLED_IMPULSIVE_BURNS,
    NOT_MODELLED_POINT_MASS_GRAVITY,
    NOT_MODELLED_RELATIVITY,
    NOT_MODELLED_SRP,
    NOT_MODELLED_THIRD_BODIES,
)
from orbitopt.optimize.runner import run_optimization
from orbitopt.pipeline.pipeline import CONSTRAINTS, OPTIMIZE, REFINE, SEARCH, VERIFY, StageRecorder
from orbitopt.problems.geo_raising import (
    GeoRaisingProblem,
    MU_EARTH_KM3_S2,
    single_impulse_geo_insertion_ms,
)
from orbitopt.verify import report as verification_report
from orbitopt.verify.geo_insertion import verify_geo_raising
from orbitopt.verify.tudat_propagate import ReusableCoastPropagator
from orbitopt.viz.scene import (
    COLOR,
    RADIUS_DISPLAY,
    ROTATION_PERIOD_HOURS,
    TEXTURE,
    body_entry,
    phase_spans,
    scene_document,
)

# gto_apogee_km only feeds single_impulse_geo_insertion_ms's closed form below --
# GeoRaisingProblem always models the shared burn apogee at r_geo (see the
# "known floor" note in problems/geo_raising.py), so it isn't a constructor
# parameter of the problem itself.
GOES_GTO = dict(gto_perigee_km=8108.0, gto_apogee_km=35286.0, gto_inclination_deg=10.6)
GEO_RAISING_KWARGS = {k: v for k, v in GOES_GTO.items() if k != "gto_apogee_km"}
APOGEE_DWELL_S = 41 * 60

# Real Atlas V SLC-41 pad geodetic coordinates (Cape Canaveral SFS).
# Longitude orients the exported trajectory (see _launch_site_rotation);
# latitude isn't fed to that rotation (see its docstring) -- it's already
# represented by PARKING_ORBIT's inclination, which was chosen to match it.
LAUNCH_SITE_LATITUDE_DEG = 28.5721
LAUNCH_SITE_LONGITUDE_DEG = -80.5853
# Illustrative liftoff date -- matches mission_timeline.py's Artemis II and
# verify.geo_insertion.verify_geo_raising's own default, so every mission in
# the app nominally happens around the same near-future date, not because
# any of these dates are individually meaningful.
DEFAULT_LAUNCH_EPOCH_MJD2000 = mjd2000_from_date(2026, 8, 1)


def _launch_site_rotation(lon_deg, mjd2000):
    """Rigid rotation from this module's internal local convention (+x =
    the apsis/launch-site-longitude reference direction, +z = the
    orbital-plane-tilt reference) to real ECLIPJ2000 inertial directions,
    at a real liftoff epoch -- so the exported trajectory actually launches
    from the real geographic site (previously: an arbitrary, unrelated-to-
    reality fixed +x axis, confirmed by rendering to land over open ocean
    near the equator, nowhere near Florida) and every inclination in this
    module is measured relative to Earth's REAL equator (previously:
    ECLIPJ2000's own z axis, the ECLIPTIC pole -- ~23.4 degrees away from
    Earth's real spin axis, a second, related error since every GOES
    orbital element used here (28.15 deg parking-orbit inclination, 10.6
    deg injection, GEO's i=0, ...) is a real published number relative to
    Earth's equator, not the ecliptic).

    Only longitude, not the launch site's full geodetic position, feeds
    this rotation: +x targets a point on Earth's real equator at the launch
    site's longitude, since the latitude offset is already what the
    parking orbit's own inclination (chosen to match the launch site's
    latitude, see LAUNCH_SITE_LATITUDE_DEG / PARKING_ORBIT) represents --
    folding latitude in here too would double-count it. +z targets Earth's
    real north pole (IAU_Earth's own +z), exactly orthogonal to any
    equatorial +x by construction, so together they form a valid rotation
    with y = z cross x.
    """
    lon_rad = np.radians(lon_deg)
    x_ecef_equatorial = np.array([np.cos(lon_rad), np.sin(lon_rad), 0.0])
    z_ecef_pole = np.array([0.0, 0.0, 1.0])
    x_target = earth_body_fixed_to_eclipj2000(x_ecef_equatorial, mjd2000)
    z_target = earth_body_fixed_to_eclipj2000(z_ecef_pole, mjd2000)
    y_target = np.cross(z_target, x_target)
    return np.column_stack([x_target, y_target, z_target])




EARTH_RADIUS_KM = 6378.0

# Real Atlas V 541 / GOES-16 launch-to-GTO profile (docs/goes_gto_geo_mission_plan.md
# Section 2 -- the well-documented, sourced launch-vehicle elements, not the
# "[illus.]"-flagged spacecraft-phase ones). Liftoff/ascent (T0 to ~T+5 min:
# SRB burn, staging, powered flight to parking-orbit insertion) is real but
# isn't a coast/burn a two-body propagator can represent -- not drawn, same
# as mission_timeline.py's Artemis scene, which likewise starts its trail
# already in orbit, not at the pad; flagged with an event note instead of
# silently vanishing from the story. Every burn below fires exactly at an
# apsis (see the module docstring for why that's load-bearing, not just
# tidy), so each coast targets the next apsis exactly (one Kepler period,
# not the ~32 min the real Centaur burn 2 actually waits -- it fires at an
# equatorial node that isn't quite this orbit's own perigee/apogee, a gap
# already flagged as illustrative in the mission plan itself, Section 2).
# Burn 2's own perigee (167 km, not the real ~187) and burn 3's own apogee
# (see compute_and_export_geo_mission) are likewise kept at whatever this
# module's own preceding apsis already is, an apsis-preservation
# simplification -- see the module docstring for why that's
# load-bearing, not just tidy.
PARKING_ORBIT = dict(perigee_km=167.0, apogee_km=541.0, inclination_deg=28.15)
TRANSFER_ORBIT_APOGEE_KM = 32716.0
TRANSFER_ORBIT_INCLINATION_DEG = 25.68


def _apsis_state_km(r_km, incl_rad, other_apsis_km, sign, mu=MU_EARTH_KM3_S2):
    """Position (km) and velocity (km/s) at an apsis of radius r_km (this
    module's convention: perigee/apogee always on the +/-x axis, plane
    tilted incl_rad about x), given the OTHER apsis' radius (for vis-viva).
    sign=+1 for the periapsis-side apsis (+x, prograde tangential velocity
    in +y-ish), sign=-1 for the apoapsis-side one (-x, velocity reversed)."""
    a = 0.5 * (r_km + other_apsis_km)
    speed = np.sqrt(mu * (2.0 / r_km - 1.0 / a))
    pos = np.array([sign * r_km, 0.0, 0.0])
    vel = sign * speed * np.array([0.0, np.cos(incl_rad), np.sin(incl_rad)])
    return pos, vel


def _apsis_burn_km_s(r_vec_km, v_vec_km_s, other_apsis_new_km, target_incl_rad, mu=MU_EARTH_KM3_S2):
    """Post-burn velocity (km/s) for an apsis-preserving burn: the current
    position (assumed to already be an apsis -- r_vec_km . v_vec_km_s ~ 0)
    stays exactly as-is; only the OTHER apsis' radius (hence orbit shape)
    changes, and the plane tilts to reach ``target_incl_rad`` exactly (an
    ABSOLUTE inclination, not a delta from the current one -- computing the
    rotation angle from the CURRENT state's own actual inclination, fresh
    every call, rather than trusting a caller-tracked "previous" value, is
    what keeps a multi-burn chain from silently drifting: an earlier
    version took delta_incl_rad instead, and a caller loop that updated its
    own "current inclination" bookkeeping from the *schedule's* intended
    value rather than each burn's actually-achieved one baked in a small
    compounding error at every step -- confirmed by direct comparison
    against the optimizer's own per-burn schedule, not assumed).

    Tries both signs of the rotation and keeps whichever actually lands
    closer to target_incl_rad -- simpler and more robust than hand-deriving
    which sign is which, since (confirmed during development, not assumed)
    the correct sign flips between the +x and -x apsis for the exact same
    rotation formula: a rotation "around the local radial axis" reverses
    handedness when that axis itself reverses from perigee (+x) to apogee
    (-x).
    """
    r = np.linalg.norm(r_vec_km)
    r_hat = r_vec_km / r
    v_hat = v_vec_km_s / np.linalg.norm(v_vec_km_s)
    a_new = 0.5 * (r + other_apsis_new_km)
    speed_new = np.sqrt(mu * (2.0 / r - 1.0 / a_new))

    h_before = np.cross(r_vec_km, v_vec_km_s)
    incl_before_rad = np.arccos(np.clip(h_before[2] / np.linalg.norm(h_before), -1.0, 1.0))
    delta_incl_rad = incl_before_rad - target_incl_rad

    def rotated(sign):
        v_hat_new = v_hat * np.cos(sign * delta_incl_rad) + np.cross(r_hat, v_hat) * np.sin(sign * delta_incl_rad)
        return v_hat_new * speed_new

    def resulting_incl_rad(v_after):
        h = np.cross(r_vec_km, v_after)
        return np.arccos(np.clip(h[2] / np.linalg.norm(h), -1.0, 1.0))

    v_plus, v_minus = rotated(1.0), rotated(-1.0)
    err_plus = abs(resulting_incl_rad(v_plus) - target_incl_rad)
    err_minus = abs(resulting_incl_rad(v_minus) - target_incl_rad)
    return v_plus if err_plus <= err_minus else v_minus


def _kepler_period_s(a_km, mu=MU_EARTH_KM3_S2):
    return 2.0 * np.pi * np.sqrt(a_km ** 3 / mu)


def _geo_ring(r_geo_km, n=180):
    theta = np.linspace(0.0, 2.0 * np.pi, n)
    return np.stack([r_geo_km * np.cos(theta), r_geo_km * np.sin(theta), np.zeros_like(theta)], axis=1)


def _search_feasible_schedule(
    n_burns_min, n_burns_max, pop_size, generations, seed,
    gto_perigee_km, gto_inclination_deg, apogee_dwell_s,
    wet_mass_kg, dry_mass_kg, isp_s, thrust_n,
    target_longitude_deg, penalty_weight,
    recorder=None,
):
    """Search n_burns in [n_burns_min, n_burns_max] for the smallest burn
    count GeoRaisingProblem can satisfy within its own finite-burn delta-v
    cap, returning (problem, decision_vector, decoded_schedule) for the
    first feasible one. Factored out of _build_geo_mission so
    build_from_config (below) can also get at the raw problem/decision
    vector, which orbitopt.verify.geo_insertion.verify_geo_raising needs
    and a plain scene dict doesn't carry.

    wet_mass_kg/dry_mass_kg/isp_s/thrust_n/target_longitude_deg/
    penalty_weight are None-able: a None is simply omitted from the
    GeoRaisingProblem kwargs, so its own constructor defaults apply --
    single source of truth for those numbers instead of duplicating them
    here.

    ``recorder`` (orbitopt.pipeline.pipeline.StageRecorder) receives the constraints
    (finite-burn per-pass cap), search (burn-count sweep) and optimize (the
    winning PSO run) stage results.
    """
    recorder = StageRecorder() if recorder is None else recorder
    kwargs = dict(gto_perigee_km=gto_perigee_km, gto_inclination_deg=gto_inclination_deg)
    for key, value in (
        ("wet_mass_kg", wet_mass_kg), ("dry_mass_kg", dry_mass_kg),
        ("isp_s", isp_s), ("thrust_n", thrust_n),
        ("target_longitude_deg", target_longitude_deg), ("penalty_weight", penalty_weight),
    ):
        if value is not None:
            kwargs[key] = value

    with recorder.stage(CONSTRAINTS) as st:
        cap = GeoRaisingProblem(n_burns=2, **kwargs).max_dv_per_pass_ms(apogee_dwell_s)
        st.physical_model = {"name": "finite-burn per-apogee-pass delta-v cap", "fidelity": "analytic"}
        st.record_physics(
            assumptions=["per-pass dv cap = apogee dwell time x thrust/mass, the engine's finite-thrust budget"],
            limitations=["a budget check on the burn schedule; models no trajectory"],
        )
        st.candidates = [{"max_dv_per_burn_ms": float(cap), "apogee_dwell_s": float(apogee_dwell_s),
                          "n_burns_range": [n_burns_min, n_burns_max]}]

    search = recorder[SEARCH]
    search.physical_model = {"name": "impulsive two-body GTO->GEO apogee-burn campaign (GeoRaisingProblem)",
                             "fidelity": "two-body"}
    search.record_physics(
        assumptions=["all burns impulsive at a shared apogee taken at the GEO radius; GEO holds by construction",
                     "per-burn dv from the apogee velocity triangle; finite thrust enters only as the per-pass cap"],
        limitations=["coarse closed-form screening model: shared apogee at r_geo makes the total dv a lower bound; "
                    "the tudatpy re-fly is authoritative"],
        not_modelled=[NOT_MODELLED_POINT_MASS_GRAVITY, NOT_MODELLED_THIRD_BODIES,
                      NOT_MODELLED_SRP, NOT_MODELLED_DRAG, NOT_MODELLED_IMPULSIVE_BURNS],
    )
    search.notes.append("sweep n_burns upward; the first finite-burn-feasible PSO optimum wins")
    for n_burns in range(n_burns_min, n_burns_max + 1):
        problem = GeoRaisingProblem(n_burns=n_burns, max_dv_per_burn_ms=cap, **kwargs)
        t_run = time.perf_counter()
        x, f, _ = run_optimization(problem, pop_size=pop_size, generations=generations, seed=seed, verbose=False)
        dt = time.perf_counter() - t_run
        sched = problem.decode(x)
        overshoot = max(0.0, sched["max_burn_ms"] - cap)
        search.candidates.append({
            "n_burns": n_burns, "feasible": sched["feasible"], "dv_total_ms": sched["dv_total_ms"],
            "max_burn_ms": sched["max_burn_ms"], "selected": sched["feasible"],
        })
        if sched["feasible"]:
            search.convergence = {"converged": True, "n_burns": n_burns, "attempts": len(search.candidates)}
            opt = recorder.add_time(OPTIMIZE, dt)
            opt.physical_model = dict(search.physical_model)
            opt.record_physics(assumptions=search.assumptions, limitations=search.limitations,
                               not_modelled=search.not_modelled)
            opt.candidates = [{"n_burns": n_burns, "decision_vector": np.asarray(x).tolist(),
                               "fitness": float(np.ravel(f)[0]), "dv_total_ms": sched["dv_total_ms"],
                               "dv_per_burn_ms": sched["dv_per_burn_ms"], "selected": True}]
            opt.convergence = {"converged": True, "algorithm": "pso_gen", "population": pop_size,
                               "generations": generations, "seed": seed}
            opt.constraint_violations = {"finite_burn_cap_ms": overshoot}
            search.status = "completed"
            return problem, x, sched
        recorder.add_time(SEARCH, dt)
    search.convergence = {"converged": False, "attempts": len(search.candidates)}
    search.status = "failed"
    search.error = "no finite-burn-feasible schedule in the n_burns range"
    raise RuntimeError(
        f"No finite-burn-feasible GTO->GEO schedule within n_burns in [{n_burns_min}, {n_burns_max}]."
    )


def _build_geo_mission(
    seed=1,
    step_size_s=2.0,
    max_output_points=2500,
    *,
    scene_id="goes-gto-geo",
    title="GOES — GTO to GEO Raising",
    parking_orbit=None,
    transfer_orbit_apogee_km=None,
    transfer_orbit_inclination_deg=None,
    injection_orbit=None,
    apogee_dwell_s=None,
    wet_mass_kg=None,
    dry_mass_kg=None,
    isp_s=None,
    thrust_n=None,
    target_longitude_deg=None,
    penalty_weight=None,
    launch_epoch_mjd2000=None,
    n_burns_min=2,
    n_burns_max=6,
    pop_size=160,
    generations=150,
    points_per_arc=150,
    recorder=None,
):
    """Does the actual work for compute_and_export_geo_mission (see that
    function's docstring), additionally returning (problem, decision_vector,
    decoded_schedule) alongside the scene dict -- build_from_config (below)
    needs those for verify_geo_raising; compute_and_export_geo_mission
    itself just discards them to keep its own return type a plain scene
    dict, for missions.py compatibility.

    Every keyword-only parameter besides scene_id/title/n_burns_*/pop_size/
    generations/points_per_arc defaults to None and falls back to the real
    GOES-16 numbers this module has always used (PARKING_ORBIT, GOES_GTO,
    etc.) -- so the zero-argument call is unchanged. These parameters exist
    so orbitopt.pipeline.mission_config's config-driven path can override any of them
    from a user-edited YAML file instead of editing this source.

    ``launch_epoch_mjd2000`` (default DEFAULT_LAUNCH_EPOCH_MJD2000) is the
    real liftoff time used only to orient the exported trajectory -- see
    _launch_site_rotation -- against Earth's real rotational state then. It
    doesn't affect the campaign's own physics/optimization at all (those
    are orientation-independent, plain 2-body point-mass dynamics), only
    where in inertial space the whole rigid trajectory ends up pointing.
    """
    mu = MU_EARTH_KM3_S2
    launch_epoch_mjd2000 = DEFAULT_LAUNCH_EPOCH_MJD2000 if launch_epoch_mjd2000 is None else launch_epoch_mjd2000
    launch_rotation = _launch_site_rotation(LAUNCH_SITE_LONGITUDE_DEG, launch_epoch_mjd2000)
    parking_orbit = dict(PARKING_ORBIT if parking_orbit is None else parking_orbit)
    transfer_apogee = TRANSFER_ORBIT_APOGEE_KM if transfer_orbit_apogee_km is None else transfer_orbit_apogee_km
    transfer_incl_deg = (
        TRANSFER_ORBIT_INCLINATION_DEG if transfer_orbit_inclination_deg is None else transfer_orbit_inclination_deg
    )
    injection_orbit = dict(
        {
            "perigee_km": GOES_GTO["gto_perigee_km"],
            "apogee_km": GOES_GTO["gto_apogee_km"],
            "inclination_deg": GOES_GTO["gto_inclination_deg"],
        }
        if injection_orbit is None else injection_orbit
    )
    apogee_dwell_s = APOGEE_DWELL_S if apogee_dwell_s is None else apogee_dwell_s

    problem, x, sched = _search_feasible_schedule(
        n_burns_min=n_burns_min, n_burns_max=n_burns_max,
        pop_size=pop_size, generations=generations, seed=seed,
        gto_perigee_km=injection_orbit["perigee_km"],
        gto_inclination_deg=injection_orbit["inclination_deg"],
        apogee_dwell_s=apogee_dwell_s,
        wet_mass_kg=wet_mass_kg, dry_mass_kg=dry_mass_kg,
        isp_s=isp_s, thrust_n=thrust_n,
        target_longitude_deg=target_longitude_deg, penalty_weight=penalty_weight,
        recorder=recorder,
    )
    recorder = StageRecorder() if recorder is None else recorder
    refine_t0 = time.perf_counter()

    r_geo = problem.r_geo
    rp0 = problem.rp0
    i0 = problem.i0
    incl_after = np.radians(sched["inclination_after_deg"])
    rp_after = sched["perigee_after_km"]
    n_burns = sched["n_burns"]

    states_km = []
    epochs_s = []
    events = []
    burn_events = []
    t_cursor = 0.0

    # Build the tudat dynamical model (system-of-bodies + accelerations +
    # SPICE) ONCE and coast every arc through it, instead of the old one
    # propagate_multi_arc call per arc, which rebuilt that identical Earth
    # point-mass environment ~9 times per mission (its dominant cost). The
    # arcs can't be handed over as one sequence because each apsis burn below
    # is computed from the *numerically-propagated* end state of the previous
    # coast (see _apsis_burn_km_s calls), so this drives them one at a time --
    # byte-identical dynamics, setup paid once. Earth point mass only, matching
    # the campaign's own idealized two-body physics.
    propagator = ReusableCoastPropagator(
        central_body="Earth", perturbing_bodies=("Earth",), step_size=step_size_s,
    )

    def _propagate(r_km, v_km_s, duration_s):
        nonlocal t_cursor
        state_si = np.concatenate([np.asarray(r_km, float), np.asarray(v_km_s, float)]) * 1000.0
        epochs, states = propagator.coast(state_si, 0.0, duration_s)
        final = states[-1] / 1000.0
        last_epoch = float(epochs[-1])
        # step_size_s is fine (see the docstring's own precision note), so a
        # single arc can carry thousands of raw samples -- decimating each
        # arc to a FIXED point count here, not a shared budget divided
        # across the whole mission at the end, is what keeps a short-period
        # orbit (e.g. the ~91.6-minute parking orbit) visually smooth: a
        # single global end-of-mission decimation allocates points roughly
        # by each arc's raw SAMPLE COUNT, which scales with its *period*,
        # not its visual complexity -- so the near-GEO-period final arcs
        # would soak up most of a shared budget and the short, fast, small
        # early orbits would be left options-short enough to render as
        # visibly straight-line facets instead of a smooth curve.
        if len(states) > points_per_arc:
            keep = np.unique(np.linspace(0, len(states) - 1, points_per_arc).round().astype(int))
            states = states[keep]
            epochs = epochs[keep]
        states_km.append(states / 1000.0)
        epochs_s.append(epochs + t_cursor)
        t_cursor += last_epoch
        return final[:3], final[3:]

    events.append({
        "label": "Liftoff", "time": 0.0,
        "note": f"Atlas V 541 / Centaur from Cape Canaveral SLC-41 "
                f"({LAUNCH_SITE_LATITUDE_DEG:.2f}N, {-LAUNCH_SITE_LONGITUDE_DEG:.2f}W); "
                "ascent to parking-orbit insertion (SRB burn, staging, ~5 min) isn't "
                "itself drawn -- the trail starts already in orbit, same as the "
                "Artemis II scene.",
    })

    parking_rp = EARTH_RADIUS_KM + parking_orbit["perigee_km"]
    parking_ra = EARTH_RADIUS_KM + parking_orbit["apogee_km"]
    parking_i = np.radians(parking_orbit["inclination_deg"])
    r_km, v_km_s = _apsis_state_km(parking_rp, parking_i, parking_ra, sign=+1.0, mu=mu)
    events.append({
        "label": "Parking-orbit insertion", "time": 0.0,
        "note": f"Centaur burn 1 (~7 min 38 s) -- {parking_orbit['perigee_km']:.0f} x "
                f"{parking_orbit['apogee_km']:.0f} km, {parking_orbit['inclination_deg']:.2f} deg",
    })

    # Burn 2 (apsis-preserving, at parking perigee): raise apogee toward the
    # transfer orbit's, with the same plane change the real Centaur burn 2
    # does. Real burn 2 also nudges perigee 167->187 km; keeping THIS
    # apsis exactly fixed (167 km) is what keeps it -- and everything
    # downstream -- on a real node (see module docstring), a tradeoff for
    # a ~20 km perigee difference from the sourced figure.
    r_km, v_km_s = _propagate(r_km, v_km_s, _kepler_period_s(0.5 * (parking_rp + parking_ra), mu))
    transfer_ra = EARTH_RADIUS_KM + transfer_apogee
    transfer_i = np.radians(transfer_incl_deg)
    v_after = _apsis_burn_km_s(r_km, v_km_s, transfer_ra, transfer_i, mu=mu)
    burn_events.append((t_cursor, "Transfer-orbit injection",
                        f"Centaur burn 2 (~5 min 36 s) -- apsis-preserving: perigee stays "
                        f"{parking_orbit['perigee_km']:.0f} km (real burn 2 also nudges it to ~187 km; "
                        "kept fixed here so it -- and every later burn -- still fires at a real "
                        f"equatorial node, see module docstring), apogee -> {transfer_apogee:.0f} km, "
                        f"{transfer_incl_deg:.2f} deg",
                        r_km.tolist(), ((v_after - v_km_s) * 1000.0).tolist()))
    v_km_s = v_after

    # Coast to the transfer orbit's own apogee (a node, since perigee -- the
    # other apsis -- didn't move) -- burn 3a fires there.
    r_km, v_km_s = _propagate(r_km, v_km_s, _kepler_period_s(0.5 * (parking_rp + transfer_ra), mu) / 2.0)

    # Burn 3 (real Centaur burn 3, "apogee raise + plane cut") is split into
    # two apsis-preserving steps -- see module docstring for why a single
    # general (non-apsis) burn can't correctly hit both the target (a, e, i)
    # AND leave a node where the next burn needs one:
    #  3a, at the transfer orbit's apogee (preserved): raise perigee to the
    #      real GOES-16 injection perigee (rp0) and do the FULL plane cut.
    #  3b, at the resulting perigee (rp0, still a node since apogee didn't
    #      move at 3a): raise apogee the rest of the way to r_geo -- this
    #      is also where the GeoRaisingProblem "shared r_geo apogee"
    #      idealization (see that module's own docstring) actually starts,
    #      one step later than the real mission's own apogee (~35,286 km).
    v_after = _apsis_burn_km_s(r_km, v_km_s, rp0, i0, mu=mu)
    burn_events.append((t_cursor, "Apogee raise + plane cut (3a) / separation",
                        f"Centaur burn 3, part 1 of 2 -- apsis-preserving: apogee stays "
                        f"{transfer_apogee:.0f} km, perigee -> {injection_orbit['perigee_km']:.0f} km "
                        f"(matches the real GOES-16 injection exactly), {injection_orbit['inclination_deg']:.1f} deg "
                        "(the full plane cut happens here, in one step); spacecraft separates ~3.5 h "
                        "after liftoff.",
                        r_km.tolist(), ((v_after - v_km_s) * 1000.0).tolist()))
    v_km_s = v_after

    r_km, v_km_s = _propagate(r_km, v_km_s, _kepler_period_s(0.5 * (rp0 + transfer_ra), mu) / 2.0)
    v_after = _apsis_burn_km_s(r_km, v_km_s, r_geo, i0, mu=mu)
    burn_events.append((t_cursor, "Apogee raise (3b)",
                        f"Centaur-equivalent, part 2 of 2 -- apsis-preserving: perigee stays "
                        f"{injection_orbit['perigee_km']:.0f} km, apogee -> {r_geo - EARTH_RADIUS_KM:,.0f} km "
                        "(the geostationary radius -- vs. the real mission's own ~35,286 km injection "
                        "apogee, which then grows gradually across the first few LAE burns; this is "
                        "GeoRaisingProblem's own \"shared r_geo apogee\" screening-model idealization, "
                        "just made explicit as its own step here), no further plane change.",
                        r_km.tolist(), ((v_after - v_km_s) * 1000.0).tolist()))
    v_km_s = v_after

    r_km, v_km_s = _propagate(r_km, v_km_s, _kepler_period_s(0.5 * (rp0 + r_geo), mu) / 2.0)

    apogee_times = [t_cursor]  # burn k fires at the k-th apogee arrival
    for k in range(n_burns):
        v_after = _apsis_burn_km_s(r_km, v_km_s, rp_after[k], incl_after[k], mu=mu)
        burn_events.append((t_cursor, f"Apogee burn {k + 1}",
                            f"delta-v {np.linalg.norm((v_after - v_km_s) * 1000.0):.0f} m/s, "
                            f"perigee -> {rp_after[k]:,.0f} km, i -> {sched['inclination_after_deg'][k]:.1f} deg",
                            r_km.tolist(), ((v_after - v_km_s) * 1000.0).tolist()))
        v_km_s = v_after
        a_next = 0.5 * (rp_after[k] + r_geo)
        # Every pass -- including after the final burn -- coasts a full
        # period back to apogee: for the final burn this is what actually
        # reaches the circularized result (rp_after[-1] == r_geo by
        # construction) instead of leaving the last recorded trail point on
        # the previous, still-inclined orbit, and gives the animation a real
        # "arrived, going around GEO" payoff instead of stopping mid-burn.
        r_km, v_km_s = _propagate(r_km, v_km_s, _kepler_period_s(a_next, mu))
        if k < n_burns - 1:
            apogee_times.append(t_cursor)

    states_km = np.concatenate(states_km, axis=0)
    epochs_s = np.concatenate(epochs_s, axis=0)
    days = epochs_s / 86400.0

    # Refine = the launch profile + campaign re-flown as one continuously
    # propagated tudatpy trajectory; its terminal-state miss from the ideal
    # circular equatorial GEO is the fixed-step integration error estimate.
    final_r, final_v = states_km[-1, :3], states_km[-1, 3:]
    final_h = np.cross(final_r, final_v)
    refine = recorder.add_time(REFINE, time.perf_counter() - refine_t0)
    refine.physical_model = {"name": "tudatpy Earth point mass, adaptive RKDP 8(7) (dop853) integrator", "fidelity": "two-body",
                             "step_size_s": float(step_size_s)}
    refine.record_physics(
        assumptions=["the winning impulsive schedule re-flown as coast arcs under Earth's point mass; "
                     "the launch profile prepended as for the scene"],
        limitations=["terminal-state miss against ideal GEO measures integration error, not perturbation response "
                    "-- the verify stage runs the perturbed model"],
        not_modelled=[NOT_MODELLED_POINT_MASS_GRAVITY, NOT_MODELLED_THIRD_BODIES,
                      NOT_MODELLED_SRP, NOT_MODELLED_DRAG, NOT_MODELLED_IMPULSIVE_BURNS],
    )
    refine.candidates = [{"n_burns": int(n_burns), "duration_days": float(days[-1]),
                          "burns": len(burn_events), "selected": True}]
    refine.numerical_error = {
        "final_radius_error_km": float(abs(np.linalg.norm(final_r) - r_geo)),
        "final_inclination_deg": float(np.degrees(np.arccos(np.clip(final_h[2] / np.linalg.norm(final_h), -1, 1)))),
    }

    # Every position/velocity/delta-v vector so far is in this module's
    # local convention (see _launch_site_rotation) -- rotate the whole
    # rigid trajectory (position AND velocity columns) into real ECLIPJ2000
    # directions now, in one place, rather than threading the rotation
    # through every apsis/burn/coast call above. Valid because the
    # propagation itself (plain 2-body Earth point-mass) has no preferred
    # direction -- rotating the already-computed result is exactly
    # equivalent to having computed it in the rotated frame from the start.
    states_km[:, :3] = states_km[:, :3] @ launch_rotation.T
    states_km[:, 3:] = states_km[:, 3:] @ launch_rotation.T

    for burn_time_s, label, note, position, delta_v in burn_events:
        events.append({
            "label": label, "time": round(burn_time_s / 86400.0, 4), "note": note,
            "vector": {
                "position": [round(c, 1) for c in launch_rotation @ position],
                "deltaV": [round(c, 2) for c in launch_rotation @ delta_v],
            },
        })
    events.sort(key=lambda e: e["time"])
    events.append({"label": "GEO insertion", "time": round(float(days[-1]), 4),
                   "note": f"circular {r_geo:,.0f} km, i ~ 0 deg"})

    if len(states_km) > max_output_points:
        keep = np.unique(np.linspace(0, len(states_km) - 1, max_output_points).round().astype(int))
        spacecraft_positions = states_km[keep, :3].round(1).tolist()
        spacecraft_days = days[keep].round(4).tolist()
    else:
        spacecraft_positions = states_km[:, :3].round(1).tolist()
        spacecraft_days = days.round(4).tolist()

    geo_period_h = 2.0 * np.pi * np.sqrt(r_geo ** 3 / mu) / 3600.0
    single = single_impulse_geo_insertion_ms(
        gto_perigee_km=injection_orbit["perigee_km"],
        gto_apogee_km=injection_orbit["apogee_km"],
        gto_inclination_deg=injection_orbit["inclination_deg"],
    )

    bodies = [
        body_entry("earth", "Earth", COLOR["earth"], "planet",
                   radius_display=RADIUS_DISPLAY["earth"], position=[0.0, 0.0, 0.0],
                   texture=TEXTURE["earth"], radius=EARTH_RADIUS_KM,
                   rotation_period_hours=ROTATION_PERIOD_HOURS["earth"],
                   orientation_basis=body_fixed_to_eclipj2000_matrix(
                       "Earth", launch_epoch_mjd2000).tolist()),
        body_entry("geo", "GEO ring", "#2fa97a", "reference", radius_display=2.4,
                   orbit=(_geo_ring(r_geo) @ launch_rotation.T).round(1).tolist(), orbit_dashed=True,
                   position=(launch_rotation @ [float(r_geo), 0.0, 0.0]).round(1).tolist(),
                   info=[
                       {"label": "Radius", "value": f"{r_geo:,.0f} km"},
                       {"label": "Period", "value": f"{geo_period_h:.2f} h (1 sidereal day)"},
                       {"label": "Note", "value": "shared apogee — every apogee-raising burn fires here"},
                   ]),
        body_entry(
            "spacecraft", "GOES", COLOR["spacecraft"], "spacecraft",
            radius_display=RADIUS_DISPLAY["spacecraft"],
            trail={"times": spacecraft_days, "positions": spacecraft_positions},
            info=[
                {"label": "Apogee burns", "value": f"{n_burns} (min feasible)"},
                {"label": "Total delta-v (campaign)", "value": f"{sched['dv_total_ms']:.0f} m/s"},
                {"label": "1-impulse ideal (campaign)", "value": f"{single:.0f} m/s"},
                {"label": "Injection", "value": f"{injection_orbit['perigee_km']:.0f}x"
                                                 f"{injection_orbit['apogee_km']:.0f} km, "
                                                 f"{injection_orbit['inclination_deg']:.1f} deg"},
            ],
        ),
    ]

    scene = scene_document(
        scene_id=scene_id,
        title=title,
        subtitle="Real Atlas V/Centaur launch-to-transfer-orbit profile (GOES-16), continuously\n"
                 "propagated (Earth two-body, matching the campaign's own idealized physics) into an\n"
                 "optimized minimum finite-burn-feasible apogee-burn campaign to geostationary orbit.\n"
                 "Timeline is the consecutive-apogee lower bound for the campaign (a real campaign\n"
                 "skips apogees between burns over ~2 weeks); every burn fires exactly at an apsis, so\n"
                 "the launch segment's own coast durations are apsis-exact too, not each burn's real\n"
                 "documented elapsed time (see event notes).",
        distance_unit="km",
        central_body_id="earth",
        bodies=bodies,
        timeline={
            "unitLabel": "days",
            "min": 0.0,
            "max": round(float(days[-1]), 4),
            "events": events,
            "phases": _geo_phases(events, round(float(days[-1]), 4)),
        },
    )
    return scene, problem, x, sched


def _geo_phases(events, end):
    """Coast to the first apogee, the apogee-raising burn sequence (first to
    last burn), and the final coast after it."""
    burns = sorted(e["time"] for e in events if "vector" in e)
    if not burns:
        return phase_spans([("Coast", 0.0, end)])
    return phase_spans([
        ("Coast to first apogee", 0.0, burns[0]),
        ("Apogee-raising burns", burns[0], burns[-1], f"{len(burns)} burns at the shared apogee"),
        ("Final coast", burns[-1], end, "to GEO insertion"),
    ])


def compute_and_export_geo_mission(seed=1, step_size_s=2.0, max_output_points=2500, **kwargs) -> dict:
    """Optimize a GOES-like GTO->GEO raising campaign (minimum finite-burn-
    feasible burn count), fly the real Atlas V launch-to-GTO profile plus
    that campaign as one continuously-propagated trajectory, and export it
    as a SceneData document.

    Every keyword-only parameter besides seed/step_size_s/max_output_points
    (see _build_geo_mission) defaults to None (or, for the burn-count/
    optimizer/points knobs, to today's already-tuned values) and falls back
    to the real GOES-16 numbers this module has always used -- so the
    zero-argument call (the "goes" built-in mission, see missions.py) is
    unchanged. These parameters exist so orbitopt.pipeline.mission_config's
    config-driven path (see build_from_config below) can override any of
    them from a user-edited YAML file instead of editing this source.

    step_size_s=2.0 is an empirically-checked tradeoff, not a round-number
    guess: at 60s (tudat_propagate's usual default), the terminal GEO
    state's own fixed-step RK4 drift alone put it ~575 km off both its
    target radius and the equatorial plane -- large enough to be visibly
    wrong for a "circular, equatorial" ending. 10s got that down to ~84 km;
    2s to ~24 km (0.03% of r_geo, i.e. visually exact) for ~15s of total
    compute, the point this stopped being worth spending more time on.
    """
    scene, _problem, _x, _sched = _build_geo_mission(
        seed=seed, step_size_s=step_size_s, max_output_points=max_output_points, **kwargs
    )
    return scene


def build_from_config(config: dict, recorder=None) -> dict:
    """orbitopt.pipeline.mission_config adapter for mission.kind == "geo-raising":
    unpack a validated config dict into _build_geo_mission's parameters, run
    it, and -- unless verification.enabled is explicitly False -- re-fly the
    winning schedule through orbitopt.verify.geo_insertion.verify_geo_raising's
    high-fidelity (tudatpy, J2+J22+Sun/Moon) re-fly + final-burn targeter,
    appending a one-line pass/fail summary to the scene's subtitle. That's
    the "give the user a way to verify the result, not just the config"
    half of the config-driven mission workflow; the schema-validation half
    already happened before this function is ever called (see
    mission_config.build_scene_from_config).

    Reuses verify_geo_raising as-is rather than duplicating its physics --
    it already returns exactly the achieved-vs-target report a user would
    need to trust (or distrust) the optimizer's answer without reading any
    source code."""
    mission = config["mission"]
    launch = config.get("launch_profile", {})
    spacecraft = config.get("spacecraft", {})
    target = config.get("target", {})
    search = config.get("campaign_search", {})
    n_burns = search.get("n_burns", {})
    optimizer = search.get("optimizer", {})
    propagation = config.get("propagation", {})
    verification = config.get("verification", {})

    kwargs = dict(scene_id=mission["id"], title=mission["title"])
    if "parking_orbit" in launch:
        kwargs["parking_orbit"] = launch["parking_orbit"]
    if "transfer_orbit" in launch:
        kwargs["transfer_orbit_apogee_km"] = launch["transfer_orbit"]["apogee_km"]
        kwargs["transfer_orbit_inclination_deg"] = launch["transfer_orbit"]["inclination_deg"]
    if "injection_orbit" in launch:
        kwargs["injection_orbit"] = launch["injection_orbit"]
    if "apogee_dwell_minutes" in launch:
        kwargs["apogee_dwell_s"] = launch["apogee_dwell_minutes"] * 60.0
    if "launch_epoch_mjd2000" in launch:
        kwargs["launch_epoch_mjd2000"] = launch["launch_epoch_mjd2000"]
    for key in ("wet_mass_kg", "dry_mass_kg", "isp_s", "thrust_n"):
        if key in spacecraft:
            kwargs[key] = spacecraft[key]
    if "geostationary_longitude_deg" in target:
        kwargs["target_longitude_deg"] = target["geostationary_longitude_deg"]
    if "penalty_weight" in target:
        kwargs["penalty_weight"] = target["penalty_weight"]
    if "min" in n_burns:
        kwargs["n_burns_min"] = n_burns["min"]
    if "max" in n_burns:
        kwargs["n_burns_max"] = n_burns["max"]
    if "population" in optimizer:
        kwargs["pop_size"] = optimizer["population"]
    if "generations" in optimizer:
        kwargs["generations"] = optimizer["generations"]
    seed = optimizer.get("seed", 1)
    step_size_s = propagation.get("step_size_s", 2.0)
    max_output_points = propagation.get("max_output_points", 2500)
    if "points_per_arc" in propagation:
        kwargs["points_per_arc"] = propagation["points_per_arc"]

    recorder = StageRecorder() if recorder is None else recorder
    scene, problem, x, _sched = _build_geo_mission(
        seed=seed, step_size_s=step_size_s, max_output_points=max_output_points, recorder=recorder, **kwargs
    )

    if not verification.get("enabled", True):
        recorder.skip(VERIFY, "verification.enabled is false")
    else:
        with recorder.stage(VERIFY) as st:
            result = verify_geo_raising(
                problem, x,
                step_size=verification.get("step_size_s", 120.0),
                stationkeeping_days=verification.get("stationkeeping_days", 3.0),
                epoch_mjd2000=verification.get("epoch_mjd2000"),
            )
            achieved = result.achieved_corrected
            st.physical_model = {"name": "tudatpy Earth J2+J22 + Sun/Moon third body, final-burn targeter",
                                 "fidelity": "high-fidelity"}
            st.record_physics(
                assumptions=["impulsive burn+coast re-fly with burns at a shared apogee; the final burn is "
                             "Newton-targeted onto osculating GEO over a station-keeping window"],
                limitations=["achieved osculating (a, e, i) at end of the station-keeping window: says nothing "
                            "about months-scale station-keeping or mass decay beyond the campaign"],
                not_modelled=[NOT_MODELLED_SRP, NOT_MODELLED_DRAG, NOT_MODELLED_RELATIVITY,
                              "gravity_field_beyond_J2_J22", NOT_MODELLED_IMPULSIVE_BURNS],
            )
            st.convergence = {"converged": bool(result.converged), "iterations": int(result.iterations)}
            st.candidates = [{"achieved": achieved, "selected": True}]
            st.numerical_error = {
                "final_a_error_km": abs(float(achieved["a_km"]) - float(result.r_geo_km)),
                "final_eccentricity": float(achieved["e"]),
                "final_inclination_deg": float(achieved["i_deg"]),
            }
        summary = (
            f"High-fidelity verification (tudatpy, J2+J22+Sun/Moon): "
            f"{'CONVERGED' if result.converged else 'DID NOT CONVERGE'} -- achieved "
            f"a={achieved['a_km']:,.0f} km, e={achieved['e']:.4f}, i={achieved['i_deg']:.2f} deg "
            f"after {result.iterations} targeter iterations."
        )
        scene["subtitle"] = scene.get("subtitle", "") + "\n" + summary
        if result.report is not None:
            # Popped and written next to the scene by `orbitopt run`.
            verification_report.attach_to_scene(scene, result.report)
    return scene
