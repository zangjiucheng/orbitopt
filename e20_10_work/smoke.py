import numpy as np, traceback
from tudatpy.kernel import astro, interface
from tudatpy.kernel.dynamics import environment_setup as es, propagation_setup as ps, simulator
from tudatpy.kernel.astro.time_representation import Time

print("Time doc:", (Time.__doc__ or "")[:300].replace("\n", " "))
try:
    t = Time(0.0)
    print("Time(0.0) ok")
except Exception as e:
    print("Time(0.0) fail:", e)
    from tudatpy.kernel.astro.time_representation import TimeType
    print([m for m in dir(TimeType) if not m.startswith("_")])

from tudatpy.kernel.dynamics import parameters as pars, parameters_setup as psx
print("parameters:", [n for n in dir(pars) if not n.startswith("_")][:25])
print("parameters_setup:", [n for n in dir(psx) if not n.startswith("_")][:25])
try:
    print("constant_mass:", (pars.constant_mass.__doc__ or "")[:150])
except Exception as e:
    print("no pars.constant_mass:", e)

try:
    ps.acceleration.point_mass_gravity(1)
except TypeError as e:
    print("PMG:", str(e)[:400])
try:
    ps.acceleration.spherical_harmonic_gravity(1)
except TypeError as e:
    print("SHG:", str(e)[:300])
print("AvailAccel:", [m for m in dir(ps.acceleration.AvailableAcceleration) if not m.startswith("_")][:25])
try:
    ps.propagator.TranslationalStatePropagatorSettings(1)
except TypeError as e:
    print("TSPS:", str(e)[:900])
try:
    ps.integrator.runge_kutta_fixed_step(1)
except TypeError as e:
    print("RKFS:", str(e)[:400])
try:
    es.aerodynamic_coefficients.constant(1)
except TypeError as e:
    print("AERO-C:", str(e)[:600])
print("spice names:", [n for n in dir(interface.spice) if "state" in n.lower() or "grav" in n.lower() or "epoch" in n.lower()])
interface.spice.load_standard_kernels()
bs = es.get_default_body_settings(["Earth", "Sun", "Moon", "Vehicle"])
print("Vehicle attrs:", [m for m in dir(bs.get("Vehicle")) if not m.startswith("_")])

# tiny end-to-end: SH10 earth + SPICE-default sun/moon, 1 minute, RK4 fixed
import math
mu, Re = 3.986004415e14, 6378137.0
cos = np.zeros((11, 11)); sin = np.zeros((11, 11))
cos[0][0] = 1.0; cos[0][2] = -1.08262668e-3 / math.sqrt(5.0)
rot = es.rotation_model.simple("GCRS", "IAU_Earth", np.eye(3), Time(0.0), 7.2921159e-5)
bs.get("Earth").gravity_field = es.gravity_field.spherical_harmonic(mu, Re, cos, sin, "IAU_Earth")
bs.get("Earth").rotation_model = rot
bs.get("Vehicle").mass_properties = es.parameters.constant_mass(1000.0)
bodies = es.create_system_of_bodies(bs)
print("bodies:", [n for n in dir(bodies) if "body" in n.lower()][:10])
acc = {"Vehicle": {"Earth": [ps.acceleration.spherical_harmonic_gravity(10, 10)]}}
dvs = [ps.dependent_variable.single_acceleration(
    ps.acceleration.AvailableAcceleration.spherical_harmonic_gravity, "Vehicle", "Earth")]
try:
    prop = ps.propagator.TranslationalStatePropagatorSettings(
        central_bodies=["Earth"], acceleration_models=acc, bodies_to_propagate=["Vehicle"],
        initial_states=[np.array([7000e3, 0, 0, 0, 7.5e3, 0.0])], initial_time=Time(0.0),
        termination_settings=ps.propagator.time_termination(60.0),
        propagator_type=ps.propagator.TranslationalPropagatorType.cowell,
        integrator_settings=ps.integrator.runge_kutta_fixed_step(Time(0.0), 10.0, ps.integrator.CoefficientSets.rk_4),
        additional_dependent_variables_to_save=dvs)
    print("kwargs OK")
except TypeError as e:
    print("kwargs fail:", str(e)[:600])
    prop = None
if prop is not None:
    sim = simulator.create_dynamics_simulator(bodies, prop)
    print("sim:", [m for m in dir(sim) if "histor" in m.lower() or "state" in m.lower()][:15])
    h = sim.dependent_variable_history
    print("dv:", h.shape if hasattr(h, "shape") else type(h), "nstates", len(sim.translational_state_history))
    print("row0:", np.array(list(sim.dependent_variable_history)[0][1])[:3])
