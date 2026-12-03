import numpy as np, math
from tudatpy.kernel import interface
from tudatpy.kernel.dynamics import environment_setup as es, propagation_setup as ps, simulator
from tudatpy.kernel.astro.time_representation import Time
interface.spice.load_standard_kernels()
print("TIME attrs:", sorted(n for n in dir(Time) if not n.startswith("_")))
try:
    t2 = Time(0.0, 10.0)
    print("Time(t, step) OK")
except Exception as e:
    print("Time(t,dt) fail:", str(e)[:150])
    for args in [(0.0, 10.0, "tdb_seconds"), (0.0, 10.0, "time")]:
        try:
            Time(*args); print("Time", args, "OK")
        except Exception as e2:
            print("Time", args, str(e2)[:120])
print("ES:", sorted(n for n in dir(es) if not n.startswith("_")))
print("SIM:", sorted(n for n in dir(simulator) if not n.startswith("_")))
try:
    print("ESD:", sorted(n for n in dir(es.environment_setup__doc__ if False else es) if "mass" in n.lower()))
except Exception as e:
    pass

acc = {"Vehicle": {"Earth": [ps.acceleration.spherical_harmonic_gravity(10, 10)]}}
y0 = [7000e3, 0, 0, 0, 7.5e3, 0.0]
integ = ps.integrator.runge_kutta_fixed_step(Time(0.0), ps.integrator.CoefficientSets.rk_4)
try:
    integ = ps.integrator.runge_kutta_fixed_step(Time(0.0, 10.0), ps.integrator.CoefficientSets.rk_4)
    print("integ w/step ok")
except Exception as e:
    print("integ step fail:", str(e)[:120])
try:
    prop = ps.propagator.translational(
        propagator_type=ps.propagator.cowell,
        initial_states=[np.array(y0)], initial_time=Time(0.0),
        termination=ps.propagator.time_termination(60.0),
        bodies_to_propagate=["Vehicle"], acceleration_models=acc,
        central_bodies=["Earth"], integrator_settings=integ)
    print("translational kwargs OK")
except Exception as e:
    print("TRANS:", str(e)[:1600])
    prop = None
if prop is not None:
    bs = es.get_default_body_settings(["Earth", "Sun", "Moon"])
    bs.add_empty_settings("Vehicle")
    mu, Re = 3.986004415e14, 6378137.0
    cos = np.zeros((11, 11)); sin = np.zeros((11, 11))
    cos[0][0] = 1.0; cos[0][2] = -1.08262668e-3 / math.sqrt(5.0)
    bs.get("Earth").gravity_field = es.gravity_field.spherical_harmonic(mu, Re, cos, sin, "IAU_Earth")
    bs.get("Earth").rotation_model = es.rotation_model.simple("GCRS", "IAU_Earth", np.eye(3), Time(0.0), 7.2921159e-5)
    vset = bs.get("Vehicle")
    print("Vattrs:", sorted(n for n in dir(vset) if not n.startswith("_"))[:40])
    import tudatpy.kernel.dynamics.environment_setup as _e
    sub = [n for n in dir(_e) if n.islower()]
    print("lower es:", sub)
    dv = ps.dependent_variable.single_acceleration(
        ps.acceleration.AvailableAcceleration.spherical_harmonic_gravity_type, "Vehicle", "Earth")
    ps.propagator.add_dependent_variable_settings(prop, [dv])
    bodies = es.create_system_of_bodies(bs)
    try:
        sim = simulator.create_dynamics_simulator(bodies, prop)
        print("sim ok:", sorted(n for n in dir(sim) if "histor" in n.lower()))
        st = sim.translational_state_history
        ks = sorted(st.keys())
        print("nsteps", len(ks), "last", st[ks[-1]][:3])
        dvh = sim.dependent_variable_history
        print("dv0", np.array(dvh[ks[0]])[:3])
    except Exception as e:
        print("SIMFAIL:", str(e)[:400])
