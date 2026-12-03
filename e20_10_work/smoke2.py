import numpy as np, math, types
import tudatpy
from tudatpy.kernel import interface
from tudatpy.kernel.dynamics import environment_setup as es, propagation_setup as ps, simulator
from tudatpy.kernel.astro.time_representation import Time
interface.spice.load_standard_kernels()

print("cowell callable:", callable(ps.propagator.cowell), type(ps.propagator.cowell))
try:
    ps.propagator.cowell(1)
except Exception as e:
    print("COWELL:", str(e)[:1200])
print("RKFS doc:", (ps.integrator.runge_kutta_fixed_step.__doc__ or "")[:700])
print("es mass-ish:", [n for n in dir(es) if "mass" in n.lower()])
try:
    print("mp names:", [n for n in dir(es.mass_properties) if not n.startswith("_")][:12])
    print("mp cmass:", (es.mass_properties.constant_mass.__doc__ or "")[:200])
except Exception as e:
    print("no mp:", e)
try:
    b1 = es.BodySettings("Vehicle"); print("BodySettings(name) ok:", b1)
except Exception as e:
    print("BodySettings ctor:", str(e)[:300])
try:
    bl = es.BodyListSettings(["Earth", "Sun", "Moon", "Vehicle"]); print("BodyListSettings(list) ok")
except Exception as e:
    print("BLS ctor:", str(e)[:300])
print("BLS methods:", [m for m in dir(es.BodyListSettings) if not m.startswith("_")])
for n in ["PropagationPrintSettings", "time_termination"]:
    print(n, callable(getattr(ps.propagator, n)))
print("propagator funcs:", sorted(n for n in dir(ps.propagator) if n.islower()))
