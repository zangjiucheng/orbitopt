"""Space-weather observation record: the activity hook of the environment (E20-04).

Atmospheric density is not a function of position alone: at a fixed point in
low orbit the thermosphere breathes with solar EUV output and with
geomagnetic activity, by factors of ten over a solar cycle. That makes the
activity indices a first-class *input* to the environment contract -- not a
parameter of any one model -- so the same model instance answers whatever
the caller's space-weather feed supplied.

:class:`SpaceWeatherIndices` is that feed's standard record, a frozen,
JSON-round-trippable snapshot of the four indices the empirical thermospheric
models consume:

* ``f107_sfui``   -- daily F10.7 radio flux at 10.7 cm, solar flux units;
* ``f107a_sfui``  -- the 81-day (three-month) centred mean of F10.7, the
  quantity thermosphere models actually correlate with;
* ``ap_index``    -- daily equivalent-amplitude geomagnetic index (nT);
* ``kp_index``    -- daily mean planetary geomagnetic index (dimensionless).

E20-07 (space-weather data consolidation, epic #504) owns producing this
record from prediction/final products; E20-04 (this task) defines the record
shape and consumes it: a model that declares ``required_inputs=
("space_weather",)`` refuses any sample that carries none, fail-closed. Every
field is optional *individually* -- a forecast product may ship only a flux
-- but the record must carry at least one index, and values outside the
observed plausible envelope are rejected rather than trusted.

Units are the conventional ones (sfu for flux, nT for Ap); values are
floats; ``None`` means "not provided", never zero -- a missing index must
not silently read as a quiet sun.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .errors import SpaceEnvironmentError

#: Plausible envelopes for each index, observed-record wide with margin:
#: F10.7 has never left ~[64, 300] sfu in the satellite era, daily Ap has
#: never exceeded ~500 nT, daily-mean Kp cannot exceed the 0-9 scale (10 is
#: the fail-closed bound, not an expected value).
_F107_BOUNDS = (30.0, 400.0)
_AP_BOUNDS = (0.0, 500.0)
_KP_BOUNDS = (0.0, 10.0)


def _optional_bounded(value, bounds: tuple, name: str) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SpaceEnvironmentError(
            f"space-weather index {name}={value!r} is neither a number nor None") from None
    if not math.isfinite(number):
        raise SpaceEnvironmentError(f"space-weather index {name}={value!r} is not finite")
    lo, hi = bounds
    if not lo <= number <= hi:
        raise SpaceEnvironmentError(
            f"space-weather index {name}={number!r} is outside the plausible envelope "
            f"[{lo}, {hi}]; refusing to extrapolate a thermosphere model from a bogus index")
    return number


@dataclass(frozen=True)
class SpaceWeatherIndices:
    """One activity snapshot consumed by space-weather-dependent models.

    At least one index must be present (the empty record is refused: it
    carries information the model cannot use and would read as "quiet" by
    accident). ``mean_flux_sfui`` is what the thermospheric temperature
    laws want; with only the daily flux provided, the daily value falls
    back with that documented in the method -- a documented degradation,
    not a silent substitution.
    """

    f107_sfui: float | None = None
    f107a_sfui: float | None = None
    ap_index: float | None = None
    kp_index: float | None = None

    def __post_init__(self):
        for name, bounds in (("f107_sfui", _F107_BOUNDS), ("f107a_sfui", _F107_BOUNDS),
                             ("ap_index", _AP_BOUNDS), ("kp_index", _KP_BOUNDS)):
            object.__setattr__(self, name, _optional_bounded(getattr(self, name), bounds, name))
        if self.f107_sfui is None and self.f107a_sfui is None and \
                self.ap_index is None and self.kp_index is None:
            raise SpaceEnvironmentError(
                "SpaceWeatherIndices carries no index at all; an empty record must not "
                "read as a quiet sun -- provide at least f107/f107a or ap/kp")

    def mean_flux_sfui(self, model_id: str) -> float:
        """The 81-day mean flux, falling back to the daily value (documented
        degradation: daily F10.7 is noisy but directionally right; the
        centred mean is what the linear temperature laws were fitted to)."""
        if self.f107a_sfui is not None:
            return self.f107a_sfui
        if self.f107_sfui is not None:
            return self.f107_sfui
        raise SpaceEnvironmentError(
            f"{model_id}: this record carries no F10.7 flux (f107_sfui or f107a_sfui); "
            "the thermospheric temperature law cannot run on geomagnetic indices alone")

    def to_dict(self) -> dict:
        return {"f107_sfui": self.f107_sfui, "f107a_sfui": self.f107a_sfui,
                "ap_index": self.ap_index, "kp_index": self.kp_index}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "SpaceWeatherIndices":
        return cls(f107_sfui=doc.get("f107_sfui"), f107a_sfui=doc.get("f107a_sfui"),
                   ap_index=doc.get("ap_index"), kp_index=doc.get("kp_index"))


#: Named activity regimes, shared by the error budget (E20-08), the
#: selection probe sample and the comparison workspace's scenarios.
WEATHER_QUIET = SpaceWeatherIndices(f107_sfui=75.0, f107a_sfui=75.0, ap_index=4.0, kp_index=1.0)
WEATHER_REFERENCE = SpaceWeatherIndices(f107_sfui=150.0, f107a_sfui=150.0, ap_index=18.0, kp_index=3.0)
WEATHER_STORM = SpaceWeatherIndices(f107_sfui=210.0, f107a_sfui=200.0, ap_index=60.0, kp_index=7.0)
