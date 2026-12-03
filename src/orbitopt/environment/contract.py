"""The ForceModel protocol: what every perturbation model must expose (E20-01).

A force model is the unit of the space-environment contract: given a state
sample ``(r, v, t)`` in a declared frame and a spacecraft record, it returns
an acceleration in m/s^2, and it *declares everything a propagator, a
verifier or a report needs to know about trusting that number*:

* ``metadata.frame`` -- the frame ``(r, v)`` must be expressed in (see
  :mod:`orbitopt.environment.frames`);
* ``metadata.validity`` -- the regime the model means anything in, checked
  fail-closed before the first acceleration call (:mod:`.validity`);
* ``metadata.reference`` / ``metadata.provenance`` -- the authoritative
  citation and one :class:`~orbitopt.data_provenance.DataSource` per
  number baked into the model (constants, fit coefficients);
* ``metadata.fidelity`` / ``metadata.accuracy`` -- where it sits on the
  package's fidelity ladder and the claimed error, so a report can rank
  and compare models without re-deriving either;
* ``metadata.required_inputs`` -- inputs beyond ``(r, v, t)`` the model
  consumes, from the declared vocabulary (``"spacecraft"``,
  ``"space_weather"``);
* optional analytical partials ``da/dr``, ``da/dv`` for propagators that
  carry a state-transition matrix; a model without them (``supports_partials
  = False``) is still a first-class citizen -- the propagator falls back to
  its own scheme -- but must not fake them.

Partials are analytical or absent, never finite-difference-in-disguise:
``supports_partials=True`` promises the model returns ``6`` matrices of
its own derivation, and :meth:`ForceModel.partials` raises if the flag and
the method disagree. The registry and stack (see :mod:`.registry` /
:.mod:`.stack`) know only this protocol, so a model can be added, toggled
or swapped without touching any propagator's internals -- which is the
acceptance criterion this contract exists for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Protocol, Sequence, runtime_checkable

from .errors import ContractRegistrationError
from .frames import require_inertial_frame
from .spacecraft import SpacecraftProperties
from .spaceweather import SpaceWeatherIndices
from .validity import ValidityDomain
from orbitopt.data_provenance import PROVENANCES, DataSource
from orbitopt.model_fidelity import FIDELITIES

#: Inputs a force model may declare beyond ``(r, v, t)``; the stack refuses
#: a sample that cannot supply one, so this vocabulary is closed on purpose.
#: ``"space_weather"`` (E20-04) is the activity feed the empirical
#: thermospheric models consume; the record lives in :mod:`.spaceweather`.
REQUIRED_INPUT_VOCABULARY = ("spacecraft", "space_weather")

#: Acceleration units are m/s^2 everywhere in the contract; a model that
#: thinks in another unit converts in its own ``acceleration``.
ACCELERATION_UNIT = "m/s^2"


@dataclass(frozen=True)
class ForceModelMetadata:
    """The full disclosure record every registered model must carry.

    Every field is mandatory without physical default: a model that omits
    its reference, provenance or validity domain does not register at all
    (fail-closed -- the AC's "every registered model exposes explicit
    metadata"). ``accuracy`` is one honest sentence on the claimed error
    ("~1e-9 m/s^2 vs EGM08 at 400 km", "order-of-magnitude density"),
    ``fidelity`` sits on the package-wide ``model_fidelity.FIDELITIES``
    ladder so environment reports and mission-segment reports rank models
    on the same scale.
    """

    model_id: str
    frame: str
    validity: ValidityDomain
    fidelity: str
    accuracy: str
    reference: str
    provenance: tuple[DataSource, ...]
    required_inputs: tuple[str, ...] = ()
    supports_partials: bool = False
    summary: str = ""

    def __post_init__(self):
        if not isinstance(self.model_id, str) or not self.model_id or self.model_id != self.model_id.strip():
            raise ContractRegistrationError(f"model_id {self.model_id!r} is blank")
        if not isinstance(self.validity, ValidityDomain):
            raise ContractRegistrationError(f"{self.model_id}: validity must be a ValidityDomain")
        require_inertial_frame(self.frame, f"model {self.model_id} frame")
        if self.fidelity not in FIDELITIES:
            raise ContractRegistrationError(
                f"{self.model_id}: fidelity {self.fidelity!r} not on the fidelity ladder {FIDELITIES}")
        for name in ("accuracy", "reference"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractRegistrationError(
                    f"{self.model_id}: {name} is required and must be a non-blank string")
        prov = tuple(self.provenance)
        if not prov:
            raise ContractRegistrationError(
                f"{self.model_id}: provenance is required -- every baked-in number needs a data source")
        for source in prov:
            if not isinstance(source, DataSource):
                raise ContractRegistrationError(
                    f"{self.model_id}: provenance entries must be orbitopt.data_provenance.DataSource, "
                    f"got {type(source).__name__}")
            if source.provenance not in PROVENANCES:
                raise ContractRegistrationError(
                    f"{self.model_id}: provenance {source.provenance!r} of item {source.item!r} not in "
                    f"{PROVENANCES}")
        inputs = tuple(self.required_inputs)
        for name in inputs:
            if name not in REQUIRED_INPUT_VOCABULARY:
                raise ContractRegistrationError(
                    f"{self.model_id}: required input {name!r} not in vocabulary "
                    f"{REQUIRED_INPUT_VOCABULARY}")
        object.__setattr__(self, "provenance", prov)
        object.__setattr__(self, "required_inputs", tuple(dict.fromkeys(inputs)))

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "frame": self.frame, "validity": self.validity.to_dict(),
                "fidelity": self.fidelity, "accuracy": self.accuracy, "reference": self.reference,
                "provenance": [p.to_dict() for p in self.provenance],
                "required_inputs": list(self.required_inputs),
                "supports_partials": self.supports_partials, "summary": self.summary}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ForceModelMetadata":
        return cls(model_id=str(doc["model_id"]), frame=str(doc["frame"]),
                   validity=ValidityDomain.from_dict(dict(doc["validity"])),
                   fidelity=str(doc["fidelity"]), accuracy=str(doc["accuracy"]),
                   reference=str(doc["reference"]),
                   provenance=tuple(DataSource(**p) for p in doc["provenance"]),
                   required_inputs=tuple(doc.get("required_inputs", ())),
                   supports_partials=bool(doc.get("supports_partials", False)),
                   summary=str(doc.get("summary", "")))


@dataclass(frozen=True)
class EnvironmentSample:
    """One evaluation point: state ``(r, v)`` at epoch ``t``, in a declared
    inertial frame, with the optional spacecraft record.

    ``t`` is MJD2000 (the package's time label). Positions in metres,
    velocities m/s -- SI throughout. The spacecraft and space_weather
    fields are checked against the model's ``required_inputs`` by the
    stack, not here: the same sample is valid for a gravity-only model
    and for a comparison sweep that also asks a drag model about it.
    ``space_weather`` (E20-04) is the activity feed of
    :mod:`.spaceweather`, supplied by the E20-07 consolidation layer; a
    model declaring ``"space_weather"`` refuses a sample that carries
    none.
    """

    frame: str
    r_m: tuple[float, float, float]
    v_m_s: tuple[float, float, float]
    t_mjd2000: float
    spacecraft: SpacecraftProperties | None = None
    space_weather: SpaceWeatherIndices | None = None

    def __post_init__(self):
        require_inertial_frame(self.frame, "sample frame")
        for name in ("r_m", "v_m_s"):
            vec = tuple(float(c) for c in getattr(self, name))
            if len(vec) != 3:
                raise ContractRegistrationError(f"sample {name} must have 3 components, got {len(vec)}")
            if not all(math.isfinite(c) for c in vec):
                raise ContractRegistrationError(f"sample {name} contains a non-finite component")
            object.__setattr__(self, name, vec)
        t = float(self.t_mjd2000)
        if not math.isfinite(t):
            raise ContractRegistrationError("sample t_mjd2000 must be finite")
        object.__setattr__(self, "t_mjd2000", t)

    def to_dict(self) -> dict:
        return {"frame": self.frame, "r_m": list(self.r_m), "v_m_s": list(self.v_m_s),
                "t_mjd2000": self.t_mjd2000,
                "spacecraft": None if self.spacecraft is None else self.spacecraft.to_dict(),
                "space_weather": (None if self.space_weather is None
                                  else self.space_weather.to_dict())}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "EnvironmentSample":
        spacecraft = doc.get("spacecraft")
        space_weather = doc.get("space_weather")
        return cls(frame=str(doc["frame"]), r_m=tuple(doc["r_m"]), v_m_s=tuple(doc["v_m_s"]),
                   t_mjd2000=doc["t_mjd2000"],
                   spacecraft=None if spacecraft is None else SpacecraftProperties.from_dict(dict(spacecraft)),
                   space_weather=(None if space_weather is None
                                  else SpaceWeatherIndices.from_dict(dict(space_weather))))


@runtime_checkable
class ForceModel(Protocol):
    """Structural contract every force model implements (see module
    docstring). ``acceleration`` takes an ``EnvironmentSample`` (already
    frame-checked, validity-checked and required-input-checked by the
    caller) and returns the 3-acceleration in m/s^2.

    ``parameters()`` is the model's tunable theta as a JSON-safe mapping;
    ``with_parameters(theta)`` returns a copy with theta replaced,
    revalidated -- this is what makes a registered model swappable by
    configuration alone, without constructing a subclass. Partials are
    deliberately *not* protocol members: ``supports_partials=True`` in the
    metadata obliges the model to implement ``partials(sample) -> (J_r,
    J_v)`` with analytical 3x3 matrices, and
    :func:`check_supports_partials` is the agreement guard -- models
    without partials omit the method and stay first-class.
    """

    model_id: str
    metadata: ForceModelMetadata

    def acceleration(self, sample: EnvironmentSample) -> Sequence[float]: ...

    def parameters(self) -> Mapping: ...

    def with_parameters(self, theta: Mapping) -> "ForceModel": ...


def check_supports_partials(model: ForceModel) -> None:
    """The metadata/method agreement guard, shared by the registry and the
    stack: a model that claims partials must actually implement them."""
    if model.metadata.supports_partials and not callable(getattr(model, "partials", None)):
        raise ContractRegistrationError(
            f"model {model.model_id}: metadata supports_partials=True but no partials() method -- "
            "the contract forbids faking analytical partials")
