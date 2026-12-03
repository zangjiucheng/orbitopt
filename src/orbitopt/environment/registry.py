"""The Force Model Registry: named models, capability lookup, comparison (E20-01).

The registry is the seam between mission code and perturbation physics,
mirroring how :mod:`orbitopt.optimization.solvers.registry` decides
solvers: callers ask for *a model that can do this job* and never import a
physics class, so a model can be added, replaced or retired without
touching any propagator's internals (the acceptance criterion).

Registration is fail-closed and total:

* the object must structurally satisfy :class:`~orbitopt.environment.contract.ForceModel`;
* its ``metadata.model_id`` must equal its ``model_id`` (an id that lies
  is worse than no id);
* the id must be new -- no silent shadowing, same rule as the solver and
  uncertainty registries;
* a ``supports_partials=True`` model must implement ``partials``.

:class:`ForceModelStack` (see :mod:`.stack`) is what propagates: an ordered,
enabled-flagged selection of registered models that serializes to strict
JSON. The registry itself holds the catalogue, answers capability queries
(:meth:`ForceModelRegistry.suitable_for`, ``frame=...``,
``needs_partials=...``, ``provides=...``), and compares models at one
sample (:meth:`ForceModelRegistry.compare`) -- the comparison report is
how "comparing multiple force models" happens without touching the
propagator: every suitable model answers the same
:class:`~orbitopt.environment.contract.EnvironmentSample`, with its
validity findings recorded instead of raised.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable

from .contract import (ForceModel, ForceModelMetadata, EnvironmentSample,
                       check_supports_partials)
from .errors import ContractRegistrationError
from .models import builtin_models
from .validity import check_domain

REGISTRY_SCHEMA_VERSION = "force-model-registry-1.0"
"""Version stamped into every serialized registry catalogue."""


def _strict_json(payload) -> str:
    """Canonical JSON: sorted keys, compact separators, and ``allow_nan=False``
    -- a NaN/Infinity anywhere makes this raise, which is exactly the point
    (strict JSON round-trip is an acceptance criterion)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


class ForceModelRegistry:
    """Force models by ``metadata.model_id``; :func:`default_registry`
    holds every built-in."""

    def __init__(self, models: Iterable[ForceModel] = ()):
        self._models: dict[str, ForceModel] = {}
        for model in models:
            self.register(model)

    # -- registration ------------------------------------------------------
    def register(self, model: ForceModel) -> ForceModel:
        """Add a model; its id must be new and its disclosure complete."""
        if not isinstance(model, ForceModel):
            raise ContractRegistrationError(
                f"{type(model).__name__} does not satisfy the ForceModel protocol (needs model_id, "
                "metadata, acceleration, parameters, with_parameters)")
        meta = getattr(model, "metadata", None)
        if not isinstance(meta, ForceModelMetadata):
            raise ContractRegistrationError(
                f"{type(model).__name__}: metadata must be a ForceModelMetadata instance")
        if meta.model_id != model.model_id:
            raise ContractRegistrationError(
                f"model id mismatch: model_id={model.model_id!r} but metadata declares "
                f"{meta.model_id!r}")
        check_supports_partials(model)
        if model.model_id in self._models:
            raise ContractRegistrationError(f"force model {model.model_id!r} is already registered")
        self._models[model.model_id] = model
        return model

    def replace(self, model: ForceModel) -> ForceModel:
        """Register ``model``, superseding the same-id entry (an explicit,
        audited swap -- register refuses silence, replace requires intent)."""
        if model.model_id not in self._models:
            raise ContractRegistrationError(f"no force model {model.model_id!r} registered to replace")
        self._models.pop(model.model_id)
        return self.register(model)

    def unregister(self, model_id: str) -> ForceModel:
        if model_id not in self._models:
            raise ContractRegistrationError(f"no force model {model_id!r} is registered")
        return self._models.pop(model_id)

    def get(self, model_id: str) -> ForceModel:
        try:
            return self._models[model_id]
        except KeyError:
            raise ContractRegistrationError(
                f"no force model {model_id!r}; known: {sorted(self._models)}") from None

    def __contains__(self, model_id: object) -> bool:
        return model_id in self._models

    def __len__(self) -> int:
        return len(self._models)

    def ids(self) -> tuple[str, ...]:
        """Every registered id, sorted (never registration order)."""
        return tuple(sorted(self._models))

    # -- capability lookup -------------------------------------------------
    def metadata(self, model_id: str) -> ForceModelMetadata:
        return self.get(model_id).metadata

    def suitable_for(self, *, frame: str | None = None, needs_partials: bool = False,
                     provides: Iterable[str] = ()) -> tuple[ForceModel, ...]:
        """Registered models that can serve this job: stated in ``frame``
        (if given), analytical partials if demanded, and consuming only
        required inputs the caller can provide (``provides`` names inputs
        the run supplies, e.g. ``("spacecraft",)``)."""
        available = set(provides)
        out = []
        for model in self._models.values():
            meta = model.metadata
            if frame is not None and meta.frame != frame:
                continue
            if needs_partials and not meta.supports_partials:
                continue
            if not set(meta.required_inputs) <= available:
                continue
            out.append(model)
        return tuple(sorted(out, key=lambda m: m.model_id))

    # -- comparison --------------------------------------------------------
    def compare(self, sample: EnvironmentSample, model_ids: Iterable[str] | None = None,
                strict: bool = False) -> dict:
        """Every (selected) model's answer to the same sample, plus its
        disclosure, as a JSON-ready report.

        Validity findings are recorded, not raised, so one out-of-regime
        model cannot hide the other columns -- unless ``strict=True``, where
        any error-severity breach raises instead (the caller wants the
        comparison only where it is valid). ``model_ids=None`` compares
        every model whose frame matches the sample's.
        """
        ids = sorted(model_ids) if model_ids is not None else tuple(
            sorted(m for m, mo in self._models.items() if mo.metadata.frame == sample.frame))
        for model_id in ids:
            self.get(model_id)  # fail closed on unknown ids before any physics
        columns = []
        for model_id in ids:
            model = self._models[model_id]
            meta = model.metadata
            findings = check_domain(meta.validity, model_id, altitude_m=self._altitude_m(sample),
                                    epoch_mjd2000=sample.t_mjd2000)
            column = {"model_id": model_id, "metadata": meta.to_dict(),
                      "findings": [f.to_dict() for f in findings]}
            errors = [f for f in findings if f.severity == "error"]
            if errors and strict:
                from .errors import ValidityViolationError
                raise ValidityViolationError("; ".join(f.message for f in errors))
            if sample.frame != meta.frame:
                column["error"] = (f"frame contract: sample is {sample.frame}, model requires "
                                   f"{meta.frame}")
            elif not self._inputs_available(model, sample):
                column["error"] = ("required input missing: model needs "
                                   f"{sorted(meta.required_inputs)} but the sample carries none")
            elif errors:
                column["error"] = "invalid at this sample: " + "; ".join(f.message for f in errors)
            else:
                a = tuple(float(c) for c in model.acceleration(sample))
                if not all(math.isfinite(c) for c in a):
                    column["error"] = f"model returned a non-finite acceleration: {a}"
                else:
                    column["acceleration_m_s2"] = list(a)
                    column["magnitude_m_s2"] = math.sqrt(sum(c * c for c in a))
            columns.append(column)
        return {"schema_version": REGISTRY_SCHEMA_VERSION, "kind": "force-model-comparison",
                "sample": sample.to_dict(), "models": columns}

    def compare_json(self, sample: EnvironmentSample, model_ids: Iterable[str] | None = None,
                     strict: bool = False) -> str:
        """Canonical strict JSON of :meth:`compare`."""
        return _strict_json(self.compare(sample, model_ids, strict=strict))

    # -- catalogue serialization ------------------------------------------
    def to_dict(self) -> dict:
        return {"schema_version": REGISTRY_SCHEMA_VERSION,
                "models": [{**self._models[k].metadata.to_dict(),
                            "parameters": self._models[k].parameters()}
                           for k in sorted(self._models)]}

    def to_json(self, indent: int | None = None) -> str:
        if indent is None:
            return _strict_json(self.to_dict())
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent, allow_nan=False)

    def canonical_digest(self) -> str:
        """SHA-256 of the canonical catalogue JSON."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _inputs_available(model: ForceModel, sample: EnvironmentSample) -> bool:
        return all(name not in ("spacecraft", "space_weather")
                   or getattr(sample, name) is not None
                   for name in model.metadata.required_inputs)

    @staticmethod
    def _altitude_m(sample: EnvironmentSample) -> float:
        from .constants import EARTH_EQUATORIAL_RADIUS_M
        r = sample.r_m
        return math.sqrt(sum(c * c for c in r)) - EARTH_EQUATORIAL_RADIUS_M


def default_registry() -> ForceModelRegistry:
    """A registry seeded with every built-in model of
    :mod:`orbitopt.environment.models`."""
    return ForceModelRegistry(builtin_models())
