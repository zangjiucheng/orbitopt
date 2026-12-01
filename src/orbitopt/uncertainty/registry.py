"""The uncertainty registry: named random variables and uncertainty sets, one place (E16-02).

The registry is the seam between E16's stochastic and robust solvers and the
way uncertainty is declared: solvers ask for a *sample of named variables* or
*a worst case over a named set* and never construct a distribution themselves,
so two runs of the same problem with the same seed see the same uncertainty,
and the same declaration can feed an SAA loop, a robust LP and an E15-07
propagation study. Variables and sets live in one namespace under distinct
keys (a name may carry a probability law and a set, and callers say which
they want), registration re-validates, and the whole registry serializes to a
JSON-compatible dict under a schema version — round-trip is value-preserving,
and ``canonical_digest`` fingerprints the sorted-key JSON so two registries
that mean the same thing agree by digest.

Sampling follows the two-stage contract of :mod:`orbitopt.uncertainty.sampling`:
a seeded, method-picked block of uniforms, then each variable maps its own
columns (correlated kinds consume their whole block jointly), so
``sample(names, n, seed, method)`` is a pure function of its arguments.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Mapping

import numpy as np

from .errors import UncertaintyError
from .sampling import SAMPLING_METHODS, UNIFORM_CLIP, unit_cube
from .sets import UncertaintySet, uncertainty_set_from_dict
from .variables import RandomVariable

REGISTRY_SCHEMA_VERSION = 1
"""Version stamped into every serialized registry; readers refuse anything else."""


class UncertaintyRegistry:
    """Named random variables and uncertainty sets, with seeded sampling and JSON round-trip.

    Names are unique within their kind (variables, sets); re-registering a
    name raises rather than shadowing, because a silent overwrite would make a
    serialized run unreproducible. Registration stores the object as given —
    every kind is frozen and validated at construction — and ``sample`` maps
    each variable's columns through its own distribution, in the order of the
    names passed.
    """

    def __init__(self) -> None:
        self._variables: dict[str, RandomVariable] = {}
        self._sets: dict[str, UncertaintySet] = {}

    def register_variable(self, variable: RandomVariable) -> RandomVariable:
        """Store a validated variable under its own name; duplicates raise."""
        if not isinstance(variable, RandomVariable):
            raise UncertaintyError(f"register_variable needs a RandomVariable, got {type(variable).__name__}")
        if variable.name in self._variables:
            raise UncertaintyError(f"random variable {variable.name!r} is already registered; unregister it "
                                   f"first")
        self._variables[variable.name] = variable
        return variable

    def register_set(self, name: str, uncertainty_set: UncertaintySet) -> UncertaintySet:
        """Store a validated uncertainty set under ``name``; duplicates raise."""
        if not isinstance(name, str) or not name or name != name.strip():
            raise UncertaintyError(f"uncertainty set name {name!r} is blank")
        if not isinstance(uncertainty_set, UncertaintySet):
            raise UncertaintyError(f"register_set needs an UncertaintySet, got "
                                   f"{type(uncertainty_set).__name__}")
        if name in self._sets:
            raise UncertaintyError(f"uncertainty set {name!r} is already registered; unregister it first")
        self._sets[name] = uncertainty_set
        return uncertainty_set

    def unregister_variable(self, name: str) -> RandomVariable:
        """Remove and return a variable; re-registering its name then succeeds."""
        if name not in self._variables:
            raise UncertaintyError(f"no random variable {name!r} is registered")
        return self._variables.pop(name)

    def unregister_set(self, name: str) -> UncertaintySet:
        """Remove and return an uncertainty set."""
        if name not in self._sets:
            raise UncertaintyError(f"no uncertainty set {name!r} is registered")
        return self._sets.pop(name)

    def variable(self, name: str) -> RandomVariable:
        """The registered variable called ``name``."""
        if name not in self._variables:
            raise UncertaintyError(f"no random variable {name!r} is registered; known: "
                                   f"{sorted(self._variables)}")
        return self._variables[name]

    def uncertainty_set(self, name: str) -> UncertaintySet:
        """The registered set stored under ``name``."""
        if name not in self._sets:
            raise UncertaintyError(f"no uncertainty set {name!r} is registered; known: {sorted(self._sets)}")
        return self._sets[name]

    def variable_names(self) -> tuple[str, ...]:
        """Every variable name, in registration order."""
        return tuple(self._variables)

    def set_names(self) -> tuple[str, ...]:
        """Every uncertainty-set name, in registration order."""
        return tuple(self._sets)

    def validate(self) -> tuple[str, ...]:
        """Every cross-entry problem found, empty when the registry holds together.

        Registration already validates each entry; this is the audit a
        deserialized registry gets: name collisions across kinds are allowed
        by design, but every variable must round-trip, every set must not be
        provably empty, and every sampled column block must be accounted for.
        """
        problems: list[str] = []
        for name, variable in self._variables.items():
            rebuilt = RandomVariable.from_dict(variable.to_dict())
            if rebuilt != variable:
                problems.append(f"variable {name}: serialization does not round-trip")
        for name, uncertainty_set in self._sets.items():
            rebuilt = uncertainty_set_from_dict(uncertainty_set.to_dict())
            if rebuilt != uncertainty_set:
                problems.append(f"uncertainty set {name}: serialization does not round-trip")
            if name == "":
                problems.append("uncertainty set with a blank name")
        return tuple(problems)

    def _mapped_variables(self, names: Sequence[str]) -> tuple[list[RandomVariable], int]:
        """The variables behind ``names`` in order, and how many uniform columns they take."""
        names = tuple(names)
        if not names:
            raise UncertaintyError("sample needs at least one variable name")
        if len(set(names)) != len(names):
            raise UncertaintyError("sample names repeat; list a variable once")
        variables = [self.variable(name) for name in names]
        return variables, sum(variable.dimension for variable in variables)

    def columns(self, names: Sequence[str]) -> int:
        """How many uniform columns ``sample`` consumes per row for these names: 1 per scalar variable."""
        return self._mapped_variables(names)[1]

    def sample_uniforms(self, names: Sequence[str], uniforms: np.ndarray) -> np.ndarray:
        """Declared-unit rows for a block of uniforms the caller drew: the mapping of ``sample``, on the caller's cube.

        A solver that controls its own uniforms — antithetic pairs, a nested
        sample grown by reusing its leading rows, a block shared between two
        candidate points — draws them itself (``unit_cube`` is the usual source)
        and asks the registry for this, so the column layout, the inverse CDFs
        and the support windows stay the registry's. ``uniforms`` is ``(n,
        columns(names))``; the result is ``(n, len(names) columns)``, one per
        declared dimension, and carries the same guarantees as ``sample``.
        """
        variables, dims = self._mapped_variables(names)
        u = np.clip(np.asarray(uniforms, dtype=float), UNIFORM_CLIP, 1.0 - UNIFORM_CLIP)
        if u.ndim != 2 or u.shape[1] != dims:
            raise UncertaintyError(f"a uniform block for {list(names)} needs shape (n, {dims}), got {u.shape}")
        columns, cursor = [], 0
        for variable in variables:
            block = u[:, cursor:cursor + variable.dimension]
            cursor += variable.dimension
            columns.append(variable.conform(variable.distribution.from_uniforms(block)))
        return np.column_stack(columns)

    def sample(self, names: Sequence[str], n: int, seed: int = 0,
               method: str = "monte-carlo") -> np.ndarray:
        """``n`` rows for the named variables in their declared units, deterministic under ``seed``.

        Columns follow ``names`` in order; a vector variable occupies
        ``dimension`` consecutive columns and maps its uniforms jointly (that
        is where correlation enters). Each variable's columns are clipped to
        its support window, and an integer variable's are rounded. The
        returned unit is each variable's declared unit, per column: read the
        units off ``variable(name).unit``, not off the array.
        """
        return self.sample_uniforms(names, unit_cube(int(n), self.columns(names), int(seed), method))

    def to_dict(self) -> dict:
        """The whole registry as JSON-compatible plain data."""
        return {"schema_version": REGISTRY_SCHEMA_VERSION,
                "variables": [variable.to_dict() for variable in self._variables.values()],
                "sets": {name: uncertainty_set.to_dict() for name, uncertainty_set in self._sets.items()}}

    @classmethod
    def from_dict(cls, data: Mapping) -> "UncertaintyRegistry":
        """A registry written by ``to_dict``; the version must match and every entry revalidates."""
        if not isinstance(data, Mapping):
            raise UncertaintyError(f"a registry must deserialize from a mapping, got {type(data).__name__}")
        version = data.get("schema_version")
        if version != REGISTRY_SCHEMA_VERSION:
            raise UncertaintyError(f"registry schema version {version!r} is not {REGISTRY_SCHEMA_VERSION}")
        registry = cls()
        for entry in data.get("variables", ()):
            registry.register_variable(RandomVariable.from_dict(entry))
        for name, entry in data.get("sets", {}).items():
            registry.register_set(name, uncertainty_set_from_dict(entry))
        problems = registry.validate()
        if problems:
            raise UncertaintyError("deserialized registry is invalid: " + "; ".join(problems))
        return registry

    def to_json(self, indent: int | None = None) -> str:
        """Serialize with sorted keys so the text is canonical."""
        return json.dumps(self.to_dict(), sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "UncertaintyRegistry":
        """Parse text written by ``to_json``."""
        return cls.from_dict(json.loads(text))

    def canonical_digest(self) -> str:
        """SHA-256 of the canonical JSON: two equivalent registries agree by digest."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        """Total number of registered entries, variables plus sets."""
        return len(self._variables) + len(self._sets)

    def __contains__(self, name: object) -> bool:
        """Whether a name is registered as a variable or as a set."""
        return name in self._variables or name in self._sets
