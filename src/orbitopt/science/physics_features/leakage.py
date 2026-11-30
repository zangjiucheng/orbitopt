"""Mechanical leakage audit for physics feature sets (E15C-06).

E15-04 reported a physics-arm win on every case it touched, and some of that win
was real geometry (Hohmann's ``dv`` is genuinely a function of the radius ratio)
and some of it was the feature *being* the answer: a ``sin`` quadrature set whose
columns are the exact antiderivative and its correction term leaves a surrogate
with nothing to learn — the affine map from features to target is exact by
construction, and a CV score on it measures the bookkeeping, not the model.

The audit draws the line at exactly that construction. Fit the target affinely in
the feature columns (intercept included, least squares) and report the residual
standard deviation relative to the target's own. A set whose affine residual
falls below :data:`LEAKAGE_RESIDUAL_RELATIVE` carries the answer in its columns:
whatever the surrogate does, it is being handed a closed-form shortcut, so the
set is not admissible for a generalization or extrapolation evaluation. The audit
is deliberately blunt — one regression, one number — because it is a *gate*, not
a judgment: it cannot tell a legitimate physical group from an unregistered
stolen formula, which is why the declared per-feature ``target_knowledge`` level
is checked alongside it, and both must pass.

The gate composes the other way too: a set declared ``"none"`` on every feature
but measuring a near-exact affine residual is a mislabelled set, and the audit
reports it as one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..errors import PhysicsFeatureError
from .base import PhysicsFeatureSet

LEAKAGE_RESIDUAL_RELATIVE = 0.02
"""Largest affine residual (residual std / target std) a set may show and still be fit for generalization.

Two percent of the target's own spread is nothing a surrogate could need to learn: a fitted surface
reproducing this residual profile is interpolating a linear identity, not modelling a response.
"""


def affine_residual_relative(matrix: np.ndarray, y: np.ndarray) -> float:
    """Standard deviation of the least-squares affine fit residual, relative to the target's own spread."""
    values = np.asarray(y, dtype=float).reshape(-1)
    columns = np.atleast_2d(matrix).astype(float)
    if values.size < 2 or columns.shape[0] != values.size:
        raise PhysicsFeatureError(f"the leakage audit needs matching rows, got {columns.shape[0]} feature rows "
                                  f"and {values.size} targets")
    spread = float(np.std(values))
    if spread == 0.0:
        raise PhysicsFeatureError("the leakage audit cannot run on a constant target")
    design = np.hstack([columns, np.ones((columns.shape[0], 1))])
    fit, *_ = np.linalg.lstsq(design, values, rcond=None)
    return float(np.std(values - design @ fit) / spread)


@dataclass(frozen=True)
class LeakageAudit:
    """The audit verdict on one feature set: declared levels, mechanical residuals, and the gate they drive."""

    model_id: str
    output: str
    n_rows: int
    declared_target_knowledge: str
    residual_relative: float
    per_feature_residuals: dict[str, float]
    threshold: float

    @property
    def leakage_free(self) -> bool:
        """Affinely non-informative: the feature columns cannot be holding the target's closed form."""
        return self.residual_relative >= self.threshold

    @property
    def generalization_admissible(self) -> bool:
        """Declared ``"none"`` on every feature *and* mechanically leakage-free."""
        return self.declared_target_knowledge == "none" and self.leakage_free

    @property
    def refusal_reason(self) -> str:
        """Why this set is inadmissible, or ``""`` when it is admissible."""
        if self.generalization_admissible:
            return ""
        if self.declared_target_knowledge != "none":
            return (f"{self.model_id} declares target knowledge {self.declared_target_knowledge!r}; a set encoding "
                    "the target's closed form cannot carry a generalization evaluation")
        return (f"{self.model_id} shows an affine residual of {self.residual_relative:.4f} of the target spread, "
                f"below the {self.threshold:.2f} leakage ceiling: its columns encode the target")

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "output": self.output, "n_rows": self.n_rows,
                "declared_target_knowledge": self.declared_target_knowledge,
                "residual_relative": self.residual_relative,
                "per_feature_residuals": dict(self.per_feature_residuals),
                "threshold": self.threshold, "leakage_free": self.leakage_free,
                "generalization_admissible": self.generalization_admissible,
                "refusal_reason": self.refusal_reason}


def audit_feature_set(feature_set: PhysicsFeatureSet, raw_rows: np.ndarray, y: np.ndarray,
                      names: Sequence[str], threshold: float = LEAKAGE_RESIDUAL_RELATIVE) -> LeakageAudit:
    """Audit ``feature_set`` on sampled raw rows: declared levels plus the mechanical affine-residual gate.

    ``raw_rows`` are raw SI design rows and ``y`` the contract's output values on them; the fitted
    target under the set's own response transform is what the affine fit is scored against, so a
    nondimensionalising transform neither creates nor hides a leak.
    """
    if not 0.0 <= threshold < 1.0:
        raise PhysicsFeatureError(f"the leakage threshold must be in [0, 1), got {threshold!r}")
    matrix = feature_set.design_matrix(raw_rows, names)
    targets = feature_set.targets(raw_rows, y, names)
    per_feature = {feature.name: affine_residual_relative(matrix[:, j:j + 1], targets)
                   for j, feature in enumerate(feature_set.features)}
    return LeakageAudit(model_id=feature_set.model_id, output=feature_set.output, n_rows=int(targets.size),
                        declared_target_knowledge=feature_set.target_knowledge,
                        residual_relative=affine_residual_relative(matrix, targets),
                        per_feature_residuals=per_feature, threshold=float(threshold))


def generalization_feature_set(feature_set: PhysicsFeatureSet, raw_rows: np.ndarray, y: np.ndarray,
                               names: Sequence[str], threshold: float = LEAKAGE_RESIDUAL_RELATIVE) -> PhysicsFeatureSet:
    """Return ``feature_set`` when it passes the leakage gate; raise ``PhysicsFeatureError`` stating why not.

    The gate every generalization and extrapolation evaluation in
    :mod:`orbitopt.science.physics_features.generalization` runs before its first fit.
    """
    audit = audit_feature_set(feature_set, raw_rows, y, names, threshold=threshold)
    if not audit.generalization_admissible:
        raise PhysicsFeatureError(f"generalization evaluation refused: {audit.refusal_reason}")
    return feature_set
