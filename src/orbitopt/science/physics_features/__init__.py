"""Physics-informed features for surrogate models, and the paired evidence that they help (E15-04).

Raw SI inputs are a legitimate choice of coordinates and often a poor one. This
subpackage states a better choice per case, in a form a report can be checked
against:

* :class:`~orbitopt.science.physics_features.base.PhysicsFeature` — one engineered
  column, with its dimension, its physical argument and its provenance;
* :class:`~orbitopt.science.physics_features.PhysicsFeatureSet` — the features, the
  target transform and the physical constraints registered for one contract
  output, which is what :func:`featurize` and :func:`feature_study` read;
* the constraints in :mod:`~orbitopt.science.physics_features.consistency` —
  conservation, monotonicity, bounds, self-similarity and asymptotics, asked of a
  *fitted model's* predictions rather than of the simulator;
* :func:`feature_study` — the paired comparison: both arms on the same rows, the
  same folds, the same output unit, with a Wilcoxon signed-rank test on the
  differences.

Importing this package registers the four feature sets of the E15 reference cases.
"""

from __future__ import annotations

from .base import (FEATURE_KINDS, FEATURE_SETS, IDENTITY_RESPONSE, TRANSFORM_MODES, PhysicsFeature,
                  PhysicsFeatureSet, ResponseTransform, feature_set, feature_window, featurize, list_feature_sets,
                  register_feature_set)
from .comparison import (COMPARISON_FORMAT, COMPARISON_SCHEMA_VERSION, PHYSICS_ARM, RAW_ARM, ArmResult, FeatureRun,
                         FeatureStudy, PairedModel, PairedSample, feature_study)
from .consistency import (CONSTRAINT_KINDS, INTERVAL_LEVEL, AsymptoticConvergenceConstraint, BoundConstraint,
                          ConservationBalanceConstraint, ConstraintCheck, ConstraintProbe, MonotonicityConstraint,
                          PhysicalConstraint, ScaleInvarianceConstraint, check_constraint, check_constraints)
from . import sets  # noqa: F401 -- importing registers the reference feature sets

__all__ = ["AsymptoticConvergenceConstraint", "ArmResult", "BoundConstraint", "COMPARISON_FORMAT",
           "COMPARISON_SCHEMA_VERSION", "CONSTRAINT_KINDS", "ConservationBalanceConstraint",
           "ConstraintCheck", "ConstraintProbe", "FEATURE_KINDS", "FEATURE_SETS", "FeatureRun", "FeatureStudy",
           "IDENTITY_RESPONSE", "INTERVAL_LEVEL", "MonotonicityConstraint", "PHYSICS_ARM", "PairedModel",
           "PairedSample", "PhysicalConstraint", "PhysicsFeature", "PhysicsFeatureSet", "RAW_ARM",
           "ResponseTransform", "ScaleInvarianceConstraint", "TRANSFORM_MODES", "check_constraint",
           "check_constraints", "feature_set", "feature_study", "feature_window", "featurize", "list_feature_sets",
           "register_feature_set"]
