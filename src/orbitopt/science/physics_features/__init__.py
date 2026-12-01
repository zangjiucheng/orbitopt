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
  same folds, the same output unit, with grouped and pooled tests on the
  differences;
* :func:`~orbitopt.science.physics_features.leakage.audit_feature_set` and
  :func:`~orbitopt.science.physics_features.leakage.generalization_feature_set` —
  the leakage gate (E15C-06): a set whose columns affine-encode its target cannot
  carry a generalization evaluation;
* :func:`~orbitopt.science.physics_features.generalization.extrapolation_study` —
  fit inside the registered window, score across regimes that leave it.

Importing this package registers the feature sets of the E15 reference cases and
the E15C-06 fin.
"""

from __future__ import annotations

from .base import (FEATURE_KINDS, FEATURE_SETS, IDENTITY_RESPONSE, TRANSFORM_MODES, PhysicsFeature,
                  PhysicsFeatureSet, ResponseTransform, feature_set, feature_window, featurize, list_feature_sets,
                  register_feature_set)
from .comparison import (COMPARISON_FORMAT, COMPARISON_SCHEMA_VERSION, PHYSICS_ARM, RAW_ARM, UNIT_OF_INDEPENDENCE,
                         ArmResult, FeatureRun, FeatureStudy, PairedModel, PairedSample, feature_study)
from .consistency import (CONSTRAINT_KINDS, INTERVAL_LEVEL, AsymptoticConvergenceConstraint, BoundConstraint,
                          ConservationBalanceConstraint, ConstraintCheck, ConstraintProbe, MonotonicityConstraint,
                          PhysicalConstraint, ScaleInvarianceConstraint, check_constraint, check_constraints)
from .generalization import (EXTRAPOLATION, GENERALIZATION_FORMAT, GENERALIZATION_SCHEMA_VERSION, INTERPOLATION,
                             GeneralizationStudy, RegimeResult, extrapolation_study)
from .leakage import (LEAKAGE_RESIDUAL_RELATIVE, LeakageAudit, affine_residual_relative, audit_feature_set,
                      generalization_feature_set)
from .base import TARGET_KNOWLEDGE
from . import sets  # noqa: F401 -- importing registers the reference feature sets

__all__ = ["AsymptoticConvergenceConstraint", "ArmResult", "BoundConstraint", "COMPARISON_FORMAT",
           "COMPARISON_SCHEMA_VERSION", "CONSTRAINT_KINDS", "ConservationBalanceConstraint",
           "ConstraintCheck", "ConstraintProbe", "EXTRAPOLATION", "FEATURE_KINDS", "FEATURE_SETS", "FeatureRun",
           "FeatureStudy", "GENERALIZATION_FORMAT", "GENERALIZATION_SCHEMA_VERSION", "GeneralizationStudy",
           "IDENTITY_RESPONSE", "INTERPOLATION", "INTERVAL_LEVEL", "LEAKAGE_RESIDUAL_RELATIVE", "LeakageAudit",
           "MonotonicityConstraint", "PHYSICS_ARM", "PairedModel", "PairedSample", "PhysicalConstraint",
           "PhysicsFeature", "PhysicsFeatureSet", "RAW_ARM", "RegimeResult", "ResponseTransform",
           "ScaleInvarianceConstraint", "TARGET_KNOWLEDGE", "TRANSFORM_MODES", "affine_residual_relative",
           "audit_feature_set", "check_constraint", "check_constraints", "extrapolation_study", "feature_set",
           "feature_study", "feature_window", "featurize", "generalization_feature_set", "list_feature_sets",
           "register_feature_set"]
