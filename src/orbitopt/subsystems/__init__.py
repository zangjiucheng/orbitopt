"""Spacecraft subsystem modeling (epic E22): typed ports, reference models
and time-series budgets for power, thermal and communications.

Qt-free core. See :mod:`.ports` for the contracts and :mod:`.reference`
for the analytic reference models and named consumers.
"""
from __future__ import annotations

from .ports import (KINDS, REQUIRED_INPUT_VOCABULARY, BudgetSample, BudgetSeries, Channel,
                    SubsystemContext, SubsystemContractError, SubsystemMetadata, SubsystemModel,
                    SubsystemRegistry)
from .reference import (CONSUMERS, FreeSpaceLinkBudget, LumpedNodeThermal, LumpedSolarPower,
                        REFERENCE_MODELS, budget_report, default_registry, get_consumer, orbit_history)

__all__ = ["CONSUMERS", "KINDS", "REFERENCE_MODELS", "REQUIRED_INPUT_VOCABULARY",
           "BudgetSample", "BudgetSeries", "Channel", "FreeSpaceLinkBudget", "LumpedNodeThermal",
           "LumpedSolarPower", "SubsystemContext", "SubsystemContractError", "SubsystemMetadata",
           "SubsystemModel", "SubsystemRegistry", "budget_report", "default_registry", "get_consumer",
           "orbit_history"]
