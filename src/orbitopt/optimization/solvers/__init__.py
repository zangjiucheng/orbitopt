"""Solver registry and adapters (E14-03): one call solves an IR problem with any compatible solver.

``default_registry().compatible(problem)`` lists the installed solvers that can
take a problem, most specialised first, and every solver's ``solve`` returns
the shared ``OptimizationResult``. A solver that reads an uncertainty section
(E16-03's ``SaaSolver``, E16-05's ``RiskSolver``) takes an ``UncertainProblem`` instead and returns its
own result, which carries the same fields plus what its stochastic answer means.
Backends (scipy, pygmo, cma) are imported only when a solver runs. See
``docs/optimization/solvers.md``.
"""

from .base import (CONVERGENCE_MEANINGS, RESTORE_STEPS, SELECTION_FRACTION, AdapterSolver, BudgetExhausted, OptionSpec,
                   Outcome, Run, Solver, SolverCapability, band_fraction, restoration_reserve)
from .bayesian import BayesianOptimizationSolver
from .cma_solvers import CmaEsSolver
from .enumeration import EnumerationSolver
from .pygmo_solvers import Nsga2Solver
from .registry import SolverRegistry, default_registry
from .risk import RiskConstraint, RiskResult, RiskSolver
from .robust_surrogate import RobustSurrogateResult, RobustSurrogateSolver
from .saa import SaaBatch, SaaResult, SaaRound, SaaSolver
from .scipy_solvers import DifferentialEvolutionSolver, HighsSolver, LbfgsbSolver, SlsqpSolver

__all__ = [
    "AdapterSolver", "BayesianOptimizationSolver", "BudgetExhausted", "CONVERGENCE_MEANINGS", "CmaEsSolver",
    "DifferentialEvolutionSolver", "EnumerationSolver", "HighsSolver", "LbfgsbSolver", "Nsga2Solver", "OptionSpec",
    "Outcome", "RESTORE_STEPS", "RiskConstraint", "RiskResult", "RiskSolver", "RobustSurrogateResult",
    "RobustSurrogateSolver", "Run", "SELECTION_FRACTION", "SaaBatch", "SaaResult", "SaaRound", "SaaSolver",
    "SlsqpSolver", "Solver", "SolverCapability", "SolverRegistry", "band_fraction", "default_registry",
    "restoration_reserve",
]
