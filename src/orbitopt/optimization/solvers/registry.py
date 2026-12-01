"""The solver registry: solver ids to solvers, and which of them can take a given problem.

``compatible`` answers for a deterministic problem and for an
``UncertainProblem`` alike; a solver that needs uncertainty is only offered
when the problem declares some.
"""

from __future__ import annotations

from typing import Any, Iterable

from ..classify import classify
from ..errors import InvalidProblemError
from ..problem import OptimizationProblem
from ..result import OptimizationResult
from ..uncertainty import UncertainProblem, validate_uncertain_problem
from .base import Solver, SolverCapability, require_valid
from .bayesian import BayesianOptimizationSolver
from .cma_solvers import CmaEsSolver
from .enumeration import EnumerationSolver
from .pygmo_solvers import Nsga2Solver
from .risk import RiskSolver
from .robust_surrogate import RobustSurrogateSolver
from .saa import SaaSolver
from .scipy_solvers import DifferentialEvolutionSolver, HighsSolver, LbfgsbSolver, SlsqpSolver


def _specialisation(capability: SolverCapability) -> tuple:
    """Sort key: the least general solver first, then the id, so the order never depends on registration.

    A solver that walks the whole domain comes after every other solver that takes the same problems, and a solver
    with an ``evaluation_cap`` comes after every solver of the same form and constraints that can spend the budget.
    """
    return (capability.max_form, capability.supports_constraints, capability.supports_equality,
            capability.evaluation_cap is not None, capability.supports_integers, capability.is_global,
            capability.max_domain_size is not None, capability.solver_id)


class SolverRegistry:
    """Solvers by ``capability.solver_id``; ``default_registry()`` holds every built-in."""

    def __init__(self, solvers: Iterable[Solver] = ()):
        self._solvers: dict[str, Solver] = {}
        for solver in solvers:
            self.register(solver)

    def register(self, solver: Solver) -> None:
        """Add a solver; its id must be new."""
        solver_id = solver.capability.solver_id
        if solver_id in self._solvers:
            raise ValueError(f"solver {solver_id!r} is already registered")
        self._solvers[solver_id] = solver

    def get(self, solver_id: str) -> Solver:
        """The solver with this id; ``KeyError`` naming the known ids otherwise."""
        try:
            return self._solvers[solver_id]
        except KeyError:
            raise KeyError(f"no solver {solver_id!r}; known: {sorted(self._solvers)}") from None

    def capabilities(self) -> tuple[SolverCapability, ...]:
        """Every registered solver's capability, available or not, by id."""
        return tuple(sorted((s.capability for s in self._solvers.values()), key=lambda c: c.solver_id))

    def compatible(self, problem: OptimizationProblem | UncertainProblem) -> tuple[Solver, ...]:
        """The available solvers whose capability takes ``problem``, most specialised first.

        An ``UncertainProblem`` is matched against the deterministic problem it
        wraps, and a solver that requires uncertainty is kept in only when the
        section declares at least one uncertain parameter: the same rule that
        keeps a stochastic solver away from a deterministic problem.

        Raises ``InvalidProblemError`` for an invalid problem, wrapper included.
        """
        axes = 0
        if isinstance(problem, UncertainProblem):
            errors = validate_uncertain_problem(problem)
            if errors:
                raise InvalidProblemError(errors)
            axes, problem = len(problem.uncertainty.parameters), problem.problem
        require_valid(problem)
        structure = classify(problem)
        capable = [(s.capability, s) for s in self._solvers.values()]
        capable = [(c, s) for c, s in capable if c.available and c.uncertainty_rejection(axes) is None
                   and c.rejection(structure) is None]
        return tuple(s for _, s in sorted(capable, key=lambda pair: _specialisation(pair[0])))

    def solve_with(self, problem: OptimizationProblem | UncertainProblem, solver_id: str,
                   **kwargs: Any) -> OptimizationResult:
        """``get(solver_id).solve(problem, **kwargs)``: the same call for every solver.

        A wrapper reaches a solver that reads uncertainty (its own result type
        comes back); a deterministic solver's ``solve`` never sees one, because
        ``compatible`` and its own guard refuse it.
        """
        return self.get(solver_id).solve(problem, **kwargs)


def default_registry() -> SolverRegistry:
    """A registry of every built-in solver, including those whose backend is not installed.

    The robust counterpart and the DRO solver are imported inside the function:
    they depend on the registry's own module-level machinery, so a module-level
    import would be a cycle.
    """
    from ..dro import DroSolver
    from ..robust import RobustCounterpartSolver
    return SolverRegistry([HighsSolver(), SlsqpSolver(), LbfgsbSolver(), DifferentialEvolutionSolver(),
                           CmaEsSolver(), BayesianOptimizationSolver(), Nsga2Solver(), SaaSolver(), RiskSolver(),
                           RobustSurrogateSolver(), EnumerationSolver(), RobustCounterpartSolver(), DroSolver()])
