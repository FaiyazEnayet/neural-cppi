"""Pathwise downside learning objectives (R2).

The corrected loss family, its component-wise ablation, the
constraint-first candidate ranking and the growth-risk frontier live
in ``dhl.training.objectives``. The benchmark runner that trains and
compares policies under these objectives lives in
``dhl.benchmarks.objectives``.
"""

from dhl.training.objectives import (
    COMPONENTS,
    ObjectiveConfig,
    ablation_configs,
    cvar_pathwise_shortfall,
    lexicographic_rank,
    pareto_frontier,
    pathwise_drawdowns,
    pathwise_loss,
    pathwise_shortfalls,
    protected_log_utility,
    softmin_path_min,
    wealth_only_rank,
)

__all__ = [
    "COMPONENTS",
    "ObjectiveConfig",
    "ablation_configs",
    "cvar_pathwise_shortfall",
    "lexicographic_rank",
    "pareto_frontier",
    "pathwise_drawdowns",
    "pathwise_loss",
    "pathwise_shortfalls",
    "protected_log_utility",
    "softmin_path_min",
    "wealth_only_rank",
]
