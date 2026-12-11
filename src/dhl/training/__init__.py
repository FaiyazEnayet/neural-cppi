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
from dhl.training.regime_groups import (
    RegimePartition,
    canonical_partition,
    check_disjoint,
    group_sampler,
    train_test_split,
    worst_group_report,
)
from dhl.training.robust_objectives import (
    dro_weights,
    group_mean_losses,
    robust_objective,
    robust_pathwise_loss,
    worst_group_loss,
)

__all__ = [
    "COMPONENTS",
    "ObjectiveConfig",
    "RegimePartition",
    "ablation_configs",
    "canonical_partition",
    "check_disjoint",
    "cvar_pathwise_shortfall",
    "dro_weights",
    "group_mean_losses",
    "group_sampler",
    "lexicographic_rank",
    "pareto_frontier",
    "pathwise_drawdowns",
    "pathwise_loss",
    "pathwise_shortfalls",
    "protected_log_utility",
    "robust_objective",
    "robust_pathwise_loss",
    "softmin_path_min",
    "train_test_split",
    "wealth_only_rank",
    "worst_group_loss",
    "worst_group_report",
]
