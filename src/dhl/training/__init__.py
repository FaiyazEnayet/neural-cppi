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
    per_group_metrics,
    train_test_split,
    update_dro_weights,
    worst_group_report,
)
from dhl.training.robust_objectives import (
    compare_robust_modes,
    differentiable_robust_loss,
    dro_weights,
    group_mean_losses,
    robust_objective,
    robust_pathwise_loss,
    train_robust_cppi_policy,
    worst_group_loss,
)

__all__ = [
    "COMPONENTS",
    "ObjectiveConfig",
    "RegimePartition",
    "ablation_configs",
    "canonical_partition",
    "check_disjoint",
    "compare_robust_modes",
    "cvar_pathwise_shortfall",
    "differentiable_robust_loss",
    "dro_weights",
    "group_mean_losses",
    "group_sampler",
    "per_group_metrics",
    "lexicographic_rank",
    "pareto_frontier",
    "pathwise_drawdowns",
    "pathwise_loss",
    "pathwise_shortfalls",
    "protected_log_utility",
    "robust_objective",
    "robust_pathwise_loss",
    "train_robust_cppi_policy",
    "softmin_path_min",
    "train_test_split",
    "update_dro_weights",
    "wealth_only_rank",
    "worst_group_loss",
    "worst_group_report",
]
