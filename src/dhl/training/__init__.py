"""Training objectives for learned CPPI policies.

This package holds the loss functions the learned policies train
against. The first module, :mod:`dhl.training.objectives`, is the
R2 correctly signed pathwise downside objective: every penalty
enters a minimization loss with a positive sign, and the components
are introduced one at a time so each contribution can be isolated.

The private ``round2/`` trainer (``round2_common.py``) is not
migrated here. That file lives outside the public repo, and the
public objectives module is the migration target for its loss, not
a line-for-line port of its trainer.
"""

from dhl.training.objectives import (
    ObjectiveConfig,
    ablation_configs,
    cvar_pathwise_shortfall,
    lexicographic_rank,
    pareto_frontier,
    pathwise_loss,
    protected_log_utility,
    softmin_path_min,
    wealth_only_rank,
)

__all__ = [
    "ObjectiveConfig",
    "ablation_configs",
    "cvar_pathwise_shortfall",
    "lexicographic_rank",
    "pareto_frontier",
    "pathwise_loss",
    "protected_log_utility",
    "softmin_path_min",
    "wealth_only_rank",
]
