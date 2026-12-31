"""Core package for diagnosing and curing Overthinking Contagion Collapse."""

__version__ = "1.0.0"

from .diagnostics import (
    audit_decontamination,
    audit_ood_common_closed,
    compute_survival_and_16bin_hazard,
    probe_fixed_prefix_reflection,
)
from .rewards import (
    compute_concise_reward,
    compute_exact_rkl_loss,
    compute_forward_kl_loss,
    compute_jsd_loss,
    compute_pg_rkl_loss,
    compute_stop_shielded_rkl,
    extract_pred_norm_unsupervised,
    grade_math,
    project_stop_shield_probs,
)
from .stats import (
    crossed_re_sensitivity,
    exact_mcnemar,
    holm_bonferroni,
    one_sided_non_inferiority,
    paired_bootstrap_ci,
    paired_sign_flip_permutation,
    seed_level_welch_t,
)

__all__ = [
    "__version__",
    "audit_decontamination",
    "audit_ood_common_closed",
    "compute_concise_reward",
    "compute_exact_rkl_loss",
    "compute_forward_kl_loss",
    "compute_jsd_loss",
    "compute_pg_rkl_loss",
    "compute_stop_shielded_rkl",
    "compute_survival_and_16bin_hazard",
    "crossed_re_sensitivity",
    "exact_mcnemar",
    "extract_pred_norm_unsupervised",
    "grade_math",
    "holm_bonferroni",
    "one_sided_non_inferiority",
    "paired_bootstrap_ci",
    "paired_sign_flip_permutation",
    "probe_fixed_prefix_reflection",
    "project_stop_shield_probs",
    "seed_level_welch_t",
]
