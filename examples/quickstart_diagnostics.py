#!/usr/bin/env python3
"""Minimal CPU-only quickstart demonstrating core Overthinking Contagion Collapse utilities:
1. Exact float64 multi-token excess-only probability-simplex Stop-Shield RKL.
2. Floor-protected Budget-GRPO length-aware reward shaping.
3. Common-closed principal-stratum OOD decomposition & crossed-RE statistical audit.
"""
from __future__ import annotations

import numpy as np
import torch

from overthink_cure import (
    audit_ood_common_closed,
    compute_concise_reward,
    compute_stop_shielded_rkl,
    crossed_re_sensitivity,
)


def main() -> None:
    # 1. Exact float64 multi-token |S|>=2 excess-only simplex Stop-Shield (adversarial overflow)
    p_s = torch.tensor([[0.70, 0.20, 0.05, 0.05]], dtype=torch.float64)
    p_t = torch.tensor([[0.05, 0.80, 0.10, 0.05]], dtype=torch.float64)
    loss_shield = compute_stop_shielded_rkl(
        torch.log(p_s), torch.log(p_t), shield_ids=[0, 1], space="prob_simplex"
    )
    assert float(loss_shield.item()) >= 0.0
    print(f"[1] Prob-simplex Stop-Shield RKL (|S|=2 overflow): {loss_shield.item():.6f} (>= 0)")

    # 2. Budget-GRPO reward shaping across concise, verbose, and floor-protected trajectories
    r_floor_short = compute_concise_reward(think_len=96, roll_max=1536, min_floor=128, concise_bonus=0.55)
    r_concise = compute_concise_reward(think_len=400, roll_max=1536, min_floor=128, concise_bonus=0.55)
    r_verbose = compute_concise_reward(think_len=1400, roll_max=1536, min_floor=128, concise_bonus=0.55)
    assert r_floor_short > r_concise > r_verbose
    print(f"[2] Budget-GRPO rewards: L=96 -> {r_floor_short:.3f}, L=400 -> {r_concise:.3f}, L=1400 -> {r_verbose:.3f}")

    # 3. Principal-stratum OOD decomposition (Delta_tot = (|C_inter|/N)*Delta_inter + Delta_tr + Delta_new)
    base_rows = {
        "0": {"think_closed_2048": 1, "strict_prompt_2048": 1},
        "1": {"think_closed_2048": 1, "strict_prompt_2048": 1},
        "2": {"think_closed_2048": 1, "strict_prompt_2048": 0},
        "3": {"think_closed_2048": 0, "strict_prompt_2048": 0},
    }
    cand_rows = {
        "0": {"think_closed_2048": 1, "strict_prompt_2048": 1},
        "1": {"think_closed_2048": 0, "strict_prompt_2048": 0},  # newly truncated by overthinking
        "2": {"think_closed_2048": 1, "strict_prompt_2048": 1},
        "3": {"think_closed_2048": 1, "strict_prompt_2048": 1},
    }
    ood = audit_ood_common_closed(base_rows, cand_rows, n_boot=1000, seed=42)
    lhs = ood["decomp_inter_pp"] + ood["decomp_trunc_loss_pp"] + ood["decomp_new_closed_pp"]
    assert abs(lhs - ood["delta_tot_pp"]) < 0.05
    print(f"[3] OOD additive identity: {lhs:+.2f} pp == delta_tot {ood['delta_tot_pp']:+.2f} pp")

    # 4. Bounded independent-MS Crossed-RE sensitivity check
    rng = np.random.default_rng(7)
    b_mat = rng.binomial(1, 0.35, size=(1, 100)).astype(float) * 100.0
    c_mat = rng.binomial(1, 0.50, size=(3, 100)).astype(float) * 100.0
    cre = crossed_re_sensitivity(b_mat, c_mat, margin_pp=3.0)
    assert cre["se_tot_pp"] >= max(cre["se_item_pp"], cre["se_seed_pp"])
    print(f"[4] Crossed-RE: diff={cre['diff_pp']:+.2f} pp, SE_tot={cre['se_tot_pp']:.2f}, df_ws={cre['df_ws']:.1f}")


if __name__ == "__main__":
    main()
