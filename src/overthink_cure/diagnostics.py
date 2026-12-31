"""Unified diagnostic and audit utilities for Overthinking Contagion Collapse:
1. Discrete 16-bin survival S(t) and Eq. (1) covariate-shift hazard decomposition.
2. Fixed-prefix 32-token pre-closing reflection-token probe (strictly asserting full n_prompts coverage).
3. Common-closed principal-stratum OOD spillover decomposition (exact additive identity + 95% CI).
4. Body-only exact-match and 13-gram benchmark decontamination audit.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .stats import exact_mcnemar
from .thinking_utils import find_subseq, get_end_think_ids


def compute_survival_and_16bin_hazard(think_lens: list[int], closed_flags: list[bool], budget: int = 2048) -> dict:
    """Compute 16-bin empirical survival S(t) and arithmetic-mean bin hazard over 128-token bins."""
    n = max(1, len(think_lens))
    bins = [128 * k for k in range(1, 17)]
    surv = []
    for b in bins:
        n_unclosed_gt_b = sum(1 for L, cl in zip(think_lens, closed_flags) if (not cl) or (L > b))
        surv.append(round(100.0 * n_unclosed_gt_b / n, 2))
    bin_haz = []
    prev_s = 100.0
    for s in surv:
        if prev_s > 1e-9:
            bin_haz.append(max(0.0, (prev_s - s) / prev_s))
        else:
            bin_haz.append(0.0)
        prev_s = s
    return {
        "n_prompts": len(think_lens),
        "bins": bins,
        "survival_pct": surv,
        "arith_mean_bin_hazard_pct": round(100.0 * float(np.mean(bin_haz)), 3),
        "geom_equiv_bin_hazard_pct": round(100.0 * (1.0 - (max(surv[-1], 1e-9) / 100.0) ** (1.0 / 16.0)), 3),
    }


@torch.inference_mode()
def probe_fixed_prefix_reflection(
    model,
    tok,
    base_traces: list[dict],
    reflection_token_ids: list[int],
    device: str,
    n_prompts: int = 200,
    window: int = 32,
) -> dict:
    """Score summed softmax probability over reflection cue tokens in the final `window` tokens
    preceding `</think>` on fixed Base prefixes (explicitly separating closed vs truncated)."""
    assert len(base_traces) == n_prompts, f"Expected {n_prompts} traces, got {len(base_traces)} (prevents [:100] slicing bugs)"
    end_think_ids = get_end_think_ids(tok)
    refl_idx = torch.tensor(reflection_token_ids, dtype=torch.long, device=device)
    all_probs, closed_probs = [], []
    for tr in base_traces:
        p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
        pos = find_subseq(r_ids, end_think_ids)
        is_closed = pos != -1
        think_end = pos if is_closed else len(r_ids)
        if think_end < 2:
            continue
        full = torch.tensor([p_ids + r_ids[:think_end]], dtype=torch.long, device=device)
        p_len = len(p_ids)
        logits = model(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + think_end, :].float()
        probs = F.softmax(logits, dim=-1).index_select(-1, refl_idx).sum(dim=-1)
        w_prob = float(probs[max(0, think_end - window) :].mean().item())
        all_probs.append(w_prob)
        if is_closed:
            closed_probs.append(w_prob)
    return {
        "n_fixed_prefixes_all": len(all_probs),
        "n_fixed_prefixes_closed": len(closed_probs),
        "fixed_base_pre_close32_p_reflection": round(float(np.mean(all_probs)) if all_probs else 0.0, 6),
        "fixed_base_pre_close32_p_reflection_closed_only": round(float(np.mean(closed_probs)) if closed_probs else 0.0, 6),
    }


def audit_ood_common_closed(
    base_rows: dict[str, dict],
    cand_rows: dict[str, dict],
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict:
    """Exact additive principal-stratum decomposition on common-closed items (C_base ∩ C_cand):
    Delta_tot = (|C_inter| / N) * Delta_inter + Delta_trunc + Delta_new_closed."""
    ids = sorted(set(base_rows.keys()) & set(cand_rows.keys()))
    N = len(ids)
    assert N > 0
    cb = np.array([int(round(base_rows[k]["think_closed_2048"])) for k in ids])
    cc = np.array([int(round(cand_rows[k]["think_closed_2048"])) for k in ids])
    yb = np.array([float(base_rows[k]["strict_prompt_2048"]) for k in ids])
    yc = np.array([float(cand_rows[k]["strict_prompt_2048"]) for k in ids])

    inter = (cb == 1) & (cc == 1)
    trunc = (cb == 1) & (cc == 0)
    newcl = (cb == 0) & (cc == 1)
    n_inter = int(inter.sum())

    delta_inter = 100.0 * float((yc[inter] - yb[inter]).mean()) if n_inter else 0.0
    decomp_inter = 100.0 * float((yc[inter] - yb[inter]).sum()) / N
    decomp_trunc = -100.0 * float(yb[trunc].sum()) / N
    decomp_new = 100.0 * float(yc[newcl].sum()) / N
    tot_diff = 100.0 * float((yc - yb).mean())
    assert abs((decomp_inter + decomp_trunc + decomp_new) - tot_diff) < 1e-6

    pm = exact_mcnemar(yb[inter], yc[inter])["p_exact"] if n_inter else 1.0
    ci95 = [0.0, 0.0]
    if n_inter >= 2:
        diffs = 100.0 * (yc[inter] - yb[inter])
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
        lo, hi = np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])
        ci95 = [round(float(lo), 1), round(float(hi), 1)]
    return {
        "n_total": N,
        "n_inter": n_inter,
        "delta_tot_pp": round(tot_diff, 2),
        "delta_inter_pp": round(delta_inter, 2),
        "delta_inter_ci95": ci95,
        "decomp_inter_pp": round(decomp_inter, 2),
        "decomp_trunc_loss_pp": round(decomp_trunc, 2),
        "decomp_new_closed_pp": round(decomp_new, 2),
        "p_mcnemar_inter": pm,
    }


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def audit_decontamination(train_prompts: list[str], eval_prompts: list[str], ngram: int = 13) -> dict:
    """Body-only exact-match and word 13-gram overlap decontamination audit."""
    train_exact = {" ".join(_norm_words(p)) for p in train_prompts}
    train_ngrams: set[tuple[str, ...]] = set()
    for p in train_prompts:
        ws = _norm_words(p)
        for i in range(max(0, len(ws) - ngram + 1)):
            train_ngrams.add(tuple(ws[i : i + ngram]))
    exact_hits, ng_hits = 0, 0
    for p in eval_prompts:
        ws = _norm_words(p)
        if " ".join(ws) in train_exact:
            exact_hits += 1
        if any(tuple(ws[i : i + ngram]) in train_ngrams for i in range(max(0, len(ws) - ngram + 1))):
            ng_hits += 1
    n = max(1, len(eval_prompts))
    return {
        "n_total": len(eval_prompts),
        "exact_match_hits": exact_hits,
        "ngram_k": ngram,
        "ngram_hits": ng_hits,
        "ngram_pct": round(100.0 * ng_hits / n, 2),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description="CLI diagnostics for survival/hazard, OOD common-closed audit, and decontamination.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ood = sub.add_parser("ood_common_closed", help="Common-closed principal-stratum OOD decomposition.")
    p_ood.add_argument("--base_jsonl", type=Path, required=True)
    p_ood.add_argument("--cand_jsonl", type=Path, required=True)
    p_ood.add_argument("--n_boot", type=int, default=10000)

    p_surv = sub.add_parser("survival", help="16-bin empirical survival & hazard from item JSONL.")
    p_surv.add_argument("--items_jsonl", type=Path, required=True)
    p_surv.add_argument("--horizon", type=int, default=2048)

    p_dec = sub.add_parser("decontam", help="Body-only exact & 13-gram decontamination.")
    p_dec.add_argument("--train_jsonl", type=Path, required=True)
    p_dec.add_argument("--test_jsonl", type=Path, required=True)
    p_dec.add_argument("--ngram", type=int, default=13)

    args = ap.parse_args(argv)
    if args.cmd == "ood_common_closed":
        b_rows = {str(r["problem_id"]): r for r in (json.loads(l) for l in args.base_jsonl.read_text().splitlines() if l.strip())}
        c_rows = {str(r["problem_id"]): r for r in (json.loads(l) for l in args.cand_jsonl.read_text().splitlines() if l.strip())}
        print(json.dumps(audit_ood_common_closed(b_rows, c_rows, n_boot=args.n_boot), indent=2))
    elif args.cmd == "survival":
        rows = [json.loads(l) for l in args.items_jsonl.read_text().splitlines() if l.strip()]
        lens = [int(r.get("think_tokens", r.get("gen_tokens_2048", r.get("gen_tokens", args.horizon)))) for r in rows]
        closed = [bool(r.get(f"think_closed_{args.horizon}", False)) for r in rows]
        print(json.dumps(compute_survival_and_16bin_hazard(lens, closed, budget=args.horizon), indent=2))
    elif args.cmd == "decontam":
        tr = [json.loads(l)["prompt"] for l in args.train_jsonl.read_text().splitlines() if l.strip()]
        te = [json.loads(l)["prompt"] for l in args.test_jsonl.read_text().splitlines() if l.strip()]
        print(json.dumps(audit_decontamination(tr, te, ngram=args.ngram), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
