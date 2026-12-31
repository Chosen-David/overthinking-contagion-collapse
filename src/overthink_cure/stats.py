"""Statistical inference utilities: paired percentile bootstrap 95% CIs, Monte Carlo paired
sign-flip permutation (Phipson-Smyth +1), exact McNemar (binary only), Holm-Bonferroni
step-down correction, percentile bootstrap one-sided non-inferiority, unpaired seed-level
Welch t-tests, and crossed-random-effects sensitivity variance."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta I_x(a, b) (Lentz method)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc_reg(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_sf(t: float, df: float) -> float:
    """Exact survival function P(T_df > t) for Student-t with arbitrary positive real df."""
    if df <= 0.0:
        raise ValueError("df must be positive")
    if abs(t) < 1e-15:
        return 0.5
    x = df / (df + t * t)
    half_two_tail = 0.5 * _betainc_reg(0.5 * df, 0.5, x)
    return half_two_tail if t > 0.0 else (1.0 - half_two_tail)


def _student_t2_sf(t: float) -> float:
    """Exact survival function P(T > t) for Student-t with df=2."""
    return 0.5 - t / (2.0 * math.sqrt(2.0 + t * t))


def load_metric_map(jsonl_path: Path, metric: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(jsonl_path) as f:
        for line in f:
            r = json.loads(line)
            if metric in r:
                out[str(r["problem_id"])] = float(r[metric])
    return out


def paired_bootstrap_ci(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2027,
) -> dict:
    """Paired percentile bootstrap 95% CI with +1/(B+1) Monte Carlo resolution floor."""
    assert len(base_vals) == len(cand_vals) and len(base_vals) > 0
    diff = cand_vals - base_vals
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    c_le = int(np.sum(boot_means <= 0.0))
    c_ge = int(np.sum(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * (min(c_le, c_ge) + 1.0) / (n_boot + 1.0))
    return {
        "n": int(len(diff)),
        "base_pct": round(100.0 * float(base_vals.mean()), 2),
        "cand_pct": round(100.0 * float(cand_vals.mean()), 2),
        "delta_pp": round(100.0 * float(diff.mean()), 2),
        "ci95_lo_pp": round(100.0 * float(lo), 2),
        "ci95_hi_pp": round(100.0 * float(hi), 2),
        "p_two_sided": round(p_two, 6),
    }


def paired_sign_flip_permutation(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    n_perm: int = 100000,
    seed: int = 2027,
) -> dict:
    """Monte Carlo paired sign-flip permutation test valid for binary OR continuous/pooled item scores."""
    assert len(base_vals) == len(cand_vals) and len(base_vals) > 0
    diff = cand_vals - base_vals
    obs = abs(float(diff.mean()))
    if obs < 1e-12:
        return {"n": int(len(diff)), "delta_pp": 0.0, "p_perm": 1.0}
    rng = np.random.default_rng(seed)
    n_ge = 0
    chunk = 10000
    for start in range(0, n_perm, chunk):
        sz = min(chunk, n_perm - start)
        signs = rng.choice([-1.0, 1.0], size=(sz, len(diff)))
        pm = (signs * diff[None, :]).mean(axis=1)
        n_ge += int(np.sum(np.abs(pm) >= obs - 1e-12))
    p_perm = min(1.0, (n_ge + 1.0) / (n_perm + 1.0))
    return {"n": int(len(diff)), "delta_pp": round(100.0 * float(diff.mean()), 2), "p_perm": round(p_perm, 6)}


def exact_mcnemar(base_vals: np.ndarray, cand_vals: np.ndarray) -> dict:
    """Exact two-sided binomial McNemar test for paired STRICTLY BINARY {0,1} outcomes.
    Computed in log-space via lgamma + log-sum-exp to prevent 0.5**m underflow for m>=1075."""
    is_bin = bool(np.all((base_vals == 0) | (base_vals == 1)) and np.all((cand_vals == 0) | (cand_vals == 1)))
    if not is_bin:
        raise ValueError("exact_mcnemar requires strictly binary {0,1} arrays; use paired_sign_flip_permutation for pooled/sampled scores.")
    b01 = int(np.sum((base_vals == 0) & (cand_vals == 1)))
    b10 = int(np.sum((base_vals == 1) & (cand_vals == 0)))
    m = b01 + b10
    if m == 0:
        return {"b01": 0, "b10": 0, "p_exact": 1.0}
    k = min(b01, b10)
    log_half_m = -m * math.log(2.0)
    lg_m1 = math.lgamma(m + 1)
    lterms = [lg_m1 - math.lgamma(i + 1) - math.lgamma(m - i + 1) + log_half_m for i in range(k + 1)]
    mx_lt = max(lterms)
    tail = math.exp(mx_lt) * sum(math.exp(lt - mx_lt) for lt in lterms)
    return {"b01": b01, "b10": b10, "p_exact": round(min(1.0, 2.0 * tail), 6)}


def one_sided_non_inferiority(
    base_vals: np.ndarray,
    cand_vals: np.ndarray,
    margin_pp: float = 3.0,
    n_boot: int = 100000,
    seed: int = 2027,
) -> dict:
    """Percentile paired bootstrap one-sided non-inferiority (H0: delta <= -margin_pp)
    and two-sided TOST equivalence (+/-margin_pp), aligned with percentile ci90_pp
    (so p_noninferior < 0.05 iff ci90_pp[0] > -margin_pp up to the +1/(B+1) MC floor)."""
    diff_pp = 100.0 * (cand_vals - base_vals)
    obs_pp = float(diff_pp.mean())
    sd = float(np.std(diff_pp))
    if sd < 1e-12:
        # Degenerate zero-variance array (e.g. 0/40 vs 0/40 tie): do NOT fabricate p=1e-5!
        return {
            "margin_pp": margin_pp,
            "zero_variance": True,
            "ci90_pp": [round(obs_pp, 2), round(obs_pp, 2)],
            "p_noninferior": None,
            "p_tost_equiv": None,
            "noninferior_at_005": False,
        }
    rng = np.random.default_rng(seed)
    bms = []
    chunk = 10000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, len(diff_pp), size=(sz, len(diff_pp)))
        bms.append(diff_pp[idx].mean(axis=1))
    bm = np.concatenate(bms)
    lo90, hi90 = np.percentile(bm, [5.0, 95.0])
    # Percentile bootstrap NI p-value aligned with percentile ci90_pp
    p_noninf = (int(np.sum(bm <= -margin_pp + 1e-12)) + 1.0) / (n_boot + 1.0)
    p_upper = (int(np.sum(bm >= margin_pp - 1e-12)) + 1.0) / (n_boot + 1.0)
    return {
        "margin_pp": margin_pp,
        "zero_variance": False,
        "ci90_pp": [round(float(lo90), 2), round(float(hi90), 2)],
        "p_noninferior": round(min(1.0, p_noninf), 6),
        "p_tost_equiv": round(min(1.0, max(p_noninf, p_upper)), 6),
        "noninferior_at_005": bool(p_noninf < 0.05),
    }


# Backwards-compatible alias
tost_non_inferiority = one_sided_non_inferiority


def seed_level_paired_t(seed_diffs_pp: list[float], margin_pp: float = 3.0) -> dict:
    """Exact seed-level paired t-test (df=n_seeds-1; exact closed-form for n_seeds=3 / df=2)."""
    arr = np.asarray(seed_diffs_pp, dtype=np.float64)
    n = len(arr)
    assert n == 3, "Closed-form exact Student-t helper currently targets n_seeds=3 (df=2)."
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit_95 = 4.302652729911275  # exact t_{0.975, df=2}
    if se < 1e-12:
        return {
            "n_seeds": n,
            "df": n - 1,
            "zero_se": True,
            "seed_diffs_pp": [round(float(x), 2) for x in arr],
            "mean_pp": round(mean, 2),
            "ci95_t_pp": [round(mean, 2), round(mean, 2)],
            "p_t_two_sided": None,
            "p_t_noninf": None,
        }
    t_val = mean / se
    p2 = 2.0 * _student_t2_sf(abs(t_val))
    t_ni = (mean + margin_pp) / se
    p_ni = _student_t2_sf(t_ni)
    ci = [round(mean - t_crit_95 * se, 2), round(mean + t_crit_95 * se, 2)]
    return {
        "n_seeds": n,
        "df": n - 1,
        "zero_se": False,
        "seed_diffs_pp": [round(float(x), 2) for x in arr],
        "mean_pp": round(mean, 2),
        "ci95_t_pp": ci,
        "p_t_two_sided": round(min(1.0, max(0.0, p2)), 6),
        "p_t_noninf": round(min(1.0, max(0.0, p_ni)), 6),
    }


def seed_level_welch_t(
    base_seeds_pp: list[float],
    cand_seeds_pp: list[float],
    margin_pp: float = 3.0,
) -> dict:
    """Standard textbook unpaired Welch two-sample t-test across independent training seeds
    (reduces to exact one-sample t-test with df = n_cand - 1 against a frozen deterministic base).

    Avoids invalid cross-algorithm seed pairing (e.g. zipping seed 777 across independent RL runs)
    and replaces custom clamped two-way variance estimators.
    """
    c_arr = np.asarray(cand_seeds_pp, dtype=np.float64)
    b_arr = np.asarray(base_seeds_pp, dtype=np.float64)
    nc = len(c_arr)
    nb = len(b_arr)
    if nc < 2:
        raise ValueError("Candidate arm requires at least 2 independent seeds for seed-level inference.")
    mc = float(c_arr.mean())
    mb = float(b_arr.mean())
    diff = mc - mb
    vc = float(c_arr.var(ddof=1)) / nc
    if nb >= 2:
        vb = float(b_arr.var(ddof=1)) / nb
        is_frozen_base = False
    else:
        vb = 0.0
        is_frozen_base = True
    var_tot = vc + vb
    se = math.sqrt(var_tot)
    if se < 1e-12:
        return {
            "n_base_seeds": int(nb),
            "n_cand_seeds": int(nc),
            "is_frozen_base": is_frozen_base,
            "zero_se": True,
            "diff_pp": round(diff, 2),
            "se_pp": 0.0,
            "df_welch": None,
            "p_welch_two_sided": None,
            "p_welch_ni": None,
            "p_welch_ni_1p8": None,
        }
    if is_frozen_base or vb < 1e-24:
        df_w = float(nc - 1)
    elif vc < 1e-24:
        df_w = float(nb - 1)
    else:
        denom = (vc ** 2) / (nc - 1) + (vb ** 2) / (nb - 1)
        df_w = (var_tot ** 2) / denom
    p2 = 2.0 * student_t_sf(abs(diff) / se, df_w)
    p_ni = student_t_sf((diff + margin_pp) / se, df_w)
    p_ni_1p8 = student_t_sf((diff + 1.8) / se, df_w)
    return {
        "n_base_seeds": int(nb),
        "n_cand_seeds": int(nc),
        "is_frozen_base": is_frozen_base,
        "zero_se": False,
        "diff_pp": round(diff, 2),
        "se_pp": round(se, 3),
        "df_welch": round(df_w, 2),
        "p_welch_two_sided": round(min(1.0, max(0.0, p2)), 6),
        "p_welch_ni": round(min(1.0, max(0.0, p_ni)), 6),
        "p_welch_ni_1p8": round(min(1.0, max(0.0, p_ni_1p8)), 6),
    }


def crossed_re_sensitivity(
    base_item_seed_pp: np.ndarray,
    cand_item_seed_pp: np.ndarray,
    margin_pp: float = 3.0,
) -> dict:
    """Crossed-random-effects sensitivity check combining item and seed variance:
    Var_tot = Var_item + Var_seed - Var_int_sub (unbiased Cornfield-Tukey estimator
    with conservative df = min(S_c - 1, S_b - 1) or S_c - 1 for frozen base).

    Args:
        base_item_seed_pp: shape (S_b, N) array of scores in percentage points [0, 100].
        cand_item_seed_pp: shape (S_c, N) array of scores in percentage points [0, 100].
    """
    B = np.asarray(base_item_seed_pp, dtype=np.float64)
    C = np.asarray(cand_item_seed_pp, dtype=np.float64)
    if B.ndim == 1:
        B = B[None, :]
    Sb, N = B.shape
    Sc, Nc = C.shape
    assert N == Nc and N >= 2 and Sc >= 2
    diff = float(C.mean() - B.mean())
    c_item = C.mean(axis=0)
    b_item = B.mean(axis=0)
    var_item = float(np.var(c_item - b_item, ddof=1)) / N
    c_seed = C.mean(axis=1)
    var_seed_c = float(np.var(c_seed, ddof=1)) / Sc
    e_c = C - c_seed[:, None] - c_item[None, :] + float(C.mean())
    var_int_c = float(np.sum(e_c ** 2)) / ((N - 1) * (Sc - 1) * N * Sc)
    var_int_sub = var_int_c
    if Sb < 2:
        var_seed_b = 0.0
        var_int_b = 0.0
        df_cons = float(Sc - 1)
    else:
        b_seed = B.mean(axis=1)
        var_seed_b = float(np.var(b_seed, ddof=1)) / Sb
        e_b = B - b_seed[:, None] - b_item[None, :] + float(B.mean())
        var_int_b = float(np.sum(e_b ** 2)) / ((N - 1) * (Sb - 1) * N * Sb)
        var_int_sub += var_int_b
        df_cons = float(min(Sc - 1, Sb - 1))
    var_seed = var_seed_c + var_seed_b
    var_tot_raw = var_item + var_seed - var_int_sub
    # Non-negative clamped variance floor (prevents noisy S=3 interaction over-subtraction
    # from collapsing SE_tot below marginal SEs; NOT claimed to be exact REML):
    var_tot = max(var_item, var_seed, var_tot_raw, 1e-12)
    # Independent-mean-square Welch-Satterthwaite df (uses un-dropped ANOVA mean squares
    # so seed df = S-1 is NEVER zero-clamped out of the denominator; strictly bounded by
    # (S_c - 1) / (var_seed_c / var_tot)^2 whenever var_seed_c > 0!):
    denom_ws = (
        (var_item ** 2) / max(N - 1, 1)
        + (var_seed_c ** 2) / max(Sc - 1, 1)
        + ((var_seed_b ** 2) / max(Sb - 1, 1) if Sb >= 2 else 0.0)
        + (var_int_c ** 2) / max((N - 1) * (Sc - 1), 1)
        + ((var_int_b ** 2) / max((N - 1) * (Sb - 1), 1) if Sb >= 2 else 0.0)
    )
    seed_cap = float((Sc - 1) / ((var_seed_c / var_tot) ** 2)) if var_seed_c > 1e-18 else df_cons
    df_ws = float(min(N - 1, seed_cap, max(df_cons, (var_tot ** 2) / max(denom_ws, 1e-24))))
    se_tot = math.sqrt(var_tot)
    p2 = 2.0 * student_t_sf(abs(diff) / se_tot, df_cons)
    p_ni = student_t_sf((diff + margin_pp) / se_tot, df_cons)
    p_ni_1p8 = student_t_sf((diff + 1.8) / se_tot, df_cons)
    p2_ws = 2.0 * student_t_sf(abs(diff) / se_tot, df_ws)
    p_ni_ws = student_t_sf((diff + margin_pp) / se_tot, df_ws)
    return {
        "n_items": int(N),
        "n_base_seeds": int(Sb),
        "n_cand_seeds": int(Sc),
        "df_conservative": round(df_cons, 2),
        "df_ws": round(df_ws, 2),
        "diff_pp": round(diff, 2),
        "se_item_pp": round(math.sqrt(max(var_item, 0.0)), 2),
        "se_seed_pp": round(math.sqrt(max(var_seed, 0.0)), 2),
        "se_tot_pp": round(se_tot, 2),
        "clamped_nn": bool(var_tot_raw < max(var_item, var_seed)),
        "p_crossed_two_sided": round(min(1.0, max(0.0, p2)), 6),
        "p_crossed_ni": round(min(1.0, max(0.0, p_ni)), 6),
        "p_crossed_ni_1p8pp": round(min(1.0, max(0.0, p_ni_1p8)), 6),
        "p_crossed_ws_two_sided": round(min(1.0, max(0.0, p2_ws)), 6),
        "p_crossed_ws_ni": round(min(1.0, max(0.0, p_ni_ws)), 6),
    }


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values preserving original order."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--metric", type=str, default="correct_2048")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--ni_margin_pp", "--tost_margin_pp", dest="ni_margin_pp", type=float, default=3.0)
    args = ap.parse_args()

    b_map = load_metric_map(args.baseline, args.metric)
    c_map = load_metric_map(args.candidate, args.metric)
    common = sorted(set(b_map.keys()) & set(c_map.keys()))
    b_arr = np.asarray([b_map[k] for k in common], dtype=np.float64)
    c_arr = np.asarray([c_map[k] for k in common], dtype=np.float64)
    is_bin = bool(np.all((b_arr == 0) | (b_arr == 1)) and np.all((c_arr == 0) | (c_arr == 1)))
    out = {
        "is_binary": is_bin,
        "bootstrap": paired_bootstrap_ci(b_arr, c_arr, n_boot=args.n_boot, seed=args.seed),
        "permutation": paired_sign_flip_permutation(b_arr, c_arr, n_perm=args.n_boot, seed=args.seed),
        "mcnemar": exact_mcnemar(b_arr, c_arr) if is_bin else None,
        "non_inferiority": one_sided_non_inferiority(b_arr, c_arr, margin_pp=args.ni_margin_pp, n_boot=args.n_boot, seed=args.seed),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
