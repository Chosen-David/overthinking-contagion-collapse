"""Reward functions, distillation divergences, and SymPy-backed math verification."""
from __future__ import annotations

import math
import re
from fractions import Fraction

import torch
import torch.nn.functional as F

try:
    import sympy
    from sympy.parsing.latex import parse_latex
except ImportError:  # pragma: no cover
    sympy = None
    parse_latex = None


def compute_concise_reward(
    think_len: int,
    roll_max: int,
    min_floor: int = 128,
    concise_bonus: float = 0.55,
) -> float:
    """Floor-protected concise reward for closed, correct reasoning traces.

    Clamping the effective thinking length at ``min_floor`` eliminates length
    reward slope below ``min_floor`` while linearly rewarding concise closure
    above ``min_floor``.
    """
    if concise_bonus <= 0.0:
        return 1.0
    eff_len = max(int(think_len), int(min_floor))
    denom = max(1.0, float(roll_max - min_floor))
    frac = max(0.0, min(1.0, (float(roll_max) - float(eff_len)) / denom))
    return 1.0 + float(concise_bonus) * frac


def compute_exact_rkl_loss(s_lg: torch.Tensor, t_lg: torch.Tensor) -> torch.Tensor:
    """Exact token-level Reverse KL divergence KL(p_student || p_teacher)."""
    v_min = min(s_lg.size(-1), t_lg.size(-1))
    s_lp = F.log_softmax(s_lg[..., :v_min].float(), dim=-1)
    t_lp = F.log_softmax(t_lg[..., :v_min].float(), dim=-1).detach()
    s_p = s_lp.exp()
    return (s_p * (s_lp - t_lp)).sum(dim=-1).mean()


def compute_pg_rkl_loss(
    s_lg: torch.Tensor, t_lg: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """On-policy policy-gradient estimator of Reverse KL along sampled tokens."""
    v_min = min(s_lg.size(-1), t_lg.size(-1))
    s_lp_all = F.log_softmax(s_lg[..., :v_min].float(), dim=-1)
    t_lp_all = F.log_softmax(t_lg[..., :v_min].float(), dim=-1).detach()
    tgt = targets.clamp(0, v_min - 1).unsqueeze(-1)
    s_tok = s_lp_all.gather(-1, tgt).squeeze(-1)
    t_tok = t_lp_all.gather(-1, tgt).squeeze(-1)
    adv = (t_tok - s_tok).detach().clamp(-5.0, 5.0)
    return -(adv * s_tok).mean()


def compute_forward_kl_loss(s_lg: torch.Tensor, t_lg: torch.Tensor) -> torch.Tensor:
    """Exact token-level Forward KL divergence KL(p_teacher || p_student) (GKD)."""
    v_min = min(s_lg.size(-1), t_lg.size(-1))
    s_lp = F.log_softmax(s_lg[..., :v_min].float(), dim=-1)
    with torch.no_grad():
        t_lp = F.log_softmax(t_lg[..., :v_min].float(), dim=-1)
        t_p = t_lp.exp()
    return (t_p * (t_lp - s_lp)).sum(dim=-1).mean()


def compute_jsd_loss(s_lg: torch.Tensor, t_lg: torch.Tensor, beta: float = 0.5) -> torch.Tensor:
    """Exact token-level Generalized Jensen-Shannon Divergence (GKD)."""
    v_min = min(s_lg.size(-1), t_lg.size(-1))
    s_lp = F.log_softmax(s_lg[..., :v_min].float(), dim=-1)
    s_p = s_lp.exp()
    with torch.no_grad():
        t_lp = F.log_softmax(t_lg[..., :v_min].float(), dim=-1)
        t_p = t_lp.exp()
    m_p = (beta * t_p + (1.0 - beta) * s_p).clamp_min(1e-12)
    m_lp = torch.log(m_p)
    return beta * (t_p * (t_lp - m_lp)).sum(dim=-1).mean() + (1.0 - beta) * (s_p * (s_lp - m_lp)).sum(dim=-1).mean()


def project_stop_shield_probs(
    p_s: torch.Tensor,
    p_t: torch.Tensor,
    shield_ids: list[int],
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact float64 excess-only simplex projection for arbitrary |S| >= 1.

    Guarantees sum_v p_tilde_T(v) == 1.0, p_tilde_T(v) >= p_S(v) for all v in S
    (whenever sum_{u in S} p_S(u) <= 1.0), and zero 0/0 singularity when excess == 0.
    """
    p_s_d = p_s.double()
    p_t_d = p_t.double()
    v_dim = p_t_d.size(-1)
    valid_ids = sorted({tid for tid in shield_ids if 0 <= tid < v_dim})
    if not valid_ids:
        return p_t_d

    idx_t = torch.tensor(valid_ids, dtype=torch.long, device=p_t_d.device)
    p_t_s = p_t_d.index_select(-1, idx_t)
    p_s_s = p_s_d.index_select(-1, idx_t)
    excess = (p_t_s - p_s_s).clamp_min(0.0)
    sum_p_s = p_s_s.sum(dim=-1, keepdim=True)
    sum_e = excess.sum(dim=-1, keepdim=True)
    sum_raw = sum_p_s + sum_e
    cap = 1.0 - eps

    # Scale ONLY positive excess e(v) when sum_raw > cap (zero 0/0 singularity when sum_e == 0)
    avail = (cap - sum_p_s).clamp_min(0.0)
    safe_e = torch.where(sum_e > 0.0, sum_e, torch.ones_like(sum_e))
    lam = torch.where((sum_raw > cap) & (sum_e > 0.0), (avail / safe_e).clamp(0.0, 1.0), torch.ones_like(sum_e))
    # If sum_p_s itself already exceeds cap, keep p_new_s = p_s_s (already <= 1.0 on simplex)
    lam = torch.where(sum_p_s >= cap, torch.zeros_like(lam), lam)
    p_new_s = p_s_s + lam * excess

    # Exact complement mass rescaling (falls back to uniform over complement if rem_old == 0)
    comp_mask = torch.ones(v_dim, dtype=torch.bool, device=p_t_d.device)
    comp_mask[idx_t] = False
    n_comp = int(comp_mask.sum().item())
    rem_new = (1.0 - p_new_s.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    if n_comp > 0:
        comp_f = comp_mask.to(p_t_d.dtype)
        t_comp = p_t_d * comp_f
        rem_old = t_comp.sum(dim=-1, keepdim=True)
        unif_comp = comp_f / float(n_comp)
        safe_rem_old = torch.where(rem_old > eps, rem_old, torch.ones_like(rem_old))
        scaled_comp = torch.where(rem_old > eps, t_comp * (rem_new / safe_rem_old), unif_comp * rem_new)
        t_mod = scaled_comp
    else:
        t_mod = torch.zeros_like(p_t_d)

    exp_idx = idx_t.view(*([1] * (t_mod.ndim - 1)), -1).expand(*t_mod.shape[:-1], -1)
    t_mod.scatter_(-1, exp_idx, p_new_s)
    # Exact simplex renormalization in float64 (guards floating-point ULP drift)
    t_mod = t_mod / t_mod.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return t_mod


def compute_stop_shielded_rkl(
    s_lg: torch.Tensor,
    t_lg: torch.Tensor,
    shield_ids: list[int],
    boost_end_think: float = 0.5,
    space: str = "prob_simplex",
    eps: float = 1e-12,
) -> torch.Tensor:
    """Diagnostic Reverse KL shielding </think> and EOS tokens from teacher suppression.

    Args:
        space: ``"prob_simplex"`` (default) executes exact float64 excess-only projection
            via :func:`project_stop_shield_probs`, guaranteeing ``sum_v p_tilde_T(v) == 1``,
            ``p_tilde_T(v) >= p_S(v)`` for all ``v in S``, ``KL >= 0``, and shift invariance
            to ``z_T -> z_T + c``, with stop-gradient ``sg[p_tilde_T]``.
            ``"raw_logit"`` reproduces the legacy pre-softmax heuristic clamp.
    """
    v_min = min(s_lg.size(-1), t_lg.size(-1))
    if space == "prob_simplex":
        s_lp_d = F.log_softmax(s_lg[..., :v_min].double(), dim=-1)
        s_p_d = s_lp_d.exp()
        with torch.no_grad():
            t_p_d = F.softmax(t_lg[..., :v_min].double(), dim=-1)
            t_mod_d = project_stop_shield_probs(s_p_d.detach(), t_p_d, shield_ids, eps=eps)
            t_lp_d = torch.log(t_mod_d.clamp_min(1e-30))
        rkl_d = (s_p_d * (s_lp_d - t_lp_d)).sum(dim=-1).clamp_min(0.0).mean()
        return rkl_d.float()
    elif space == "raw_logit":
        s_f = s_lg[..., :v_min].float()
        t_f = t_lg[..., :v_min].float()
        s_lp = F.log_softmax(s_f, dim=-1)
        s_p = s_lp.exp()
        t_mod = t_f.clone()
        with torch.no_grad():
            for tid in shield_ids:
                if 0 <= tid < v_min:
                    t_mod[..., tid] = torch.maximum(
                        t_mod[..., tid], s_f[..., tid].detach() + float(boost_end_think)
                    )
        t_lp = F.log_softmax(t_mod, dim=-1).detach()
        return (s_p * (s_lp - t_lp)).sum(dim=-1).mean()
    else:
        raise ValueError(f"Unknown stop-shield space: {space!r}")


def extract_boxed(text: str) -> str:
    """Extract the content of the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    start = idx + len("\\boxed{")
    depth = 1
    out = []
    for ch in text[start:]:
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return "".join(out).strip()
            out.append(ch)
        else:
            out.append(ch)
    return ""


def _strip_var_eq(s: str) -> str:
    s = s.strip()
    m = re.match(r"^[a-zA-Z]\s*=\s*(.+)$", s)
    return m.group(1).strip() if m else s


def normalize_math_str(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\dfrac", "\\\\frac", s)
    s = re.sub(r"\\tfrac", "\\\\frac", s)
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def _to_number(s: str) -> float | None:
    s = normalize_math_str(s)
    if not s:
        return None
    m = re.fullmatch(r"\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m and int(m.group(2)) != 0:
        return float(Fraction(int(m.group(1)), int(m.group(2))))
    if "/" in s and re.fullmatch(r"-?\d+/-?\d+", s):
        num, den = s.split("/", 1)
        if int(den) != 0:
            return float(Fraction(int(num), int(den)))
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _latex_to_sympy(s: str):
    if sympy is None:
        return None
    s = _strip_var_eq(s)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace(",", "").strip().rstrip(".")
    if not s or len(s) > 120:
        return None
    try:
        s_py = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        s_py = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s_py)
        s_py = s_py.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
        s_py = re.sub(r"(\d)(sqrt|pi|\()", r"\1*\2", s_py)
        expr = sympy.sympify(s_py, locals={"sqrt": sympy.sqrt, "pi": sympy.pi})
        if expr is not None and not isinstance(expr, (bool, sympy.logic.boolalg.Boolean)):
            return expr
    except Exception:
        pass
    if parse_latex is not None:
        try:
            return parse_latex(s)
        except Exception:
            return None
    return None


def extract_pred_raw(pred_text: str) -> str:
    pred_raw = extract_boxed(pred_text)
    if not pred_raw:
        m = re.search(r"####\s*([^\n]+)", pred_text)
        if m:
            pred_raw = m.group(1).strip()
    if not pred_raw:
        m = re.search(
            r"(?:final answer is|answer is|therefore,? the answer is)[:\s]*\$?([-\d.,/\\a-zA-Z{}^=+*\s()]+?)\$?(?:\.|\n|$)",
            pred_text,
            re.IGNORECASE,
        )
        if m:
            pred_raw = m.group(1).strip()
    if not pred_raw:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?", pred_text)
        pred_raw = nums[-1] if nums else ""
    return pred_raw


def extract_pred_norm_unsupervised(pred_text: str) -> str:
    """Extract and normalize a predicted final answer without ground-truth labels."""
    return normalize_math_str(_strip_var_eq(extract_pred_raw(pred_text)))


def grade_math(pred_text: str, gold_text: str, task: str = "math") -> tuple[bool, str]:
    """Deterministic + SymPy-backed mathematical answer grader."""
    pred_raw = extract_pred_raw(pred_text)
    pred_norm = normalize_math_str(_strip_var_eq(pred_raw))
    gold_raw = extract_boxed(gold_text) if "\\boxed{" in gold_text else gold_text
    if task == "gsm8k" and "####" in gold_raw:
        gold_raw = gold_raw.split("####")[-1].strip()
    gold_norm = normalize_math_str(_strip_var_eq(gold_raw))
    if not pred_norm or not gold_norm:
        return False, pred_norm
    if pred_norm == gold_norm:
        return True, pred_norm
    pn, gn = _to_number(pred_norm), _to_number(gold_norm)
    if pn is not None and gn is not None and abs(pn - gn) <= 1e-4 * max(1.0, abs(gn)):
        return True, pred_norm
    ep, eg = _latex_to_sympy(pred_raw), _latex_to_sympy(gold_raw)
    if ep is not None and eg is not None and sympy is not None:
        try:
            diff = sympy.simplify(ep - eg)
            if diff == 0:
                return True, pred_norm
            val = complex(diff.evalf())
            if abs(val.imag) < 1e-6 and abs(val.real) <= 1e-4 * max(1.0, abs(complex(eg.evalf()).real)):
                return True, pred_norm
        except Exception:
            pass
    return False, pred_norm
