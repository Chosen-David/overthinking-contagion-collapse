"""Unified trainer for Overthinking Contagion diagnostics, published RL baselines, and zero-teacher cures.

Supported methods:
  - budget_grpo       : Floor-protected budget-compressed Thinking GRPO (0-teacher)
  - selfsup_maj_grpo  : Concise majority-vote Thinking GRPO (0-teacher, 0-verifier)
  - vanilla_grpo_nolen: Standard Thinking GRPO ablation without length/closure shaping
  - dr_grpo           : Dr. GRPO (Liu et al., COLM 2025; no 1/|y| or group-std bias)
  - arora_zanette     : Length-penalized RL (Arora & Zanette, NeurIPS 2025)
  - thinkprune        : Hard-limit length pruning RL (Hou et al., TMLR 2026)
  - opd_exact_rkl     : Thinking-Mode Exact Reverse-KL OPD (optional base-KL anchor & custom teacher ckpt)
  - opd_sr            : Success-Referenced OPD (Chen et al., 2026; selectable exact_rkl or pg_rkl)
  - opd_relay         : Trajectory-Relayed OPD (Xu et al., 2026; selectable exact_rkl or pg_rkl & beta_kl)
  - opd_stop_shield   : Diagnostic </think>+EOS shielded OPD (default exact excess-scaling prob_simplex; optional raw_logit)
  - opd_forward_kl    : GKD Forward-KL OPD KL(p_teacher || p_student)
  - opd_jsd           : GKD Generalized JSD (beta=0.5) OPD
  - opd_closed_filtered: Closure-filtered Exact Reverse-KL OPD (only closed trajectories)
  - opd_budget_shaped : Budget-GRPO combined with teacher Exact-RKL on failed trajectories
  - opd_nothink_hybrid: Diagnostic answer-zone NoThink-4B RKL + unclosed-trace RL penalty
  - crossmode_budget_grpo : Budget-GRPO + post-</think> NoThink-4B answer-zone RKL ablation
  - sft_concise       : Shortest verified teacher-trace SFT baseline (budget-aware teacher trace collection)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .rewards import (
    compute_concise_reward,
    compute_exact_rkl_loss,
    compute_forward_kl_loss,
    compute_jsd_loss,
    compute_pg_rkl_loss,
    compute_stop_shielded_rkl,
    extract_pred_norm_unsupervised,
    grade_math,
)
from .thinking_utils import (
    find_subseq,
    format_prompt_mode,
    get_end_think_ids,
    load_causal_lm,
    rollout_think_batch,
    set_seed,
    summarize_step_times,
)


def lr_with_warmup(progress: float, base_lr: float, min_lr: float, warmup_frac: float = 0.08) -> float:
    if progress < warmup_frac:
        return base_lr * max(0.05, progress / max(warmup_frac, 1e-6))
    t = min(1.0, max(0.0, (progress - warmup_frac) / max(1e-6, 1.0 - warmup_frac)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))


def load_math_pool(path: Path, seed: int) -> list[dict]:
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            x = json.loads(line)
            items.append(
                {
                    "id": str(x.get("id", i)),
                    "task": str(x.get("task", "math")),
                    "prompt": x["prompt"],
                    "gold": str(x.get("gold_answer", x.get("gold", ""))),
                }
            )
    random.Random(seed + 888).shuffle(items)
    return items


@torch.no_grad()
def extract_progress_hidden_states(student, p_ids: list[int], g_ids: list[int], device: str, M: int = 16) -> torch.Tensor:
    seq = torch.tensor([p_ids + g_ids], dtype=torch.long, device=device)
    out = student(input_ids=seq, output_hidden_states=True, use_cache=False)
    h_resp = out.hidden_states[-1][0, len(p_ids) :, :].float()
    L = h_resp.shape[0]
    idxs = torch.linspace(0, max(0, L - 1), M, device=device).long()
    return F.normalize(h_resp[idxs], dim=-1)


def compute_pda_score(z_fail: torch.Tensor, z_succs: list[torch.Tensor]) -> float:
    sims = [(z_fail * zs).sum(dim=-1).mean().item() for zs in z_succs]
    return float(1.0 - max(sims)) if sims else 0.0


def kl_k3_term(s_lg: torch.Tensor, ref_lg: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    """Schulman k_3 non-negative KL estimator along sampled tokens."""
    s_lp = F.log_softmax(s_lg.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    ref_lp = F.log_softmax(ref_lg.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    diff = (ref_lp - s_lp).clamp(-10.0, 10.0)
    return (torch.exp(diff) - diff - 1.0).mean()


def do_grpo_backward(
    student,
    ref_model,
    rl_pairs: list[tuple[dict, float]],
    device: str,
    cost: dict,
    beta_kl: float = 0.03,
    dr_grpo_max_len: float | None = None,
) -> float:
    valid = [(tr, adv) for tr, adv in rl_pairs if len(tr["resp_ids"]) >= 4]
    if not valid:
        return 0.0
    scale = 1.0 / float(len(valid))
    tot = 0.0
    for tr, adv in valid:
        p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
        full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
        p_len, r_len = len(p_ids), len(r_ids)
        tgt = full[0, p_len : p_len + r_len]
        ts0 = time.time()
        with torch.no_grad():
            ref_lg = ref_model(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
            ref_lp = F.log_softmax(ref_lg.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
        s_lp = F.log_softmax(s_lg.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        diff = (ref_lp - s_lp).clamp(-10.0, 10.0)
        k3 = torch.exp(diff) - diff - 1.0
        if dr_grpo_max_len is not None:
            loss = (-(adv * (s_lp.sum() / dr_grpo_max_len)) + beta_kl * (k3.sum() / dr_grpo_max_len)) * scale
        else:
            loss = (-(adv * s_lp.mean()) + beta_kl * k3.mean()) * scale
        loss.backward()
        cost["student_update_s"] += time.time() - ts0
        tot += float(loss.detach().item())
        cost["grad_update_tokens"] += r_len
    return tot


def build_reflection_token_set(tok) -> set[int]:
    words = ["Wait", "But", "However", "Actually", "Hold", "Hmm", "Alternatively", "Check", "No", "Instead", "Let"]
    ids: set[int] = set()
    for w in words:
        for var in (w, " " + w, "\n" + w, w.lower(), " " + w.lower()):
            enc = tok.encode(var, add_special_tokens=False)
            if len(enc) == 1:
                ids.add(enc[0])
    return ids


@torch.inference_mode()
def generate_batched_relay_trajs(
    student,
    teacher,
    tok,
    items: list[dict],
    refl_ids: set[int],
    max_new_tokens: int,
    device: str,
    cost: dict,
    temperature: float = 0.8,
) -> list[dict]:
    """Batched Trajectory-Relayed OPD (zero-verifier prefix-splice adaptation):
    384-token student draft (eval mode), teacher reflection divergence check (splicing
    at the first divergence position or the full draft if none is triggered), 96-token
    batched teacher relay leg, and batched student continuation."""
    student.eval()
    teacher.eval()
    eos_id, pad_id = tok.eos_token_id, tok.pad_token_id
    eos_set = set(eos_id) if isinstance(eos_id, (list, tuple)) else {eos_id}
    if pad_id is not None:
        eos_set.add(pad_id)

    p_texts = [format_prompt_mode(tok, it["prompt"], enable_thinking=True) for it in items]
    enc = tok(p_texts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
    in_len = enc["input_ids"].shape[1]
    out1 = student.generate(
        **enc,
        max_new_tokens=min(384, max_new_tokens),
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        use_cache=True,
    )
    trajs: list[dict] = []
    relay_pending = []
    for j, it in enumerate(items):
        pm = enc["attention_mask"][j]
        p_ids = enc["input_ids"][j][pm == 1].tolist()
        raw_g = out1[j, in_len:].tolist()
        draft, hit_eos = [], False
        for tid in raw_g:
            if tid in eos_set:
                hit_eos = True
                break
            draft.append(tid)
        cost["student_rollout_tokens"] += len(draft)
        if hit_eos or len(draft) < 16 or len(draft) >= max_new_tokens:
            trajs.append({"item": it, "prompt_ids": p_ids, "resp_ids": draft})
            continue
        seq_chk = torch.tensor([p_ids + draft], dtype=torch.long, device=device)
        start_pos = len(p_ids) - 1
        t_lg = teacher(input_ids=seq_chk, use_cache=False).logits[0, start_pos : start_pos + len(draft), :]
        s_lg = student(input_ids=seq_chk, use_cache=False).logits[0, start_pos : start_pos + len(draft), :]
        cost["teacher_prefill_tokens"] += seq_chk.shape[1]
        t_top1 = t_lg.argmax(dim=-1).tolist()
        s_topk = s_lg.topk(5, dim=-1).indices.tolist()
        trig = -1
        for pos in range(len(draft)):
            if (t_top1[pos] in refl_ids) and all(tk not in refl_ids for tk in s_topk[pos]):
                trig = pos
                break
        relay_pending.append((it, p_ids, draft[:trig] if trig != -1 else draft))

    if relay_pending:
        t_texts = [tok.decode(p_ids + pref, skip_special_tokens=False) for _, p_ids, pref in relay_pending]
        t_enc = tok(t_texts, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to(device)
        t_in = t_enc["input_ids"].shape[1]
        t_out = teacher.generate(
            **t_enc,
            max_new_tokens=96,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        fin_pending = []
        for j, (it, p_ids, pref) in enumerate(relay_pending):
            cost["teacher_prefill_tokens"] += int(t_enc["attention_mask"][j].sum().item())
            t_raw = t_out[j, t_in:].tolist()
            t_leg, t_hit = [], False
            for tid in t_raw:
                if tid in eos_set:
                    t_hit = True
                    break
                t_leg.append(tid)
            cost["teacher_decode_tokens"] += len(t_leg)
            cur = pref + t_leg
            if t_hit or len(cur) >= max_new_tokens:
                trajs.append({"item": it, "prompt_ids": p_ids, "resp_ids": cur[:max_new_tokens]})
            else:
                fin_pending.append((it, p_ids, cur))
        if fin_pending:
            rem_max = min(max_new_tokens - min(len(c) for _, _, c in fin_pending), max_new_tokens - 96)
            f_texts = [tok.decode(p_ids + cur, skip_special_tokens=False) for _, p_ids, cur in fin_pending]
            f_enc = tok(f_texts, return_tensors="pt", padding=True, truncation=True, max_length=1600, add_special_tokens=False).to(device)
            f_in = f_enc["input_ids"].shape[1]
            f_out = student.generate(
                **f_enc,
                max_new_tokens=max(64, rem_max),
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            for j, (it, p_ids, cur) in enumerate(fin_pending):
                s_raw = f_out[j, f_in:].tolist()
                s_fin = []
                for tid in s_raw:
                    if tid in eos_set:
                        break
                    s_fin.append(tid)
                cost["student_rollout_tokens"] += len(s_fin)
                trajs.append({"item": it, "prompt_ids": p_ids, "resp_ids": (cur + s_fin)[:max_new_tokens]})
    return trajs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", type=str, required=True)
    ap.add_argument(
        "--method",
        type=str,
        required=True,
        choices=[
            "budget_grpo",
            "selfsup_maj_grpo",
            "vanilla_grpo_nolen",
            "dr_grpo",
            "arora_zanette",
            "thinkprune",
            "opd_exact_rkl",
            "opd_forward_kl",
            "opd_jsd",
            "opd_closed_filtered",
            "opd_sr",
            "opd_stop_shield",
            "opd_relay",
            "opd_budget_shaped",
            "opd_nothink_hybrid",
            "opd_pure_nothink",
            "crossmode_budget_grpo",
            "selfsup_nolen_ttrl",
            "sft_concise",
        ],
    )
    ap.add_argument("--student_model", type=str, default="Qwen/Qwen3-0.6B")
    ap.add_argument("--init_ckpt", type=str, default="", help="Optional student checkpoint to resume from")
    ap.add_argument("--teacher_model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--teacher_ckpt", type=str, default="")
    ap.add_argument("--train_data", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--budget_sec", type=float, default=3600.0)
    ap.add_argument("--exact_steps", type=int, default=0, help="If >0, run exactly this many steps (overrides budget_sec)")
    ap.add_argument("--max_steps", type=int, default=320)
    ap.add_argument("--rollout_max_tokens", type=int, default=1536)
    ap.add_argument("--batch_prompts", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=6)
    ap.add_argument("--rollout_chunk_size", type=int, default=48, help="Rollout micro-batch size (48 gives single-pass B*K=48; 32 splits into 32+16)")
    ap.add_argument("--base_lr", type=float, default=8.0e-6)
    ap.add_argument("--min_lr", type=float, default=1.5e-6)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lr_schedule", type=str, default="wallclock", choices=["step", "wallclock"])
    ap.add_argument("--beta_kl", type=float, default=0.03)
    ap.add_argument("--opd_loss", type=str, default="exact_rkl", choices=["exact_rkl", "pg_rkl"])
    ap.add_argument("--stop_shield_space", type=str, default="prob_simplex", choices=["prob_simplex", "raw_logit"])
    ap.add_argument("--sft_prep_budget_frac", type=float, default=0.80, help="Fraction of wall-clock budget capped for SFT teacher trace prep (default 0.80; paper's 2,000-prompt trace bank used 97.4% prep)")
    ap.add_argument("--min_think_floor", type=int, default=128)
    ap.add_argument("--concise_bonus", type=float, default=0.55)
    ap.add_argument("--unclosed_penalty", type=float, default=-0.4)
    ap.add_argument("--dead_group_adv", type=float, default=-0.45, help="Advantage for all-unclosed groups (0.0 disables)")
    ap.add_argument("--grad_checkpointing", action="store_true")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--ckpt_dir", type=Path, required=True)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.student_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    end_think_ids = get_end_think_ids(tok)
    eos_ids = tok.eos_token_id if isinstance(tok.eos_token_id, (list, tuple)) else [tok.eos_token_id]
    # For single-token </think> (Qwen3), shield </think> + EOS; for multi-token </think>, shield its opening token + EOS (never bare '>')
    shield_ids = list({*(end_think_ids[:1]), *eos_ids})

    math_pool = load_math_pool(args.train_data, args.seed)
    needs_teacher = args.method.startswith("opd_") or args.method in ("sft_concise", "crossmode_budget_grpo")
    needs_ref = args.method != "sft_concise"
    roll_max = 1024 if args.method == "thinkprune" else args.rollout_max_tokens

    student = load_causal_lm(args.student_model, device, args.init_ckpt)
    if args.grad_checkpointing:
        student.gradient_checkpointing_enable()
    teacher = load_causal_lm(args.teacher_model, device, args.teacher_ckpt).eval() if needs_teacher else None
    if teacher is not None:
        for p in teacher.parameters():
            p.requires_grad_(False)
    ref_model = load_causal_lm(args.student_model, device).eval() if needs_ref else None
    if ref_model is not None:
        for p in ref_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(student.parameters(), lr=args.base_lr, betas=(0.9, 0.95), weight_decay=0.01)
    cost: dict[str, Any] = {
        "run_id": args.run_id,
        "method": args.method,
        "student_model": args.student_model,
        "teacher_model": args.teacher_model if needs_teacher else "",
        "use_inst_gate": False,
        "seed": args.seed,
        "hyperparams": {
            "base_lr": args.base_lr,
            "min_lr": args.min_lr,
            "lr_schedule": args.lr_schedule,
            "beta_kl": args.beta_kl,
            "batch_prompts": args.batch_prompts,
            "group_size": args.group_size,
            "rollout_chunk_size": args.rollout_chunk_size,
            "max_steps": args.max_steps,
            "rollout_max_tokens": roll_max,
            "min_think_floor": args.min_think_floor,
            "concise_bonus": args.concise_bonus,
            "unclosed_penalty": args.unclosed_penalty,
            "opd_loss": args.opd_loss,
            "stop_shield_space": args.stop_shield_space,
        },
        "beta_kl": args.beta_kl,
        "prep_s": 0.0,
        "student_rollout_s": 0.0,
        "teacher_prefill_s": 0.0,
        "student_update_s": 0.0,
        "teacher_prefill_tokens": 0,
        "teacher_decode_tokens": 0,
        "student_rollout_tokens": 0,
        "grad_update_tokens": 0,
        "verifier_eval_calls": 0,
        "total_groups": 0,
        "zero_var_skipped_groups": 0,
        "steps_completed": 0,
    }

    t_start = time.time()
    concise_sft_bank: list[dict] = []
    if args.method == "sft_concise":
        tp0 = time.time()
        prep_cap_s = max(60.0, args.budget_sec * args.sft_prep_budget_frac)
        verified = []
        chunk_n = 32
        for start in range(0, min(2000, len(math_pool)), chunk_n):
            if (time.time() - t_start) >= prep_cap_s:
                break
            t_grps = rollout_think_batch(
                teacher, tok, math_pool[start : start + chunk_n], roll_max, device, K=1, enable_thinking=True, temperature=0.0, chunk_size=args.rollout_chunk_size
            )
            for tg in t_grps:
                tr = tg[0]
                cost["teacher_prefill_tokens"] += len(tr["prompt_ids"])
                cost["teacher_decode_tokens"] += len(tr["resp_ids"])
                if tr["think_closed"] and tr["ans_text"]:
                    ok, _ = grade_math(tr["ans_text"], tr["item"]["gold"], tr["item"]["task"])
                    cost["verifier_eval_calls"] += 1
                    if ok and len(tr["resp_ids"]) >= 8:
                        verified.append(tr)
        verified.sort(key=lambda x: len(x["resp_ids"]))
        concise_sft_bank = verified[: max(1, int(len(verified) * 0.60))] if verified else []
        random.Random(args.seed + 99).shuffle(concise_sft_bank)
        cost["prep_s"] = round(time.time() - tp0, 2)
        cost["sft_verified_traces"] = len(concise_sft_bank)

    refl_ids = build_reflection_token_set(tok) if args.method == "opd_relay" else set()
    step_times: list[float] = []
    losses: list[float] = []
    ptr, step = 0, 0

    target_steps = args.exact_steps if args.exact_steps > 0 else args.max_steps
    while step < target_steps:
        elapsed = time.time() - t_start
        if args.exact_steps <= 0 and elapsed >= args.budget_sec:
            break
        t_step0 = time.time()
        prog = (float(step) / float(max(1, target_steps))) if (args.exact_steps > 0 or args.lr_schedule == "step") else min(1.0, elapsed / max(args.budget_sec, 1.0))
        cur_lr = lr_with_warmup(prog, args.base_lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if args.method == "sft_concise":
            if not concise_sft_bank or ptr >= len(concise_sft_bank) * 4:
                break
            b_tr = [concise_sft_bank[(ptr + i) % len(concise_sft_bank)] for i in range(args.batch_prompts)]
            ptr += args.batch_prompts
            student.train()
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            scale = 1.0 / float(len(b_tr))
            for tr in b_tr:
                p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
                full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
                p_len, r_len = len(p_ids), len(r_ids)
                s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                loss = F.cross_entropy(s_lg.float(), full[0, p_len : p_len + r_len]) * scale
                loss.backward()
                loss_val += float(loss.item())
                cost["grad_update_tokens"] += r_len
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()

        elif args.method in ("opd_exact_rkl", "opd_forward_kl", "opd_jsd", "opd_closed_filtered", "opd_stop_shield", "opd_relay", "opd_sr", "opd_nothink_hybrid", "opd_pure_nothink"):
            bs = min(args.batch_prompts, 4) if args.method == "opd_relay" else args.batch_prompts
            batch_items = [math_pool[(ptr + i) % len(math_pool)] for i in range(bs)]
            ptr += bs
            tr0 = time.time()
            if args.method == "opd_relay":
                trajs = generate_batched_relay_trajs(
                    student, teacher, tok, batch_items, refl_ids, roll_max, device, cost, temperature=args.temperature
                )
            elif args.method == "opd_sr":
                grps = rollout_think_batch(
                    student, tok, batch_items, roll_max, device, K=args.group_size, enable_thinking=True, temperature=args.temperature, chunk_size=args.rollout_chunk_size
                )
                trajs = []
                for g in grps:
                    succs, fails = [], []
                    for tr in g:
                        cost["student_rollout_tokens"] += len(tr["resp_ids"])
                        ok = False
                        if tr["think_closed"] and tr["ans_text"]:
                            ok, _ = grade_math(tr["ans_text"], tr["item"]["gold"], tr["item"]["task"])
                        cost["verifier_eval_calls"] += 1
                        (succs if ok else fails).append(tr)
                    if succs and fails:
                        best_f = fails[0]
                        if len(fails) > 1:
                            zs = [extract_progress_hidden_states(student, tr["prompt_ids"], tr["resp_ids"], device) for tr in succs if len(tr["resp_ids"]) >= 4]
                            best_sc = -1.0
                            for tr in fails:
                                if len(tr["resp_ids"]) < 4 or not zs:
                                    continue
                                zf = extract_progress_hidden_states(student, tr["prompt_ids"], tr["resp_ids"], device)
                                sc = compute_pda_score(zf, zs) / max(1.0, math.sqrt(float(len(tr["resp_ids"]))))
                                if sc > best_sc:
                                    best_sc, best_f = sc, tr
                        trajs.append(best_f)
                if not trajs:
                    # Fallback when zero mixed groups occur: distill on up to 2 student trajectories (grps[:2])
                    trajs = [g[0] for g in grps[:2] if len(g[0]["resp_ids"]) >= 4]
            else:
                grps = rollout_think_batch(
                    student, tok, batch_items, roll_max, device, K=1, enable_thinking=True, temperature=args.temperature, chunk_size=args.rollout_chunk_size
                )
                trajs = [g[0] for g in grps]
                for tr in trajs:
                    cost["student_rollout_tokens"] += len(tr["resp_ids"])
            cost["student_rollout_s"] += time.time() - tr0
            valid = [tr for tr in trajs if len(tr["resp_ids"]) >= 4]
            if args.method == "opd_closed_filtered":
                valid = [tr for tr in valid if tr.get("think_closed")]
            elif args.method == "opd_pure_nothink":
                valid = [
                    tr for tr in valid
                    if tr.get("think_closed")
                    and (find_subseq(tr["resp_ids"], end_think_ids) != -1)
                    and len(tr["resp_ids"][find_subseq(tr["resp_ids"], end_think_ids) + len(end_think_ids) :]) >= 2
                ]
            student.train()
            opt.zero_grad(set_to_none=True)
            loss_val = 0.0
            did_grad = False
            if valid:
                scale = 1.0 / float(len(valid))
                for tr in valid:
                    p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
                    full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
                    p_len, r_len = len(p_ids), len(r_ids)
                    tgt = full[0, p_len : p_len + r_len]
                    if args.method in ("opd_nothink_hybrid", "opd_pure_nothink"):
                        et_pos = find_subseq(r_ids, end_think_ids)
                        if args.method == "opd_pure_nothink" and not (tr["think_closed"] and et_pos != -1):
                            continue
                        with torch.no_grad():
                            ref_lg = ref_model(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :] if args.beta_kl > 0 else None
                        ts0 = time.time()
                        s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                        base_l = None
                        kl_l = None
                        n_upd_tok = r_len
                        if tr["think_closed"] and et_pos != -1:
                            ans_start = et_pos + len(end_think_ids)
                            ans_ids = r_ids[ans_start:]
                            if len(ans_ids) >= 2:
                                nt_p = tok.encode(format_prompt_mode(tok, tr["item"]["prompt"], enable_thinking=False), add_special_tokens=False)[:640]
                                nt_full = torch.tensor([nt_p + ans_ids], dtype=torch.long, device=device)
                                tt0 = time.time()
                                with torch.no_grad():
                                    t_lg = teacher(input_ids=nt_full, use_cache=False).logits[0, len(nt_p) - 1 : len(nt_p) - 1 + len(ans_ids), :]
                                cost["teacher_prefill_s"] += time.time() - tt0
                                cost["teacher_prefill_tokens"] += nt_full.numel()
                                s_ans = s_lg[ans_start : ans_start + len(ans_ids), :]
                                base_l = compute_exact_rkl_loss(s_ans, t_lg)
                                if args.method == "opd_pure_nothink":
                                    n_upd_tok = len(ans_ids)
                                    if args.beta_kl > 0 and ref_lg is not None:
                                        ref_ans = ref_lg[ans_start : ans_start + len(ans_ids), :]
                                        tgt_ans = tgt[ans_start : ans_start + len(ans_ids)]
                                        kl_l = args.beta_kl * kl_k3_term(s_ans, ref_ans, tgt_ans)
                                elif args.beta_kl > 0 and ref_lg is not None:
                                    kl_l = args.beta_kl * kl_k3_term(s_lg, ref_lg, tgt)
                        elif args.method == "opd_nothink_hybrid":
                            s_lp = F.log_softmax(s_lg.float(), dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                            base_l = 0.35 * (0.45 * s_lp.mean())
                            if args.beta_kl > 0 and ref_lg is not None:
                                kl_l = args.beta_kl * kl_k3_term(s_lg, ref_lg, tgt)
                        terms = [t for t in (base_l, kl_l) if t is not None and t.requires_grad]
                        if not terms:
                            continue
                        loss = sum(terms) * scale
                        loss.backward()
                        cost["student_update_s"] += time.time() - ts0
                        loss_val += float(loss.item())
                        cost["grad_update_tokens"] += n_upd_tok
                        did_grad = True
                    else:
                        if args.method == "opd_closed_filtered" and not tr.get("think_closed"):
                            continue
                        tt0 = time.time()
                        with torch.no_grad():
                            t_lg = teacher(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                            ref_lg = ref_model(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :] if args.beta_kl > 0 else None
                        cost["teacher_prefill_s"] += time.time() - tt0
                        cost["teacher_prefill_tokens"] += full.numel()
                        ts0 = time.time()
                        s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                        if args.method == "opd_stop_shield":
                            base_l = compute_stop_shielded_rkl(s_lg, t_lg, shield_ids, boost_end_think=0.5, space=args.stop_shield_space)
                        elif args.method == "opd_forward_kl":
                            base_l = compute_forward_kl_loss(s_lg, t_lg)
                        elif args.method == "opd_jsd":
                            base_l = compute_jsd_loss(s_lg, t_lg, beta=0.5)
                        elif args.opd_loss == "pg_rkl":
                            base_l = compute_pg_rkl_loss(s_lg, t_lg, tgt)
                        else:
                            base_l = compute_exact_rkl_loss(s_lg, t_lg)
                        kl_l = args.beta_kl * kl_k3_term(s_lg, ref_lg, tgt) if (args.beta_kl > 0 and ref_lg is not None) else 0.0
                        loss = (base_l + kl_l) * scale
                        loss.backward()
                        cost["student_update_s"] += time.time() - ts0
                        loss_val += float(loss.item())
                        cost["grad_update_tokens"] += r_len
                        did_grad = True
                if did_grad:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()

        else:
            batch_items = [math_pool[(ptr + i) % len(math_pool)] for i in range(args.batch_prompts)]
            ptr += args.batch_prompts
            tr0 = time.time()
            grps = rollout_think_batch(
                student, tok, batch_items, roll_max, device, K=args.group_size, enable_thinking=True, temperature=args.temperature, chunk_size=args.rollout_chunk_size
            )
            cost["student_rollout_s"] += time.time() - tr0
            rl_pairs: list[tuple[dict, float]] = []
            opd_trajs: list[dict] = []

            if args.method in ("selfsup_maj_grpo", "selfsup_nolen_ttrl"):
                for g in grps:
                    cost["total_groups"] += 1
                    ans_list = []
                    for tr in g:
                        cost["student_rollout_tokens"] += len(tr["resp_ids"])
                        ans_list.append(
                            extract_pred_norm_unsupervised(tr["ans_text"])
                            if (tr["think_closed"] and tr["ans_text"])
                            else ""
                        )
                    non_empty = [a for a in ans_list if a]
                    if not non_empty:
                        cost["zero_var_skipped_groups"] += 1
                        if args.method == "selfsup_maj_grpo" and args.dead_group_adv != 0.0 and all(not tr["think_closed"] for tr in g):
                            for tr in g[:2]:
                                rl_pairs.append((tr, float(args.dead_group_adv)))
                        continue
                    maj_ans, maj_cnt = collections.Counter(non_empty).most_common(1)[0]
                    if maj_cnt >= 2:
                        rews = []
                        for tr, a in zip(g, ans_list):
                            if args.method == "selfsup_nolen_ttrl":
                                rews.append(1.0 if (tr["think_closed"] and a == maj_ans) else 0.0)
                            elif not tr["think_closed"]:
                                rews.append(args.unclosed_penalty)
                            elif a == maj_ans:
                                rews.append(
                                    compute_concise_reward(
                                        tr["think_len"], roll_max, args.min_think_floor, args.concise_bonus
                                    )
                                )
                            else:
                                rews.append(0.0)
                        arr = np.asarray(rews, dtype=np.float64)
                        if arr.std() > 1e-5:
                            advs = np.clip((arr - arr.mean()) / (arr.std() + 1e-6), -2.0, 2.0)
                            for tr, adv in zip(g, advs):
                                rl_pairs.append((tr, float(adv)))
                        else:
                            cost["zero_var_skipped_groups"] += 1
                    else:
                        cost["zero_var_skipped_groups"] += 1
            else:
                for g in grps:
                    oks = []
                    for tr in g:
                        cost["student_rollout_tokens"] += len(tr["resp_ids"])
                        ok = False
                        if tr["think_closed"] and tr["ans_text"]:
                            ok, _ = grade_math(tr["ans_text"], tr["item"]["gold"], tr["item"]["task"])
                        cost["verifier_eval_calls"] += 1
                        oks.append(ok)
                    if args.method in ("vanilla_grpo_nolen", "dr_grpo", "thinkprune"):
                        rews = [1.0 if ok else 0.0 for ok in oks]
                    elif args.method == "arora_zanette":
                        c_lens = [float(len(tr["resp_ids"])) for tr, ok in zip(g, oks) if ok]
                        mu_c = float(np.mean(c_lens)) if c_lens else 0.0
                        sd_c = float(np.std(c_lens)) if len(c_lens) > 1 else 1.0
                        rews = [
                            (1.0 - 0.4 / (1.0 + math.exp(-max(-10.0, min(10.0, (len(tr["resp_ids"]) - mu_c) / max(sd_c, 1.0)))))) if ok else 0.0
                            for tr, ok in zip(g, oks)
                        ]
                    else:
                        rews = []
                        for tr, ok in zip(g, oks):
                            if not tr["think_closed"]:
                                rews.append(args.unclosed_penalty)
                            elif ok:
                                rews.append(
                                    compute_concise_reward(
                                        tr["think_len"], roll_max, args.min_think_floor, args.concise_bonus
                                    )
                                )
                            else:
                                rews.append(0.0)
                        if args.method == "opd_budget_shaped":
                            for tr, ok in zip(g, oks):
                                if not ok and len(tr["resp_ids"]) >= 4:
                                    opd_trajs.append(tr)
                                    break
                    cost["total_groups"] += 1
                    arr = np.asarray(rews, dtype=np.float64)
                    if arr.std() > 1e-5:
                        advs = np.clip(arr - arr.mean(), -2.0, 2.0) if args.method == "dr_grpo" else np.clip((arr - arr.mean()) / (arr.std() + 1e-6), -2.0, 2.0)
                        for tr, adv in zip(g, advs):
                            rl_pairs.append((tr, float(adv)))
                    else:
                        cost["zero_var_skipped_groups"] += 1
                        if args.method in ("budget_grpo", "opd_budget_shaped", "crossmode_budget_grpo") and args.dead_group_adv != 0.0 and all(not tr["think_closed"] for tr in g):
                            rl_pairs.append((g[0], float(args.dead_group_adv)))

            student.train()
            opt.zero_grad(set_to_none=True)
            loss_val = do_grpo_backward(
                student, ref_model, rl_pairs, device, cost, beta_kl=args.beta_kl,
                dr_grpo_max_len=(float(roll_max) if args.method == "dr_grpo" else None),
            )
            did_aux_grad = False
            if args.method == "opd_budget_shaped" and opd_trajs:
                sel = opd_trajs[:4]
                scale_t = 0.25 / float(len(sel))
                for tr in sel:
                    p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
                    full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
                    p_len, r_len = len(p_ids), len(r_ids)
                    tt0 = time.time()
                    with torch.no_grad():
                        t_lg = teacher(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                    cost["teacher_prefill_s"] += time.time() - tt0
                    cost["teacher_prefill_tokens"] += full.numel()
                    ts0 = time.time()
                    s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                    lt = compute_exact_rkl_loss(s_lg, t_lg) * scale_t
                    lt.backward()
                    cost["student_update_s"] += time.time() - ts0
                    loss_val += float(lt.item())
                    cost["grad_update_tokens"] += r_len
                    did_aux_grad = True
            elif args.method == "crossmode_budget_grpo":
                # Post-</think> NoThink-4B answer-zone Exact-RKL ablation on closed rollouts
                cm_trajs = [
                    tr for g in grps for tr in g
                    if tr["think_closed"]
                    and (find_subseq(tr["resp_ids"], end_think_ids) != -1)
                    and len(tr["resp_ids"][find_subseq(tr["resp_ids"], end_think_ids) + len(end_think_ids) :]) >= 2
                ][:4]
                if cm_trajs:
                    scale_cm = 0.25 / float(len(cm_trajs))
                    for tr in cm_trajs:
                        p_ids, r_ids = tr["prompt_ids"], tr["resp_ids"]
                        ans_start = find_subseq(r_ids, end_think_ids) + len(end_think_ids)
                        ans_ids = r_ids[ans_start:]
                        nt_p = tok.encode(format_prompt_mode(tok, tr["item"]["prompt"], enable_thinking=False), add_special_tokens=False)[:640]
                        nt_full = torch.tensor([nt_p + ans_ids], dtype=torch.long, device=device)
                        tt0 = time.time()
                        with torch.no_grad():
                            t_lg = teacher(input_ids=nt_full, use_cache=False).logits[0, len(nt_p) - 1 : len(nt_p) - 1 + len(ans_ids), :]
                        cost["teacher_prefill_s"] += time.time() - tt0
                        cost["teacher_prefill_tokens"] += nt_full.numel()
                        full = torch.tensor([p_ids + r_ids], dtype=torch.long, device=device)
                        p_len, r_len = len(p_ids), len(r_ids)
                        ts0 = time.time()
                        s_lg = student(input_ids=full, use_cache=False).logits[0, p_len - 1 : p_len - 1 + r_len, :]
                        s_ans = s_lg[ans_start : ans_start + len(ans_ids), :]
                        lt = compute_exact_rkl_loss(s_ans, t_lg) * scale_cm
                        lt.backward()
                        cost["student_update_s"] += time.time() - ts0
                        loss_val += float(lt.item())
                        cost["grad_update_tokens"] += len(ans_ids)
                        did_aux_grad = True
            if rl_pairs or did_aux_grad:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

        step_times.append(time.time() - t_step0)
        losses.append(float(loss_val))
        step += 1
        cost["steps_completed"] = step

    total_wall_s = time.time() - t_start
    cost["total_wall_s"] = round(total_wall_s, 2)
    cost["training_acc_h"] = round(total_wall_s / 3600.0, 5)
    cost["step_timing"] = summarize_step_times(step_times)
    cost["step_times_raw"] = [round(x, 3) for x in step_times]

    ckpt_path = args.ckpt_dir / f"{args.run_id}.pt"
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, ckpt_path)
    out_json = args.out_dir / f"{args.run_id}_train_summary.json"
    with open(out_json, "w") as f:
        json.dump({"run_id": args.run_id, "cost": cost}, f, indent=2)


if __name__ == "__main__":
    main()
